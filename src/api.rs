//! The HTTP side: OpenAI's POST /v1/audio/transcriptions and GET /v1/models,
//! and Piquito's own POST /v1/audio/vad (a recording's speech, as piquito-c
//! segments finds it). Each request's work is the engine's; here are its
//! form, its answer's format, and OpenAI's errors.
//!
//! The key, when the server has one, is the API's, /v1: GET /health, /ping,
//! /version and /metrics take none, as vLLM's take none, so that a probe or
//! a scraper needs no secret. They tell what the server runs and how busy
//! it is, never what a request sent.

use crate::engine::{Busy, Engine, Event, Failure, Health, Task};
use crate::ffi::{self, Device, Model, Opts};
use crate::format::{self, Heard, Transcript};
use crate::metrics::{self, Http};
use crate::serve::Stalled;
use axum::extract::multipart::{Field, MultipartError};
use axum::extract::{DefaultBodyLimit, MatchedPath, Multipart, Path, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc::UnboundedReceiver;

pub struct Server {
    pub engine: Engine,
    /// The key every request bears, if the server has one
    pub api_key: Option<String>,
}

/// The server as its handlers have it, with what the HTTP side counts
struct Api {
    server: Server,
    http: Http,
}

impl std::ops::Deref for Api {
    type Target = Server;

    fn deref(&self) -> &Server {
        &self.server
    }
}

type App = Arc<Api>;

pub fn router(server: Server, max_upload: usize) -> Router {
    let app = Arc::new(Api {
        server,
        http: Http::new(),
    });
    Router::new()
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/audio/vad", post(vad))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model))
        .route_layer(middleware::from_fn_with_state(app.clone(), count))
        .route("/health", get(health))
        .route("/ping", get(ping))
        .route("/version", get(version))
        .route("/metrics", get(prometheus))
        .layer(DefaultBodyLimit::max(max_upload))
        .with_state(app)
}

/// An API request's answer, counted by its route and status
async fn count(State(app): State<App>, req: Request, next: Next) -> Response {
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map_or(String::new(), |p| p.as_str().to_string());
    let res = next.run(req).await;
    app.http.answered(&route, res.status().as_u16());
    res
}

/// An error as OpenAI's API gives one
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    code: Option<&'static str>,
    param: Option<&'static str>,
    message: String,
}

impl ApiError {
    fn invalid(param: &'static str, message: impl Into<String>) -> ApiError {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            code: None,
            param: Some(param),
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> ApiError {
        ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "server_error",
            code: None,
            param: None,
            message: message.into(),
        }
    }

    fn body(&self) -> Value {
        json!({ "error": { "message": self.message, "type": self.kind, "param": self.param, "code": self.code } })
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

impl From<Failure> for ApiError {
    fn from(f: Failure) -> ApiError {
        match f {
            Failure::Unreadable(why) => ApiError::invalid("file", why),
            Failure::TooLong(limit) => ApiError::invalid(
                "file",
                format!(
                    "the recording is longer than this server takes, {limit:.0} s (--max-hours)"
                ),
            ),
            Failure::Internal(why) => ApiError::internal(why),
        }
    }
}

impl From<Busy> for ApiError {
    fn from(_: Busy) -> ApiError {
        ApiError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            kind: "server_error",
            code: Some("server_busy"),
            param: None,
            message: "every request this server takes at once is taken (--max-requests): try again"
                .into(),
        }
    }
}

impl From<MultipartError> for ApiError {
    fn from(e: MultipartError) -> ApiError {
        // an upload that stopped coming (serve's Idle): Stalled, down the
        // errors multer and axum wrap it in
        let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(&e);
        while let Some(c) = cause {
            if let Some(s) = c.downcast_ref::<Stalled>() {
                return ApiError {
                    status: StatusCode::REQUEST_TIMEOUT,
                    kind: "invalid_request_error",
                    code: None,
                    param: Some("file"),
                    message: s.to_string(),
                };
            }
            cause = c.source();
        }
        ApiError {
            status: e.status(),
            kind: "invalid_request_error",
            code: None,
            param: None,
            message: e.body_text(),
        }
    }
}

/// The same bytes, in a time that does not say how many lead
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

fn authorize(app: &Server, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(key) = &app.api_key else {
        return Ok(());
    };
    let given = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("");
    if same(given.as_bytes(), key.as_bytes()) {
        return Ok(());
    }
    Err(ApiError {
        status: StatusCode::UNAUTHORIZED,
        kind: "invalid_request_error",
        code: Some("invalid_api_key"),
        param: None,
        message: "this server takes requests with its key: Authorization: Bearer KEY".into(),
    })
}

/// What a request asks of the transcription, beside its file and format
#[derive(Default)]
struct Asked {
    language: Option<String>,
    /// Piquito's own: piquito-c's --no-retry and --no-context, as false
    retry: Option<bool>,
    context: Option<bool>,
}

/// A request's form. prompt and temperature, Whisper's, are read and left:
/// no model here takes words to expect (pk_model_caps' takes_context) or
/// samples its output.
#[derive(Default)]
struct Form {
    /// The upload, in a scratch file (src/scratch.rs)
    file: Option<std::fs::File>,
    /// Its name as the client gave it, for piquito_json's "file"
    file_name: Option<String>,
    model: String,
    asked: Asked,
    response_format: Option<String>,
    granularities: Vec<String>,
    stream: bool,
}

fn boolean(param: &'static str, s: &str) -> Result<bool, ApiError> {
    match s.trim() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        other => Err(ApiError::invalid(
            param,
            format!("{param} {other}: true or false"),
        )),
    }
}

/// A request's language, a model's two-letter code: a locale ("en-US",
/// "pt_BR") is its language, and "auto", Whisper servers' word for none,
/// is none
fn language(s: &str) -> Option<String> {
    let lower = s.trim().to_lowercase();
    let l = lower.split(['-', '_']).next().unwrap_or_default();
    (!l.is_empty() && l != "auto").then(|| l.to_string())
}

/// An upload's name as piquito_json names its file: what follows the last
/// separator of the name the client gave, as piquito-c names a path's file,
/// and "-", piquito-c's name for stdin, where it gave none
fn base_name(name: Option<&str>) -> String {
    let base = name.unwrap_or_default().rsplit(['/', '\\']).next();
    match base {
        Some(b) if !b.is_empty() => b.to_string(),
        _ => "-".to_string(),
    }
}

async fn form(mut mp: Multipart) -> Result<Form, ApiError> {
    let mut f = Form::default();
    while let Some(field) = mp.next_field().await? {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                f.file_name = field.file_name().map(str::to_string);
                f.file = Some(upload(field).await?)
            }
            "model" => f.model = field.text().await?.trim().to_string(),
            "language" => f.asked.language = language(&field.text().await?),
            "response_format" => f.response_format = Some(field.text().await?.trim().to_string()),
            "timestamp_granularities[]" | "timestamp_granularities" => {
                f.granularities.push(field.text().await?.trim().to_string())
            }
            "stream" => f.stream = boolean("stream", &field.text().await?)?,
            "retry" => f.asked.retry = Some(boolean("retry", &field.text().await?)?),
            "context" => f.asked.context = Some(boolean("context", &field.text().await?)?),
            _ => {}
        }
    }
    Ok(f)
}

/// A file field, written to a scratch file as it comes: an upload is not
/// held in memory
async fn upload(mut field: Field<'_>) -> Result<std::fs::File, ApiError> {
    let failed =
        |e: std::io::Error| ApiError::internal(format!("cannot write the upload to disk: {e}"));
    let mut f = tokio::fs::File::from_std(crate::scratch::file().map_err(failed)?);
    while let Some(bytes) = field.chunk().await? {
        f.write_all(&bytes).await.map_err(failed)?;
    }
    f.flush().await.map_err(failed)?;
    Ok(f.into_std().await)
}

/// The model a request names; for a name the server does not have (an
/// OpenAI client's whisper-1), the first that writes its language, or the
/// first of all
fn pick(app: &Server, name: &str, language: Option<&str>) -> Result<usize, ApiError> {
    let models = app.engine.models();
    if let Some(i) = models.iter().position(|m| m.name == name) {
        return Ok(i);
    }
    match language {
        None => Ok(0),
        Some(l) => models
            .iter()
            .position(|m| m.writes(l))
            .ok_or_else(|| ApiError::invalid("language", format!("no model here writes {l}"))),
    }
}

/// What a request asks of model m (piquito-c's transcribe_opts_of): the
/// model's own transcription (pk_transcribe_defaults), the request's
/// language told to a model that takes one, and its retry and context
/// where it gave them. The language must be one the model writes; a model
/// not told one (Parakeet writes what it hears) still has it as the
/// transcript's, for its sentences' and captions' rules, as piquito-c's
/// --language is where it chose the model. What a model cannot take is
/// refused with why, never passed over.
fn opts_of(m: &Model, f: &Asked) -> Result<Opts, ApiError> {
    let mut o = m.defaults();
    if let Some(l) = &f.language {
        if !m.writes(l) {
            return Err(ApiError::invalid(
                "language",
                format!("{} writes {}, not {l}", m.name, m.languages.join(" ")),
            ));
        }
        if m.caps.takes_language {
            o.ask.language = Some(l.clone());
            m.check(&o.ask)
                .map_err(|why| ApiError::invalid("language", why))?;
        }
    }
    if let Some(r) = f.retry {
        if r && !m.caps.retry {
            return Err(ApiError::invalid(
                "retry",
                format!("{} has no retry of speech it wrote nothing for", m.name),
            ));
        }
        o.retry = r;
    }
    if let Some(c) = f.context {
        if c && !m.caps.context {
            return Err(ApiError::invalid(
                "context",
                format!("{} has no context past a cut in mid-sentence", m.name),
            ));
        }
        o.context = c;
    }
    Ok(o)
}

/// A transcription's chunks as they come, to its end
async fn collect(
    m: &Model,
    mut rx: UnboundedReceiver<Event>,
) -> Result<(usize, Vec<Heard>), ApiError> {
    let mut samples = 0;
    let mut chunks = Vec::new();
    loop {
        match rx.recv().await {
            Some(Event::Planned { samples: n, .. }) => samples = n,
            Some(Event::Chunk(c)) => chunks.push(format::heard(m, &c)),
            Some(Event::Done) => return Ok((samples, chunks)),
            Some(Event::Failed(f)) => return Err(f.into()),
            Some(Event::Speech { .. }) | None => {
                return Err(ApiError::internal("the request was dropped"))
            }
        }
    }
}

fn sse(v: Value) -> SseEvent {
    SseEvent::default().data(v.to_string())
}

fn error_event(e: ApiError) -> SseEvent {
    let mut e = e.body();
    e["type"] = "error".into();
    sse(e)
}

/// The text so far and the sentences just ended: their delta, which goes
/// onto the text
fn delta(text: &mut String, ended: &[format::Sentence]) -> SseEvent {
    let t = format::text_of(ended);
    let delta = if text.is_empty() { t } else { format!(" {t}") };
    text.push_str(&delta);
    sse(json!({ "type": "transcript.text.delta", "delta": delta }))
}

/// A stream's state: hearing the chunks, with the text so far and the
/// sentences under way; or, after the last delta, the event that ends it
enum Streaming {
    Hearing(UnboundedReceiver<Event>, String, format::Sentences),
    Ending(SseEvent),
}

/// stream=true: the sentences each chunk ends, in order, as OpenAI's
/// transcript.text.delta events, and those the recording's end ends; then
/// transcript.text.done with the whole
fn stream(m: Arc<Model>, language: Option<String>, rx: UnboundedReceiver<Event>) -> Response {
    let start = Streaming::Hearing(
        rx,
        String::new(),
        format::Sentences::new(&m, language.as_deref()),
    );
    let events = futures::stream::unfold(Some(start), move |st| {
        let m = m.clone();
        async move {
            let (mut rx, mut text, mut sentences) = match st? {
                Streaming::Ending(e) => return Some((Ok::<_, Infallible>(e), None)),
                Streaming::Hearing(rx, text, sentences) => (rx, text, sentences),
            };
            let no_memory = || error_event(ApiError::internal("out of memory"));
            let last = loop {
                match rx.recv().await {
                    Some(Event::Chunk(c)) => {
                        let Some(ended) = sentences.add(&format::heard(&m, &c)) else {
                            break no_memory();
                        };
                        if ended.is_empty() {
                            continue;
                        }
                        let e = delta(&mut text, &ended);
                        return Some((Ok(e), Some(Streaming::Hearing(rx, text, sentences))));
                    }
                    Some(Event::Planned { .. }) => continue,
                    Some(Event::Done) => {
                        let Some(ended) = sentences.finish() else {
                            break no_memory();
                        };
                        let e = (!ended.is_empty()).then(|| delta(&mut text, &ended));
                        let done = sse(json!({ "type": "transcript.text.done", "text": text }));
                        match e {
                            Some(e) => return Some((Ok(e), Some(Streaming::Ending(done)))),
                            None => break done,
                        }
                    }
                    Some(Event::Failed(f)) => break error_event(f.into()),
                    Some(Event::Speech { .. }) | None => {
                        break error_event(ApiError::internal("the request was dropped"))
                    }
                }
            };
            Some((Ok(last), None))
        }
    });
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn plain(content_type: &'static str, body: String) -> Response {
    ([(header::CONTENT_TYPE, content_type)], body).into_response()
}

const FORMATS: &str = "json, text, srt, vtt, verbose_json or piquito_json";

async fn transcriptions(
    State(app): State<App>,
    headers: HeaderMap,
    mp: Multipart,
) -> Result<Response, ApiError> {
    authorize(&app, &headers)?;
    // the request's slot before its upload: uploads coming in count against
    // --max-requests, bytes and all, and a busy server says so before the
    // file is sent
    let slot = app.engine.slot()?;
    let f = form(mp).await?;
    let format = f.response_format.clone().unwrap_or_else(|| "json".into());
    if !matches!(
        format.as_str(),
        "json" | "text" | "srt" | "vtt" | "verbose_json" | "piquito_json"
    ) {
        return Err(ApiError::invalid(
            "response_format",
            format!("response_format {format}: {FORMATS}"),
        ));
    }
    if let Some(g) = f
        .granularities
        .iter()
        .find(|g| *g != "word" && *g != "segment")
    {
        return Err(ApiError::invalid(
            "timestamp_granularities",
            format!("timestamp_granularities {g}: word or segment"),
        ));
    }
    let file_name = base_name(f.file_name.as_deref());
    let file = f.file.ok_or_else(|| ApiError::invalid("file", "no file"))?;
    let i = pick(&app, &f.model, f.asked.language.as_deref())?;
    let m = app.engine.models()[i].clone();
    let o = opts_of(&m, &f.asked)?;
    // Each of its words has its whole chunk's times, which would be written
    // as if they were the word's: refused, as piquito-c refuses --srt and
    // --vtt. A stream is text whatever the format
    if !f.stream && !m.caps.word_times && matches!(format.as_str(), "srt" | "vtt" | "verbose_json")
    {
        return Err(ApiError::invalid(
            "response_format",
            format!(
                "{} has no times for its words, which {format} needs: json, text or piquito_json",
                m.name
            ),
        ));
    }
    let t0 = Instant::now();
    let mut rx = slot.submit(i, file, Task::Transcribe(o.clone()));
    if f.stream {
        // An upload that is not audio is an error before the stream, not in it
        return match rx.recv().await {
            Some(Event::Planned { .. }) => Ok(stream(m, f.asked.language, rx)),
            Some(Event::Failed(f)) => Err(f.into()),
            _ => Err(ApiError::internal("the request was dropped")),
        };
    }
    let (samples, chunks) = collect(&m, rx).await?;
    let t = Transcript {
        model: &m,
        fast: app.engine.fast(),
        file: file_name,
        samples,
        opts: o,
        language: f.asked.language,
        chunks,
    };
    let took = t0.elapsed().as_secs_f64();
    tracing::info!(
        "{}: {:.1} s of audio in {:.2} s ({:.0}x), {} chunks, {}",
        m.name,
        t.seconds(),
        took,
        t.seconds() / took.max(1e-9),
        t.chunks.len(),
        format
    );
    let words = f.granularities.iter().any(|g| g == "word");
    let segments = f.granularities.is_empty() || f.granularities.iter().any(|g| g == "segment");
    let no_memory = || ApiError::internal("out of memory");
    Ok(match format.as_str() {
        "json" => Json(format::json(&t).ok_or_else(no_memory)?).into_response(),
        "text" => plain(
            "text/plain; charset=utf-8",
            t.text().ok_or_else(no_memory)? + "\n",
        ),
        "srt" => plain(
            "text/plain; charset=utf-8",
            format::subtitles(&t, false).ok_or_else(no_memory)?,
        ),
        "vtt" => plain(
            "text/vtt; charset=utf-8",
            format::subtitles(&t, true).ok_or_else(no_memory)?,
        ),
        "verbose_json" => {
            Json(format::verbose_json(&t, segments, words).ok_or_else(no_memory)?).into_response()
        }
        _ => plain(
            "application/json",
            format::piquito_json(&t).ok_or_else(no_memory)?,
        ),
    })
}

/// A recording's speech: Silero's segments with its defaults, as piquito-c
/// segments prints them, in seconds
async fn vad(
    State(app): State<App>,
    headers: HeaderMap,
    mp: Multipart,
) -> Result<Json<Value>, ApiError> {
    authorize(&app, &headers)?;
    let slot = app.engine.slot()?; // as a transcription's
    let f = form(mp).await?;
    let file = f.file.ok_or_else(|| ApiError::invalid("file", "no file"))?;
    let i = pick(&app, &f.model, None)?; // each model file holds the VAD
    let rate = app.engine.models()[i].rate as f64;
    let mut rx = slot.submit(i, file, Task::Speech);
    match rx.recv().await {
        Some(Event::Speech { samples, segments }) => {
            let segs: Vec<Value> = segments
                .iter()
                .map(|s| json!({ "start": s.start as f64 / rate, "end": s.end as f64 / rate }))
                .collect();
            Ok(Json(
                json!({ "duration": samples as f64 / rate, "segments": segs }),
            ))
        }
        Some(Event::Failed(f)) => Err(f.into()),
        _ => Err(ApiError::internal("the request was dropped")),
    }
}

fn model_json(m: &Model) -> Value {
    let owner = if m.credit.is_empty() {
        "piquito"
    } else {
        m.credit.as_str()
    };
    json!({ "id": m.name, "object": "model", "created": 0, "owned_by": owner })
}

async fn models(State(app): State<App>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    authorize(&app, &headers)?;
    let data: Vec<Value> = app.engine.models().iter().map(|m| model_json(m)).collect();
    Ok(Json(json!({ "object": "list", "data": data })))
}

async fn model(
    State(app): State<App>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    authorize(&app, &headers)?;
    match app.engine.models().iter().find(|m| m.name == id) {
        Some(m) => Ok(Json(model_json(m))),
        None => Err(ApiError {
            status: StatusCode::NOT_FOUND,
            kind: "invalid_request_error",
            code: Some("model_not_found"),
            param: Some("model"),
            message: format!("no model {id} here"),
        }),
    }
}

fn status(h: Health) -> (&'static str, StatusCode) {
    match h {
        Health::Ok => ("ok", StatusCode::OK),
        Health::Degraded => ("degraded", StatusCode::OK),
        Health::Unavailable => ("unavailable", StatusCode::SERVICE_UNAVAILABLE),
    }
}

/// Whether the server can hear a request, and what it is doing: 200 while a
/// worker can ("ok" when every one can, "degraded" when some cannot), 503
/// when none can
async fn health(State(app): State<App>) -> (StatusCode, Json<Value>) {
    let w = app.engine.workers_now();
    let (said, code) = status(w.health());
    let (backend, compiler) = ffi::backend();
    let body = json!({
        "status": said,
        "workers": app.engine.workers,
        "worker_threads": app.engine.worker_threads,
        "workers_busy": w.busy,
        "workers_failed": w.failed,
        "requests": app.engine.requests(),
        "max_requests": app.engine.max_requests(),
        "fast": app.engine.fast(),
        "gpu": app.engine.device() == Device::Gpu,
        "backend": backend,
        "compiler": compiler,
    });
    (code, Json(body))
}

/// /health's status alone, with no body, as vLLM's and SGLang's /ping
async fn ping(State(app): State<App>) -> StatusCode {
    status(app.engine.workers_now().health()).1
}

/// The server's version, and libpiquito's
async fn version() -> Json<Value> {
    Json(json!({ "version": env!("CARGO_PKG_VERSION"), "libpiquito": ffi::version() }))
}

async fn prometheus(State(app): State<App>) -> Response {
    plain(
        "text/plain; version=0.0.4; charset=utf-8",
        metrics::page(&app.engine, &app.http),
    )
}

use clap::Parser;
use piquito_server::api::{self, Server};
use piquito_server::engine::{Config, Engine, IDLE};
use piquito_server::ffi::{self, Asr, Device, Model};
use piquito_server::ffmpeg::Ffmpeg;
use piquito_server::serve;
use std::io::IsTerminal;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

const HELP: &str = "\
usage: piquito-server -m FILE.pkf [options]   serve OpenAI's speech-to-text API

  -m, --model FILE.pkf    a recognizer's model to serve (repeatable), such as
                          cohere-transcribe-2.0-nano.pkf; the first is the
                          default
  -t, --threads N         threads (default: one per core, and no more than a
                          CPU quota such as Docker's --cpus, to the nearest
                          CPU)
  -w, --workers N         workers, the threads dealt among them (default: one
                          per 4 threads); a worker hears one chunk at a time
  -l, --listen ADDR       address to listen on (127.0.0.1:8000)
      --api-key KEY       require \"Authorization: Bearer KEY\" ($PIQUITO_API_KEY)
      --max-upload-mb MB  largest upload (256)
      --max-hours H       longest recording (4)
      --max-requests N    requests at once (16); more get 503
      --gpu               every model's encoder on a GPU, through Vulkan (Linux),
                          or the server does not start; without it, the CPU
      --fast              Parakeet on the CPU up to 7% faster; transcripts may
                          differ slightly (not with --gpu, nor a Cohere model)
      --ffmpeg PATH       ffmpeg 6.0 or later, for formats besides WAV and AIFF
      --no-idle-release   hold the workers' buffers from the start and when idle
                          (by default they go after 30 s with no request)
  -V, --version           the version

piquito-server ends 1 where it cannot start (a model, a device, ffmpeg or the
address not to be had), and 2 where the command line cannot be acted on.
";

#[derive(Parser)]
#[command(version, override_help = HELP)]
struct Args {
    #[arg(short, long = "model", value_name = "FILE.pkf", required = true)]
    model: Vec<PathBuf>,
    #[arg(short, long, value_name = "N")]
    threads: Option<usize>,
    #[arg(short, long, value_name = "N")]
    workers: Option<usize>,
    #[arg(short, long, value_name = "ADDR", default_value = "127.0.0.1:8000")]
    listen: SocketAddr,
    #[arg(
        long,
        value_name = "KEY",
        env = "PIQUITO_API_KEY",
        hide_env_values = true
    )]
    api_key: Option<String>,
    #[arg(long, value_name = "MB", default_value_t = 256)]
    max_upload_mb: usize,
    #[arg(long, value_name = "H", default_value_t = 4.0)]
    max_hours: f64,
    #[arg(long, value_name = "N", default_value_t = 16)]
    max_requests: usize,
    // Where the encoders run: the CPU, the same transcript on every machine,
    // unless the operator names the GPU; never the library's own choice
    #[arg(long)]
    gpu: bool,
    // pk_asr_set_fast_mode: WER level, a few more transcripts not float32's
    #[arg(long)]
    fast: bool,
    #[arg(long, value_name = "PATH")]
    ffmpeg: Option<PathBuf>,
    // Where memory is shared and tight (a DGX Spark beside an LLM): what is
    // held stays held, not taken again when a request comes
    #[arg(long)]
    no_idle_release: bool,
}

/// A command line that cannot be acted on, on any machine: exit 2, where a
/// run that failed (a file, a device not there) ends 1, as piquito-c's do
fn bad(why: impl std::fmt::Display) -> ExitCode {
    eprintln!("piquito-server: {why}");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal())
        .init();
    // A setting under the name pktito had: refused, not passed over. An env
    // file from before the rename that sets PKTITO_API_KEY would otherwise
    // start a server that asks for no key.
    if let Some(old) = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .find(|k| k.starts_with("PKTITO_"))
    {
        return bad(format!(
            "{old} is now PIQUITO_{}: rename it",
            &old["PKTITO_".len()..]
        ));
    }
    let args = Args::parse();
    // what can be refused before anything is opened
    if args.fast && args.gpu {
        return bad("--fast is the CPU's arithmetic: not with --gpu");
    }
    if args.threads == Some(0) {
        return bad("-t: 1 or more");
    }
    if args.max_requests == 0 {
        return bad("--max-requests: 1 or more");
    }
    if args.max_upload_mb == 0 {
        return bad("--max-upload-mb: 1 or more");
    }
    if args.max_hours.is_nan() || args.max_hours <= 0.0 {
        return bad("--max-hours: more than 0");
    }
    let mut models = Vec::new();
    for path in &args.model {
        match Model::load(path) {
            Ok(m) => models.push(Arc::new(m)),
            Err(e) => {
                eprintln!("piquito-server: {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        }
    }
    // Uploads and their samples go to scratch files (src/scratch.rs): a
    // folder that cannot take one would fail every request
    match piquito_server::scratch::folder() {
        Ok((dir, tmpfs)) => {
            tracing::info!("scratch files in {}", dir.display());
            if tmpfs {
                tracing::warn!(
                    "{} is a tmpfs: uploads and their samples there are held in memory (TMPDIR names a folder on disk)",
                    dir.display()
                );
            }
        }
        Err(e) => {
            eprintln!("piquito-server: no folder for scratch files (TMPDIR, /var/tmp, /tmp): {e}");
            return ExitCode::FAILURE;
        }
    }
    // The ffmpeg's check: it runs under a decode's limits, and reads fd:
    let ffmpeg = match &args.ffmpeg {
        Some(p) => {
            // ffmpeg runs as the server's user, who can read a dumpable
            // process's environment, and the key in it, through /proc: in
            // Docker as DOCKER.md runs it, a stand-in for an ffmpeg that a
            // crafted upload took over read it (2026-11-04). The /proc
            // entries of a process that is not dumpable are root's.
            #[cfg(target_os = "linux")]
            if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0) } != 0 {
                eprintln!(
                    "piquito-server: --ffmpeg: cannot hide the server's environment: {}",
                    std::io::Error::last_os_error()
                );
                return ExitCode::FAILURE;
            }
            match Ffmpeg::new(p, args.max_hours * 3600.0) {
                Ok(f) => Some(Arc::new(f)),
                Err(e) => {
                    eprintln!("piquito-server: --ffmpeg {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        None => None,
    };
    // --fast is a model's that has the mode (Parakeet's encoder): with one
    // that has none it would change nothing there, and is refused
    if args.fast {
        if let Some(m) = models.iter().find(|m| !m.caps.fast_mode) {
            return bad(format!(
                "--fast: {} has no fast mode (Parakeet's encoder alone has one)",
                m.name
            ));
        }
    }
    let device = if args.gpu { Device::Gpu } else { Device::Cpu };
    // --gpu is a GPU or nothing: every model's encoder opened on it now,
    // or the server does not start
    if device == Device::Gpu {
        for m in &models {
            let Some(mut a) = Asr::new(m, 1, false, device) else {
                eprintln!("piquito-server: {}: out of memory", m.name);
                return ExitCode::FAILURE;
            };
            let (on, gpu) = a.gpu_open();
            if !on {
                eprintln!(
                    "piquito-server: --gpu: no GPU runs {} here: {}",
                    m.name, gpu.reason
                );
                return ExitCode::FAILURE;
            }
            tracing::info!("{} on the GPU: {}, {}", m.name, gpu.device, gpu.driver);
        }
    }
    // libpiquito's count of the cores, from a transcriber made to ask it
    let threads = args
        .threads
        .unwrap_or_else(|| Asr::new(&models[0], 0, false, Device::Cpu).map_or(1, |a| a.threads()));
    // A worker for every 4 threads: libpiquito's own split of a transcriber's
    // threads into lanes (core/asr.h, PK_LANE_THREADS), the threads 4 doesn't
    // divide dealt among them. Smaller workers hear more at once, but a
    // one-chunk request about twice as slowly on half the threads
    // (AGENT_NOTES.md, "Smaller workers"); -w 1, one worker with every
    // thread, hears it as fast as piquito-c does.
    let workers = args.workers.unwrap_or((threads / 4).max(1));
    if workers == 0 || workers > threads {
        return bad(format!("-w: from 1 to the threads ({threads})"));
    }
    if args.workers.is_some() && threads % workers != 0 {
        tracing::warn!("{threads} threads don't divide evenly into {workers} workers");
    }
    let engine = Engine::new(
        models.clone(),
        Config {
            threads,
            workers,
            fast: args.fast,
            device,
            max_requests: args.max_requests,
            max_seconds: args.max_hours * 3600.0,
            ffmpeg: ffmpeg.clone(),
            idle: (!args.no_idle_release).then_some(IDLE),
        },
    );
    if args.no_idle_release && !engine.held_from_start() {
        eprintln!(
            "piquito-server: --no-idle-release: out of memory or threads making every worker's \
             transcriber ({workers} workers, {} model{})",
            models.len(),
            if models.len() == 1 { "" } else { "s" }
        );
        return ExitCode::FAILURE;
    }
    let (backend, compiler) = ffi::backend();
    tracing::info!(
        "{}, {backend}, {compiler}{}",
        workers_of(&engine.worker_threads),
        match (args.fast, device) {
            (true, _) => ", fast mode",
            (_, Device::Gpu) => ", encoders on the GPU",
            _ => "",
        }
    );
    for m in &models {
        tracing::info!("model {}, {}", m.name, m.languages.join(" "));
    }
    match &ffmpeg {
        Some(f) => tracing::info!(
            "formats besides WAV and AIFF: {}, {}",
            f.path.display(),
            f.version
        ),
        None => tracing::info!("WAV and AIFF only (--ffmpeg PATH for other formats)"),
    }
    let app = api::router(
        Server {
            engine,
            api_key: args.api_key,
        },
        args.max_upload_mb << 20,
    );
    // The HTTP side's threads read uploads and write answers; the workers
    // have the transcription's
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("piquito-http")
        .enable_all()
        .build()
        .expect("a runtime");
    let served = rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(args.listen).await?;
        tracing::info!("listening on http://{}", listener.local_addr()?);
        serve::serve(listener, app, serve::HEADERS, serve::STALL).await;
        Ok::<_, std::io::Error>(())
    });
    if let Err(e) = served {
        eprintln!("piquito-server: {}: {e}", args.listen);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

/// "2 workers of 4 threads", or where they differ "3 workers: 2 of 5
/// threads, 1 of 4"
fn workers_of(each: &[usize]) -> String {
    let plural =
        |n: usize, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
    let (most, least) = (each[0], each[each.len() - 1]);
    if most == least {
        return format!(
            "{} of {}",
            plural(each.len(), "worker", "workers"),
            plural(most, "thread", "threads")
        );
    }
    let wide = each.iter().filter(|&&n| n == most).count();
    format!(
        "{} workers: {wide} of {most} threads, {} of {least}",
        each.len(),
        each.len() - wide
    )
}

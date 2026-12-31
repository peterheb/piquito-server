//! libpiquito through its own `extern "C"` (core/piquito.h, core/wav.h,
//! core/resample.h), and the few safe types the server holds it by.
//!
//! Each `Pk` struct is the header's, field for field and in its order: a
//! mirror that went stale would still compile, and read every field after
//! the change wrong, so tests/layout.rs compiles the header with these
//! sizes and offsets asserted and fails on any that differ.
//!
//! The library's own rules carry over: a model is read-only once loaded and
//! may be shared by any number of threads (Model is Sync); a transcriber
//! belongs to one thread at a time (Asr is Send, not Sync), as does a
//! step-wise transcription (Steps), which the engine moves between threads
//! only under its lock.

use std::ffi::{c_char, c_int, c_long, c_void, CStr, CString};
use std::path::Path;

/// A token and when the model wrote it, in samples from its stretch's
/// first (pk_tok)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PkTok {
    pub id: i32,
    pub start: i32,
    pub end: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PkSeg {
    pub start: i64,
    pub end: i64,
}

/// A recording as libpiquito reads it, a stretch at a time through `read`
/// (pk_audio), here a Source's
#[repr(C)]
pub struct PkAudio {
    pub n: i64,
    pub read: Option<unsafe extern "C" fn(*mut c_void, i64, *mut f32, usize) -> c_int>,
    pub arg: *mut c_void,
    /// for a recording still being read; a Source's length is known
    pub wait: Option<unsafe extern "C" fn(*mut c_void, i64) -> i64>,
}

/// A recording at the model's rate, read a stretch at a time: what the
/// library is given of it (pk_audio). A call reads one stretch at a time
/// but not always on the thread that called it, and the engine's workers
/// read their chunks at once, so a Source is Sync.
pub trait Source: Sync {
    /// Its samples
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Samples [at, at + out.len()) into out; false if they cannot be read
    fn read(&self, at: usize, out: &mut [f32]) -> bool;
}

/// The library's read of a Source
unsafe extern "C" fn source_read<S: Source>(
    arg: *mut c_void,
    at: i64,
    out: *mut f32,
    n: usize,
) -> c_int {
    let s = &*(arg as *const S);
    let out = std::slice::from_raw_parts_mut(out, n);
    // a panic does not cross into C
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.read(at as usize, out))) {
        Ok(true) => 0,
        _ => -1,
    }
}

/// x as a pk_audio, which points at x
fn audio_of<S: Source>(x: &S) -> PkAudio {
    PkAudio {
        n: x.len() as i64,
        read: Some(source_read::<S>),
        arg: x as *const S as *mut c_void,
        wait: None,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PkJob {
    pub chunk: usize,
    pub retry: c_int,
    pub at: PkSeg,
}

/// What a caller says of a recording (pk_ask): NULL and PK_STYLE_DEFAULT
/// are the model's own
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PkAsk {
    pub language: *const c_char,
    pub context: *const c_char,
    /// pk_style: an enum, an int in C
    pub style: c_int,
}

pub const PK_STYLE_DEFAULT: c_int = 0;
pub const PK_STYLE_VERBATIM: c_int = 1;
pub const PK_STYLE_CLEAN: c_int = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PkTranscribeOpts {
    pub max_chunk_s: f64,
    pub retry: c_int,
    pub context: c_int,
    pub ask: PkAsk,
}

/// A word: bytes [text, text + len) of its stretch's text, and when it was
/// said, [start, end) in samples, its letters ending at said; tokens [tok,
/// tok + ntok) (pk_word)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PkWord {
    pub text: i32,
    pub len: i32,
    pub start: i32,
    pub end: i32,
    pub said: i32,
    pub tok: i32,
    pub ntok: i32,
}

/// What was heard in a stretch of audio (pk_heard)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PkHeard {
    pub text: *const c_char,
    pub text_len: usize,
    pub language: *const c_char,
    pub words: *const PkWord,
    pub n_words: c_long,
    pub toks: *const PkTok,
    pub n_toks: c_long,
}

impl PkHeard {
    fn empty() -> PkHeard {
        PkHeard {
            text: std::ptr::null(),
            text_len: 0,
            language: std::ptr::null(),
            words: std::ptr::null(),
            n_words: 0,
            toks: std::ptr::null(),
            n_toks: 0,
        }
    }
}

#[repr(C)]
pub struct PkChunkOut {
    pub i: usize,
    pub n: usize,
    pub at: PkSeg,
    pub heard: PkHeard,
    pub retried: c_int,
    pub done: i64,
    pub total: i64,
    /// 1 only of a recording still being read
    pub provisional: c_int,
    pub speech: *const PkSeg,
    pub n_speech: usize,
}

/// What a model is and can do (pk_model_caps)
#[repr(C)]
pub struct PkModelCaps {
    /// pk_task: an enum, an int in C
    pub task: c_int,
    pub family: *const c_char,
    pub id: *const c_char,
    pub languages: *const c_char,
    pub takes_language: c_int,
    pub tells_language: c_int,
    pub takes_context: c_int,
    pub styles: c_int,
    pub word_times: c_int,
    pub streams: c_int,
    pub fast_mode: c_int,
    pub time_step_s: f64,
    pub chunk_s: f64,
    pub max_chunk_s: f64,
    pub retry: c_int,
    pub context: c_int,
}

pub const PK_TASK_ASR: c_int = 1;

/// A word of a transcript with its own text and its times in milliseconds
/// of the recording (pk_tword)
#[repr(C)]
pub struct PkTword {
    pub text: *const c_char,
    pub start: i64,
    pub end: i64,
    pub said: i64,
    pub glued: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PkSegParams {
    pub threshold: f64,
    pub neg_threshold: f64,
    pub min_speech_ms: f64,
    pub max_speech_s: f64,
    pub min_silence_ms: f64,
    pub speech_pad_ms: f64,
    pub min_silence_at_max_speech_ms: f64,
    pub use_max_poss_sil_at_max_speech: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PkCue {
    pub first: i32,
    pub n: i32,
    pub line2: i32,
    pub chars: i32,
    pub flags: i32,
    pub start: i64,
    pub end: i64,
}

pub const PK_CUE_PAUSE: i32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PkSentence {
    pub first: i32,
    pub n: i32,
    pub flags: i32,
}

/// A passage where the model likely failed (pk_mark): milliseconds
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PkMark {
    pub start: i64,
    pub end: i64,
    pub kinds: c_int,
    pub unheard: i64,
}

/// A GPU's state as the library says it (pk_gpu_info)
#[repr(C)]
pub struct PkGpuInfo {
    /// pk_gpu_status: an enum, an int in C
    pub status: c_int,
    pub api: [c_char; 16],
    pub device: [c_char; 128],
    pub driver: [c_char; 64],
    pub tier: [c_char; 64],
    pub reason: [c_char; 160],
    pub gpu_gmac: f64,
    pub cpu_gmac: f64,
    pub exact: c_int,
    pub asr: c_int,
    pub diar: c_int,
}

/// pk_asr_set_gpu's modes: the CPU alone, or a GPU or nothing (gpu/gpu.h;
/// 1, the library's own choice, is not one the server makes)
const GPU_OFF: c_int = 0;
const GPU_FORCE: c_int = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PkWavInfo {
    pub rate: u32,
    pub channels: u32,
    pub format: u32,
    pub bytes: u32,
    pub frames: u64,
}

#[repr(C)]
pub struct PkModel {
    _private: [u8; 0],
}
#[repr(C)]
pub struct PkAsr {
    _private: [u8; 0],
}
#[repr(C)]
pub struct PkSteps {
    _private: [u8; 0],
}
#[repr(C)]
pub struct PkWav {
    _private: [u8; 0],
}
#[repr(C)]
pub struct PkResampler {
    _private: [u8; 0],
}

extern "C" {
    fn pk_model_load(path: *const c_char, err: *mut c_char, errlen: usize) -> *mut PkModel;
    fn pk_model_free(m: *mut PkModel);
    fn pk_model_name(m: *const PkModel) -> *const c_char;
    fn pk_model_meta(m: *const PkModel, key: *const c_char) -> *const c_char;
    fn pk_model_has_encoder(m: *const PkModel) -> c_int;
    fn pk_model_rate(m: *const PkModel) -> c_int;
    fn pk_model_caps_get(m: *const PkModel, out: *mut PkModelCaps);
    fn pk_asr_check(m: *const PkModel, ask: *const PkAsk, err: *mut c_char, errlen: usize)
        -> c_int;
    fn pk_asr_new(m: *const PkModel, threads: c_int) -> *mut PkAsr;
    fn pk_asr_free(a: *mut PkAsr);
    fn pk_asr_threads(a: *const PkAsr) -> c_int;
    fn pk_asr_set_fast_mode(a: *mut PkAsr, on: c_int);
    fn pk_asr_set_gpu(a: *mut PkAsr, mode: c_int) -> c_int;
    fn pk_asr_gpu(a: *const PkAsr, out: *mut PkGpuInfo) -> c_int;
    fn pk_asr_gpu_open(a: *mut PkAsr, out: *mut PkGpuInfo) -> c_int;
    fn pk_asr_run(
        a: *mut PkAsr,
        x: *const f32,
        n: usize,
        ask: *const PkAsk,
        out: *mut PkHeard,
    ) -> c_long;
    fn pk_transcribe_defaults(m: *const PkModel, o: *mut PkTranscribeOpts);
    fn pk_steps_new(a: *mut PkAsr, x: *const PkAudio, o: *const PkTranscribeOpts) -> *mut PkSteps;
    fn pk_steps_chunks(s: *const PkSteps) -> usize;
    fn pk_steps_job(s: *mut PkSteps, j: *mut PkJob) -> c_int;
    fn pk_steps_put(s: *mut PkSteps, j: *const PkJob, heard: *const PkHeard) -> c_int;
    fn pk_steps_take(s: *mut PkSteps, out: *mut PkChunkOut) -> c_int;
    fn pk_steps_free(s: *mut PkSteps);
    fn pk_piece(m: *const PkModel, id: i32, len: *mut usize) -> *const c_char;
    fn pk_backend() -> *const c_char;
    fn pk_compiler() -> *const c_char;
    fn pk_version() -> *const c_char;
    fn pk_gpu_describe(out: *mut PkGpuInfo);
    fn pk_seg_defaults(p: *mut PkSegParams);
    fn pk_asr_speech(
        a: *mut PkAsr,
        x: *const PkAudio,
        p: *const PkSegParams,
        out: *mut PkSeg,
        cap: usize,
    ) -> c_long;
    fn pk_twords(
        h: *const PkHeard,
        at: i64,
        rate: c_int,
        buf: *mut c_char,
        cap: usize,
        out: *mut PkTword,
    ) -> usize;
    fn pk_captions(
        w: *const PkTword,
        n: usize,
        speaker: *const i32,
        lang: *const c_char,
        media_end: i64,
        out: *mut PkCue,
    ) -> c_long;
    fn pk_language_guess(w: *const PkTword, n: usize) -> *const c_char;
    fn pk_sentences(
        w: *const PkTword,
        n: usize,
        speaker: *const i32,
        lang: *const c_char,
        done: c_int,
        out: *mut PkSentence,
    ) -> c_long;
    fn pk_marks(
        w: *const PkTword,
        n: usize,
        speech: *const PkSeg,
        ns: usize,
        rate: c_int,
        lang: *const c_char,
        out: *mut PkMark,
        cap: usize,
    ) -> c_long;
    pub fn pk_wav_open_file(
        f: *mut libc::FILE,
        name: *const c_char,
        info: *mut PkWavInfo,
        err: *mut c_char,
        errlen: usize,
    ) -> *mut PkWav;
    pub fn pk_wav_read(w: *mut PkWav, out: *mut f32, n: usize) -> usize;
    pub fn pk_wav_seekable(w: *mut PkWav, frames: *mut u64) -> c_int;
    pub fn pk_wav_seek(w: *mut PkWav, frame: u64) -> c_int;
    pub fn pk_wav_status(w: *const PkWav, err: *mut c_char, errlen: usize) -> c_int;
    pub fn pk_wav_close(w: *mut PkWav);
    fn pk_resampler_new(from: u32, to: u32) -> *mut PkResampler;
    fn pk_resampler_free(r: *mut PkResampler);
    fn pk_resample_room(r: *const PkResampler, n: usize) -> usize;
    fn pk_resample(r: *mut PkResampler, input: *const f32, n: usize, out: *mut f32) -> usize;
    fn pk_resample_flush(r: *mut PkResampler, out: *mut f32) -> usize;
    fn pk_resample_total(r: *const PkResampler, n: u64) -> u64;
    fn pk_resampler_seek(r: *mut PkResampler, at: u64, skip: *mut usize) -> u64;
}

fn owned(s: *const c_char) -> String {
    if s.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

/// An error buffer's message, up to its NUL
pub fn message(err: &[c_char]) -> String {
    // c_char is i8 on x86-64 and u8 on Arm, where the cast is to its own type
    #[allow(clippy::unnecessary_cast)]
    let bytes: Vec<u8> = err
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The backend the library was built with, and the compiler that built it
pub fn backend() -> (String, String) {
    unsafe { (owned(pk_backend()), owned(pk_compiler())) }
}

/// The library's version (PIQUITO_VERSION)
pub fn version() -> String {
    unsafe { owned(pk_version()) }
}

/// How a transcript is written, of those a model writes in (pk_style)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Style {
    /// The model's own
    #[default]
    Default,
    Verbatim,
    Clean,
}

/// What a request says of its recording (pk_ask): the language spoken, a
/// two-letter code the model lists, and the style. A model that cannot
/// take one refuses it (Model::check), and never passes it over.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ask {
    pub language: Option<String>,
    pub style: Style,
}

impl Ask {
    /// f with the ask as libpiquito reads it, its language's string alive
    /// for the call
    fn with<R>(&self, f: impl FnOnce(&PkAsk) -> R) -> R {
        let language = self
            .language
            .as_deref()
            .map(|l| CString::new(l).unwrap_or_default());
        let ask = PkAsk {
            language: language.as_ref().map_or(std::ptr::null(), |l| l.as_ptr()),
            context: std::ptr::null(),
            style: match self.style {
                Style::Default => PK_STYLE_DEFAULT,
                Style::Verbatim => PK_STYLE_VERBATIM,
                Style::Clean => PK_STYLE_CLEAN,
            },
        };
        f(&ask)
    }
}

/// How a recording is transcribed (pk_transcribe_opts): the longest chunk,
/// the retry of speech the model wrote nothing for, the context past a cut
/// in mid-sentence, and what is said of it
#[derive(Clone, Debug, PartialEq)]
pub struct Opts {
    pub max_chunk_s: f64,
    pub retry: bool,
    pub context: bool,
    pub ask: Ask,
}

impl Opts {
    fn with<R>(&self, f: impl FnOnce(&PkTranscribeOpts) -> R) -> R {
        self.ask.with(|ask| {
            f(&PkTranscribeOpts {
                max_chunk_s: self.max_chunk_s,
                retry: self.retry as c_int,
                context: self.context as c_int,
                ask: *ask,
            })
        })
    }
}

/// What a recognizer's model can do and be asked (pk_model_caps), owned
#[derive(Clone, Debug, Default)]
pub struct Caps {
    /// The file's architecture: "parakeet-tdt", "cohere-asr"
    pub family: String,
    /// The file's digest, 64 hex digits
    pub id: String,
    /// It may be told the language spoken
    pub takes_language: bool,
    /// Bits 1 << style of the styles it writes in
    pub styles: i32,
    /// Its words have times
    pub word_times: bool,
    /// pk_asr_set_fast_mode changes something
    pub fast_mode: bool,
    /// What its times are multiples of, in seconds
    pub time_step_s: f64,
    /// The most it hears at once, in seconds; 0, no limit of its own
    pub max_chunk_s: f64,
    /// It has the retry, and the context past a cut
    pub retry: bool,
    pub context: bool,
}

/// A loaded .pkf: a recognizer, its vocabulary and Silero's VAD
pub struct Model {
    ptr: *mut PkModel,
    pub name: String,
    /// The languages it writes, two-letter codes (its "languages" metadata)
    pub languages: Vec<String>,
    /// It writes English alone, and English's rules apply to its captions
    pub english: bool,
    /// Whose model it is (its "credit" metadata: NVIDIA's, Cohere's)
    pub credit: String,
    pub rate: u32,
    pub caps: Caps,
}

// core/piquito.h: "A model is read-only once loaded and may be shared by any
// number of transcribers on any number of threads".
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    /// A recognizer's model file, whole: a diarizer's, an embedder's or a
    /// slim file (its only encoder an NPU's, which the server runs none of)
    /// is refused, with why
    pub fn load(path: &Path) -> Result<Model, String> {
        let p = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let mut err = [0 as c_char; 512];
        let ptr = unsafe { pk_model_load(p.as_ptr(), err.as_mut_ptr(), err.len()) };
        if ptr.is_null() {
            return Err(message(&err));
        }
        let meta = |key: &CStr| owned(unsafe { pk_model_meta(ptr, key.as_ptr()) });
        let languages = meta(c"languages");
        let mut c = std::mem::MaybeUninit::<PkModelCaps>::zeroed();
        let c = unsafe {
            pk_model_caps_get(ptr, c.as_mut_ptr());
            c.assume_init()
        };
        let m = Model {
            ptr,
            name: owned(unsafe { pk_model_name(ptr) }),
            english: languages == "en",
            languages: languages
                .split([',', ' '])
                .filter(|l| !l.is_empty())
                .map(String::from)
                .collect(),
            credit: meta(c"credit"),
            rate: unsafe { pk_model_rate(ptr) } as u32,
            caps: Caps {
                family: owned(c.family),
                id: owned(c.id),
                takes_language: c.takes_language != 0,
                styles: c.styles,
                // 2 is times only with an aligner's model, which the server
                // does not load
                word_times: c.word_times == 1,
                fast_mode: c.fast_mode != 0,
                time_step_s: c.time_step_s,
                max_chunk_s: c.max_chunk_s,
                retry: c.retry != 0,
                context: c.context != 0,
            },
        };
        if c.task != PK_TASK_ASR {
            return Err(format!(
                "{} is not a recognizer's model: the server transcribes, and runs no diarizer or embedder",
                m.name
            ));
        }
        if unsafe { pk_model_has_encoder(ptr) } == 0 {
            return Err(format!(
                "{} is a slim model file, whose only encoder is an NPU's: the server runs the whole model, {}.pkf",
                m.name, m.name
            ));
        }
        Ok(m)
    }

    /// It writes the language (a two-letter code)
    pub fn writes(&self, language: &str) -> bool {
        self.languages.iter().any(|l| l == language)
    }

    /// Whether it can take what is asked of it (pk_asr_check), and if not,
    /// why
    pub fn check(&self, ask: &Ask) -> Result<(), String> {
        let mut err = [0 as c_char; 256];
        let rc = ask.with(|a| unsafe { pk_asr_check(self.ptr, a, err.as_mut_ptr(), err.len()) });
        if rc == 0 {
            Ok(())
        } else {
            Err(message(&err))
        }
    }

    /// Its own transcription (pk_transcribe_defaults): the chunk it was
    /// measured at, and the retry and the context where it has them
    pub fn defaults(&self) -> Opts {
        let mut o = std::mem::MaybeUninit::<PkTranscribeOpts>::zeroed();
        let o = unsafe {
            pk_transcribe_defaults(self.ptr, o.as_mut_ptr());
            o.assume_init()
        };
        Opts {
            max_chunk_s: o.max_chunk_s,
            retry: o.retry != 0,
            context: o.context != 0,
            ask: Ask::default(),
        }
    }

    /// A token's piece of the vocabulary, its bytes as the file has them:
    /// U+2581 stands for a space, and a piece may be one byte of a
    /// character (pk_piece)
    pub fn piece(&self, id: i32) -> Vec<u8> {
        let mut len = 0usize;
        let p = unsafe { pk_piece(self.ptr, id, &mut len) };
        if p.is_null() {
            return Vec::new();
        }
        #[allow(clippy::unnecessary_cast)] // as in message()
        unsafe { std::slice::from_raw_parts(p as *const u8, len) }.to_vec()
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { pk_model_free(self.ptr) }
    }
}

/// What was heard in a stretch, owned (pk_heard): its text, its language
/// where it was asked, its words and its tokens, times in samples from the
/// stretch's first
#[derive(Clone, Debug, Default)]
pub struct Heard {
    /// The text's bytes and a NUL after them, as pk_heard's text is
    text: Vec<u8>,
    pub language: Option<String>,
    pub words: Vec<PkWord>,
    pub toks: Vec<PkTok>,
}

impl Heard {
    /// A copy of h, whose pointers are the library's until its next call
    ///
    /// # Safety
    /// h's pointers must be as pk_heard's are: text_len bytes and a NUL,
    /// n_words words, n_toks tokens
    unsafe fn of(h: &PkHeard) -> Heard {
        unsafe fn slice<T: Copy>(p: *const T, n: c_long) -> Vec<T> {
            if n > 0 && !p.is_null() {
                std::slice::from_raw_parts(p, n as usize).to_vec()
            } else {
                Vec::new()
            }
        }
        let mut text = if h.text.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(h.text as *const u8, h.text_len).to_vec()
        };
        text.push(0);
        Heard {
            text,
            language: (!h.language.is_null()).then(|| owned(h.language)),
            words: slice(h.words, h.n_words),
            toks: slice(h.toks, h.n_toks),
        }
    }

    /// The text's bytes, UTF-8
    pub fn text(&self) -> &[u8] {
        &self.text[..self.text.len().saturating_sub(1)]
    }

    /// f with this as libpiquito reads a pk_heard
    fn with<R>(&self, f: impl FnOnce(&PkHeard) -> R) -> R {
        let mut text = self.text.clone();
        if text.is_empty() {
            text.push(0);
        }
        let language = self
            .language
            .as_deref()
            .map(|l| CString::new(l).unwrap_or_default());
        f(&PkHeard {
            text: text.as_ptr() as *const c_char,
            text_len: text.len() - 1,
            language: language.as_ref().map_or(std::ptr::null(), |l| l.as_ptr()),
            words: self.words.as_ptr(),
            n_words: self.words.len() as c_long,
            toks: self.toks.as_ptr(),
            n_toks: self.toks.len() as c_long,
        })
    }

    /// Its words as a transcript's (pk_twords): each with its own text and
    /// its times in milliseconds of the recording, for a stretch that
    /// starts at sample `at` of it, at `rate` samples a second
    pub fn twords(&self, at: i64, rate: u32) -> Vec<TWord> {
        let n = self.words.len();
        let mut buf = vec![0u8; self.text().len() + n + 1];
        let mut out: Vec<PkTword> = (0..n)
            .map(|_| PkTword {
                text: std::ptr::null(),
                start: 0,
                end: 0,
                said: 0,
                glued: 0,
            })
            .collect();
        self.with(|h| unsafe {
            pk_twords(
                h,
                at,
                rate as c_int,
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
                out.as_mut_ptr(),
            )
        });
        out.iter()
            .map(|w| TWord {
                text: if w.text.is_null() {
                    CString::default()
                } else {
                    unsafe { CStr::from_ptr(w.text) }.to_owned()
                },
                start: w.start,
                end: w.end,
                said: w.said,
                glued: w.glued != 0,
            })
            .collect()
    }
}

/// A word of a transcript (pk_tword), owned: its text, with the
/// punctuation it carries; its start, end and where its letters end, in
/// milliseconds of the recording; and whether no space goes before it
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TWord {
    pub text: CString,
    pub start: i64,
    pub end: i64,
    pub said: i64,
    pub glued: bool,
}

impl TWord {
    pub fn str(&self) -> std::borrow::Cow<'_, str> {
        self.text.to_string_lossy()
    }
}

/// The words as libpiquito reads them, pointing at their texts
fn view(words: &[TWord]) -> Vec<PkTword> {
    words
        .iter()
        .map(|w| PkTword {
            text: w.text.as_ptr(),
            start: w.start,
            end: w.end,
            said: w.said,
            glued: w.glued as c_int,
        })
        .collect()
}

fn lang_c(lang: Option<&str>) -> Option<CString> {
    lang.map(|l| CString::new(l).unwrap_or_default())
}

fn ptr_of(s: &Option<CString>) -> *const c_char {
    s.as_ref().map_or(std::ptr::null(), |s| s.as_ptr())
}

/// Subtitle cues of words in order (pk_captions), in lang, a two-letter
/// code: "en" adds the English rules, "ja", "zh" and "ko" their own lines.
/// None if memory runs out.
pub fn captions(words: &[TWord], lang: Option<&str>, media_end: i64) -> Option<Vec<PkCue>> {
    let w = view(words);
    let mut out = vec![PkCue::default(); w.len().max(1)];
    let lang = lang_c(lang);
    let n = unsafe {
        pk_captions(
            w.as_ptr(),
            w.len(),
            std::ptr::null(), // no speakers: the server runs no diarizer
            ptr_of(&lang),
            media_end,
            out.as_mut_ptr(),
        )
    };
    if n < 0 {
        return None;
    }
    out.truncate(n as usize);
    Some(out)
}

/// The language of the words (pk_language_guess), its two-letter code;
/// None for words too few, or no language ahead by enough
pub fn language_guess(words: &[TWord]) -> Option<String> {
    let w = view(words);
    let l = unsafe { pk_language_guess(w.as_ptr(), w.len()) };
    (!l.is_null()).then(|| owned(l))
}

/// The sentences of words in order (pk_sentences), lang a two-letter code
/// or None. done when the words run to the recording's end; before it, the
/// words after the last sentence's end are none yet. None if memory runs
/// out.
pub fn sentences(words: &[TWord], lang: Option<&str>, done: bool) -> Option<Vec<PkSentence>> {
    let w = view(words);
    let mut out = vec![PkSentence::default(); w.len().max(1)];
    let lang = lang_c(lang);
    let n = unsafe {
        pk_sentences(
            w.as_ptr(),
            w.len(),
            std::ptr::null(), // no speakers
            ptr_of(&lang),
            done as c_int,
            out.as_mut_ptr(),
        )
    };
    if n < 0 {
        return None;
    }
    out.truncate(n as usize);
    Some(out)
}

/// The passages where the model likely failed (pk_marks), of a recording's
/// words (times from its start) and Silero's speech segments in samples at
/// rate; lang the words' language, or None. None if memory runs out.
pub fn marks(
    words: &[TWord],
    speech: &[PkSeg],
    rate: u32,
    lang: Option<&str>,
) -> Option<Vec<PkMark>> {
    let w = view(words);
    let lang = lang_c(lang);
    let count = |out: *mut PkMark, cap: usize| unsafe {
        pk_marks(
            w.as_ptr(),
            w.len(),
            speech.as_ptr(),
            speech.len(),
            rate as c_int,
            ptr_of(&lang),
            out,
            cap,
        )
    };
    // the first call says the room for every mark found, before those
    // under 5 s apart are joined; the second, given it, how many there are
    // once joined (core/piquito.h)
    let room = count(std::ptr::null_mut(), 0);
    if room <= 0 {
        return (room == 0).then(Vec::new);
    }
    let mut out = vec![PkMark::default(); room as usize];
    let n = count(out.as_mut_ptr(), out.len());
    if n < 0 {
        return None;
    }
    out.truncate(n as usize);
    Some(out)
}

/// What a GPU is doing, or why none is, as the library says it
/// (pk_gpu_info), owned
#[derive(Clone, Debug, Default)]
pub struct Gpu {
    /// pk_gpu_status: 0 off, 1 none found, 2 found and not taken, 3 active
    pub status: i32,
    pub device: String,
    pub driver: String,
    pub reason: String,
}

impl Gpu {
    fn of(g: &PkGpuInfo) -> Gpu {
        Gpu {
            status: g.status,
            device: message(&g.device),
            driver: message(&g.driver),
            reason: message(&g.reason),
        }
    }
}

fn gpu_info() -> std::mem::MaybeUninit<PkGpuInfo> {
    std::mem::MaybeUninit::zeroed()
}

/// The machine's GPU as the library's probe finds it (pk_gpu_describe)
pub fn gpu_describe() -> Gpu {
    let mut g = gpu_info();
    unsafe {
        pk_gpu_describe(g.as_mut_ptr());
        Gpu::of(&g.assume_init())
    }
}

/// Where a transcriber's encoder runs: the server's operator says, and the
/// library never chooses (pk_asr_set_gpu's auto mode is not used)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    /// The CPU alone: the same transcript on every machine
    #[default]
    Cpu,
    /// A GPU, or nothing (--gpu)
    Gpu,
}

/// A transcriber on its own pool of threads, the calling thread one of them
pub struct Asr {
    ptr: *mut PkAsr,
}

// A transcriber belongs to one thread at a time.
unsafe impl Send for Asr {}

impl Asr {
    /// A transcriber of m on `threads` threads (0: one a core), its encoder
    /// on `device` from the start, and in the fast mode where fast is set
    /// and the model has one. None if memory or a thread cannot be had.
    pub fn new(m: &Model, threads: usize, fast: bool, device: Device) -> Option<Asr> {
        let ptr = unsafe { pk_asr_new(m.ptr, threads as c_int) };
        if ptr.is_null() {
            return None;
        }
        // A transcriber starts in the library's auto mode, in which a build
        // with GPU support takes a GPU its probe finds faster: set before it
        // hears anything, since it opens its GPU at its first audio
        let mode = match device {
            Device::Cpu => GPU_OFF,
            Device::Gpu => GPU_FORCE,
        };
        unsafe {
            pk_asr_set_gpu(ptr, mode);
            pk_asr_set_fast_mode(ptr, (fast && m.caps.fast_mode) as c_int);
        }
        Some(Asr { ptr })
    }

    pub fn threads(&self) -> usize {
        unsafe { pk_asr_threads(self.ptr) as usize }
    }

    /// Its GPU encoder opened now, not at the first audio (pk_asr_gpu_open):
    /// whether it runs on the GPU, and the library's account of it
    pub fn gpu_open(&mut self) -> (bool, Gpu) {
        let mut g = gpu_info();
        unsafe {
            let on = pk_asr_gpu_open(self.ptr, g.as_mut_ptr()) != 0;
            (on, Gpu::of(&g.assume_init()))
        }
    }

    /// Whether its encoder runs on a GPU now (pk_asr_gpu): one that failed
    /// partway is dropped, and the CPU hears the rest
    pub fn on_gpu(&self) -> bool {
        unsafe { pk_asr_gpu(self.ptr, std::ptr::null_mut()) != 0 }
    }

    /// pk_asr_run: the model's transcript of exactly these samples, with
    /// ask said of them, copied out of the transcriber. None if the model
    /// cannot take the ask, memory runs out or the encoder cannot run.
    pub fn run(&mut self, x: &[f32], ask: &Ask) -> Option<Heard> {
        let mut h = PkHeard::empty();
        let n = ask.with(|a| unsafe { pk_asr_run(self.ptr, x.as_ptr(), x.len(), a, &mut h) });
        if n < 0 {
            return None;
        }
        Some(unsafe { Heard::of(&h) })
    }

    /// The speech in x (pk_asr_speech), Silero's defaults. None if memory
    /// runs out or x cannot be read.
    pub fn speech<S: Source>(&mut self, x: &S) -> Option<Vec<PkSeg>> {
        let frames = x.len().div_ceil(512);
        let mut out = vec![PkSeg::default(); 2 * frames + 1];
        let n = unsafe {
            let rec = audio_of(x);
            pk_asr_speech(
                self.ptr,
                &rec,
                std::ptr::null(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if n < 0 {
            return None;
        }
        out.truncate(n as usize);
        Some(out)
    }
}

impl Drop for Asr {
    fn drop(&mut self) {
        unsafe { pk_asr_free(self.ptr) }
    }
}

/// One of a recording's chunks, in order, as pk_steps_take has it
#[derive(Clone, Debug)]
pub struct Chunk {
    pub i: usize,
    pub n: usize,
    /// Its samples in the recording
    pub at: PkSeg,
    /// What was heard in it, times from at.start, its retries' included
    pub heard: Heard,
    pub retried: i32,
    /// Silero's speech segments that meet it, in the recording's samples
    pub speech: Vec<PkSeg>,
}

/// pk_steps said -1: memory ran out, or a job came back that it did not
/// hand out. The run is over: every later call says -1 too.
#[derive(Debug)]
pub struct StepsFailed;

/// A recording's transcription in steps (pk_steps)
pub struct Steps {
    ptr: *mut PkSteps,
}

// It belongs to one thread at a time; the engine holds it under its lock.
unsafe impl Send for Steps {}

impl Steps {
    /// The VAD and the chunks of x, on a's threads. None if memory runs
    /// out, x cannot be read, the model cannot take o (a chunk longer than
    /// it hears, a retry or a context it has not, an ask it refuses), or
    /// max_chunk_s is under a second.
    ///
    /// # Safety
    /// x must outlive the Steps, which reads it until it is dropped (its
    /// pk_audio, which pk_steps_new copies, points at x).
    pub unsafe fn new<S: Source>(a: &mut Asr, x: &S, o: &Opts) -> Option<Steps> {
        let rec = audio_of(x);
        let ptr = o.with(|o| pk_steps_new(a.ptr, &rec, o));
        if ptr.is_null() {
            None
        } else {
            Some(Steps { ptr })
        }
    }

    pub fn chunks(&self) -> usize {
        unsafe { pk_steps_chunks(self.ptr) }
    }

    /// The next job to hear, if there is one now; Err if memory runs out
    pub fn job(&mut self) -> Result<Option<PkJob>, StepsFailed> {
        let mut j = PkJob {
            chunk: 0,
            retry: 0,
            at: PkSeg::default(),
        };
        match unsafe { pk_steps_job(self.ptr, &mut j) } {
            1 => Ok(Some(j)),
            0 => Ok(None),
            _ => Err(StepsFailed),
        }
    }

    /// What a job's stretch was heard as, as pk_asr_run gave it
    pub fn put(&mut self, j: &PkJob, heard: &Heard) -> Result<(), StepsFailed> {
        match heard.with(|h| unsafe { pk_steps_put(self.ptr, j, h) }) {
            0 => Ok(()),
            _ => Err(StepsFailed),
        }
    }

    /// The next chunk in order, if it is done
    pub fn take(&mut self) -> Result<Option<Chunk>, StepsFailed> {
        let mut c = PkChunkOut {
            i: 0,
            n: 0,
            at: PkSeg::default(),
            heard: PkHeard::empty(),
            retried: 0,
            done: 0,
            total: 0,
            provisional: 0,
            speech: std::ptr::null(),
            n_speech: 0,
        };
        match unsafe { pk_steps_take(self.ptr, &mut c) } {
            1 => {
                let speech = if c.n_speech > 0 && !c.speech.is_null() {
                    unsafe { std::slice::from_raw_parts(c.speech, c.n_speech) }.to_vec()
                } else {
                    Vec::new()
                };
                Ok(Some(Chunk {
                    i: c.i,
                    n: c.n,
                    at: c.at,
                    heard: unsafe { Heard::of(&c.heard) },
                    retried: c.retried,
                    speech,
                }))
            }
            0 => Ok(None),
            _ => Err(StepsFailed),
        }
    }
}

impl Drop for Steps {
    fn drop(&mut self) {
        unsafe { pk_steps_free(self.ptr) }
    }
}

/// A resampler to the model's rate (core/resample.h: torchaudio's Resample,
/// its output the same however the input is cut into calls)
pub struct Resampler {
    ptr: *mut PkResampler,
}

unsafe impl Send for Resampler {}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Option<Resampler> {
        let ptr = unsafe { pk_resampler_new(from, to) };
        if ptr.is_null() {
            None
        } else {
            Some(Resampler { ptr })
        }
    }

    /// Push the inputs (none: the end), the outputs they complete onto out
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        let room = unsafe { pk_resample_room(self.ptr, input.len()) };
        out.reserve(room);
        let at = out.len();
        let got = unsafe {
            let dst = out.as_mut_ptr().add(at);
            if input.is_empty() {
                pk_resample_flush(self.ptr, dst)
            } else {
                pk_resample(self.ptr, input.as_ptr(), input.len(), dst)
            }
        };
        unsafe { out.set_len(at + got) };
    }

    /// The outputs of n inputs (pk_resample_total)
    pub fn total(&self, n: u64) -> u64 {
        unsafe { pk_resample_total(self.ptr, n) }
    }

    /// Ready to give its outputs from output `at` on (pk_resampler_seek):
    /// the input to push from, and how many of the outputs that come lie
    /// before `at`
    pub fn seek(&mut self, at: u64) -> (u64, usize) {
        let mut skip = 0;
        let from = unsafe { pk_resampler_seek(self.ptr, at, &mut skip) };
        (from, skip)
    }
}

impl Drop for Resampler {
    fn drop(&mut self) {
        unsafe { pk_resampler_free(self.ptr) }
    }
}

/// Silero's segment parameters at their defaults
pub fn seg_defaults() -> PkSegParams {
    let mut p = PkSegParams::default();
    unsafe { pk_seg_defaults(&mut p) };
    p
}

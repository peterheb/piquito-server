//! src/ffi.rs's structs are the header's, field for field: a C file that
//! asserts each one's size and each field's offset, as Rust lays them out
//! here, compiled against the tree's core/piquito.h and core/wav.h. A field
//! the header added, dropped or moved fails here, where the server would
//! otherwise read every field after it wrong and say nothing.

mod common;

use piquito_server::ffi::*;
use std::fmt::Write;
use std::mem::{offset_of, size_of};
use std::process::Command;

/// `_Static_assert`s of a struct's size and its fields' offsets
macro_rules! layout {
    ($c:expr, $rust:ty, $name:literal { $($field:ident),* $(,)? }) => {{
        let c: &mut String = $c;
        let _ = writeln!(
            c,
            "_Static_assert(sizeof({}) == {}, \"{} is {} bytes in src/ffi.rs\");",
            $name, size_of::<$rust>(), $name, size_of::<$rust>()
        );
        $(
            let _ = writeln!(
                c,
                "_Static_assert(offsetof({}, {}) == {}, \"{}.{} is at {} in src/ffi.rs\");",
                $name, stringify!($field), offset_of!($rust, $field),
                $name, stringify!($field), offset_of!($rust, $field)
            );
        )*
    }};
}

#[test]
fn the_mirror_is_the_headers() {
    let tree = common::libpiquito();
    let core = tree.join("core");
    if !core.join("piquito.h").exists() {
        eprintln!("no libpiquito tree at {}", tree.display());
        return;
    }
    let mut c = String::from("#include <stddef.h>\n#include \"piquito.h\"\n#include \"wav.h\"\n");
    layout!(&mut c, PkTok, "pk_tok" { id, start, end });
    layout!(&mut c, PkSeg, "pk_seg" { start, end });
    layout!(&mut c, PkAudio, "pk_audio" { n, read, arg, wait });
    layout!(&mut c, PkJob, "pk_job" { chunk, retry, at });
    layout!(&mut c, PkAsk, "pk_ask" { language, context, style });
    layout!(&mut c, PkTranscribeOpts, "pk_transcribe_opts" { max_chunk_s, retry, context, ask });
    layout!(&mut c, PkWord, "pk_word" { text, len, start, end, said, tok, ntok });
    layout!(&mut c, PkHeard, "pk_heard" { text, text_len, language, words, n_words, toks, n_toks });
    layout!(&mut c, PkChunkOut, "pk_chunk_out" {
        i, n, at, heard, retried, done, total, provisional, speech, n_speech
    });
    layout!(&mut c, PkModelCaps, "pk_model_caps" {
        task, family, id, languages, takes_language, tells_language, takes_context, styles,
        word_times, streams, fast_mode, time_step_s, chunk_s, max_chunk_s, retry, context
    });
    layout!(&mut c, PkTword, "pk_tword" { text, start, end, said, glued });
    layout!(&mut c, PkSegParams, "pk_seg_params" {
        threshold, neg_threshold, min_speech_ms, max_speech_s, min_silence_ms, speech_pad_ms,
        min_silence_at_max_speech_ms, use_max_poss_sil_at_max_speech
    });
    layout!(&mut c, PkCue, "pk_cue" { first, n, line2, chars, flags, start, end });
    layout!(&mut c, PkSentence, "pk_sentence" { first, n, flags });
    layout!(&mut c, PkMark, "pk_mark" { start, end, kinds, unheard });
    layout!(&mut c, PkGpuInfo, "pk_gpu_info" {
        status, api, device, driver, tier, reason, gpu_gmac, cpu_gmac, exact, asr, diar
    });
    layout!(&mut c, PkWavInfo, "pk_wav_info" { rate, channels, format, bytes, frames });
    // the enums' values the server writes
    let _ = writeln!(
        c,
        "_Static_assert(PK_STYLE_DEFAULT == {PK_STYLE_DEFAULT} && PK_STYLE_VERBATIM == \
         {PK_STYLE_VERBATIM} && PK_STYLE_CLEAN == {PK_STYLE_CLEAN}, \"pk_style\");\n\
         _Static_assert(PK_TASK_ASR == {PK_TASK_ASR}, \"pk_task\");\n\
         _Static_assert(PK_CUE_PAUSE == {PK_CUE_PAUSE}, \"PK_CUE_PAUSE\");\n\
         _Static_assert(sizeof(pk_style) == sizeof(int) && sizeof(pk_task) == sizeof(int), \
         \"the enums are ints\");"
    );

    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let file = dir.join("layout.c");
    std::fs::write(&file, &c).unwrap();
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let out = Command::new(&cc)
        .args(["-std=c11", "-fsyntax-only", "-I"])
        .arg(&core)
        .arg(&file)
        .output()
        .unwrap_or_else(|e| panic!("{cc}: {e}"));
    assert!(
        out.status.success(),
        "src/ffi.rs is not core/piquito.h:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

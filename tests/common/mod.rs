//! What the tests share: a libpiquito tree (PIQUITO_DIR, or ../libpiquito),
//! its models and test recording, and its piquito-c, whose answers the
//! server's are held to. A model is named as the tests name it: nano,
//! 2b, ultra, v2 or v3.

#![allow(dead_code)]

use piquito_server::engine::{Config, Engine, IDLE};
use piquito_server::ffi::{Device, Model};
use piquito_server::ffmpeg::Ffmpeg;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

pub fn libpiquito() -> PathBuf {
    std::env::var("PIQUITO_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../libpiquito")))
}

/// A model's file name, without .pkf
pub fn model_name(name: &str) -> &'static str {
    match name {
        "nano" => "cohere-transcribe-2.0-nano",
        "2b" => "cohere-transcribe-2.0",
        "ultra" => "parakeet-ultra",
        "v2" => "parakeet-tdt-0.6b-v2",
        "v3" => "parakeet-tdt-0.6b-v3",
        other => panic!("no model {other} in the tests"),
    }
}

pub fn model_path(name: &str) -> PathBuf {
    libpiquito().join(format!("models/{}.pkf", model_name(name)))
}

/// libpiquito's tests/data/test.NAME.json for a model, the document
/// piquito-c --cpu --json writes of test.wav, less its "engine" line
pub fn test_json(name: &str, fast: bool) -> Vec<u8> {
    let stem = if name == "nano" { "cohere-nano" } else { name };
    data(&format!(
        "test.{stem}{}.json",
        if fast { ".fast" } else { "" }
    ))
}

/// A document less its "engine" line, the one line a release changes, as
/// libpiquito's tests/check-c.sh compares one with tests/data's (its doc())
pub fn doc(json: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(json.len());
    for line in json.split_inclusive(|&b| b == b'\n') {
        if !line.starts_with(b"  \"engine\": ") {
            out.extend_from_slice(line);
        }
    }
    out
}

/// The model, or None and a note when the tree has not got it
pub fn model(name: &str) -> Option<Arc<Model>> {
    let p = model_path(name);
    if !p.exists() {
        eprintln!("{}: not there, its checks skipped", p.display());
        return None;
    }
    Some(Arc::new(Model::load(&p).expect("the model loads")))
}

pub fn data(name: &str) -> Vec<u8> {
    std::fs::read(libpiquito().join("tests/data").join(name)).expect("libpiquito's tests/data")
}

/// A file of the server's own tests/data
pub fn own(name: &str) -> Vec<u8> {
    std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(name),
    )
    .expect("the server's tests/data")
}

/// test.wav (16 kHz mono 16-bit PCM, 60 s, a 44-byte header) n times over
pub fn test_wav_times(n: usize) -> Vec<u8> {
    let wav = data("test.wav");
    assert_eq!(&wav[36..40], b"data");
    let pcm = &wav[44..];
    let len = (pcm.len() * n) as u32;
    let mut out = wav[..44].to_vec();
    out[4..8].copy_from_slice(&(36 + len).to_le_bytes());
    out[40..44].copy_from_slice(&len.to_le_bytes());
    for _ in 0..n {
        out.extend_from_slice(pcm);
    }
    out
}

/// piquito-c's standard output for the arguments, run in the tree, on the
/// CPU: without --cpu, a piquito-c built with Vulkan may take a GPU, where
/// the server stays on the CPU unless --gpu
pub fn cli(args: &[&str]) -> Vec<u8> {
    let tree = libpiquito();
    let out = Command::new(tree.join("piquito-c"))
        .arg("--cpu")
        .args(args)
        .current_dir(&tree)
        .output()
        .expect("piquito-c runs");
    assert!(
        out.status.success(),
        "piquito-c {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

pub fn engine(models: Vec<Arc<Model>>, threads: usize, workers: usize, fast: bool) -> Engine {
    Engine::new(
        models,
        Config {
            threads,
            workers,
            fast,
            device: Device::Cpu,
            max_requests: 16,
            max_seconds: 4.0 * 3600.0,
            ffmpeg: None,
            idle: Some(IDLE),
        },
    )
}

/// The ffmpeg the tests decode with: PIQUITO_FFMPEG, which must pass the
/// server's check, or ffmpeg on PATH; None and a note when there is none,
/// or the one on PATH does not pass (older than 6.0, say)
pub fn ffmpeg() -> Option<Arc<Ffmpeg>> {
    let given = std::env::var_os("PIQUITO_FFMPEG").map(PathBuf::from);
    let path = given.clone().or_else(|| {
        std::env::split_paths(&std::env::var_os("PATH")?)
            .map(|d| d.join("ffmpeg"))
            .find(|p| p.is_file())
    });
    let Some(path) = path else {
        eprintln!("no ffmpeg (PIQUITO_FFMPEG, or on PATH): its checks skipped");
        return None;
    };
    match Ffmpeg::new(&path, 4.0 * 3600.0) {
        Ok(f) => Some(Arc::new(f)),
        Err(e) if given.is_some() => panic!("PIQUITO_FFMPEG: {e}"),
        Err(e) => {
            eprintln!("ffmpeg {e}: its checks skipped");
            None
        }
    }
}

/// libpiquito's test.wav as ffmpeg makes it with args, into a file named
/// like name (an MP4 is indexed at its end, as ffmpeg writes one); None and
/// a note when that ffmpeg cannot
pub fn transcode(ff: &Ffmpeg, args: &[&str], name: &str) -> Option<Vec<u8>> {
    let out =
        std::env::temp_dir().join(format!("piquito-server-test-{}-{name}", std::process::id()));
    let made = Command::new(&ff.path)
        .args(["-nostdin", "-loglevel", "error", "-y", "-i"])
        .arg(libpiquito().join("tests/data/test.wav"))
        .args(args)
        .arg(&out)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let bytes = if made { std::fs::read(&out).ok() } else { None };
    let _ = std::fs::remove_file(&out);
    if bytes.is_none() {
        eprintln!(
            "{} cannot make {name} with {args:?}: its check skipped",
            ff.version
        );
    }
    bytes
}

pub fn engine_ffmpeg(models: Vec<Arc<Model>>, ff: Arc<Ffmpeg>, max_seconds: f64) -> Engine {
    Engine::new(
        models,
        Config {
            threads: 2,
            workers: 1,
            fast: false,
            device: Device::Cpu,
            max_requests: 16,
            max_seconds,
            ffmpeg: Some(ff),
            idle: Some(IDLE),
        },
    )
}

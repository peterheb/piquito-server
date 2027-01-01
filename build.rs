// libpiquito.a from a libpiquito tree built with `make libpiquito.a`: PIQUITO_DIR,
// or ../libpiquito beside this one. The archive is linked from a copy in
// OUT_DIR, as examples/rust does there: given -lpiquito, macOS's linker takes
// libpiquito.dylib over libpiquito.a beside it, and `make shared` leaves one.
// It needs libpiquito 1.0's interface (core/piquito.h), which src/ffi.rs
// mirrors and tests/layout.rs holds the mirror to, field by field.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let dir = std::env::var("PIQUITO_DIR")
        .unwrap_or_else(|_| format!("{}/../libpiquito", env!("CARGO_MANIFEST_DIR")));
    // A tree of another major version has other structs under the same
    // names, which would link and be read wrong: refused by its header
    let header = format!("{dir}/core/piquito.h");
    let version = std::fs::read_to_string(&header)
        .ok()
        .and_then(|h| {
            h.lines()
                .find_map(|l| l.strip_prefix("#define PIQUITO_VERSION "))
                .map(|v| v.trim().trim_matches('"').to_string())
        })
        .unwrap_or_else(|| panic!("{header}: no PIQUITO_VERSION (PIQUITO_DIR=a libpiquito tree)"));
    if !version.starts_with("1.") {
        panic!("{header}: libpiquito {version}; this server is built on libpiquito 1.x");
    }
    let out = std::env::var("OUT_DIR").unwrap();
    std::fs::copy(format!("{dir}/libpiquito.a"), format!("{out}/libpiquito.a")).unwrap_or_else(|e| {
        panic!("{dir}/libpiquito.a: {e} (make libpiquito.a in a libpiquito tree, and PIQUITO_DIR=that tree)")
    });
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=piquito");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=pthread");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    // dlopen, which libpiquito's gpu/ opens the Vulkan loader with on Linux
    // (its Makefile's -ldl for VULKAN=1): in libc itself from glibc 2.34,
    // where libdl is an empty library kept for this
    if os == "linux" {
        println!("cargo:rustc-link-lib=dl");
    }
    // Core ML, in an archive made with ANE=1, and Metal, which libpiquito
    // 1.2 and later build in by default on Apple silicon with macOS 26's
    // SDK: build.opts, which make writes beside the archive, says which
    // this one has, as libpiquito's examples/rust reads it
    let opts = std::fs::read_to_string(format!("{dir}/build.opts")).unwrap_or_default();
    let with = |o| opts.split_whitespace().any(|x| x == o);
    if with("ANE=1") {
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
    if with("METAL=1") {
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
    // Apple silicon's neon-sme backend (M4 and later) calls compiler-rt's
    // SME routines, __arm_tpidr2_save among them, which clang links into a
    // program of its own and rustc's link (-nodefaultlibs) leaves out: the
    // link failed with that symbol undefined against libpiquito 1.0.0-rc.1.
    // They are in libclang_rt.osx.a, in the runtime folder of the clang
    // that compiled the archive, as the Piquito app's build.rs finds it.
    if os == "macos" && arch == "aarch64" {
        link_clang_runtime();
    }
    println!("cargo:rerun-if-changed={dir}/libpiquito.a");
    println!("cargo:rerun-if-changed={dir}/build.opts");
    println!("cargo:rerun-if-changed={header}");
    println!("cargo:rerun-if-env-changed=PIQUITO_DIR");
    println!("cargo:rerun-if-env-changed=CC");
}

/// libclang_rt.osx.a from the runtime folder of $CC, or of cc, the compiler
/// libpiquito's Makefile takes where CC is not set
fn link_clang_runtime() {
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let dir = Command::new(&cc)
        .arg("--print-runtime-dir")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| PathBuf::from(s.trim()))
        .filter(|d| d.join("libclang_rt.osx.a").is_file());
    match dir {
        Some(d) => {
            println!("cargo:rustc-link-search=native={}", d.display());
            println!("cargo:rustc-link-lib=static:-bundle=clang_rt.osx");
        }
        None => println!(
            "cargo:warning=no libclang_rt.osx.a in {cc}'s runtime folder: libpiquito's neon-sme backend will not link"
        ),
    }
}

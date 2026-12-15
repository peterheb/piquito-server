//! The environment's names: one under pktito's name is refused, not passed
//! over (main.rs), since an old env file's PKTITO_API_KEY would otherwise
//! start a server that asks for no key.

use std::process::Command;

#[test]
fn an_old_name_is_refused() {
    let out = Command::new(env!("CARGO_BIN_EXE_piquito-server"))
        .env("PKTITO_API_KEY", "a key")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(
        said.contains("PKTITO_API_KEY is now PIQUITO_API_KEY"),
        "{said}"
    );
}

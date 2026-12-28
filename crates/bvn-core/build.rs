use std::{env, fs, io, path::PathBuf};

fn main() -> io::Result<()> {
    if env::var_os("CARGO_FEATURE_PYTHON").is_none() {
        return Ok(());
    }
    // Only these redistributable resources belong in the wheel. Never copy optional media,
    // user submissions, checkpoints or tournament outputs. The checkout remains authoritative.
    // Cargo can reuse the executable of a newer build.rs from a different
    // checkout. A runtime rerun alone would still execute that other resource
    // allow-list. Track this value in rustc dep-info as well as at runtime.
    // The actual copy source below always comes from CARGO_MANIFEST_DIR.
    let compiled_for = option_env!("BVN_PACKAGING_WORKTREE");
    if compiled_for != env::var("BVN_PACKAGING_WORKTREE").ok().as_deref() {
        return Err(io::Error::other("stale resource build script for another checkout"));
    }
    // The per-checkout value in .cargo/config.toml invalidates even a move to a
    // different worktree whose inputs have *older* modification times.
    println!("cargo:rerun-if-env-changed=BVN_PACKAGING_WORKTREE");
    if env::var_os("BVN_PACKAGING_WORKTREE").is_none() {
        // Direct builds that do not load this repository's Cargo config (e.g.
        // --manifest-path from elsewhere) must refresh instead of using stale data.
        println!("cargo:rerun-if-changed=.bvn-uncached-resource-probe");
    }
    let repo = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR")).join("../..");
    let dest = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR")).join("_resources");
    // A previous full wheel in a shared Cargo target may include private maps.
    // Clear only this build script's generated resource directory.
    if dest.exists() {
        fs::remove_dir_all(&dest)?;
    }
    for path in [
        "data/rules/sports_v1.json",
        "data/maps/standard_arena.json",
        "data/maps/seireitei.json",
        "data/maps/shumatsu_no_tani.json",
        "data/maps/hidden/karakura.json",
        "data/maps/hidden/konoha_mura.json",
        "data/maps/hidden/konoha_roof.json",
        "data/maps/hidden/las_noches.json",
        "data/maps/hidden/snowfield.json",
        "data/maps/hidden/uchiha_mura.json",
        "data/fighters/ichigo.json",
        "data/fighters/naruto.json",
        "data/fighters/sasuke.json",
        "data/fighters/uryuu.json",
        "viewer/dashboard.html",
        "viewer/index.html",
    ] {
        let source = repo.join(path);
        println!("cargo:rerun-if-changed=../../{path}");
        let target = dest.join(path);
        fs::create_dir_all(target.parent().expect("resource has a parent"))?;
        fs::copy(source, target)?;
    }
    Ok(())
}

use std::{env, path::PathBuf};

fn main() {
    let gemma = env::var_os("CARGO_FEATURE_GEMMA3_BACKEND").is_some()
        || env::var_os("CARGO_FEATURE_GEMMA4_BACKEND").is_some();
    println!("cargo:rustc-check-cfg=cfg(model_gemma)");
    println!("cargo:rustc-check-cfg=cfg(model_minicpm)");
    if gemma {
        println!("cargo:rustc-cfg=model_gemma");
    }
    // Existing callers of --features kernel or chat-console get MiniCPM.
    if !gemma || env::var_os("CARGO_FEATURE_MINICPM_BACKEND").is_some() {
        println!("cargo:rustc-cfg=model_minicpm");
    }
    let script = "src/bin/kernel-x86/kernel.ld";
    println!("cargo:rerun-if-changed={script}");
    if env::var("TARGET").as_deref() == Ok("x86_64-unknown-none")
        && env::var_os("CARGO_FEATURE_KERNEL").is_some()
    {
        let path = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join(script);
        println!("cargo:rustc-link-arg-bin=kernel-x86=-T{}", path.display());
    }
}

use std::{env, path::PathBuf};

fn main() {
    let script = "src/bin/kernel-x86/kernel.ld";
    println!("cargo:rerun-if-changed={script}");
    if env::var("TARGET").as_deref() == Ok("x86_64-unknown-none")
        && env::var_os("CARGO_FEATURE_KERNEL").is_some()
    {
        let path = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join(script);
        println!("cargo:rustc-link-arg-bin=kernel-x86=-T{}", path.display());
    }
}

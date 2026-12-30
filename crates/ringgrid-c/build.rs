//! Names the shared library independently of where it was built, so that an
//! installed copy can be moved: `@rpath/...` as the macOS install name (the
//! default is the absolute path of the build output), a SONAME on ELF systems
//! (the default is none, and a program linked by path would record that path).

use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_VENDOR").is_ok_and(|vendor| vendor == "apple") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libringgrid_c.dylib");
    } else if env::var_os("CARGO_CFG_UNIX").is_some() {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libringgrid_c.so");
    }
}

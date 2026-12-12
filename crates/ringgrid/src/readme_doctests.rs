//! Compiles the Rust snippets of the READMEs as doctests, so they cannot
//! drift from the API. Built only under `cfg(doctest)`.

/// The repository's root `README.md`.
#[doc = include_str!("../../../README.md")]
pub struct RootReadme;

/// The crate's `README.md`, the crates.io page.
#[doc = include_str!("../README.md")]
pub struct CrateReadme;

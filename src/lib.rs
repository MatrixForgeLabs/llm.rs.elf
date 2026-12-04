#![no_std]

pub mod q8;

extern crate alloc;

pub mod chat;
pub mod gemma;
#[cfg(feature = "gemma-chat")]
pub mod gemma_chat;
#[cfg(all(
    target_arch = "x86_64",
    any(
        test,
        target_os = "linux",
        all(target_os = "none", feature = "gemma-smoke")
    )
))]
mod gemma_dot;
pub mod gemma_tokenizer;
pub mod gguf;
pub mod llama;
pub mod tokenizer;
pub mod zappm;

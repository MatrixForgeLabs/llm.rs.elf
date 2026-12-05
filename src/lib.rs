#![no_std]

pub mod q8;

extern crate alloc;

pub mod chat;
#[cfg(any(not(target_os = "none"), model_gemma))]
pub mod gemma;
#[cfg(all(model_gemma, feature = "chat-console"))]
pub mod gemma_chat;
#[cfg(all(
    target_arch = "x86_64",
    any(test, target_os = "linux", all(target_os = "none", model_gemma))
))]
mod gemma_dot;
#[cfg(any(not(target_os = "none"), model_gemma))]
pub mod gemma_tokenizer;
pub mod gguf;
pub mod llama;
pub mod tokenizer;
pub mod zappm;

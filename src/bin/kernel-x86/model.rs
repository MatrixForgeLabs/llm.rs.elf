//! Select a statically linked model backend from a read-only boot module.

use core::fmt;
use core::fmt::Write;

#[cfg(feature = "chat-console")]
use bare_metal_llm_kernel::chat::{Event, Finish};
#[cfg(model_minicpm)]
use bare_metal_llm_kernel::llama::Session;
use bare_metal_llm_kernel::llama::greedy;
use bare_metal_llm_kernel::{gguf, zappm::Error};

use crate::platform::{Serial, ticks};

pub enum LoadError<'a> {
    Format(Error),
    Gguf(gguf::Error),
    Disabled(&'a str),
    UnknownArchitecture,
}

impl fmt::Display for LoadError<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(error) => write!(f, "{error:?}"),
            Self::Gguf(error) => write!(f, "GGUF {error:?}"),
            Self::Disabled(name) => write!(f, "model backend {name} is not included in this image"),
            Self::UnknownArchitecture => f.write_str("unsupported GGUF architecture"),
        }
    }
}

fn check_architecture(name: &str) -> Result<&str, LoadError<'_>> {
    let enabled = match name {
        "gemma3" => cfg!(feature = "gemma3-backend"),
        "gemma4" => cfg!(feature = "gemma4-backend"),
        _ => return Err(LoadError::UnknownArchitecture),
    };
    if enabled {
        Ok(name)
    } else {
        Err(LoadError::Disabled(name))
    }
}

pub enum Model<'a> {
    #[cfg(model_minicpm)]
    MiniCpm(bare_metal_llm_kernel::zappm::Model<'a>),
    #[cfg(model_gemma)]
    Gemma(gguf::Model<'a>, &'a str),
}

impl<'a> Model<'a> {
    pub fn load(bytes: &'a [u8]) -> Result<Self, LoadError<'a>> {
        if bytes.starts_with(b"GGUF") {
            #[cfg(not(all(feature = "gemma3-backend", feature = "gemma4-backend")))]
            let architecture =
                check_architecture(gguf::architecture(bytes).map_err(LoadError::Gguf)?)?;
            #[cfg(model_gemma)]
            {
                let model = gguf::Model::parse(bytes).map_err(LoadError::Gguf)?;
                #[cfg(all(feature = "gemma3-backend", feature = "gemma4-backend"))]
                let architecture = check_architecture(
                    model
                        .string("general.architecture")
                        .map_err(LoadError::Gguf)?
                        .ok_or(LoadError::UnknownArchitecture)?,
                )?;
                return Ok(Self::Gemma(model, architecture));
            }
            #[cfg(not(model_gemma))]
            return Err(LoadError::Disabled(architecture));
        }
        #[cfg(model_minicpm)]
        return bare_metal_llm_kernel::zappm::Model::parse(bytes)
            .map(Self::MiniCpm)
            .map_err(LoadError::Format);
        #[cfg(not(model_minicpm))]
        if bytes.starts_with(b"ZAPP5M01") {
            Err(LoadError::Disabled("minicpm"))
        } else {
            Err(LoadError::Format(Error::Header))
        }
    }

    pub fn run(&self, entry: u64, serial: &mut Serial) {
        #[cfg(all(feature = "chat-console", not(model_minicpm)))]
        let _ = entry;
        match self {
            #[cfg(model_minicpm)]
            Self::MiniCpm(model) => {
                let _ = writeln!(serial, "model backend minicpm");
                let config = model.config();
                let (prompt, steps): (&[usize], usize) =
                    match (config.hidden, config.layers, config.vocab) {
                        (2048, 42, 130560) => (&[0], 2),
                        _ => (&[1, 3, 6], 6),
                    };
                let mut session = match Session::new(model, steps) {
                    Ok(session) => session,
                    Err(error) => {
                        let _ = writeln!(serial, "P2 error inference {error:?}");
                        return;
                    }
                };
                let _ = writeln!(
                    serial,
                    "P2 model_ready_tsc_ticks {}",
                    ticks().wrapping_sub(entry)
                );
                #[cfg(feature = "chat-console")]
                crate::console::run(self, serial, |log| {
                    self_test(&mut session, prompt, steps, ticks(), log)
                });
                #[cfg(not(feature = "chat-console"))]
                self_test(&mut session, prompt, steps, entry, serial);
            }
            #[cfg(model_gemma)]
            Self::Gemma(model, name) => {
                let _ = writeln!(serial, "model backend {name}");
                #[cfg(feature = "chat-console")]
                crate::console::run(self, serial, |log| gemma_self_test(model, ticks(), log));
                #[cfg(not(feature = "chat-console"))]
                gemma_self_test(model, entry, serial);
            }
        }
    }

    #[cfg(feature = "chat-console")]
    pub fn single_turn(&self) -> bool {
        match self {
            #[cfg(model_minicpm)]
            Self::MiniCpm(_) => false,
            #[cfg(model_gemma)]
            Self::Gemma(..) => true,
        }
    }

    #[cfg(feature = "chat-console")]
    pub fn conversation(&self) -> Result<Conversation<'_>, Error> {
        match self {
            #[cfg(model_minicpm)]
            Self::MiniCpm(model) => {
                bare_metal_llm_kernel::chat::Chat::new(model).map(Conversation::MiniCpm)
            }
            #[cfg(model_gemma)]
            Self::Gemma(model, _) => {
                bare_metal_llm_kernel::gemma_chat::Chat::new(model).map(Conversation::Gemma)
            }
        }
    }
}

#[cfg(feature = "chat-console")]
// One active conversation per boot. Keeping it inline avoids an extra allocation.
#[allow(clippy::large_enum_variant)]
pub enum Conversation<'a> {
    #[cfg(model_minicpm)]
    MiniCpm(bare_metal_llm_kernel::chat::Chat<'a, 'a>),
    #[cfg(model_gemma)]
    Gemma(bare_metal_llm_kernel::gemma_chat::Chat<'a>),
}

#[cfg(feature = "chat-console")]
impl Conversation<'_> {
    pub fn reset(&mut self) {
        match self {
            #[cfg(model_minicpm)]
            Self::MiniCpm(chat) => chat.reset(),
            #[cfg(model_gemma)]
            Self::Gemma(_) => {}
        }
    }

    pub fn reply(
        &mut self,
        message: &str,
        event: impl FnMut(Event<'_>) -> bool,
    ) -> Result<Finish, Error> {
        match self {
            #[cfg(model_minicpm)]
            Self::MiniCpm(chat) => {
                chat.reply(message, bare_metal_llm_kernel::chat::REPLY_TOKENS, event)
            }
            #[cfg(model_gemma)]
            Self::Gemma(chat) => chat.reply(message, event),
        }
    }
}

#[cfg(model_gemma)]
fn gemma_self_test(model: &bare_metal_llm_kernel::gguf::Model<'_>, entry: u64, log: &mut Serial) {
    match gemma_smoke(model, entry, log) {
        Ok(()) => {
            let _ = writeln!(log, "Gemma complete");
        }
        Err(error) => {
            let _ = writeln!(log, "Gemma error {error:?}");
        }
    }
}

#[cfg(model_gemma)]
fn gemma_smoke(
    model: &bare_metal_llm_kernel::gguf::Model<'_>,
    entry: u64,
    serial: &mut Serial,
) -> Result<(), bare_metal_llm_kernel::gemma::Error> {
    use bare_metal_llm_kernel::gemma;

    // Plain-text arithmetic turn, verified by the hosted tokenizer for the
    // pinned Gemma 3 and Gemma 4 vocabularies.
    const PROMPT: [usize; 22] = [
        2, 105, 2364, 107, 3689, 563, 236743, 236778, 900, 236743, 236778, 236881, 25685, 607, 886,
        1548, 236761, 106, 107, 105, 4368, 107,
    ];
    let mut session = gemma::Session::new(model, 32)?;
    let _ = writeln!(
        serial,
        "Gemma model_ready_tsc_ticks {}",
        ticks().wrapping_sub(entry)
    );
    for &token in &PROMPT[..PROMPT.len() - 1] {
        session.prefill(token)?;
    }
    let mut input = PROMPT[PROMPT.len() - 1];
    for index in 0..3 {
        let token = greedy(session.step(input)?).ok_or(gemma::Error::Numeric)?;
        if index == 0 {
            let _ = writeln!(
                serial,
                "Gemma first_token_tsc_ticks {}",
                ticks().wrapping_sub(entry)
            );
        }
        let _ = writeln!(serial, "Gemma token {index} {token}");
        if matches!(token, 1 | 106) {
            break;
        }
        input = token;
    }
    Ok(())
}

#[cfg(model_minicpm)]
fn self_test(
    session: &mut Session<'_, '_>,
    prompt: &[usize],
    steps: usize,
    entry: u64,
    serial: &mut Serial,
) {
    match infer(session, prompt, steps, entry, serial) {
        Ok(()) => {
            let _ = writeln!(
                serial,
                "P2 elapsed_tsc_ticks {}",
                ticks().wrapping_sub(entry)
            );
            let _ = writeln!(serial, "P2 complete");
        }
        Err(error) => {
            let _ = writeln!(serial, "P2 error inference {error:?}");
        }
    }
}

#[cfg(model_minicpm)]
fn infer(
    session: &mut Session<'_, '_>,
    prompt: &[usize],
    steps: usize,
    entry: u64,
    log: &mut Serial,
) -> Result<(), Error> {
    let mut next = 0;
    for step in 0..steps {
        let input = prompt.get(step).copied().unwrap_or(next);
        next = greedy(session.step(input)?).ok_or(Error::Numeric)?;
        if step + 1 == prompt.len() {
            let _ = writeln!(
                log,
                "P2 first_token_tsc_ticks {}",
                ticks().wrapping_sub(entry)
            );
        }
        let _ = writeln!(log, "P2 token {step} {input} {next}");
    }
    Ok(())
}

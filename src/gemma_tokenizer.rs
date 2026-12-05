//! Single-turn plain-text chat encoding for the supported Gemma GGUFs.

use alloc::{collections::BTreeMap, string::String, vec::Vec};

use crate::gguf::{Error as FormatError, Model};

#[derive(Debug)]
pub enum Error {
    Format(FormatError),
    Unsupported,
    Vocabulary,
    Input,
}

impl From<FormatError> for Error {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

const MAX_PROMPT: usize = 1024;

pub struct Encoder {
    normalized: String,
    boundaries: Vec<usize>,
    tokens: Vec<usize>,
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            normalized: String::with_capacity(3 * MAX_PROMPT + 16),
            boundaries: Vec::with_capacity(MAX_PROMPT + 16),
            tokens: Vec::with_capacity(3 * MAX_PROMPT + 16),
        }
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

enum Rules<'a> {
    #[cfg(any(not(target_os = "none"), feature = "gemma3-backend"))]
    SentencePiece(&'a [u8]),
    #[cfg(any(not(target_os = "none"), feature = "gemma4-backend"))]
    Ranked(Vec<Merge<'a>>),
}

// Borrow the GGUF string and store two 32-bit indices. Sorting in place
// avoids retaining both a collection buffer and a tree in the guest arena.
#[cfg(any(not(target_os = "none"), feature = "gemma4-backend"))]
struct Merge<'a> {
    pair: &'a str,
    separator: u32,
    rank: u32,
}

#[cfg(any(not(target_os = "none"), feature = "gemma4-backend"))]
impl<'a> Merge<'a> {
    fn key(&self) -> (&'a str, &'a str) {
        let separator = self.separator as usize;
        (&self.pair[..separator], &self.pair[separator + 1..])
    }
}

pub struct Tokenizer<'a> {
    rules: Rules<'a>,
    pieces: Vec<&'a str>,
    ids: BTreeMap<&'a str, usize>,
    types: &'a [u8],
    bos: usize,
    eos: usize,
    start: usize,
    end: usize,
}

impl<'a> Tokenizer<'a> {
    pub fn new(model: &Model<'a>) -> Result<Self, Error> {
        let pieces = model
            .strings("tokenizer.ggml.tokens")?
            .ok_or(Error::Vocabulary)?;
        let types = model
            .array("tokenizer.ggml.token_type", 5)?
            .ok_or(Error::Vocabulary)?;
        if pieces.len() != 262144 || types.len() != pieces.len() * 4 {
            return Err(Error::Vocabulary);
        }
        let pieces: Vec<_> = pieces.collect();
        if pieces.iter().any(|piece| piece.len() > 1024) {
            return Err(Error::Vocabulary);
        }
        let mut ids = BTreeMap::new();
        for (id, &piece) in pieces.iter().enumerate() {
            if !piece.is_empty() {
                ids.entry(piece).or_insert(id);
            }
        }
        let (rules, start, end) = match (
            model.string("general.architecture")?,
            model.string("tokenizer.ggml.model")?,
        ) {
            #[cfg(any(not(target_os = "none"), feature = "gemma3-backend"))]
            (Some("gemma3"), Some("llama")) => {
                let scores = model
                    .array("tokenizer.ggml.scores", 6)?
                    .ok_or(Error::Vocabulary)?;
                if scores.len() != pieces.len() * 4 {
                    return Err(Error::Vocabulary);
                }
                (
                    Rules::SentencePiece(scores),
                    "<start_of_turn>",
                    "<end_of_turn>",
                )
            }
            #[cfg(any(not(target_os = "none"), feature = "gemma4-backend"))]
            (Some("gemma4"), Some("gemma4")) => {
                let merges = model
                    .strings("tokenizer.ggml.merges")?
                    .ok_or(Error::Vocabulary)?;
                if merges.len() > 600000 {
                    return Err(Error::Vocabulary);
                }
                let mut ranks = Vec::with_capacity(merges.len());
                for (rank, pair) in merges.enumerate() {
                    let separator = pair.find(' ').ok_or(Error::Vocabulary)?;
                    ranks.push(Merge {
                        pair,
                        separator: u32::try_from(separator).map_err(|_| Error::Vocabulary)?,
                        rank: rank as u32,
                    });
                }
                ranks.sort_unstable_by(|a, b| (a.key(), a.rank).cmp(&(b.key(), b.rank)));
                (Rules::Ranked(ranks), "<|turn>", "<turn|>")
            }
            _ => return Err(Error::Unsupported),
        };
        let special = |key| {
            model
                .u32(key)?
                .map(|n| n as usize)
                .filter(|&n| n < pieces.len())
                .ok_or(Error::Vocabulary)
        };
        let bos = special("tokenizer.ggml.bos_token_id")?;
        let eos = special("tokenizer.ggml.eos_token_id")?;
        Ok(Self {
            rules,
            pieces,
            types,
            bos,
            eos,
            start: *ids.get(start).ok_or(Error::Vocabulary)?,
            end: *ids.get(end).ok_or(Error::Vocabulary)?,
            ids,
        })
    }

    pub fn encode_chat(&self, prompt: &str) -> Result<Vec<usize>, Error> {
        let mut encoder = Encoder::new();
        self.encode_into(prompt, &mut encoder)?;
        Ok(encoder.tokens)
    }

    pub fn encode_into<'b>(
        &self,
        prompt: &str,
        encoder: &'b mut Encoder,
    ) -> Result<&'b [usize], Error> {
        let prompt = prompt.trim();
        if prompt.is_empty()
            || prompt.len() > MAX_PROMPT
            || prompt
                .bytes()
                .any(|byte| !matches!(byte, b'\n' | b' '..=b'~'))
        {
            return Err(Error::Input);
        }
        let Encoder {
            normalized,
            boundaries,
            tokens,
        } = encoder;
        tokens.clear();
        tokens.extend([self.bos, self.start]);
        normalized.clear();
        normalized.push_str("user\n");
        for ch in prompt.chars() {
            normalized.push(if ch == ' ' { '▁' } else { ch });
        }
        self.encode_segment(normalized, tokens, boundaries)?;
        tokens.push(self.end);
        self.encode_segment("\n", tokens, boundaries)?;
        tokens.push(self.start);
        self.encode_segment("model\n", tokens, boundaries)?;
        Ok(tokens)
    }

    pub fn is_stop(&self, token: usize) -> bool {
        token == self.eos || token == self.end
    }

    pub fn append_piece(&self, token: usize, result: &mut Vec<u8>) -> Result<(), Error> {
        self.visit_piece(token, |bytes| result.extend_from_slice(bytes))
    }

    fn visit_piece(&self, token: usize, mut emit: impl FnMut(&[u8])) -> Result<(), Error> {
        let piece = self.pieces.get(token).ok_or(Error::Vocabulary)?;
        let kind = word(self.types, token);
        if kind == 6 {
            let hex = piece
                .strip_prefix("<0x")
                .and_then(|s| s.strip_suffix('>'))
                .ok_or(Error::Vocabulary)?;
            emit(&[u8::from_str_radix(hex, 16).map_err(|_| Error::Vocabulary)?]);
        } else if matches!(kind, 1 | 4) {
            let mut parts = piece.split('▁');
            emit(parts.next().unwrap().as_bytes());
            for part in parts {
                emit(b" ");
                emit(part.as_bytes());
            }
        }
        Ok(())
    }

    fn encode_segment(
        &self,
        normalized: &str,
        output: &mut Vec<usize>,
        boundaries: &mut Vec<usize>,
    ) -> Result<(), Error> {
        match &self.rules {
            #[cfg(any(not(target_os = "none"), feature = "gemma3-backend"))]
            Rules::SentencePiece(_) => self.merge(normalized, output, boundaries),
            #[cfg(any(not(target_os = "none"), feature = "gemma4-backend"))]
            Rules::Ranked(_) => {
                let mut start = 0;
                let mut previous = None;
                for (offset, ch) in normalized.char_indices() {
                    let newline = ch == '\n';
                    if previous.is_some_and(|p| p != newline) {
                        self.merge(&normalized[start..offset], output, boundaries)?;
                        start = offset;
                    }
                    previous = Some(newline);
                }
                self.merge(&normalized[start..], output, boundaries)
            }
        }
    }

    fn merge(
        &self,
        text: &str,
        output: &mut Vec<usize>,
        boundaries: &mut Vec<usize>,
    ) -> Result<(), Error> {
        #[cfg(any(not(target_os = "none"), feature = "gemma4-backend"))]
        if matches!(self.rules, Rules::Ranked(_))
            && text.bytes().all(|b| b == b'\n')
            && let Some(&id) = self.ids.get(text)
        {
            output.push(id);
            return Ok(());
        }
        boundaries.clear();
        boundaries.extend(text.char_indices().map(|(i, _)| i));
        boundaries.push(text.len());
        loop {
            let mut best = None;
            for (index, window) in boundaries.windows(3).enumerate() {
                let (a, c) = (window[0], window[2]);
                let priority = match &self.rules {
                    #[cfg(any(not(target_os = "none"), feature = "gemma3-backend"))]
                    Rules::SentencePiece(scores) => self
                        .ids
                        .get(&text[a..c])
                        .map(|&token| f32::from_bits(word(scores, token)) as f64),
                    #[cfg(any(not(target_os = "none"), feature = "gemma4-backend"))]
                    Rules::Ranked(ranks) => {
                        let middle = window[1];
                        let key = (&text[a..middle], &text[middle..c]);
                        // The previous map kept the last entry for duplicate keys.
                        let end = ranks.partition_point(|entry| entry.key() <= key);
                        end.checked_sub(1)
                            .map(|i| &ranks[i])
                            .filter(|entry| entry.key() == key)
                            .map(|entry| -f64::from(entry.rank))
                    }
                };
                if let Some(priority) = priority.filter(|x| x.is_finite())
                    && best.is_none_or(|(_, current)| priority > current)
                {
                    best = Some((index, priority));
                }
            }
            let Some((index, _)) = best else {
                break;
            };
            boundaries.remove(index + 1);
        }
        for boundary in boundaries.windows(2) {
            let piece = &text[boundary[0]..boundary[1]];
            if let Some(&id) = self.ids.get(piece) {
                output.push(id);
            } else {
                for byte in piece.bytes() {
                    let hex = b"0123456789ABCDEF";
                    let name = [
                        b'<',
                        b'0',
                        b'x',
                        hex[(byte >> 4) as usize],
                        hex[(byte & 15) as usize],
                        b'>',
                    ];
                    let key = core::str::from_utf8(&name).unwrap();
                    output.push(*self.ids.get(key).ok_or(Error::Vocabulary)?);
                }
            }
        }
        Ok(())
    }
}

fn word(bytes: &[u8], id: usize) -> u32 {
    u32::from_le_bytes(bytes[id * 4..][..4].try_into().unwrap())
}

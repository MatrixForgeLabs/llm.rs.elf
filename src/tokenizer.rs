//! Bounded ASCII byte-level BPE for the MiniCPM ZAPPM tokenizer payload.

use crate::zappm::{Error, Model, offset, word};

#[derive(Clone, Copy)]
pub struct Tokenizer<'a> {
    bytes: &'a [u8],
    vocab: usize,
    byte_ids: usize,
    offsets: usize,
    lengths: usize,
    pool: &'a [u8],
    merges: &'a [u8],
    pub(crate) bos: usize,
    pub(crate) eos: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) think: usize,
    pub(crate) close_think: usize,
}

impl<'a> Tokenizer<'a> {
    pub fn new(model: &Model<'a>) -> Result<Self, Error> {
        let bytes = model.bytes();
        let vocab = model.config().vocab;
        let cap = word(bytes, 76)? as usize;
        if !cap.is_power_of_two() {
            return Err(Error::Token);
        }
        let pool = offset(bytes, 112)?;
        let len = offset(bytes, 120)?;
        let table = offset(bytes, 128)?;
        // Model::parse has checked section arithmetic and ranges.
        let special = |at| {
            let id = word(bytes, at)? as usize;
            (id < vocab).then_some(id).ok_or(Error::Token)
        };
        Ok(Self {
            bytes,
            vocab,
            byte_ids: offset(bytes, 88)?,
            offsets: offset(bytes, 96)?,
            lengths: offset(bytes, 104)?,
            pool: &bytes[pool..pool + len],
            merges: &bytes[table..table + 16 * cap],
            bos: special(48)?,
            eos: special(52)?,
            start: special(56)?,
            end: special(60)?,
            think: special(64)?,
            close_think: special(68)?,
        })
    }

    pub fn piece(&self, token: usize) -> Result<&'a [u8], Error> {
        if token >= self.vocab {
            return Err(Error::Token);
        }
        let start = word(self.bytes, self.offsets + 4 * token)? as usize;
        let at = self.lengths + 2 * token;
        let len = u16::from_le_bytes([self.bytes[at], self.bytes[at + 1]]) as usize;
        self.pool
            .get(start..start.checked_add(len).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)
    }

    fn merge(&self, left: usize, right: usize) -> Result<Option<(u32, usize)>, Error> {
        let count = self.merges.len() / 16;
        let hash = (left as u32).wrapping_mul(2654435761) ^ (right as u32).wrapping_mul(2246822519);
        let mut index = hash as usize & (count - 1);
        // A finite probe bound also rejects malformed tables with no empty slot.
        for _ in 0..count.min(256) {
            let slot = &self.merges[16 * index..][..16];
            let rank = word(slot, 12)?;
            if rank == u32::MAX {
                return Ok(None);
            }
            if word(slot, 0)? as usize == left && word(slot, 4)? as usize == right {
                let id = word(slot, 8)? as usize;
                return (id < self.vocab)
                    .then_some(Some((rank, id)))
                    .ok_or(Error::Token);
            }
            index = (index + 1) & (count - 1);
        }
        Err(Error::Token)
    }

    pub fn encode_ascii(&self, text: &[u8], output: &mut [usize]) -> Result<usize, Error> {
        if !text.is_ascii() || text.len() > 256 {
            return Err(Error::Token);
        }
        let mut written = 0;
        let mut scratch = [0; 256];
        let mut start = 0;
        while start < text.len() {
            let chunk = &text[start..];
            let size = chunk_len(chunk);
            let mut n = size;
            for (&byte, slot) in chunk[..size].iter().zip(&mut scratch) {
                *slot = word(self.bytes, self.byte_ids + 4 * usize::from(byte))? as usize;
                if *slot >= self.vocab {
                    return Err(Error::Token);
                }
            }
            loop {
                let mut best = None;
                for i in 0..n.saturating_sub(1) {
                    if let Some((rank, id)) = self.merge(scratch[i], scratch[i + 1])?
                        && best.is_none_or(|(_, current, _)| rank < current)
                    {
                        best = Some((i, rank, id));
                    }
                }
                let Some((i, _, id)) = best else { break };
                scratch[i] = id;
                scratch.copy_within(i + 2..n, i + 1);
                n -= 1;
            }
            let out = output.get_mut(written..written + n).ok_or(Error::Context)?;
            out.copy_from_slice(&scratch[..n]);
            written += n;
            start += size;
        }
        Ok(written)
    }
}

fn chunk_len(text: &[u8]) -> usize {
    // The first split isolates groups of at most three adjacent ASCII digits.
    if text[0].is_ascii_digit() {
        return text
            .iter()
            .take(3)
            .take_while(|b| b.is_ascii_digit())
            .count();
    }
    let end = text
        .iter()
        .position(u8::is_ascii_digit)
        .unwrap_or(text.len());
    let text = &text[..end];
    for contraction in [
        b"'re".as_slice(),
        b"'ve",
        b"'ll",
        b"'s",
        b"'t",
        b"'m",
        b"'d",
    ] {
        if text
            .get(..contraction.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(contraction))
        {
            return contraction.len();
        }
    }
    let first = text[0];
    let prefix = usize::from(!first.is_ascii_alphabetic() && first != b'\r' && first != b'\n');
    let letters = text[prefix..]
        .iter()
        .take_while(|b| b.is_ascii_alphabetic())
        .count();
    if letters > 0 {
        return prefix + letters;
    }

    // The publisher's regex uses Unicode whitespace, including ASCII VT.
    let space = |b: u8| b.is_ascii_whitespace() || b == 0x0b;
    let prefix = usize::from(first == b' ');
    let punct = text[prefix..]
        .iter()
        .take_while(|&&b| !space(b) && !b.is_ascii_alphanumeric())
        .count();
    if punct > 0 {
        let end = prefix + punct;
        return end
            + text[end..]
                .iter()
                .take_while(|&&b| b == b'\r' || b == b'\n')
                .count();
    }
    let whitespace = text.iter().take_while(|&&b| space(b)).count();
    if let Some(last_newline) = text[..whitespace]
        .iter()
        .rposition(|&b| b == b'\r' || b == b'\n')
    {
        return last_newline + 1;
    }
    if whitespace < text.len() && whitespace > 1 {
        whitespace - 1
    } else {
        whitespace.max(1)
    }
}

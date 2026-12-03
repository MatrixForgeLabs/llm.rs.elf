//! Bounded multi-turn generation shared by the hosted and graphical frontends.

use crate::{
    llama::{Session, greedy},
    tokenizer::Tokenizer,
    zappm::{Error, Model},
};

pub const CONTEXT: usize = 128;
pub const REPLY_TOKENS: usize = 16;

pub enum Event<'a> {
    Poll,
    Piece(usize, &'a [u8]),
}

#[derive(Debug, PartialEq, Eq)]
pub enum Finish {
    End,
    Limit,
    Cancelled,
}

pub struct Chat<'m, 'w> {
    tokenizer: Tokenizer<'w>,
    session: Session<'m, 'w>,
    first: bool,
}

impl<'m, 'w> Chat<'m, 'w> {
    pub fn new(model: &'m Model<'w>) -> Result<Self, Error> {
        Ok(Self {
            tokenizer: Tokenizer::new(model)?,
            session: Session::new(model, CONTEXT)?,
            first: true,
        })
    }

    pub fn reset(&mut self) {
        self.session.rewind(0);
        self.first = true;
    }

    pub fn reply(
        &mut self,
        message: &str,
        max_tokens: usize,
        mut event: impl FnMut(Event<'_>) -> bool,
    ) -> Result<Finish, Error> {
        if message.trim().is_empty() || !message.is_ascii() || message.len() > 144 {
            return Err(Error::Token);
        }
        if !(1..=REPLY_TOKENS).contains(&max_tokens) {
            return Err(Error::Context);
        }
        let mut input = [0; CONTEXT];
        let n = encode_turn(self.tokenizer, self.first, message, &mut input)?;
        let checkpoint = self.session.position();
        if checkpoint + n + max_tokens > CONTEXT {
            return Err(Error::Context);
        }

        let result = self.generate(&input[..n], max_tokens, &mut event);
        if matches!(result, Ok(Finish::End | Finish::Limit)) {
            self.first = false;
        } else {
            // Positions below the checkpoint remain valid. A retry overwrites
            // the discarded KV rows before attention can observe them again.
            self.session.rewind(checkpoint);
        }
        result
    }

    fn generate(
        &mut self,
        prompt: &[usize],
        limit: usize,
        event: &mut impl FnMut(Event<'_>) -> bool,
    ) -> Result<Finish, Error> {
        let (&last, prefix) = prompt.split_last().ok_or(Error::Token)?;
        for &token in prefix {
            if !event(Event::Poll) {
                return Ok(Finish::Cancelled);
            }
            self.session.prefill_token(token)?;
        }
        let mut input = last;
        for index in 0..limit {
            if !event(Event::Poll) {
                return Ok(Finish::Cancelled);
            }
            let predicted = greedy(self.session.step(input)?).ok_or(Error::Numeric)?;
            if predicted == self.tokenizer.end || predicted == self.tokenizer.eos {
                return Ok(Finish::End);
            }
            if !event(Event::Piece(predicted, self.tokenizer.piece(predicted)?)) {
                return Ok(Finish::Cancelled);
            }
            input = predicted;
            if index + 1 == limit {
                self.session.prefill_token(input)?;
            }
        }
        Ok(Finish::Limit)
    }
}

/// Encode the publisher's no-tools, thinking-disabled user turn using explicit
/// special IDs. User text only goes through ordinary byte BPE.
pub fn encode_turn(
    tokenizer: Tokenizer<'_>,
    first: bool,
    message: &str,
    out: &mut [usize],
) -> Result<usize, Error> {
    let mut at = 0;
    let mut emit = |part: Part<'_>| -> Result<(), Error> {
        let rest = out.get_mut(at..).ok_or(Error::Context)?;
        at += match part {
            Part::Id(id) => {
                *rest.first_mut().ok_or(Error::Context)? = id;
                1
            }
            Part::Text(text) => tokenizer.encode_ascii(text, rest)?,
        };
        Ok(())
    };
    use Part::{Id, Text};
    if first {
        emit(Id(tokenizer.bos))?;
    } else {
        emit(Id(tokenizer.end))?;
        emit(Text(b"\n"))?;
    }
    let mut user = [0; 256];
    let prefix = b"user\n";
    let end = prefix
        .len()
        .checked_add(message.len())
        .ok_or(Error::Context)?;
    user.get_mut(..prefix.len())
        .ok_or(Error::Context)?
        .copy_from_slice(prefix);
    user.get_mut(prefix.len()..end)
        .ok_or(Error::Context)?
        .copy_from_slice(message.as_bytes());
    for part in [
        Id(tokenizer.start),
        Text(&user[..end]),
        Id(tokenizer.end),
        Text(b"\n"),
        Id(tokenizer.start),
        Text(b"assistant\n"),
        Id(tokenizer.think),
        Text(b"\n\n"),
        Id(tokenizer.close_think),
        Text(b"\n\n"),
    ] {
        emit(part)?;
    }
    Ok(at)
}

enum Part<'a> {
    Id(usize),
    Text(&'a [u8]),
}

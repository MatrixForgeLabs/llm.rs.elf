//! Reusable single-turn Gemma chat state for the bare-metal console.

use alloc::vec::Vec;

use crate::{
    chat::{Event, Finish, REPLY_TOKENS},
    gemma::Session,
    gemma_tokenizer::{Encoder, Tokenizer},
    gguf::Model,
    llama::greedy,
    zappm::Error,
};

const CONTEXT: usize = 128;

pub struct Chat<'a> {
    tokenizer: Tokenizer<'a>,
    encoder: Encoder,
    session: Session<'a>,
    piece: Vec<u8>,
}

impl<'a> Chat<'a> {
    pub fn new(model: &Model<'a>) -> Result<Self, Error> {
        Ok(Self {
            session: Session::new(model, CONTEXT).map_err(|_| Error::Tensor)?,
            tokenizer: Tokenizer::new(model).map_err(|_| Error::Token)?,
            encoder: Encoder::new(),
            piece: Vec::with_capacity(1024),
        })
    }

    pub fn reply(
        &mut self,
        message: &str,
        mut event: impl FnMut(Event<'_>) -> bool,
    ) -> Result<Finish, Error> {
        let tokens = self
            .tokenizer
            .encode_into(message, &mut self.encoder)
            .map_err(|_| Error::Token)?;
        if tokens.len() + REPLY_TOKENS > CONTEXT {
            return Err(Error::Context);
        }
        let (&last, prefix) = tokens.split_last().ok_or(Error::Token)?;
        self.session.reset();
        for &token in prefix {
            if !event(Event::Poll) {
                return Ok(Finish::Cancelled);
            }
            self.session.prefill(token).map_err(|_| Error::Numeric)?;
        }
        let mut token = last;
        for _ in 0..REPLY_TOKENS {
            if !event(Event::Poll) {
                return Ok(Finish::Cancelled);
            }
            token = greedy(self.session.step(token).map_err(|_| Error::Numeric)?)
                .ok_or(Error::Numeric)?;
            if self.tokenizer.is_stop(token) {
                return Ok(Finish::End);
            }
            self.piece.clear();
            self.tokenizer
                .append_piece(token, &mut self.piece)
                .map_err(|_| Error::Token)?;
            if !event(Event::Piece(token, &self.piece)) {
                return Ok(Finish::Cancelled);
            }
        }
        Ok(Finish::Limit)
    }
}

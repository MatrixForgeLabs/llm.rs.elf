//! Single-stream scalar Llama inference with FP32 activations and KV state.

use alloc::vec::Vec;

use crate::zappm::{Config, Error, Model, Tensor};

pub struct Session<'m, 'w> {
    model: &'m Model<'w>,
    capacity: usize,
    position: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    x: Vec<f32>,
    normalized: Vec<f32>,
    query: Vec<f32>,
    projection: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    frequency: Vec<f32>,
    logits: Vec<f32>,
}

fn buffer(len: usize) -> Result<Vec<f32>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::Allocation)?;
    values.resize(len, 0.0);
    Ok(values)
}

impl<'m, 'w> Session<'m, 'w> {
    pub fn new(model: &'m Model<'w>, capacity: usize) -> Result<Self, Error> {
        if !(1..=3584).contains(&capacity) {
            return Err(Error::Context);
        }
        let c = model.config();
        let cache_len = c
            .layers
            .checked_mul(capacity)
            .and_then(|n| n.checked_mul(c.kv_width()))
            .ok_or(Error::Allocation)?;
        let mut frequency = buffer(c.head_dim / 2)?;
        for (i, freq) in frequency.iter_mut().enumerate() {
            *freq = libm::pow(c.theta as f64, -2.0 * i as f64 / c.head_dim as f64) as f32;
        }
        Ok(Self {
            model,
            capacity,
            position: 0,
            frequency,
            keys: buffer(cache_len)?,
            values: buffer(cache_len)?,
            x: buffer(c.hidden)?,
            normalized: buffer(c.hidden)?,
            query: buffer(c.hidden)?,
            projection: buffer(c.hidden)?,
            gate: buffer(c.ffn)?,
            up: buffer(c.ffn)?,
            scores: buffer(capacity)?,
            logits: buffer(c.vocab)?,
        })
    }

    pub fn step(&mut self, token: usize) -> Result<&[f32], Error> {
        self.step_traced(token, |_, _| {})
    }

    /// Reports the post-FFN residual of each layer for the current token.
    pub fn step_traced(
        &mut self,
        token: usize,
        mut trace: impl FnMut(usize, &[f32]),
    ) -> Result<&[f32], Error> {
        self.forward(token, true, &mut trace)?;
        Ok(&self.logits)
    }

    pub(crate) fn prefill_token(&mut self, token: usize) -> Result<(), Error> {
        self.forward(token, false, |_, _| {})
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn rewind(&mut self, position: usize) {
        debug_assert!(position <= self.position);
        self.position = position;
    }

    fn forward(
        &mut self,
        token: usize,
        logits: bool,
        mut trace: impl FnMut(usize, &[f32]),
    ) -> Result<(), Error> {
        let c = self.model.config();
        if token >= c.vocab {
            return Err(Error::Token);
        }
        if self.position == self.capacity {
            return Err(Error::Context);
        }

        self.model.tensor(0).embedding(token, &mut self.x)?;
        let width = c.kv_width();
        let stride = self.capacity * width;
        let current = self.position * width;
        for layer in 0..c.layers {
            let start = layer * stride;
            let keys = &mut self.keys[start..start + stride];
            let values = &mut self.values[start..start + stride];
            let base = 3 + layer * 9;
            let [norm, wq, wk, wv, wo, fnorm, wg, wu, wd] =
                core::array::from_fn(|i| self.model.tensor(base + i));

            rmsnorm(&self.x, norm, c.epsilon, &mut self.normalized);
            wq.matvec(&self.normalized, &mut self.query)?;
            wk.matvec(&self.normalized, &mut keys[current..current + width])?;
            wv.matvec(&self.normalized, &mut values[current..current + width])?;
            rope(&mut self.query, &self.frequency, self.position);
            rope(
                &mut keys[current..current + width],
                &self.frequency,
                self.position,
            );
            self.normalized.fill(0.0);
            attention(
                c,
                &self.query,
                keys,
                values,
                &mut self.scores[..=self.position],
                &mut self.normalized,
                1.0 / libm::sqrtf(c.head_dim as f32),
            );
            wo.matvec(&self.normalized, &mut self.projection)?;
            residual(&mut self.x, &self.projection);

            rmsnorm(&self.x, fnorm, c.epsilon, &mut self.normalized);
            wg.matvec(&self.normalized, &mut self.gate)?;
            wu.matvec(&self.normalized, &mut self.up)?;
            for (gate, up) in self.gate.iter_mut().zip(&self.up) {
                *gate = (*gate / (1.0 + libm::expf(-*gate))) * up;
            }
            wd.matvec(&self.gate, &mut self.projection)?;
            residual(&mut self.x, &self.projection);
            trace(layer, &self.x);
        }

        if logits {
            rmsnorm(
                &self.x,
                self.model.tensor(1),
                c.epsilon,
                &mut self.normalized,
            );
            self.model
                .tensor(2)
                .matvec(&self.normalized, &mut self.logits)?;
            if self.logits.iter().any(|n| !n.is_finite()) {
                return Err(Error::Numeric);
            }
        }
        self.position += 1;
        Ok(())
    }
}

pub fn greedy(logits: &[f32]) -> Option<usize> {
    let mut best = None;
    for (i, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return None;
        }
        if best.is_none_or(|index| value > logits[index]) {
            best = Some(i);
        }
    }
    best
}

pub(crate) fn residual(state: &mut [f32], delta: &[f32]) {
    for (x, d) in state.iter_mut().zip(delta) {
        *x += d;
    }
}

fn rmsnorm(input: &[f32], weight: Tensor<'_>, epsilon: f32, out: &mut [f32]) {
    let mean_square = input.iter().map(|x| x * x).sum::<f32>() / input.len() as f32;
    let inv = 1.0 / libm::sqrtf(mean_square + epsilon);
    for ((out, x), w) in out.iter_mut().zip(input).zip(weight.floats()) {
        *out = (x * inv) * w;
    }
}

fn rope(vector: &mut [f32], frequency: &[f32], position: usize) {
    for head in vector.chunks_exact_mut(frequency.len() * 2) {
        for (pair, freq) in head.as_chunks_mut::<2>().0.iter_mut().zip(frequency) {
            let angle = position as f32 * freq;
            let (sin, cos) = libm::sincosf(angle);
            let [a, b] = *pair;
            *pair = [a * cos - b * sin, a * sin + b * cos];
        }
    }
}

pub(crate) fn attention(
    c: Config,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    scores: &mut [f32],
    out: &mut [f32],
    scale: f32,
) {
    let group = c.heads / c.kv_heads;
    let width = c.kv_width();
    for (head, (q, output)) in query
        .chunks_exact(c.head_dim)
        .zip(out.chunks_exact_mut(c.head_dim))
        .enumerate()
    {
        let start = (head / group) * c.head_dim;
        for (t, score) in scores.iter_mut().enumerate() {
            let at = t * width + start;
            *score = q
                .iter()
                .zip(&keys[at..at + c.head_dim])
                .map(|(q, k)| q * k)
                .sum::<f32>()
                * scale;
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for score in scores.iter_mut() {
            *score = libm::expf(*score - max);
            sum += *score;
        }
        for (t, score) in scores.iter().enumerate() {
            let at = t * width + start;
            let probability = score / sum;
            for (output, v) in output.iter_mut().zip(&values[at..at + c.head_dim]) {
                *output += probability * v;
            }
        }
    }
}

//! Scalar text-only Gemma 3 and Gemma 4 inference from GGUF, with FP32 activations and KV.

use alloc::{format, vec::Vec};

use crate::gguf::{Error as FormatError, Model, Tensor};
use crate::llama::{attention, residual};
use crate::zappm::Config;

#[derive(Debug)]
pub enum Error {
    Format(FormatError),
    Architecture,
    Missing,
    Shape,
    Allocation,
    Context,
    Token,
    Numeric,
}

impl From<FormatError> for Error {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

struct Layer<'a> {
    input_norm: Tensor<'a>,
    q: Tensor<'a>,
    kv: Option<Kv<'a>>,
    cache_index: usize,
    local: bool,
    head_dim: usize,
    ffn: usize,
    q_norm: Tensor<'a>,
    o: Tensor<'a>,
    post_attention: Tensor<'a>,
    ffn_norm: Tensor<'a>,
    gate: Tensor<'a>,
    up: Tensor<'a>,
    down: Tensor<'a>,
    post_ffn: Tensor<'a>,
    extra: Option<Extra<'a>>,
}

struct Kv<'a> {
    k: Tensor<'a>,
    v: Tensor<'a>,
    norm: Tensor<'a>,
}

struct Extra<'a> {
    gate: Tensor<'a>,
    projection: Tensor<'a>,
    norm: Tensor<'a>,
    scale: f32,
}

struct PerLayer<'a> {
    token: Tensor<'a>,
    projection: Tensor<'a>,
    norm: Tensor<'a>,
    softcap: f32,
    input: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
}

pub struct Session<'a> {
    config: Config,
    layers: Vec<Layer<'a>>,
    embedding: Tensor<'a>,
    output: Tensor<'a>,
    output_norm: Tensor<'a>,
    capacity: usize,
    window: usize,
    per_layer: Option<PerLayer<'a>>,
    position: usize,
    frequency: Vec<f32>,
    local_frequency: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    x: Vec<f32>,
    normalized: Vec<f32>,
    q: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    scratch: Vec<f32>,
    logits: Vec<f32>,
}

fn buffer(n: usize) -> Result<Vec<f32>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize(n, 0.0);
    Ok(v)
}

fn frequency(dim: usize, theta: f32) -> Result<Vec<f32>, Error> {
    let mut frequencies = buffer(dim / 2)?;
    for (i, freq) in frequencies.iter_mut().enumerate() {
        *freq = libm::pow(theta as f64, -2.0 * i as f64 / dim as f64) as f32;
    }
    Ok(frequencies)
}

impl<'a> Session<'a> {
    pub fn new(model: &Model<'a>, capacity: usize) -> Result<Self, Error> {
        let architecture = model
            .string("general.architecture")?
            .ok_or(Error::Architecture)?;
        let gemma4 = match architecture {
            #[cfg(any(not(target_os = "none"), feature = "gemma3-backend"))]
            "gemma3" => false,
            #[cfg(any(not(target_os = "none"), feature = "gemma4-backend"))]
            "gemma4" => true,
            _ => return Err(Error::Architecture),
        };
        let size = |name| {
            model
                .u32(&format!("{architecture}.{name}"))?
                .map(|n| n as usize)
                .ok_or(Error::Missing)
        };
        let float = |name| {
            model
                .f32(&format!("{architecture}.{name}"))?
                .ok_or(Error::Missing)
        };
        let get = |name| model.tensor(name).ok_or(Error::Missing);
        let embedding = get("token_embd.weight")?;
        let [hidden, vocab] = *embedding.shape() else {
            return Err(Error::Shape);
        };
        let c = Config {
            hidden,
            vocab,
            ffn: if gemma4 {
                12288
            } else {
                size("feed_forward_length")?
            },
            layers: size("block_count")?,
            heads: size("attention.head_count")?,
            kv_heads: size("attention.head_count_kv")?,
            head_dim: size("attention.key_length")?,
            epsilon: float("attention.layer_norm_rms_epsilon")?,
            theta: float("rope.freq_base")?,
        };
        let window = size("attention.sliding_window")?;
        let local_theta = model
            .f32(&format!("{architecture}.rope.freq_base_swa"))?
            .unwrap_or(10_000.0);
        let variants = (c.layers, c.hidden, c.ffn, c.heads, c.head_dim);
        if (!gemma4 && !matches!(variants, (18, 640, 2048, 4, 256) | (26, 1152, 6912, 4, 256)))
            || (gemma4 && variants != (35, 1536, 12288, 8, 512))
            || size("embedding_length")? != c.hidden
            || (c.kv_heads, c.vocab, window) != (1, 262144, 512)
            || size("attention.value_length")? != c.head_dim
            || [c.epsilon, c.theta, local_theta]
                .iter()
                .any(|&f| !f.is_finite() || f <= 0.0)
        {
            return Err(Error::Shape);
        }
        if !(1..=512).contains(&capacity) {
            return Err(Error::Context);
        }
        let kv_layers = if gemma4 { 15 } else { c.layers };
        let checked = |tensor: Tensor<'a>, shape: &[usize]| {
            if tensor.shape() == shape {
                Ok(tensor)
            } else {
                Err(Error::Shape)
            }
        };
        let output = checked(
            model.tensor("output.weight").unwrap_or(embedding),
            &[hidden, vocab],
        )?;
        let output_norm = checked(get("output_norm.weight")?, &[hidden])?;
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(c.layers)
            .map_err(|_| Error::Allocation)?;
        let per_layer = if gemma4 {
            let pattern = model.array("gemma4.attention.sliding_window_pattern", 7)?;
            let ffn = model.array("gemma4.feed_forward_length", 5)?;
            if size("attention.shared_kv_layers")? != 20
                || size("attention.key_length_swa")? != 256
                || size("attention.value_length_swa")? != 256
                || size("embedding_length_per_layer_input")? != 256
                || size("rope.dimension_count")? != 512
                || size("rope.dimension_count_swa")? != 256
                || !pattern
                    .is_some_and(|a| a.iter().copied().eq((0..35).map(|i| u8::from(i % 5 != 4))))
                || !ffn.is_some_and(|a| {
                    a.chunks_exact(4)
                        .map(|bits| u32::from_le_bytes(bits.try_into().unwrap()))
                        .eq((0..35).map(|i| if i < 15 { 6144 } else { 12288 }))
                })
            {
                return Err(Error::Shape);
            }
            let width = 256 * c.layers;
            let softcap = float("final_logit_softcapping")?;
            if !softcap.is_finite() || softcap <= 0.0 {
                return Err(Error::Shape);
            }
            Some(PerLayer {
                token: checked(get("per_layer_token_embd.weight")?, &[width, vocab])?,
                projection: checked(get("per_layer_model_proj.weight")?, &[hidden, width])?,
                norm: checked(get("per_layer_proj_norm.weight")?, &[256])?,
                softcap,
                input: buffer(width)?,
                projected: buffer(width)?,
                gate: buffer(256)?,
            })
        } else {
            None
        };
        for index in 0..c.layers {
            let local = if gemma4 {
                index % 5 != 4
            } else {
                index % 6 != 5
            };
            let head_dim = if local { 256 } else { c.head_dim };
            let q_width = c.heads * head_dim;
            let ffn = if gemma4 && index < kv_layers {
                6144
            } else {
                c.ffn
            };
            let tensor = |name, shape: &[usize]| {
                let key = format!("blk.{index}.{name}.weight");
                checked(model.tensor(&key).ok_or(Error::Missing)?, shape)
            };
            let kv = if index < kv_layers {
                Some(Kv {
                    k: tensor("attn_k", &[hidden, head_dim])?,
                    v: tensor("attn_v", &[hidden, head_dim])?,
                    norm: tensor("attn_k_norm", &[head_dim])?,
                })
            } else {
                None
            };
            let cache_index = if kv.is_some() {
                index
            } else if local {
                13
            } else {
                14
            };
            let extra = if gemma4 {
                let mut scale = [0.0];
                tensor("layer_output_scale", &[1])?.row(0, &mut scale)?;
                if !scale[0].is_finite() {
                    return Err(Error::Shape);
                }
                Some(Extra {
                    gate: tensor("inp_gate", &[hidden, 256])?,
                    projection: tensor("proj", &[256, hidden])?,
                    norm: tensor("post_norm", &[hidden])?,
                    scale: scale[0],
                })
            } else {
                None
            };
            layers.push(Layer {
                local,
                head_dim,
                ffn,
                cache_index,
                kv,
                extra,
                input_norm: tensor("attn_norm", &[hidden])?,
                q: tensor("attn_q", &[hidden, q_width])?,
                q_norm: tensor("attn_q_norm", &[head_dim])?,
                o: tensor("attn_output", &[q_width, hidden])?,
                post_attention: tensor("post_attention_norm", &[hidden])?,
                ffn_norm: tensor("ffn_norm", &[hidden])?,
                gate: tensor("ffn_gate", &[hidden, ffn])?,
                up: tensor("ffn_up", &[hidden, ffn])?,
                down: tensor("ffn_down", &[ffn, hidden])?,
                post_ffn: tensor("post_ffw_norm", &[hidden])?,
            });
        }
        let mut frequency = frequency(c.head_dim, c.theta)?;
        let local_frequency = self::frequency(256, local_theta)?;
        if gemma4 {
            let mut factors = buffer(c.head_dim / 2)?;
            checked(get("rope_freqs.weight")?, &[c.head_dim / 2])?.row(0, &mut factors)?;
            for (freq, factor) in frequency.iter_mut().zip(factors) {
                if factor.is_nan() || factor <= 0.0 {
                    return Err(Error::Shape);
                }
                *freq /= factor;
            }
        }
        let q_width = c.heads * c.head_dim;
        let cache = kv_layers * capacity * c.kv_width();
        Ok(Self {
            config: c,
            layers,
            embedding,
            output,
            output_norm,
            capacity,
            window,
            position: 0,
            frequency,
            local_frequency,
            per_layer,
            keys: buffer(cache)?,
            values: buffer(cache)?,
            x: buffer(hidden)?,
            normalized: buffer(hidden)?,
            q: buffer(q_width)?,
            attended: buffer(q_width)?,
            projected: buffer(hidden)?,
            gate: buffer(c.ffn)?,
            up: buffer(c.ffn)?,
            scores: buffer(capacity)?,
            scratch: buffer(c.ffn.max(hidden).max(q_width))?,
            logits: buffer(vocab)?,
        })
    }

    pub fn reset(&mut self) {
        self.position = 0;
    }

    pub fn prefill(&mut self, token: usize) -> Result<(), Error> {
        self.forward(token, false)
    }

    pub fn step(&mut self, token: usize) -> Result<&[f32], Error> {
        self.forward(token, true)?;
        Ok(&self.logits)
    }

    fn forward(&mut self, token: usize, logits: bool) -> Result<(), Error> {
        let c = self.config;
        let position = self.position;
        if token >= c.vocab {
            return Err(Error::Token);
        }
        if position >= self.capacity {
            return Err(Error::Context);
        }
        self.embedding.row(token, &mut self.x)?;
        for x in &mut self.x {
            *x *= libm::sqrtf(c.hidden as f32);
        }
        if let Some(ple) = &mut self.per_layer {
            ple.token.row(token, &mut ple.input)?;
            ple.projection
                .matvec(&self.x, &mut ple.projected, &mut self.scratch)?;
            for (input, projected) in ple
                .input
                .chunks_exact_mut(256)
                .zip(ple.projected.chunks_exact_mut(256))
            {
                rms(
                    projected,
                    ple.norm,
                    c.epsilon * c.hidden as f32,
                    &mut self.scratch,
                )?;
                for (base, &proj) in input.iter_mut().zip(projected.iter()) {
                    *base += proj * core::f32::consts::FRAC_1_SQRT_2;
                }
            }
        }
        let stride = self.capacity * c.kv_width();
        // Shared tail layers do not contribute KV, so prefill can skip them.
        for (index, layer) in self.layers.iter().enumerate() {
            if !logits && layer.kv.is_none() {
                break;
            }
            let dim = layer.head_dim;
            let width = dim * c.kv_heads;
            let q_width = dim * c.heads;
            let current = position * width;
            let cache = layer.cache_index * stride;
            let keys = &mut self.keys[cache..cache + stride];
            let values = &mut self.values[cache..cache + stride];
            let frequency = if layer.local {
                &self.local_frequency
            } else {
                &self.frequency
            };
            let q = &mut self.q[..q_width];
            let attended = &mut self.attended[..q_width];

            self.normalized.copy_from_slice(&self.x);
            rms(
                &mut self.normalized,
                layer.input_norm,
                c.epsilon,
                &mut self.scratch,
            )?;
            if let Some(kv) = &layer.kv {
                let key = &mut keys[current..current + width];
                let value = &mut values[current..current + width];
                kv.k.matvec(&self.normalized, key, &mut self.scratch)?;
                kv.v.matvec(&self.normalized, value, &mut self.scratch)?;
                for head in key.chunks_exact_mut(dim) {
                    rms(head, kv.norm, c.epsilon, &mut self.scratch)?;
                    rotate(head, frequency, position);
                }
                if self.per_layer.is_some() {
                    for head in value.chunks_exact_mut(dim) {
                        let inv = rms_scale(head, c.epsilon);
                        for x in head {
                            *x *= inv;
                        }
                    }
                }
            }

            if !logits
                && self
                    .layers
                    .get(index + 1)
                    .is_none_or(|next| next.kv.is_none())
            {
                break;
            }
            layer.q.matvec(&self.normalized, q, &mut self.scratch)?;
            for head in q.chunks_exact_mut(dim) {
                rms(head, layer.q_norm, c.epsilon, &mut self.scratch)?;
                rotate(head, frequency, position);
            }

            let start = if layer.local {
                (position + 1).saturating_sub(self.window)
            } else {
                0
            };
            attended.fill(0.0);
            let geometry = Config { head_dim: dim, ..c };
            let scale = if self.per_layer.is_some() {
                1.0
            } else {
                1.0 / libm::sqrtf(dim as f32)
            };
            attention(
                geometry,
                q,
                &keys[start * width..],
                &values[start * width..],
                &mut self.scores[..=position - start],
                attended,
                scale,
            );
            layer
                .o
                .matvec(attended, &mut self.projected, &mut self.scratch)?;
            rms(
                &mut self.projected,
                layer.post_attention,
                c.epsilon,
                &mut self.scratch,
            )?;
            residual(&mut self.x, &self.projected);

            self.normalized.copy_from_slice(&self.x);
            rms(
                &mut self.normalized,
                layer.ffn_norm,
                c.epsilon,
                &mut self.scratch,
            )?;
            let gate = &mut self.gate[..layer.ffn];
            let up = &mut self.up[..layer.ffn];
            layer
                .gate
                .matvec(&self.normalized, gate, &mut self.scratch)?;
            layer.up.matvec(&self.normalized, up, &mut self.scratch)?;
            for (gate, &up) in gate.iter_mut().zip(up.iter()) {
                *gate = up * gelu(*gate);
            }
            layer
                .down
                .matvec(gate, &mut self.projected, &mut self.scratch)?;
            rms(
                &mut self.projected,
                layer.post_ffn,
                c.epsilon,
                &mut self.scratch,
            )?;
            residual(&mut self.x, &self.projected);
            if let (Some(ple), Some(extra)) = (&mut self.per_layer, &layer.extra) {
                extra
                    .gate
                    .matvec(&self.x, &mut ple.gate, &mut self.scratch)?;
                for (gate, &input) in ple.gate.iter_mut().zip(&ple.input[index * 256..][..256]) {
                    *gate = gelu(*gate) * input;
                }
                extra
                    .projection
                    .matvec(&ple.gate, &mut self.projected, &mut self.scratch)?;
                rms(
                    &mut self.projected,
                    extra.norm,
                    c.epsilon,
                    &mut self.scratch,
                )?;
                residual(&mut self.x, &self.projected);
                for x in &mut self.x {
                    *x *= extra.scale;
                }
            }
        }
        if logits {
            rms(&mut self.x, self.output_norm, c.epsilon, &mut self.scratch)?;
            self.output
                .matvec(&self.x, &mut self.logits, &mut self.scratch)?;
            if self.logits.iter().any(|x| !x.is_finite()) {
                return Err(Error::Numeric);
            }
            if let Some(ple) = &self.per_layer {
                for logit in &mut self.logits {
                    *logit = ple.softcap * libm::tanhf(*logit / ple.softcap);
                }
            }
        }
        self.position += 1;
        Ok(())
    }
}

fn rms(
    values: &mut [f32],
    tensor: Tensor<'_>,
    epsilon: f32,
    scratch: &mut [f32],
) -> Result<(), Error> {
    let weights = &mut scratch[..values.len()];
    tensor.row(0, weights)?;
    let scale = rms_scale(values, epsilon);
    for (value, &weight) in values.iter_mut().zip(weights.iter()) {
        *value = (*value * scale) * weight;
    }
    Ok(())
}

fn rotate(head: &mut [f32], frequency: &[f32], position: usize) {
    let (low, high) = head.split_at_mut(frequency.len());
    for ((x, y), &freq) in low.iter_mut().zip(high).zip(frequency) {
        let (sin, cos) = libm::sincosf(position as f32 * freq);
        (*x, *y) = (*x * cos - *y * sin, *x * sin + *y * cos);
    }
}

fn rms_scale(values: &[f32], epsilon: f32) -> f32 {
    let mean_square = values.iter().map(|&x| x * x).sum::<f32>() / values.len() as f32;
    1.0 / libm::sqrtf(mean_square + epsilon)
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::tanhf(0.7978846 * x * (1.0 + 0.044715 * x * x)))
}

//! Bounded access to the tensor subset of the upstream ZAPP5M01 container.
//! Tokenizer data is exposed separately to callers that accept text.

use crate::q8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Header,
    Geometry,
    Bounds,
    Tensor,
    Numeric,
    Allocation,
    Token,
    Context,
}

#[derive(Clone, Copy)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub epsilon: f32,
    pub theta: f32,
}

impl Config {
    pub(crate) fn kv_width(self) -> usize {
        self.kv_heads * self.head_dim
    }

    fn shape(self, index: usize) -> (usize, usize, bool) {
        let (h, f, k) = (self.hidden, self.ffn, self.kv_width());
        match index {
            0 | 2 => (self.vocab, h, false),
            1 => (1, h, true),
            _ => match (index - 3) % 9 {
                0 | 5 => (1, h, true),
                1 | 4 => (h, h, false),
                2 | 3 => (k, h, false),
                6 | 7 => (f, h, false),
                8 => (h, f, false),
                _ => unreachable!(),
            },
        }
    }
}

pub struct Model<'a> {
    bytes: &'a [u8],
    config: Config,
    directory: usize,
}

fn read<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N], Error> {
    bytes
        .get(offset..)
        .and_then(|suffix| suffix.first_chunk())
        .copied()
        .ok_or(Error::Bounds)
}

pub(crate) fn word(bytes: &[u8], offset: usize) -> Result<u32, Error> {
    Ok(u32::from_le_bytes(read(bytes, offset)?))
}

pub(crate) fn offset(bytes: &[u8], at: usize) -> Result<usize, Error> {
    usize::try_from(u64::from_le_bytes(read(bytes, at)?)).map_err(|_| Error::Bounds)
}

impl<'a> Model<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        if bytes.len() < 148 || &bytes[..8] != b"ZAPP5M01" {
            return Err(Error::Header);
        }

        let dim = |at| word(bytes, at).map(|value| value as usize);
        let config = Config {
            hidden: dim(8)?,
            layers: dim(12)?,
            ffn: dim(16)?,
            heads: dim(20)?,
            kv_heads: dim(24)?,
            head_dim: dim(28)?,
            vocab: dim(32)?,
            epsilon: f32::from_bits(word(bytes, 40)?),
            theta: f32::from_bits(word(bytes, 44)?),
        };
        let count = dim(36)?;
        if [
            config.layers,
            config.ffn,
            config.heads,
            config.kv_heads,
            config.head_dim,
            config.vocab,
        ]
        .contains(&0)
            || config.heads.checked_mul(config.head_dim) != Some(config.hidden)
            || !config.heads.is_multiple_of(config.kv_heads)
            || !config.head_dim.is_multiple_of(2)
            || config.layers.checked_mul(9).and_then(|n| n.checked_add(3)) != Some(count)
            || !config.epsilon.is_finite()
            || config.epsilon <= 0.0
            || !config.theta.is_finite()
            || config.theta <= 0.0
        {
            return Err(Error::Geometry);
        }

        let directory = offset(bytes, 80)?;
        let end = offset(bytes, 136)?;
        let dir_end = count
            .checked_mul(16)
            .and_then(|n| directory.checked_add(n))
            .ok_or(Error::Bounds)?;
        if directory < 148 || dir_end > end || end > bytes.len() {
            return Err(Error::Bounds);
        }
        let bytes = &bytes[..end];
        let mut previous_end = dir_end;
        // Check section ordering and ranges before accepting any tensor data.
        let sections = [
            (88, 1024),
            (96, config.vocab.checked_mul(4).ok_or(Error::Bounds)?),
            (104, config.vocab.checked_mul(2).ok_or(Error::Bounds)?),
            (112, offset(bytes, 120)?),
            (128, dim(76)?.checked_mul(16).ok_or(Error::Bounds)?),
        ];
        for (at, size) in sections {
            let start = offset(bytes, at)?;
            if start < previous_end {
                return Err(Error::Bounds);
            }
            previous_end = start
                .checked_add(size)
                .filter(|&limit| limit <= end)
                .ok_or(Error::Bounds)?;
        }

        for index in 0..count {
            let at = directory + 16 * index;
            let start = offset(bytes, at)?;
            let dtype = word(bytes, at + 8)?;
            let size = word(bytes, at + 12)? as usize;
            let (rows, cols, norm) = config.shape(index);
            let row_bytes = match dtype {
                0 => cols.checked_mul(4),
                3 if !norm && cols.is_multiple_of(32) => (cols / 32).checked_mul(34),
                _ => return Err(Error::Tensor),
            };
            if row_bytes.and_then(|n| rows.checked_mul(n)) != Some(size) {
                return Err(Error::Tensor);
            }
            if start < previous_end {
                return Err(Error::Bounds);
            }
            previous_end = start
                .checked_add(size)
                .filter(|&limit| limit <= end)
                .ok_or(Error::Bounds)?;
        }
        Ok(Self {
            bytes,
            config,
            directory,
        })
    }

    pub(crate) fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn tensor(&self, index: usize) -> Tensor<'a> {
        let at = self.directory + 16 * index;
        let start = offset(self.bytes, at).unwrap();
        let size = word(self.bytes, at + 12).unwrap() as usize;
        let (rows, _, _) = self.config.shape(index);
        Tensor {
            bytes: &self.bytes[start..start + size],
            row_bytes: size / rows,
            quantized: word(self.bytes, at + 8).unwrap() == 3,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Tensor<'a> {
    bytes: &'a [u8],
    row_bytes: usize,
    quantized: bool,
}

impl Tensor<'_> {
    fn row(&self, index: usize) -> &[u8] {
        let at = index * self.row_bytes;
        &self.bytes[at..at + self.row_bytes]
    }

    pub(crate) fn floats(&self) -> impl Iterator<Item = f32> + '_ {
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&raw| f32::from_le_bytes(raw))
    }

    pub(crate) fn embedding(&self, index: usize, out: &mut [f32]) -> Result<(), Error> {
        let row = self.row(index);
        if self.quantized {
            for (block, dst) in row.as_chunks::<34>().0.iter().zip(out.chunks_exact_mut(32)) {
                let scale = q8::decode_scale(u16::from_le_bytes([block[0], block[1]]))
                    .map_err(|_| Error::Numeric)?;
                for (value, &raw) in dst.iter_mut().zip(&block[2..]) {
                    *value = scale * f32::from(raw as i8);
                }
            }
        } else {
            for (dst, &raw) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(raw);
            }
        }
        Ok(())
    }

    pub(crate) fn matvec(&self, input: &[f32], out: &mut [f32]) -> Result<(), Error> {
        for (index, result) in out.iter_mut().enumerate() {
            let row = self.row(index);
            *result = if self.quantized {
                q8::dot(row, input).map_err(|_| Error::Numeric)?
            } else {
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .zip(input)
                    .map(|(&raw, &x)| f32::from_le_bytes(raw) * x)
                    .sum()
            };
        }
        Ok(())
    }
}

//! Read-only GGUF v3 tensor access for the supported Gemma weight types.

use alloc::{collections::BTreeMap, vec::Vec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Format,
    Bounds,
    Unsupported,
    Duplicate,
    Shape,
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let (head, tail) = self.0.split_at_checked(n).ok_or(Error::Bounds)?;
        self.0 = tail;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn size(&mut self) -> Result<usize, Error> {
        usize::try_from(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
            .map_err(|_| Error::Bounds)
    }

    fn string(&mut self) -> Result<&'a str, Error> {
        let len = self.size()?;
        core::str::from_utf8(self.bytes(len)?).map_err(|_| Error::Format)
    }

    fn value(&mut self, kind: u32) -> Result<(), Error> {
        match kind {
            8 => {
                self.string()?;
            }
            9 => {
                let element = self.u32()?;
                let count = self.size()?;
                if element == 8 {
                    if count > self.0.len() / 8 {
                        return Err(Error::Bounds);
                    }
                    for _ in 0..count {
                        self.string()?;
                    }
                } else {
                    let len = scalar_bytes(element)?
                        .checked_mul(count)
                        .ok_or(Error::Bounds)?;
                    self.bytes(len)?;
                }
            }
            _ => {
                self.bytes(scalar_bytes(kind)?)?;
            }
        }
        Ok(())
    }
}

fn scalar_bytes(kind: u32) -> Result<usize, Error> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(Error::Unsupported),
    }
}

fn header(bytes: &[u8]) -> Result<(Reader<'_>, usize, usize), Error> {
    let mut reader = Reader(bytes);
    if reader.bytes(4)? != b"GGUF" || reader.u32()? != 3 {
        return Err(Error::Format);
    }
    let tensors = reader.size()?;
    let metadata = reader.size()?;
    if tensors > 4096 || metadata > 4096 {
        return Err(Error::Unsupported);
    }
    Ok((reader, tensors, metadata))
}

/// Read the declared GGUF architecture without allocating a tensor directory.
/// A successful probe still requires full model validation before inference.
pub fn architecture(bytes: &[u8]) -> Result<&str, Error> {
    let (mut reader, _, metadata) = header(bytes)?;
    for _ in 0..metadata {
        let key = reader.string()?;
        let kind = reader.u32()?;
        if key == "general.architecture" {
            if kind != 8 {
                return Err(Error::Format);
            }
            return reader.string();
        }
        reader.value(kind)?;
    }
    Err(Error::Format)
}

pub struct Model<'a> {
    metadata: BTreeMap<&'a str, (u32, &'a [u8])>,
    tensors: BTreeMap<&'a str, Tensor<'a>>,
}

impl<'a> Model<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let (mut reader, tensors, metadata) = header(bytes)?;
        let mut model = Self {
            metadata: BTreeMap::new(),
            tensors: BTreeMap::new(),
        };
        for _ in 0..metadata {
            let key = reader.string()?;
            let kind = reader.u32()?;
            let start = reader.0;
            reader.value(kind)?;
            let raw = &start[..start.len() - reader.0.len()];
            if model.metadata.insert(key, (kind, raw)).is_some() {
                return Err(Error::Duplicate);
            }
        }
        let alignment = model.u32("general.alignment")?.unwrap_or(32) as usize;
        if !alignment.is_power_of_two() || alignment > 4096 {
            return Err(Error::Format);
        }

        let mut directory = Vec::new();
        directory
            .try_reserve_exact(tensors)
            .map_err(|_| Error::Bounds)?;
        for _ in 0..tensors {
            let name = reader.string()?;
            let rank = reader.u32()? as usize;
            if !(1..=4).contains(&rank) {
                return Err(Error::Shape);
            }
            let mut shape = [1; 4];
            for dimension in &mut shape[..rank] {
                *dimension = reader.size()?;
                if *dimension == 0 {
                    return Err(Error::Shape);
                }
            }
            let dtype = reader.u32()?;
            let offset = reader.size()?;
            if !offset.is_multiple_of(alignment) {
                return Err(Error::Format);
            }
            let (width, block) = layout(dtype)?;
            if !shape[0].is_multiple_of(width) {
                return Err(Error::Shape);
            }
            let row_bytes = (shape[0] / width).checked_mul(block).ok_or(Error::Bounds)?;
            let size = shape[1..]
                .iter()
                .try_fold(row_bytes, |n, &d| n.checked_mul(d).ok_or(Error::Bounds))?;
            directory.push((offset, size, name, rank, shape, dtype, row_bytes));
        }
        let header = bytes.len() - reader.0.len();
        let data = header
            .checked_next_multiple_of(alignment)
            .ok_or(Error::Bounds)?;
        let weights = bytes.get(data..).ok_or(Error::Bounds)?;
        directory.sort_unstable_by_key(|entry| entry.0);
        let mut end = 0;
        for (offset, size, name, rank, shape, dtype, row_bytes) in directory {
            if offset < end {
                return Err(Error::Bounds);
            }
            end = offset.checked_add(size).ok_or(Error::Bounds)?;
            let data = weights.get(offset..end).ok_or(Error::Bounds)?;
            if model
                .tensors
                .insert(
                    name,
                    Tensor {
                        data,
                        rank,
                        shape,
                        dtype,
                        row_bytes,
                    },
                )
                .is_some()
            {
                return Err(Error::Duplicate);
            }
        }
        Ok(model)
    }

    pub fn string(&self, key: &str) -> Result<Option<&'a str>, Error> {
        self.read(key, 8, |mut reader| reader.string())
    }

    pub fn u32(&self, key: &str) -> Result<Option<u32>, Error> {
        self.read(key, 4, |mut reader| reader.u32())
    }

    pub fn f32(&self, key: &str) -> Result<Option<f32>, Error> {
        self.read(key, 6, |mut reader| reader.u32().map(f32::from_bits))
    }

    #[cfg(any(not(target_os = "none"), model_gemma))]
    pub(crate) fn strings(
        &self,
        key: &str,
    ) -> Result<Option<impl ExactSizeIterator<Item = &'a str>>, Error> {
        self.read(key, 9, |mut reader| {
            if reader.u32()? != 8 {
                return Err(Error::Format);
            }
            let count = reader.size()?;
            // Parsing has already bounded and validated each string.
            Ok((0..count).map(move |_| reader.string().unwrap()))
        })
    }

    #[cfg(any(not(target_os = "none"), model_gemma))]
    pub(crate) fn array(&self, key: &str, element: u32) -> Result<Option<&'a [u8]>, Error> {
        self.read(key, 9, |mut reader| {
            if reader.u32()? != element {
                return Err(Error::Format);
            }
            reader.size()?;
            Ok(reader.0)
        })
    }

    fn read<T>(
        &self,
        key: &str,
        kind: u32,
        read: impl FnOnce(Reader<'a>) -> Result<T, Error>,
    ) -> Result<Option<T>, Error> {
        self.metadata
            .get(key)
            .map(|&(actual, raw)| {
                if actual != kind {
                    return Err(Error::Format);
                }
                read(Reader(raw))
            })
            .transpose()
    }

    pub fn tensor(&self, name: &str) -> Option<Tensor<'a>> {
        self.tensors.get(name).copied()
    }
}

fn layout(dtype: u32) -> Result<(usize, usize), Error> {
    match dtype {
        0 => Ok((1, 4)),
        1 | 30 => Ok((1, 2)),
        2 => Ok((32, 18)),
        6 => Ok((32, 22)),
        8 => Ok((32, 34)),
        12 => Ok((256, 144)),
        14 => Ok((256, 210)),
        _ => Err(Error::Unsupported),
    }
}

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    data: &'a [u8],
    rank: usize,
    shape: [usize; 4],
    dtype: u32,
    row_bytes: usize,
}

impl Tensor<'_> {
    pub fn shape(&self) -> &[usize] {
        &self.shape[..self.rank]
    }

    pub fn row(self, index: usize, output: &mut [f32]) -> Result<(), Error> {
        if self.rank > 2 || index >= self.shape[1] || output.len() != self.shape[0] {
            return Err(Error::Shape);
        }
        let (width, block) = layout(self.dtype)?;
        let start = index * self.row_bytes;
        for (encoded, decoded) in self.data[start..start + self.row_bytes]
            .chunks_exact(block)
            .zip(output.chunks_exact_mut(width))
        {
            decode(self.dtype, encoded, decoded);
        }
        Ok(())
    }

    #[cfg(any(not(target_os = "none"), model_gemma))]
    pub(crate) fn matvec(
        self,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), Error> {
        if self.rank != 2 || input.len() != self.shape[0] || output.len() != self.shape[1] {
            return Err(Error::Shape);
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", all(target_os = "none", model_gemma))
        ))]
        if let Some(dot) = crate::gemma_dot::packed_row(self.dtype, input.len()) {
            for (row, value) in self.data.chunks_exact(self.row_bytes).zip(output) {
                *value = dot(row, input);
            }
            return Ok(());
        }
        let scratch = scratch.get_mut(..input.len()).ok_or(Error::Shape)?;
        for (row, value) in output.iter_mut().enumerate() {
            self.row(row, scratch)?;
            *value = scratch.iter().zip(input).map(|(&w, &x)| w * x).sum();
        }
        Ok(())
    }
}

pub(crate) fn half(data: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([data[0], data[1]]);
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exp = u32::from((bits >> 10) & 31);
    let frac = u32::from(bits & 1023);
    match exp {
        0 if frac == 0 => f32::from_bits(sign),
        0 => f32::from_bits(sign | (103 << 23)) * frac as f32,
        31 => f32::from_bits(sign | (255 << 23) | (frac << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13)),
    }
}

fn decode(dtype: u32, b: &[u8], out: &mut [f32]) {
    match dtype {
        0 => out[0] = f32::from_le_bytes(b.try_into().unwrap()),
        1 => out[0] = half(b),
        30 => out[0] = f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16),
        2 | 6 => {
            let scale = half(b);
            let (start, high, center) = if dtype == 6 {
                (6, u32::from_le_bytes(b[2..6].try_into().unwrap()), 16)
            } else {
                (2, 0, 8)
            };
            for (i, x) in out.iter_mut().enumerate() {
                let nibble = (b[start + i % 16] >> (4 * (i / 16))) & 15;
                let value = i32::from(nibble) + (((high >> i) & 1) as i32 * 16);
                *x = (value - center) as f32 * scale;
            }
        }
        8 => {
            let scale = half(b);
            for (x, &q) in out.iter_mut().zip(&b[2..]) {
                *x = f32::from(q as i8) * scale;
            }
        }
        12 => {
            let d = half(b);
            let min = half(&b[2..]);
            let s = &b[4..16];
            for (i, group) in out.chunks_exact_mut(32).enumerate() {
                let (scale, offset) = q4_k_scale(s, i);
                let start = 16 + i / 2 * 32;
                for (x, &q) in group.iter_mut().zip(&b[start..start + 32]) {
                    *x = d * f32::from(scale) * f32::from((q >> (4 * (i % 2))) & 15)
                        - min * f32::from(offset);
                }
            }
        }
        14 => {
            let d = half(&b[208..]);
            for (i, group) in out.chunks_exact_mut(32).enumerate() {
                for (j, x) in group.iter_mut().enumerate() {
                    let scale = b[192 + i * 2 + j / 16] as i8;
                    *x = d * f32::from(scale) * f32::from(q6_k_value(b, i, j));
                }
            }
        }
        _ => unreachable!(),
    }
}

pub(crate) fn q4_k_scale(s: &[u8], i: usize) -> (u8, u8) {
    if i < 4 {
        (s[i] & 63, s[i + 4] & 63)
    } else {
        (
            (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4),
            (s[i + 4] >> 4) | ((s[i] >> 6) << 4),
        )
    }
}

pub(crate) fn q6_k_value(b: &[u8], i: usize, j: usize) -> i8 {
    let half = i / 4;
    let quarter = i % 4;
    let low = (b[half * 64 + (quarter % 2) * 32 + j] >> (4 * (quarter / 2))) & 15;
    let high = (b[128 + half * 32 + j] >> (quarter * 2)) & 3;
    (low | (high << 4)) as i8 - 32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u32(bytes: &mut Vec<u8>, n: u32) {
        bytes.extend(n.to_le_bytes());
    }

    fn push_u64(bytes: &mut Vec<u8>, n: u64) {
        bytes.extend(n.to_le_bytes());
    }

    fn string(bytes: &mut Vec<u8>, text: &str) {
        push_u64(bytes, text.len() as u64);
        bytes.extend(text.as_bytes());
    }

    fn fixture(offset: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 2);
        push_u64(&mut bytes, 1);
        string(&mut bytes, "general.architecture");
        push_u32(&mut bytes, 8);
        string(&mut bytes, "test");
        for (name, start) in [("first", 0), ("second", offset)] {
            string(&mut bytes, name);
            push_u32(&mut bytes, 2);
            push_u64(&mut bytes, 32);
            push_u64(&mut bytes, 1);
            push_u32(&mut bytes, 2);
            push_u64(&mut bytes, start);
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        for code in [0xf0, 0x88] {
            bytes.extend([0, 0x3c]);
            bytes.extend([code; 16]);
            bytes.extend([0; 14]);
        }
        bytes
    }

    #[test]
    fn parses_borrowed_q4_0_rows() {
        let bytes = fixture(32);
        let model = Model::parse(&bytes).unwrap();
        assert_eq!(model.string("general.architecture"), Ok(Some("test")));
        let first = model.tensor("first").unwrap();
        let mut row = [0.0; 32];
        first.row(0, &mut row).unwrap();
        assert_eq!(&row[..16], &[-8.0; 16]);
        assert_eq!(&row[16..], &[7.0; 16]);
        assert_eq!(first.row(1, &mut row), Err(Error::Shape));
    }

    #[test]
    fn rejects_overlapping_unaligned_and_truncated_tensors() {
        assert!(matches!(Model::parse(&fixture(0)), Err(Error::Bounds)));
        assert!(matches!(Model::parse(&fixture(19)), Err(Error::Format)));
        let mut bytes = fixture(32);
        bytes.truncate(bytes.len() - 15);
        assert!(matches!(Model::parse(&bytes), Err(Error::Bounds)));
    }
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_sse2_dots_agree_with_decoded_weights() {
        let mut state = 783_153_u32;
        for dtype in [2, 6, 8, 12, 14] {
            let (width, block) = layout(dtype).unwrap();
            for _ in 0..64 {
                let input: Vec<_> = (0..width)
                    .map(|i| ((i * 11 % 31) as f32 - 15.0) / 32.0)
                    .collect();
                let mut packed: Vec<_> = (0..block)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (state >> 24) as u8
                    })
                    .collect();
                if dtype == 14 {
                    packed[208..210].copy_from_slice(&[0, 0x24]);
                } else {
                    packed[..2].copy_from_slice(&[0, 0x24]);
                    if dtype == 12 {
                        packed[2..4].copy_from_slice(&[0, 0x20]);
                    }
                }
                let mut decoded = alloc::vec![0.0; width];
                decode(dtype, &packed, &mut decoded);
                let expected = decoded.iter().zip(&input).map(|(a, b)| a * b).sum::<f32>();
                let actual = crate::gemma_dot::packed_row(dtype, width).unwrap()(&packed, &input);
                assert!(
                    (expected - actual).abs() < 0.001,
                    "{dtype}: {expected} vs {actual}"
                );
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_rows_handle_multiple_blocks_and_scale_edges() {
        let scales = [0_u16, 0x8000, 1, 0x83ff, 0x0400, 0x3800, 0x9000, 0x7bff];
        let row: Vec<_> = scales
            .iter()
            .enumerate()
            .flat_map(|(i, scale)| {
                let mut bytes = [0; 18];
                bytes[..2].copy_from_slice(&scale.to_le_bytes());
                for (j, value) in bytes[2..].iter_mut().enumerate() {
                    *value = (37 * i + 117 * j) as u8;
                }
                bytes
            })
            .collect();
        let input: Vec<_> = (0..scales.len() * 32)
            .map(|i| ((i * 7 % 31) as f32 - 15.0) / 31.0)
            .collect();
        let mut decoded = alloc::vec![0.0; input.len()];
        for (packed, output) in row.chunks_exact(18).zip(decoded.chunks_exact_mut(32)) {
            decode(2, packed, output);
        }
        assert_row_matches(2, &row, &input, &decoded);
        for exceptional in [0x7c00_u16, 0x7e00, 0xfc00] {
            let mut packed = [0x99; 18];
            packed[..2].copy_from_slice(&exceptional.to_le_bytes());
            let dot = crate::gemma_dot::packed_row(2, 32).unwrap();
            assert!(!dot(&packed, &[1.0; 32]).is_finite());
        }

        let words = [
            0_u16, 0x8000, 0x0001, 0x807f, 0x3f80, 0xc000, 0x40c0, 0x3a21,
        ];
        let packed: Vec<_> = words.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        let decoded: Vec<_> = words
            .iter()
            .map(|&bits| f32::from_bits(u32::from(bits) << 16))
            .collect();
        assert_row_matches(30, &packed, &input[..words.len()], &decoded);
        assert!(crate::gemma_dot::packed_row(30, 3).is_none());
    }

    #[cfg(target_arch = "x86_64")]
    fn assert_row_matches(dtype: u32, packed: &[u8], input: &[f32], decoded: &[f32]) {
        let terms = decoded.iter().zip(input).map(|(&w, &x)| w * x);
        let expected: f32 = terms.clone().sum();
        let error_bound = terms.map(f32::abs).sum::<f32>() * 4.0e-6 + f32::MIN_POSITIVE;
        let dot = crate::gemma_dot::packed_row(dtype, input.len()).unwrap();
        let actual = dot(packed, input);
        assert!(actual.is_finite() && (actual - expected).abs() <= error_bound);
    }
}

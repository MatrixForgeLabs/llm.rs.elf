//! SSE2 dot products for packed Gemma matrices.

use crate::gguf::half;
#[cfg(any(test, target_os = "none"))]
use crate::q8;

core::arch::global_asm!(include_str!("gemma-dot-sse2.S"));

fn dot_group<const N: usize>(weights: &[i32; N], input: &[f32], scale: f32, offset: f32) -> f32 {
    unsafe extern "sysv64" {
        fn gemma_dot_i32(
            weights: *const i32,
            input: *const f32,
            count: usize,
            scale: u32,
            offset: u32,
        ) -> u32;
    }
    assert!(input.len() == N && N != 0 && N.is_multiple_of(4));
    // Every input covers N initialized values. The boot trampoline enables
    // SSE2 and passes float values across this ABI as their integer bits.
    let bits = unsafe {
        gemma_dot_i32(
            weights.as_ptr(),
            input.as_ptr(),
            N,
            scale.to_bits(),
            offset.to_bits(),
        )
    };
    f32::from_bits(bits)
}

type RowDot = fn(&[u8], &[f32]) -> f32;

pub(crate) fn packed_row(dtype: u32, width: usize) -> Option<RowDot> {
    match dtype {
        2 if width != 0 && width.is_multiple_of(32) => Some(q4_row),
        6 if width.is_multiple_of(32) => Some(q5_row),
        #[cfg(any(test, target_os = "none"))]
        8 if width.is_multiple_of(32) => Some(q8_row),
        12 if width.is_multiple_of(256) => Some(q4_k_row),
        14 if width.is_multiple_of(256) => Some(q6_k_row),
        30 if width != 0 && width.is_multiple_of(4) => Some(bf16_row),
        _ => None,
    }
}

fn q4_row(weight: &[u8], input: &[f32]) -> f32 {
    unsafe extern "sysv64" {
        fn gemma_dot_q4_row(weights: *const u8, input: *const f32, blocks: usize) -> u32;
    }
    let blocks = input.len() / 32;
    assert!(blocks != 0 && input.len() == blocks * 32 && weight.len() == blocks * 18);
    // The slices cover whole blocks. SSE2 is enabled by the x86-64 trampoline
    // on bare metal and is part of the x86-64 hosted ABI.
    f32::from_bits(unsafe { gemma_dot_q4_row(weight.as_ptr(), input.as_ptr(), blocks) })
}

fn bf16_row(weight: &[u8], input: &[f32]) -> f32 {
    unsafe extern "sysv64" {
        fn gemma_dot_bf16_row(weights: *const u8, input: *const f32, groups: usize) -> u32;
    }
    assert!(!input.is_empty() && input.len().is_multiple_of(4) && weight.len() / 2 == input.len());
    // The weight and input slices cover the same number of values.
    f32::from_bits(unsafe { gemma_dot_bf16_row(weight.as_ptr(), input.as_ptr(), input.len() / 4) })
}

fn q5_row(weight: &[u8], input: &[f32]) -> f32 {
    unsafe extern "sysv64" {
        fn gemma_dot_q5_block(weights: *const u8, input: *const f32, scale: u32) -> u32;
    }
    let mut sum = 0.0;
    for (block, activations) in weight.chunks_exact(22).zip(input.chunks_exact(32)) {
        let scale = half(block);
        // Each block contains a 2-byte scale, a 4-byte high-bit word and
        // 16 packed nibbles. The assembly reads exactly those 20 payload bytes.
        let bits = unsafe {
            gemma_dot_q5_block(block[2..].as_ptr(), activations.as_ptr(), scale.to_bits())
        };
        sum += f32::from_bits(bits);
    }
    sum
}

#[cfg(any(test, target_os = "none"))]
fn q8_row(weight: &[u8], input: &[f32]) -> f32 {
    q8::dot(weight, input).unwrap_or(f32::NAN)
}

fn q4_k_row(weight: &[u8], input: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (b, x) in weight.chunks_exact(144).zip(input.chunks_exact(256)) {
        let d = half(b);
        let min = half(&b[2..]);
        let scales = &b[4..16];
        for (i, group) in x.chunks_exact(32).enumerate() {
            let (scale, offset) = crate::gguf::q4_k_scale(scales, i);
            let start = 16 + i / 2 * 32;
            let q: [i32; 32] =
                core::array::from_fn(|j| i32::from((b[start + j] >> (4 * (i % 2))) & 15));
            sum += dot_group(&q, group, d * f32::from(scale), min * f32::from(offset));
        }
    }
    sum
}

fn q6_k_row(weight: &[u8], input: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (b, x) in weight.chunks_exact(210).zip(input.chunks_exact(256)) {
        let d = half(&b[208..]);
        for (i, group) in x.chunks_exact(16).enumerate() {
            let q: [i32; 16] = core::array::from_fn(|j| {
                i32::from(crate::gguf::q6_k_value(b, i / 2, i % 2 * 16 + j))
            });
            sum += dot_group(&q, group, d * f32::from(b[192 + i] as i8), 0.0);
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q5_sse2_preserves_the_previous_block_reduction() {
        let mut state = 74831_u32;
        let input: [f32; 32] = core::array::from_fn(|i| ((17 * i % 31) as f32 - 15.0) / 31.0);
        for bits in [0x0001_u16, 0x83ff, 0x2400, 0xb800, 0x7bff] {
            for _ in 0..64 {
                let mut block = [0; 22];
                block[..2].copy_from_slice(&bits.to_le_bytes());
                for byte in &mut block[2..] {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *byte = (state >> 24) as u8;
                }
                let high = u32::from_le_bytes(block[2..6].try_into().unwrap());
                let unpacked: [i32; 32] = core::array::from_fn(|i| {
                    let nibble = (block[6 + i % 16] >> (4 * (i / 16))) & 15;
                    i32::from(nibble) + (((high >> i) & 1) as i32 * 16) - 16
                });
                let previous = 0.0 + dot_group(&unpacked, &input, half(&block), 0.0);
                assert_eq!(q5_row(&block, &input).to_bits(), previous.to_bits());
            }
        }
    }
}

//! Scalar reference for Q8_0 weights multiplied by f32 activations.
//! The matched decode path will require a separate activation quantizer.

const WIDTH: usize = 32;
const BLOCK_BYTES: usize = WIDTH + 2;

#[derive(Debug, PartialEq, Eq)]
pub enum DotError {
    Shape,
    NonFiniteScale,
}

/// Accepts complete Q8_0 blocks of one little-endian binary16 scale
/// followed by 32 signed bytes. The activation slice must match exactly.
pub fn dot(weights: &[u8], activations: &[f32]) -> Result<f32, DotError> {
    let blocks = weights.chunks_exact(BLOCK_BYTES);
    if !blocks.remainder().is_empty() || blocks.len().checked_mul(WIDTH) != Some(activations.len())
    {
        return Err(DotError::Shape);
    }

    let mut sum = 0.0;
    for (block, input) in blocks.zip(activations.chunks_exact(WIDTH)) {
        let scale = decode_scale(u16::from_le_bytes([block[0], block[1]]))?;
        sum = dot_block(&block[2..], input, scale, sum);
    }
    Ok(sum)
}

#[cfg(any(not(all(target_os = "none", feature = "kernel")), test))]
fn dot_block_scalar(weights: &[u8], input: &[f32], scale: f32, mut sum: f32) -> f32 {
    for (&weight, &activation) in weights.iter().zip(input) {
        sum += (f32::from(weight as i8) * scale) * activation;
    }
    sum
}

#[cfg(not(all(target_os = "none", feature = "kernel")))]
use dot_block_scalar as dot_block;

#[cfg(all(target_os = "none", feature = "kernel"))]
use dot_block_sse2 as dot_block;

#[cfg(all(
    target_arch = "x86_64",
    any(test, all(target_os = "none", feature = "kernel"))
))]
core::arch::global_asm!(include_str!("q8-sse2.S"));

#[cfg(all(
    target_arch = "x86_64",
    any(test, all(target_os = "none", feature = "kernel"))
))]
fn dot_block_sse2(weights: &[u8], input: &[f32], scale: f32, sum: f32) -> f32 {
    unsafe extern "sysv64" {
        fn mfl_dot_block_sse2(
            weights: *const u8,
            input: *const f32,
            scale_bits: u32,
            sum_bits: u32,
        ) -> u32;
    }

    assert_eq!(weights.len(), WIDTH);
    assert_eq!(input.len(), WIDTH);
    // The slices contain exactly 32 elements each. x86-64 requires SSE2 and
    // the kernel entry enables it with round-to-nearest and gradual underflow.
    let bits = unsafe {
        mfl_dot_block_sse2(
            weights.as_ptr(),
            input.as_ptr(),
            scale.to_bits(),
            sum.to_bits(),
        )
    };
    f32::from_bits(bits)
}

pub(crate) fn decode_scale(bits: u16) -> Result<f32, DotError> {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let fraction = u32::from(bits & 0x03ff);
    // Binary16 subnormal fractions count units of 2^-24.
    match exponent {
        0 => Ok(f32::from_bits(sign | 0x3380_0000) * fraction as f32),
        31 => Err(DotError::NonFiniteScale),
        _ => Ok(f32::from_bits(
            sign | ((exponent + 112) << 23) | (fraction << 13),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sse2_matches_scalar_reduction_bit_for_bit() {
        let mut weights = [0; WIDTH];
        let mut input = [0.0; WIDTH];
        let mut state = 917_171_u32;
        for bits in (0_u16..=0xffff).step_by(5) {
            let Ok(scale) = decode_scale(bits) else {
                continue;
            };
            for (weight, activation) in weights.iter_mut().zip(&mut input) {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *weight = (state >> 24) as u8;
                *activation = f32::from_bits((state & 0x807f_ffff) | 0x3900_0000);
            }
            let expected = dot_block_scalar(&weights, &input, scale, -0.375);
            let actual = dot_block_sse2(&weights, &input, scale, -0.375);
            assert_eq!(actual.to_bits(), expected.to_bits(), "scale {bits:#06x}");
        }
    }

    #[test]
    fn applies_each_blocks_signed_weights_and_scale() {
        let mut weights = [0; 2 * BLOCK_BYTES];
        weights[..2].copy_from_slice(&[0, 0x38]); // 0.5
        weights[2] = 0x80;
        weights[3] = 0x7f;
        weights[BLOCK_BYTES..BLOCK_BYTES + 2].copy_from_slice(&[0, 0xc0]); // -2
        weights[BLOCK_BYTES + 2] = 3;
        let mut activations = [0.0; 2 * WIDTH];
        activations[0] = 2.0;
        activations[1] = 4.0;
        activations[WIDTH] = -0.5;
        assert_eq!(dot(&weights, &activations), Ok(129.0));
    }

    #[test]
    fn preserves_subnormal_scale() {
        let mut weights = [0; BLOCK_BYTES];
        weights[0] = 1;
        weights[2] = 1;
        assert_eq!(dot(&weights, &[1.0; WIDTH]), Ok(1.0 / 16_777_216.0));
    }

    #[test]
    fn rejects_partial_blocks_and_mismatched_activations() {
        assert_eq!(
            dot(&[0; BLOCK_BYTES - 1], &[0.0; WIDTH]),
            Err(DotError::Shape)
        );
        assert_eq!(
            dot(&[0; BLOCK_BYTES], &[0.0; WIDTH + 1]),
            Err(DotError::Shape)
        );
    }

    #[test]
    fn rejects_nonfinite_scale() {
        let mut weights = [0; BLOCK_BYTES];
        for scale in [[0, 0x7c], [1, 0x7c]] {
            weights[..2].copy_from_slice(&scale);
            assert_eq!(dot(&weights, &[0.0; WIDTH]), Err(DotError::NonFiniteScale));
        }
    }
}

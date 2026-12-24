mod benjamini_hochberg;
mod benjamini_yekutieli;
mod bonferroni;
mod hochberg;
mod holm;
#[cfg(feature = "std")]
mod holm_sidak;
mod hommel;
mod none;
mod qvalue;
#[cfg(feature = "std")]
mod sidak;
mod two_stage;

pub(crate) use benjamini_hochberg::benjamini_hochberg;
pub(crate) use benjamini_yekutieli::benjamini_yekutieli;
pub(crate) use bonferroni::{bonferroni, bonferroni_iter};
pub(crate) use hochberg::hochberg;
pub(crate) use holm::holm;
#[cfg(feature = "std")]
pub(crate) use holm_sidak::holm_sidak;
pub(crate) use hommel::hommel;
pub(crate) use none::{none, none_iter};
pub use qvalue::Pi0;
pub(crate) use qvalue::qvalue;
#[cfg(feature = "std")]
pub(crate) use sidak::{sidak, sidak_iter};
pub use two_stage::Alpha;
pub(crate) use two_stage::{two_stage_bh, two_stage_bky};

use alloc::vec::Vec;

use crate::{Error, Float};

fn apply_elementwise<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [T], usize, usize),
) -> Result<(), Error> {
    let non_nan_len = validate_slice(p)?;
    let n = resolve_n(explicit_n, non_nan_len)?;
    if n > 1 && non_nan_len > 0 {
        f(p, n, non_nan_len);
    }
    Ok(())
}

fn apply_iter<'a, T, I>(
    iter: I,
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [&mut T], usize),
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let mut slots = collect_iter(iter)?;
    let non_nan_len = slots.len();
    let n = resolve_n(explicit_n, non_nan_len)?;
    if n > 1 && non_nan_len > 0 {
        f(&mut slots, n);
    }
    Ok(())
}

fn apply_sorted_iter<'a, T, I>(
    iter: I,
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [&mut T], usize),
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let mut slots = collect_iter(iter)?;
    let n = resolve_n(explicit_n, slots.len())?;
    if !slots.is_empty() {
        sort_slots(&mut slots);
        f(&mut slots, n);
    }
    Ok(())
}

/// Outlined from `apply_sorted_iter` so `sort_unstable_by_key` is monomorphized
/// only per float type `T` (`f32`/`f64`) instead of per `(T, I, F)`.
fn sort_slots<T: Float>(slots: &mut [&mut T]) {
    // Validated inputs lie in [0.0, 1.0], so `abs().to_bits()` preserves
    // numeric order (normalizing -0.0 to +0.0); ties always produce
    // identical adjusted p-values, making unstable sort exact.
    slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
}

fn resolve_n(explicit_n: Option<usize>, non_nan_len: usize) -> Result<usize, Error> {
    match explicit_n {
        Some(n) if n < non_nan_len => Err(Error::InvalidCount {
            n,
            min_n: non_nan_len,
        }),
        Some(n) => Ok(n),
        None => Ok(non_nan_len),
    }
}

fn validate_slice<T: Float>(p: &[T]) -> Result<usize, Error> {
    // Fixed chunk size keeps the inner loop branchless (no early return) so
    // LLVM can auto-vectorize validation and non-NaN counting.
    const CHUNK: usize = 64;

    let mut non_nan_len = 0_usize;
    let chunks = p.chunks_exact(CHUNK);
    let remainder = chunks.remainder();

    for (chunk_idx, chunk) in chunks.enumerate() {
        let mut chunk_non_nan = 0_usize;
        let mut has_invalid = false;
        for &value in chunk {
            // Ordered comparisons return false for NaN, so `< 0.0` or `> 1.0`
            // flags exactly non-NaN out-of-range values (including ±inf).
            has_invalid |= value < T::ZERO;
            has_invalid |= value > T::ONE;
            chunk_non_nan += usize::from(!value.is_nan());
        }
        if has_invalid {
            // Cold path: rescan the failing chunk to report the first bad index.
            let base = chunk_idx * CHUNK;
            for (offset, &value) in chunk.iter().enumerate() {
                if value < T::ZERO || value > T::ONE {
                    return Err(Error::InvalidPValue {
                        index: base + offset,
                        value: value.into(),
                    });
                }
            }
            unreachable!();
        }
        non_nan_len += chunk_non_nan;
    }

    let base = p.len() - remainder.len();
    for (offset, &value) in remainder.iter().enumerate() {
        if (T::ZERO..=T::ONE).contains(&value) {
            non_nan_len += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index: base + offset,
                value: value.into(),
            });
        }
    }
    Ok(non_nan_len)
}

fn validate_iter<T: Float, I: Iterator<Item = T>>(iter: I) -> Result<usize, Error> {
    let mut non_nan_len = 0_usize;
    for (index, value) in iter.enumerate() {
        if (T::ZERO..=T::ONE).contains(&value) {
            non_nan_len += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
    }
    Ok(non_nan_len)
}

fn collect_iter<'a, T, I>(mut iter: I) -> Result<Vec<&'a mut T>, Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let mut slots: Vec<&'a mut T> = Vec::new();
    // A size hint can exceed Vec's limit even when validation stops at the first item.
    let _ = slots.try_reserve_exact(iter.size_hint().0);
    let cap = slots.capacity();
    let mut index = 0_usize;

    // Fast path: write directly into pre-allocated capacity without per-element
    // growth checks (handles slices, Vecs, arrays, and ExactSizeIterators).
    let mut len = 0_usize;
    let ptr = slots.as_mut_ptr();
    while len < cap {
        let Some(slot) = iter.next() else {
            // SAFETY: Elements `0..len` were initialized above and `len <= cap <= slots.capacity()`.
            unsafe { slots.set_len(len) };
            // Return immediately instead of breaking into the fallback loop so
            // non-fused iterators are never polled again after yielding `None`.
            return Ok(slots);
        };
        let value = *slot;
        if (T::ZERO..=T::ONE).contains(&value) {
            // SAFETY: `len < cap <= slots.capacity()`, so `ptr.add(len)` is
            // in-bounds and properly aligned for `&mut T`. `&mut T` has no drop
            // glue, so returning early on error or panic before `set_len`
            // cannot leak resources.
            unsafe { ptr.add(len).write(slot) };
            len += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
        index += 1;
    }
    // SAFETY: Elements `0..len` were initialized above and `len <= cap <= slots.capacity()`.
    unsafe { slots.set_len(len) };

    // Grow on demand if the hint was too small or the reservation failed.
    for slot in iter {
        let value = *slot;
        if (T::ZERO..=T::ONE).contains(&value) {
            slots.push(slot);
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
        index += 1;
    }
    Ok(slots)
}

// Branchless min/max/clamp helpers for inputs already guaranteed non-`NaN`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-instruction hot-loop scalar helper internal to algorithms"
)]
fn clamp_one(x: f64) -> f64 {
    if x < 1.0 { x } else { 1.0 }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-instruction hot-loop scalar helper internal to algorithms"
)]
fn min_non_nan(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-instruction hot-loop scalar helper internal to algorithms"
)]
fn max_non_nan(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// Evaluates `1 - (1 - p)^exp` via `-expm1(exp * ln1p(-p))` to avoid
/// catastrophic cancellation for small `p` (`p` in `[0.0, 1.0]`, `exp >= 1.0`).
#[cfg(feature = "std")]
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot-loop scalar helper internal to Sidak and Holm-Sidak"
)]
fn sidak_scale(p: f64, exp: f64) -> f64 {
    clamp_one(-((-p).ln_1p() * exp).exp_m1())
}

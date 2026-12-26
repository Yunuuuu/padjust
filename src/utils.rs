use alloc::vec::Vec;

use crate::{Error, Float};

#[inline]
pub(crate) fn apply_unsorted_slice<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [T], usize, usize),
) -> Result<(), Error> {
    let n_non_nan = validate_slice(p)?;
    let n = resolve_n(explicit_n, n_non_nan)?;
    if n_non_nan > 0 {
        f(p, n, n_non_nan);
    }
    Ok(())
}

#[inline]
pub(crate) fn apply_unsorted_iter<'a, T, I>(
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
        f(&mut slots, n);
    }
    Ok(())
}

#[inline]
pub(crate) fn apply_sorted_iter<'a, T, I>(
    iter: I,
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [&mut T], usize),
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    /// Outlined from `apply_sorted_iter` so `sort_unstable_by_key` is monomorphized
    /// only per float type `T` (`f32`/`f64`) instead of per `(T, I, F)`.
    fn sort<T: Float>(slots: &mut [&mut T]) {
        // Validated inputs lie in [0.0, 1.0], so `abs().to_bits()` preserves
        // numeric order (normalizing -0.0 to +0.0); ties always produce
        // identical adjusted p-values, making unstable sort exact.
        slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
    }

    apply_unsorted_iter(iter, explicit_n, |slots, n| {
        sort(slots);
        f(slots, n);
    })
}

#[inline]
pub(crate) fn resolve_n(explicit_n: Option<usize>, n_non_nan: usize) -> Result<usize, Error> {
    match explicit_n {
        Some(n) if n < n_non_nan => Err(Error::InvalidCount {
            n,
            min_n: n_non_nan,
        }),
        Some(n) => Ok(n),
        None => Ok(n_non_nan),
    }
}

pub(crate) fn validate_slice<T: Float>(p: &[T]) -> Result<usize, Error> {
    // Fixed chunk size keeps the inner loop branchless (no early return) so
    // LLVM can auto-vectorize validation and non-NaN counting.
    const CHUNK: usize = 64;

    let mut n_non_nan = 0_usize;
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
        n_non_nan += chunk_non_nan;
    }

    let base = p.len() - remainder.len();
    for (offset, &value) in remainder.iter().enumerate() {
        if (T::ZERO..=T::ONE).contains(&value) {
            n_non_nan += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index: base + offset,
                value: value.into(),
            });
        }
    }
    Ok(n_non_nan)
}

pub(crate) fn validate_iter<T: Float, I: Iterator<Item = T>>(iter: I) -> Result<usize, Error> {
    let mut n_non_nan = 0_usize;
    for (index, value) in iter.enumerate() {
        if (T::ZERO..=T::ONE).contains(&value) {
            n_non_nan += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
    }
    Ok(n_non_nan)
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

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn validate_slice_counts_non_nan_across_chunk_boundaries() {
        let mut buf = vec![0.25_f64; 140];
        buf[0] = f64::NAN;
        buf[63] = f64::NAN;
        buf[64] = -0.0;
        buf[139] = f64::NAN;

        assert_eq!(validate_slice(&buf), Ok(137));
    }

    #[test]
    fn validate_slice_reports_first_invalid_index_across_chunk_boundaries() {
        for bad_idx in [0_usize, 63, 64, 65, 130] {
            let mut buf = vec![0.01_f64; 140];
            buf[10] = f64::NAN;
            buf[bad_idx] = 1.5;

            assert_eq!(
                validate_slice(&buf),
                Err(Error::InvalidPValue {
                    index: bad_idx,
                    value: 1.5,
                })
            );
        }
    }

    #[test]
    fn resolve_n_defaults_to_non_nan_count_and_rejects_smaller_n() {
        assert_eq!(resolve_n(None, 4), Ok(4));
        assert_eq!(resolve_n(Some(4), 4), Ok(4));
        assert_eq!(resolve_n(Some(10), 4), Ok(10));
        assert_eq!(resolve_n(Some(0), 0), Ok(0));
        assert_eq!(
            resolve_n(Some(2), 3),
            Err(Error::InvalidCount { n: 2, min_n: 3 })
        );
    }

    #[test]
    fn collect_iter_handles_oversized_size_hint_without_panicking() {
        let mut bad = 2.0_f64;
        let tail = (1..usize::MAX).map(|_| unreachable!("stop at the invalid value"));
        let iter = core::iter::once(&mut bad).chain(tail);
        assert_eq!(iter.size_hint().0, usize::MAX);

        assert_eq!(
            collect_iter(iter),
            Err(Error::InvalidPValue {
                index: 0,
                value: 2.0,
            })
        );
    }

    #[test]
    fn collect_iter_stops_at_first_none_for_non_fused_iterators() {
        struct NonFused<'a> {
            step: usize,
            rest: &'a mut [f64],
        }

        impl<'a> Iterator for NonFused<'a> {
            type Item = &'a mut f64;

            fn next(&mut self) -> Option<Self::Item> {
                let step = self.step;
                self.step += 1;
                if step == 2 {
                    return None;
                }
                let slice = core::mem::take(&mut self.rest);
                let (head, tail) = slice.split_first_mut()?;
                self.rest = tail;
                Some(head)
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                (self.rest.len(), None)
            }
        }

        let mut data = [f64::NAN, 0.01, 0.1];
        let slots = collect_iter(NonFused {
            step: 0,
            rest: &mut data,
        })
        .expect("valid prefix before None");

        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].to_bits(), 0.01_f64.to_bits());
        assert_eq!(data[2].to_bits(), 0.1_f64.to_bits());
    }

    #[test]
    fn collect_iter_grows_when_size_hint_is_zero() {
        let mut items = [
            (true, 0.01_f64),
            (false, 2.5),
            (true, f64::NAN),
            (true, 0.04),
        ];
        let filtered = items.iter_mut().filter(|(keep, _)| *keep).map(|(_, p)| p);
        assert_eq!(filtered.size_hint().0, 0);

        let slots = collect_iter(filtered).expect("valid filtered items");
        let collected: Vec<f64> = slots.iter().map(|s| **s).collect();
        assert_eq!(collected, [0.01, 0.04]);
    }

    #[test]
    fn apply_sorted_iter_orders_ascending_and_normalizes_negative_zero() {
        let mut values = [0.2_f64, -0.0, 0.0, 0.01, 1.0];
        let mut ordered = Vec::new();
        apply_sorted_iter(values.iter_mut(), None, |slots, _| {
            ordered = slots.iter().map(|s| **s).collect();
        })
        .expect("valid p-values");

        assert_eq!(ordered[0].abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(ordered[1].abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            ordered[2..].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0.01_f64, 0.2, 1.0].map(f64::to_bits)
        );
    }
}

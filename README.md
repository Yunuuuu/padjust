# padjust

Multiple-testing p-value adjustment in Rust with exact parity to R's `stats::p.adjust`.

- **`#![no_std]` + `alloc` compatible** (minimal dependency: `thiserror` with `default-features = false`).
- **Minimal in-place iterator API**: just `adjust` and `adjust_with_n`, accepting any `IntoIterator<Item = &mut f64>` (`&mut [f64]`, `&mut Vec<f64>`, mapped struct fields, etc.).
- **Forbids `unsafe`** (`unsafe_code = "forbid"`).
- **Domain validation**: rejects out-of-range non-`NaN` p-values (`< 0.0`, `> 1.0`, `±inf`) and invalid `n < non_nan_len` with `Error` without modifying the input slice.
- **R parity**: matches R's `stats::p.adjust` across all seven canonical methods, `NaN` preservation, explicit `n >= non_nan_len`, and subnormals.
- **Fast Hommel**: implements the exact $O(n \log n)$ Meijer–Krebs–Goeman (2019) algorithm (matching R's $O(n^2)$ Hommel while scaling to millions of p-values).

## Methods

| Variant | Aliases | R Name | Controls | Complexity |
|---|---|---|---|---|
| `Method::Bonferroni` | — | `"bonferroni"` | FWER | $O(n)$ |
| `Method::Holm` | — | `"holm"` | FWER | $O(n \log n)$ |
| `Method::Hochberg` | — | `"hochberg"` | FWER | $O(n \log n)$ |
| `Method::Hommel` | — | `"hommel"` | FWER | $O(n \log n)$ |
| `Method::BenjaminiHochberg` | `Method::BH`, `Method::FDR` | `"BH"` (`"fdr"`) | FDR | $O(n \log n)$ |
| `Method::BenjaminiYekutieli` | `Method::BY` | `"BY"` | FDR | $O(n \log n)$ |
| `Method::None` | — | `"none"` | — | $O(1)$ |

## Usage

```rust
use padjust::{Method, adjust, adjust_with_n};

// Adjust in place with `n` defaulting to the number of non-NaN values
let mut p = [0.001, 0.01, 0.04, 0.2];
adjust(&mut p, Method::BH).unwrap(); // or: Method::BH.adjust(&mut p)

// Adjust struct fields directly in place via an iterator
struct PValue { p: f64 }
let mut values = [PValue { p: 0.01 }, PValue { p: 0.04 }];
adjust(values.iter_mut().map(|v| &mut v.p), Method::BH).unwrap();

// Explicit total number of comparisons `n` (>= count of non-NaN values)
let mut subset = [0.01, 0.05];
adjust_with_n(&mut subset, Method::Bonferroni, 10).unwrap(); // or: Method::Bonferroni.adjust_with_n(&mut subset, 10)
assert_eq!(subset, [0.1, 0.5]);

// Parse from R or full method names (case-insensitive)
let method: Method = "fdr".parse().unwrap();
assert_eq!(method, Method::BenjaminiHochberg);
assert_eq!(method.to_string(), "BH");
```

## Validation & R Parity Details

- **Range validation**: every non-`NaN` entry must lie in `[0.0, 1.0]`. Values `< 0.0`, `> 1.0`, or `±inf` return `Err(Error::InvalidPValue { index, value })` without mutating the slice (including for `n <= 1` and `Method::None`).
- **`NaN` handling**: `NaN` entries remain in their original indices and are excluded from adjustment. When `n` is omitted, it defaults to the number of non-`NaN` entries (matching R's lazy `n = length(p)` after filtering `!is.na(p)`).
- **Invalid `n`**: `adjust_with_n` returns `Err(Error::InvalidCount { n, min_n })` if `n < non_nan_len`, leaving the input slice unmodified.

## `no_std`

`padjust` is `#![no_std]` with `alloc` out of the box (requires Rust 1.85+ / Edition 2024):

```toml
[dependencies]
padjust = { version = "0.1", default-features = false }
```

## License

Dual-licensed under either of [Apache License, Version 2.0](http://www.apache.org/licenses/LICENSE-2.0) or [MIT license](http://opensource.org/licenses/MIT), at your option.

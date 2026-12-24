# padjust

Multiple-testing p-value adjustment in Rust.

- **`no_std` compatible**.
- **Minimal in-place iterator API**: just `adjust` and `adjust_with_n`, accepting any `IntoIterator<Item = &mut T>` for `f32` and `f64` (`&mut [f64]`, `&mut [f32]`, `&mut Vec<f64>`, mapped struct fields, etc.).
- **R parity**: methods shared with R's `stats::p.adjust` match its results and `NaN` handling.

## Methods

| Variant                      | Aliases                     | R Name           | Controls | Complexity    |
| ---------------------------- | --------------------------- | ---------------- | -------- | ------------- |
| `Method::Bonferroni`         | —                           | `"bonferroni"`   | FWER     | $O(n)$        |
| `Method::Holm`               | —                           | `"holm"`         | FWER     | $O(n \log n)$ |
| `Method::Hochberg`           | —                           | `"hochberg"`     | FWER     | $O(n \log n)$ |
| `Method::Hommel`             | —                           | `"hommel"`       | FWER     | $O(n \log n)$ |
| `Method::BenjaminiHochberg`  | `Method::BH`, `Method::FDR` | `"BH"` (`"fdr"`) | FDR      | $O(n \log n)$ |
| `Method::BenjaminiYekutieli` | `Method::BY`                | `"BY"`           | FDR      | $O(n \log n)$ |
| `Method::None`               | —                           | `"none"`         | —        | $O(n)$        |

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

## R Parity

- **`NaN` handling**: `NaN` entries remain in their original positions and are excluded from adjustment. When `n` is omitted, it defaults to the number of non-`NaN` entries (matching R's `n = length(p)` after filtering `!is.na(p)`).
- **Verified against R**: methods available in R's `stats::p.adjust` are cross-checked via `tests/r.rs` (`cargo test --test r -- --ignored`).

## `no_std`

`padjust` is `#![no_std]` (requires `alloc`, Rust 1.85+ / Edition 2024):

```toml
[dependencies]
padjust = { version = "0.1", default-features = false }
```

## License

Dual-licensed under either of [Apache License, Version 2.0](http://www.apache.org/licenses/LICENSE-2.0) or [MIT license](http://opensource.org/licenses/MIT), at your option.

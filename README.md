# padjust

Multiple-testing p-value adjustment in Rust.

- **`no_std` compatible**.
- **In-place API**: `Method::adjust` / `Method::adjust_with_n` operate on contiguous `&mut [T]` slices (`f32` or `f64`, zero allocation for non-ranking methods); `Method::adjust_iter` / `Method::adjust_iter_with_n` accept any `IntoIterator<Item = &mut T>`.
- **Precision**: All corrections use `f64` arithmetic. For `f32` inputs, results are rounded to `f32` only on write-back.
- **R parity**: methods shared with R's `stats::p.adjust` match its results and `NaN` handling.

## Methods

| Variant                      | Aliases                     | Name             | Controls | Complexity    | Feature         |
| ---------------------------- | --------------------------- | ---------------- | -------- | ------------- | --------------- |
| `Method::Bonferroni`         | —                           | `"bonferroni"`   | FWER     | $O(n)$        | `no_std`        |
| `Method::Sidak`              | —                           | `"sidak"`        | FWER     | $O(n)$        | `std` (default) |
| `Method::Holm`               | —                           | `"holm"`         | FWER     | $O(n \log n)$ | `no_std`        |
| `Method::HolmSidak`          | —                           | `"holm-sidak"`   | FWER     | $O(n \log n)$ | `std` (default) |
| `Method::Hochberg`           | —                           | `"hochberg"`     | FWER     | $O(n \log n)$ | `no_std`        |
| `Method::Hommel`             | —                           | `"hommel"`       | FWER     | $O(n \log n)$ | `no_std`        |
| `Method::BenjaminiHochberg`  | `Method::BH`, `Method::FDR` | `"BH"` (`"fdr"`) | FDR      | $O(n \log n)$ | `no_std`        |
| `Method::BenjaminiYekutieli` | `Method::BY`                | `"BY"`           | FDR      | $O(n \log n)$ | `no_std`        |
| `Method::QValue(Pi0)`        | —                           | `"qvalue"`       | FDR      | $O(n \log n)$ | `no_std`        |
| `Method::TwoStageBH(Alpha)`  | —                           | `"tsbh"`         | FDR      | $O(n \log n)$ | `no_std`        |
| `Method::TwoStageBKY(Alpha)` | —                           | `"tsbky"`        | FDR      | $O(n \log n)$ | `no_std`        |
| `Method::None`               | —                           | `"none"`         | —        | $O(n)$        | `no_std`        |

`Method::QValue` uses `Method::BH` when the estimated `pi0` is nonpositive.
`Pi0::smoother()` also uses BH if no p-value reaches the last grid point, `0.95`.
When `n` exceeds the non-NaN count, the extra comparisons count as p-values of `1.0` for this estimate.

## Usage

```rust
use padjust::Method;

// Adjust in place with `n` defaulting to the number of non-NaN values
let mut p = [0.001_f64, 0.01, 0.04, 0.2];
Method::BH.adjust(&mut p).unwrap();

// Also works with `f32`
let mut p32 = [0.01_f32, 0.04];
Method::BH.adjust(&mut p32).unwrap();

// Explicit total number of comparisons `n` (>= count of non-NaN values)
let mut subset = [0.01_f64, 0.05];
Method::Bonferroni.adjust_with_n(&mut subset, 10).unwrap();
assert_eq!(subset, [0.1, 0.5]);

// Arbitrary iterators yielding `&mut T`
let mut strided = [0.01_f64, 0.99, 0.04, 0.99];
Method::Bonferroni.adjust_iter(strided.iter_mut().step_by(2)).unwrap();

// Parse from R or full method names (case-insensitive)
let method: Method = "fdr".parse().unwrap();
assert_eq!(method, Method::BenjaminiHochberg);
assert_eq!(method.to_string(), "BH");
```

## R Parity

- **`NaN` handling**: `NaN` entries remain in their original positions and are excluded from adjustment. When `n` is omitted, it defaults to the number of non-`NaN` entries (matching R's `n = length(p)` after filtering `!is.na(p)`).
- **Verified against R**: methods available in R's `stats::p.adjust` are cross-checked via `tests/r.rs` (`cargo test --test r -- --ignored`).

## `no_std`

`padjust` is `#![no_std]` (requires `alloc`, Rust 1.85+ / Edition 2024). Disable default features to omit `std` (`Method::Sidak` and `Method::HolmSidak` require `std`):

```toml
[dependencies]
padjust = { version = "0.1", default-features = false }
```

## License

Dual-licensed under either of [Apache License, Version 2.0](http://www.apache.org/licenses/LICENSE-2.0) or [MIT license](http://opensource.org/licenses/MIT), at your option.

//! Integration tests verifying `padjust`'s public API against R's
//! `stats::p.adjust`.

use std::process::Command;

use padjust::{Method, adjust, adjust_with_n};

fn adjusted(p: &[f64], method: Method) -> Vec<f64> {
    let mut out = p.to_vec();
    adjust(&mut out, method).expect("valid p-values");
    out
}

fn adjusted_with_n(p: &[f64], method: Method, n: usize) -> Vec<f64> {
    let mut out = p.to_vec();
    adjust_with_n(&mut out, method, n).expect("valid p-values and n");
    out
}

fn assert_approx_eq(got: &[f64], want: &[f64], tol: f64, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{ctx}[{idx}]: expected NaN, got {g}");
        } else {
            assert!(
                (g - w).abs() <= tol,
                "{ctx}[{idx}]: got {g:?}, want {w:?} (diff {})",
                (g - w).abs()
            );
        }
    }
}

#[test]
fn unsorted_five_matches_r_all_methods() {
    let p = [0.04, 0.001, 0.2, 0.01, 0.05];

    let cases: &[(Method, [f64; 5])] = &[
        (Method::Bonferroni, [0.2, 0.005, 1.0, 0.05, 0.25]),
        (Method::Holm, [0.12, 0.005, 0.2, 0.04, 0.12]),
        (Method::Hochberg, [0.1, 0.005, 0.2, 0.04, 0.1]),
        (Method::Hommel, [0.08, 0.005, 0.2, 0.04, 0.1]),
        (Method::BH, [0.0625, 0.005, 0.2, 0.025, 0.0625]),
        (Method::FDR, [0.0625, 0.005, 0.2, 0.025, 0.0625]),
        (
            Method::BY,
            [
                0.142_708_333_333_333_33,
                0.011_416_666_666_666_667,
                0.456_666_666_666_666_67,
                0.057_083_333_333_333_33,
                0.142_708_333_333_333_33,
            ],
        ),
        (Method::None, p),
    ];

    for &(method, expected) in cases {
        let mut buf = p;
        adjust(&mut buf, method).expect("valid p-values");
        assert_approx_eq(&buf, &expected, 1e-15, method.as_str());

        let mut via_method = p;
        method.adjust(&mut via_method).expect("valid p-values");
        assert_approx_eq(&via_method, &expected, 1e-15, method.as_str());
    }
}

#[test]
fn explicit_n_greater_than_len_matches_r() {
    let p = [0.04, 0.001, 0.2, 0.01, 0.05];
    let n = 8;

    let cases: &[(Method, [f64; 5])] = &[
        (Method::Bonferroni, [0.32, 0.008, 1.0, 0.08, 0.4]),
        (Method::Holm, [0.24, 0.008, 0.8, 0.07, 0.25]),
        (Method::Hochberg, [0.24, 0.008, 0.8, 0.07, 0.25]),
        (Method::Hommel, [0.2, 0.008, 0.8, 0.07, 0.25]),
        (Method::BH, [0.1, 0.008, 0.32, 0.04, 0.1]),
        (
            Method::BY,
            [
                0.271_785_714_285_714_3,
                0.021_742_857_142_857_144,
                0.869_714_285_714_285_8,
                0.108_714_285_714_285_72,
                0.271_785_714_285_714_3,
            ],
        ),
        (Method::None, p),
    ];

    for &(method, expected) in cases {
        let mut buf = p;
        adjust_with_n(&mut buf, method, n).expect("n >= p.len()");
        assert_approx_eq(&buf, &expected, 1e-15, method.as_str());

        let mut via_method = p;
        method
            .adjust_with_n(&mut via_method, n)
            .expect("n >= p.len()");
        assert_approx_eq(&via_method, &expected, 1e-15, method.as_str());
    }
}

#[test]
fn nan_preservation_and_default_n_matches_r() {
    let p = [0.04, f64::NAN, 0.001, 0.2, f64::NAN, 0.01];

    let default_cases: &[(Method, [f64; 6])] = &[
        (
            Method::Bonferroni,
            [0.16, f64::NAN, 0.004, 0.8, f64::NAN, 0.04],
        ),
        (Method::Holm, [0.08, f64::NAN, 0.004, 0.2, f64::NAN, 0.03]),
        (
            Method::Hochberg,
            [0.08, f64::NAN, 0.004, 0.2, f64::NAN, 0.03],
        ),
        (Method::Hommel, [0.08, f64::NAN, 0.004, 0.2, f64::NAN, 0.03]),
        (
            Method::BH,
            [
                0.053_333_333_333_333_33,
                f64::NAN,
                0.004,
                0.2,
                f64::NAN,
                0.02,
            ],
        ),
        (
            Method::BY,
            [
                0.111_111_111_111_111_13,
                f64::NAN,
                0.008_333_333_333_333_335,
                0.416_666_666_666_666_74,
                f64::NAN,
                0.041_666_666_666_666_67,
            ],
        ),
        (Method::None, p),
    ];

    for &(method, expected) in default_cases {
        let got = adjusted(&p, method);
        assert_approx_eq(&got, &expected, 1e-15, method.as_str());
    }

    let n6_cases: &[(Method, [f64; 6])] = &[
        (
            Method::Bonferroni,
            [0.24, f64::NAN, 0.006, 1.0, f64::NAN, 0.06],
        ),
        (Method::Holm, [0.16, f64::NAN, 0.006, 0.6, f64::NAN, 0.05]),
        (
            Method::Hochberg,
            [0.16, f64::NAN, 0.006, 0.6, f64::NAN, 0.05],
        ),
        (Method::Hommel, [0.16, f64::NAN, 0.006, 0.6, f64::NAN, 0.05]),
        (Method::BH, [0.08, f64::NAN, 0.006, 0.3, f64::NAN, 0.03]),
        (
            Method::BY,
            [0.196, f64::NAN, 0.014_7, 0.735, f64::NAN, 0.073_5],
        ),
        (Method::None, p),
    ];

    for &(method, expected) in n6_cases {
        let got = adjusted_with_n(&p, method, 6);
        assert_approx_eq(&got, &expected, 1e-15, method.as_str());
    }

    // Explicit n == non_nan_len (< slice len) must succeed.
    let mut buf = p;
    assert!(adjust_with_n(&mut buf, Method::BH, 4).is_ok());
}

#[test]
fn convex_curve_matches_r() {
    let convex = [
        0.000_976_562_5,
        0.007_812_5,
        0.026_367_187_5,
        0.062_5,
        0.122_070_312_5,
        0.210_937_5,
        0.334_960_937_5,
        0.5,
    ];
    let convex_cases: &[(Method, [f64; 8])] = &[
        (
            Method::Bonferroni,
            [
                0.007_812_5,
                0.062_5,
                0.210_937_5,
                0.5,
                0.976_562_5,
                1.0,
                1.0,
                1.0,
            ],
        ),
        (
            Method::Holm,
            [
                0.007_812_5,
                0.054_687_5,
                0.158_203_125,
                0.312_5,
                0.488_281_25,
                0.632_812_5,
                0.669_921_875,
                0.669_921_875,
            ],
        ),
        (
            Method::Hochberg,
            [
                0.007_812_5,
                0.054_687_5,
                0.158_203_125,
                0.312_5,
                0.488_281_25,
                0.5,
                0.5,
                0.5,
            ],
        ),
        (
            Method::Hommel,
            [
                0.007_812_5,
                0.054_687_5,
                0.158_203_125,
                0.305_175_781_25,
                0.421_875,
                0.5,
                0.5,
                0.5,
            ],
        ),
        (
            Method::BH,
            [
                0.007_812_5,
                0.031_25,
                0.070_312_5,
                0.125,
                0.195_312_5,
                0.281_25,
                0.382_812_5,
                0.5,
            ],
        ),
        (
            Method::BY,
            [
                0.021_233_258_928_571_43,
                0.084_933_035_714_285_72,
                0.191_099_330_357_142_85,
                0.339_732_142_857_142_87,
                0.530_831_473_214_285_7,
                0.764_397_321_428_571_4,
                1.0,
                1.0,
            ],
        ),
    ];
    for &(method, expected) in convex_cases {
        let got = adjusted(&convex, method);
        assert_approx_eq(&got, &expected, 1e-15, method.as_str());
    }
}

#[test]
fn concave_curve_matches_r() {
    let concave: Vec<f64> = (1..=8).map(|k| (f64::from(k) / 8.0).sqrt() * 0.5).collect();
    assert_approx_eq(
        &adjusted(&concave, Method::Hommel),
        &[0.5; 8],
        1e-15,
        "concave hommel",
    );
    assert_approx_eq(
        &adjusted(&concave, Method::Holm),
        &[1.0; 8],
        1e-15,
        "concave holm",
    );
}

#[test]
fn ties_and_small_lp_match_r() {
    let ties = [0.0, 0.0, 0.02, 0.02, 0.02, 0.5, 1.0, 1.0];
    let ties_cases: &[(Method, [f64; 8])] = &[
        (Method::Bonferroni, [0.0, 0.0, 0.2, 0.2, 0.2, 1.0, 1.0, 1.0]),
        (Method::Holm, [0.0, 0.0, 0.16, 0.16, 0.16, 1.0, 1.0, 1.0]),
        (
            Method::Hochberg,
            [0.0, 0.0, 0.12, 0.12, 0.12, 1.0, 1.0, 1.0],
        ),
        (Method::Hommel, [0.0, 0.0, 0.12, 0.12, 0.12, 1.0, 1.0, 1.0]),
        (
            Method::BH,
            [
                0.0,
                0.0,
                0.04,
                0.04,
                0.04,
                0.833_333_333_333_333_4,
                1.0,
                1.0,
            ],
        ),
        (
            Method::BY,
            [
                0.0,
                0.0,
                0.117_158_730_158_730_16,
                0.117_158_730_158_730_16,
                0.117_158_730_158_730_16,
                1.0,
                1.0,
                1.0,
            ],
        ),
    ];
    for &(method, expected) in ties_cases {
        let got = adjusted_with_n(&ties, method, 10);
        assert_approx_eq(&got, &expected, 1e-15, method.as_str());
    }

    // lp = 1, n = 5
    for &(method, want) in &[
        (Method::Bonferroni, 0.75),
        (Method::Holm, 0.75),
        (Method::Hochberg, 0.75),
        (Method::Hommel, 0.75),
        (Method::BH, 0.75),
        (Method::BY, 1.0),
        (Method::None, 0.15),
    ] {
        let got = adjusted_with_n(&[0.15], method, 5);
        assert_approx_eq(&got, &[want], 1e-15, method.as_str());
    }
}

#[test]
fn hommel_subnormals_and_by_harmonic_match_r_bit_exact() {
    let sub_hard = [
        f64::from_bits(1),
        f64::from_bits(1),
        f64::from_bits(2),
        f64::from_bits(3),
    ];
    let want_hard = [
        f64::from_bits(3),
        f64::from_bits(3),
        f64::from_bits(3),
        f64::from_bits(3),
    ];
    for (i, (&g, &w)) in adjusted(&sub_hard, Method::Hommel)
        .iter()
        .zip(want_hard.iter())
        .enumerate()
    {
        assert_eq!(g.to_bits(), w.to_bits(), "subnormal_hard[{i}]");
    }

    let sub_mix = [
        f64::from_bits(1),
        f64::from_bits(2),
        f64::from_bits(3),
        f64::from_bits(4),
        f64::from_bits(6),
    ];
    let want_mix = [
        f64::from_bits(8),
        f64::from_bits(12),
        f64::from_bits(15),
        f64::from_bits(16),
        f64::from_bits(24),
    ];
    for (i, (&g, &w)) in adjusted_with_n(&sub_mix, Method::Hommel, 8)
        .iter()
        .zip(want_mix.iter())
        .enumerate()
    {
        assert_eq!(g.to_bits(), w.to_bits(), "subnormal_mix[{i}]");
    }

    let got_by = adjusted_with_n(&[1e-5, 1e-4, 1e-3], Method::BY, 1000);
    let want_by: [f64; 3] = [0.074_854_708_605_503_46, 0.374_273_543_027_517_25, 1.0];
    for (i, (&g, &w)) in got_by.iter().zip(want_by.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "by_n1000[{i}]");
    }
}

fn parse_r_float(s: &str) -> f64 {
    match s.trim() {
        "NA" | "NaN" => f64::NAN,
        other => other
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("unexpected R float {other:?}: {e}")),
    }
}

/// Live differential test against a locally installed `Rscript` (`stats::p.adjust`).
///
/// Ignored by default so `cargo test` has no external runtime dependency.
/// Run explicitly with: `cargo test --test r_parity -- --ignored`
#[test]
#[ignore = "requires local Rscript installation"]
fn live_differential_parity_with_r() {
    let script = r#"
set.seed(2026)
cases <- list(
  list(name="uniform_50", p=runif(50), n=50),
  list(name="uniform_50_padded", p=runif(50), n=120),
  list(name="beta_200", p=rbeta(200, 0.2, 5), n=200),
  list(name="nan_mix_250", p=ifelse(runif(250) < 0.15, NA, rbeta(250, 0.3, 3)), n=300),
  list(name="ties_100", p=sample(c(0, 0.001, 0.01, 0.05, 0.5, 1), 100, replace=TRUE), n=100),
  list(name="subnormals", p=c(5e-324, 5e-324, 1e-323, 1.5e-323, 2e-323, 3e-323), n=10),
  list(name="large_1000", p=rbeta(1000, 0.4, 4), n=1000)
)
methods <- c("bonferroni", "holm", "hochberg", "hommel", "BH", "BY", "none")
fmt <- function(x) paste(sprintf("%.17g", x), collapse=",")
for (c in cases) {
  for (m in methods) {
    res <- p.adjust(c$p, method=m, n=c$n)
    cat(sprintf("CASE|%s|%s|%d|%s|%s\n", c$name, m, c$n, fmt(c$p), fmt(res)))
  }
}
"#;

    let output = Command::new("Rscript")
        .args(["-e", script])
        .output()
        .expect("failed to execute Rscript");
    assert!(
        output.status.success(),
        "Rscript failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("Rscript stdout is valid UTF-8");
    let mut checked_cases = 0_usize;

    for line in stdout.lines() {
        let Some(rest) = line.strip_prefix("CASE|") else {
            continue;
        };
        let parts: Vec<&str> = rest.split('|').collect();
        assert_eq!(parts.len(), 5, "malformed R output line: {line:?}");
        let name = parts[0];
        let method: Method = parts[1].parse().expect("valid R method");
        let n: usize = parts[2].parse().expect("valid n");
        let mut input: Vec<f64> = parts[3].split(',').map(parse_r_float).collect();
        let expected: Vec<f64> = parts[4].split(',').map(parse_r_float).collect();

        adjust_with_n(&mut input, method, n).expect("valid R input");
        assert_eq!(input.len(), expected.len(), "{name}/{method}");

        for (i, (&got, &want)) in input.iter().zip(expected.iter()).enumerate() {
            if want.is_nan() {
                assert!(
                    got.is_nan(),
                    "{name}/{method}[{i}]: expected NaN, got {got}"
                );
            } else {
                let diff = (got - want).abs();
                let tol = 1e-14_f64.max(want.abs() * 1e-14);
                assert!(
                    diff <= tol,
                    "{name}/{method}[{i}]: got {got:.17e}, want {want:.17e}, diff {diff:.3e}"
                );
            }
        }
        checked_cases += 1;
    }

    assert_eq!(checked_cases, 7 * 7, "expected 7 cases x 7 methods");
}

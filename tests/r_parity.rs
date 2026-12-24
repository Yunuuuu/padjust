use padjust::{Error, Method, adjust, adjust_with_n};

fn adjusted(p: &[f64], method: Method) -> Result<Vec<f64>, Error> {
    let mut out = p.to_vec();
    adjust(&mut out, method)?;
    Ok(out)
}

fn adjusted_with_n(p: &[f64], method: Method, n: usize) -> Result<Vec<f64>, Error> {
    let mut out = p.to_vec();
    adjust_with_n(&mut out, method, n)?;
    Ok(out)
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

    // Default n is non-NaN count (4), NOT slice length (6).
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
        let got = adjusted(&p, method).expect("valid p-values");
        assert_approx_eq(&got, &expected, 1e-15, method.as_str());
    }

    // Explicit n = 6 with 4 non-NaN values (matches R's p.adjust(p, m, n = 6)).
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
        let got = adjusted_with_n(&p, method, 6).expect("n >= non_nan_len");
        assert_approx_eq(&got, &expected, 1e-15, method.as_str());
    }

    // Explicit n = 4 equals non_nan_len (< slice len 6) and must succeed.
    assert!(adjusted_with_n(&p, Method::BH, 4).is_ok());
}

#[test]
fn edge_cases_empty_single_boundary_and_all_nan() {
    for &method in Method::ALL {
        assert_eq!(adjusted(&[], method).expect("empty"), Vec::<f64>::new());
        assert_eq!(
            adjusted_with_n(&[], method, 0).expect("n=0"),
            Vec::<f64>::new()
        );
        assert_eq!(
            adjusted_with_n(&[], method, 5).expect("n=5"),
            Vec::<f64>::new()
        );

        // Single valid element + boundary values (0.0, -0.0, 1.0).
        assert_eq!(adjusted(&[0.05], method).expect("single"), vec![0.05]);
        assert_eq!(adjusted(&[0.0], method).expect("zero"), vec![0.0]);
        assert_eq!(adjusted(&[-0.0], method).expect("neg zero"), vec![-0.0]);
        assert_eq!(adjusted(&[1.0], method).expect("one"), vec![1.0]);

        // All-NaN slice: non_nan_len = 0.
        let all_nan = [f64::NAN, f64::NAN];
        let got = adjusted(&all_nan, method).expect("all nan");
        assert_eq!(got.len(), 2);
        assert!(got.iter().all(|x| x.is_nan()));
        let got_n = adjusted_with_n(&all_nan, method, 5).expect("n=5 >= 0");
        assert!(got_n.iter().all(|x| x.is_nan()));

        // One non-NaN value + NaNs => default n == 1.
        let one_valid = [f64::NAN, 0.25, f64::NAN];
        let got_one = adjusted(&one_valid, method).expect("one valid");
        assert!(got_one[0].is_nan());
        assert_eq!(got_one[1].to_bits(), 0.25_f64.to_bits());
        assert!(got_one[2].is_nan());
    }
}

#[test]
fn hommel_n_equals_two_matches_hochberg() {
    assert_approx_eq(
        &adjusted(&[0.02, 0.04], Method::Hommel).expect("valid"),
        &adjusted(&[0.02, 0.04], Method::Hochberg).expect("valid"),
        1e-15,
        "hommel n=2",
    );
    assert_approx_eq(
        &adjusted_with_n(&[0.02], Method::Hommel, 2).expect("n=2"),
        &adjusted_with_n(&[0.02], Method::Hochberg, 2).expect("n=2"),
        1e-15,
        "hommel lp=1 n=2",
    );
}

#[test]
fn hommel_huge_n_with_small_slice_does_not_oom() {
    // n = 1_000_000_000 with lp = 2 must run in O(lp) time and space.
    let mut p = [1e-12, 1e-10];
    adjust_with_n(&mut p, Method::Hommel, 1_000_000_000).expect("n >= 2");
    assert_approx_eq(&p, &[1e-3, 0.099_999_999_9], 1e-12, "hommel huge n");
}

#[test]
fn hommel_subnormals_and_by_harmonic_match_r_bit_exact() {
    // Subnormal p-values where dividing before multiplying would underflow.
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
    let got_hard = adjusted(&sub_hard, Method::Hommel).expect("valid");
    for (i, (&g, &w)) in got_hard.iter().zip(want_hard.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "subnormal_hard[{i}]: {g:?} != {w:?}"
        );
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
    let got_mix = adjusted_with_n(&sub_mix, Method::Hommel, 8).expect("n >= 5");
    for (i, (&g, &w)) in got_mix.iter().zip(want_mix.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "subnormal_mix[{i}]: {g:?} != {w:?}"
        );
    }

    // Large-n BY harmonic sum matches R's extended-precision sum(1L/(1L:1000)).
    let got_by = adjusted_with_n(&[1e-5, 1e-4, 1e-3], Method::BY, 1000).expect("n >= 3");
    let want_by: [f64; 3] = [0.074_854_708_605_503_46, 0.374_273_543_027_517_25, 1.0];
    for (i, (&g, &w)) in got_by.iter().zip(want_by.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "by_n1000[{i}]: {g:?} != {w:?}");
    }
}

#[test]
fn invalid_p_values_are_rejected_without_mutation() {
    let invalid_values = [
        -1e-16,
        -0.5,
        1.0 + f64::EPSILON,
        1.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    for &bad in &invalid_values {
        for &method in Method::ALL {
            // Even single-element slices and Method::None must reject invalid p-values.
            let mut single = [bad];
            let err = adjust(&mut single, method).expect_err("out-of-range p-value");
            assert_eq!(
                err,
                Error::InvalidPValue {
                    index: 0,
                    value: bad
                }
            );
            assert_eq!(single[0].to_bits(), bad.to_bits());

            // Multi-element slice with NaN must report the exact index and remain untouched.
            let mut buf = [0.01, f64::NAN, bad, 0.2];
            let err2 = adjust(&mut buf, method).expect_err("out-of-range p-value");
            assert_eq!(
                err2,
                Error::InvalidPValue {
                    index: 2,
                    value: bad
                }
            );
            assert_eq!(buf[0].to_bits(), 0.01_f64.to_bits());
            assert!(buf[1].is_nan());
            assert_eq!(buf[2].to_bits(), bad.to_bits());
            assert_eq!(buf[3].to_bits(), 0.2_f64.to_bits());
        }
    }

    let err = adjust(&mut [0.1, 1.5], Method::BH).expect_err("p > 1");
    assert_eq!(
        err.to_string(),
        "p-value at index 1 (1.5) must be in [0.0, 1.0]"
    );
    let _: &dyn core::error::Error = &err;
}

#[test]
fn invalid_count_error_leaves_slice_unmodified() {
    let mut buf = [0.01, f64::NAN, 0.04, 0.2];
    // 3 non-NaN values; n = 2 is invalid.
    let err: Error = adjust_with_n(&mut buf, Method::Bonferroni, 2).expect_err("n < non_nan_len");
    assert_eq!(err, Error::InvalidCount { n: 2, min_n: 3 });
    assert_eq!(
        err.to_string(),
        "comparison count (2) must be at least the number of non-NaN p-values (3)"
    );
    let _: &dyn core::error::Error = &err;

    assert_eq!(buf[0].to_bits(), 0.01_f64.to_bits());
    assert!(buf[1].is_nan());
    assert_eq!(buf[2].to_bits(), 0.04_f64.to_bits());
    assert_eq!(buf[3].to_bits(), 0.2_f64.to_bits());
}

#[test]
fn iterator_over_struct_fields_adjusts_in_place() {
    struct Gene {
        p: f64,
    }

    let mut genes = [
        Gene { p: 0.04 },
        Gene { p: f64::NAN },
        Gene { p: 0.001 },
        Gene { p: 0.2 },
        Gene { p: 0.01 },
    ];
    adjust(genes.iter_mut().map(|g| &mut g.p), Method::BH).expect("valid");
    let got: Vec<f64> = genes.iter().map(|g| g.p).collect();
    assert_approx_eq(
        &got,
        &[0.053_333_333_333_333_33, f64::NAN, 0.004, 0.2, 0.02],
        1e-15,
        "struct field iterator",
    );

    // Invalid value mid-iterator leaves earlier fields untouched.
    let mut bad_genes = [Gene { p: 0.01 }, Gene { p: 1.5 }, Gene { p: 0.04 }];
    let err = adjust(bad_genes.iter_mut().map(|g| &mut g.p), Method::Bonferroni)
        .expect_err("invalid p-value");
    assert_eq!(
        err,
        Error::InvalidPValue {
            index: 1,
            value: 1.5
        }
    );
    assert_eq!(bad_genes[0].p.to_bits(), 0.01_f64.to_bits());
    assert_eq!(bad_genes[1].p.to_bits(), 1.5_f64.to_bits());
    assert_eq!(bad_genes[2].p.to_bits(), 0.04_f64.to_bits());
}

#[test]
fn method_display_from_str_aliases_and_all() {
    assert_eq!(Method::BH, Method::BenjaminiHochberg);
    assert_eq!(Method::FDR, Method::BenjaminiHochberg);
    assert_eq!(Method::BY, Method::BenjaminiYekutieli);

    assert_eq!(Method::ALL.len(), 7);
    for &method in Method::ALL {
        let s = method.to_string();
        assert_eq!(s, method.as_str());
        assert_eq!(s.parse::<Method>(), Ok(method));
    }

    let parse_cases: &[(&str, Method)] = &[
        ("holm", Method::Holm),
        ("HOLM", Method::Holm),
        ("hochberg", Method::Hochberg),
        ("Hochberg", Method::Hochberg),
        ("hommel", Method::Hommel),
        ("bonferroni", Method::Bonferroni),
        ("BH", Method::BenjaminiHochberg),
        ("bh", Method::BenjaminiHochberg),
        ("fdr", Method::BenjaminiHochberg),
        ("FDR", Method::BenjaminiHochberg),
        ("benjamini-hochberg", Method::BenjaminiHochberg),
        ("Benjamini_Hochberg", Method::BenjaminiHochberg),
        ("BY", Method::BenjaminiYekutieli),
        ("by", Method::BenjaminiYekutieli),
        ("benjamini-yekutieli", Method::BenjaminiYekutieli),
        ("Benjamini_Yekutieli", Method::BenjaminiYekutieli),
        ("none", Method::None),
        ("NONE", Method::None),
    ];

    for &(input, expected) in parse_cases {
        assert_eq!(input.parse::<Method>(), Ok(expected), "input {input:?}");
    }

    for bad in ["", " ", " BH ", "sidak", "storey", "unknown"] {
        let err: Error = bad.parse::<Method>().expect_err("should fail");
        assert_eq!(
            err,
            Error::ParseMethod {
                input: bad.to_owned()
            }
        );
        assert_eq!(
            err.to_string(),
            format!("unknown p-value adjustment method: {bad:?}")
        );
        let _: &dyn core::error::Error = &err;
    }
}

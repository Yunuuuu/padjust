//! Live differential integration test against a locally installed `Rscript`
//! using `stats::p.adjust` and the Bioconductor packages `multtest` and `qvalue`.

use std::process::Command;

use padjust::{Method, Pi0};

const R_SCRIPT: &str = r#"
set.seed(2026)
cases <- list(
  list(name="uniform_50", p=runif(50), n=50),
  list(name="uniform_50_padded", p=runif(50), n=120),
  list(name="beta_200", p=rbeta(200, 0.2, 5), n=200),
  list(name="mixture_300", p=c(rbeta(120, 0.1, 5), runif(180)), n=300),
  list(name="nan_mix_250", p=ifelse(runif(250) < 0.15, NA, rbeta(250, 0.3, 3)), n=300),
  list(name="ties_100", p=sample(c(0, 0.001, 0.01, 0.05, 0.5, 1), 100, replace=TRUE), n=100),
  list(name="subnormals", p=c(5e-324, 5e-324, 1e-323, 1.5e-323, 2e-323, 3e-323), n=10),
  list(name="large_1000", p=rbeta(1000, 0.4, 4), n=1000),
  list(name="large_mixture_1000", p=c(rbeta(300, 0.2, 5), runif(700)), n=1000),
  list(name="hommel_equal", p=rep(0.8, 3), n=3),
  list(name="hommel_threshold", p=c(0.00101, rep(0.021, 20), rep(0.041, 20), rep(1, 9)), n=50),
  list(name="smoother_empty_tail", p=c(0.75, 0.75), n=2)
)

alphas <- c(0.01, 0.05, 0.1)
for (case in cases) {
  ok <- !is.na(case$p)
  observed <- case$p[ok]
  padded <- c(observed, rep(1, case$n - length(observed)))
  refs <- list()

  for (method in c("bonferroni", "holm", "hochberg", "hommel", "BH", "BY", "none")) {
    refs[[method]] <- stats::p.adjust(observed, method, n=case$n)
  }

  mt <- multtest::mt.rawp2adjp(padded, proc=c("SidakSS", "SidakSD", "TSBH"), alpha=alphas)
  adj <- mt$adjp[order(mt$index), ]
  refs[["sidak"]] <- adj[, "SidakSS"]
  refs[["holm-sidak"]] <- adj[, "SidakSD"]

  # multtest estimates the null count at alpha/(1+alpha). Compare decisions
  # at that level for two-stage BH and at alpha for BKY.
  for (alpha in alphas) {
    level <- alpha / (1 + alpha)
    rejected <- multtest::mt.reject(adj[, paste0("TSBH_", alpha)], level)$which
    refs[[sprintf("tsbh@%.17g", level)]] <- rejected
    refs[[sprintf("tsbky@%.17g", alpha)]] <- rejected
  }

  refs[["qvalue-lambda05"]] <- qvalue::qvalue(padded, lambda=0.5, lfdr.out=FALSE)$qvalues
  refs[["qvalue-fixed06"]] <- qvalue::qvalue(padded, pi0=0.6, lfdr.out=FALSE)$qvalues
  # qvalue requires observations in the last grid interval.
  if (max(padded) >= 0.95) {
    refs[["qvalue-bootstrap"]] <- qvalue::qvalue(padded, pi0.method="bootstrap", lfdr.out=FALSE)$qvalues
    refs[["qvalue-smoother"]] <- qvalue::qvalue(padded, pi0.method="smoother", lfdr.out=FALSE)$qvalues
  }

  input <- paste(sprintf("%.17g", case$p), collapse=",")
  for (method in names(refs)) {
    expected <- case$p
    expected[ok] <- refs[[method]][seq_along(observed)]
    output <- paste(sprintf("%.17g", expected), collapse=",")
    cat(sprintf("CASE|%s|%s|%d|%s|%s\n", case$name, method, case$n, input, output))
  }
}
"#;

fn parse_r_float(s: &str) -> f64 {
    match s.trim() {
        "NA" | "NaN" => f64::NAN,
        other => other
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("unexpected R float {other:?}: {e}")),
    }
}

fn parse_test_method(label: &str) -> Method {
    match label {
        "sidak" => Method::Sidak,
        "holm-sidak" => Method::HolmSidak,
        "qvalue-bootstrap" => Method::QValue(Pi0::bootstrap()),
        "qvalue-smoother" => Method::QValue(Pi0::smoother()),
        "qvalue-lambda05" => Method::QValue(Pi0::lambda(0.5).expect("valid lambda")),
        "qvalue-fixed06" => Method::QValue(Pi0::fixed(0.6).expect("valid pi0")),
        other => other
            .parse::<Method>()
            .unwrap_or_else(|e| panic!("unexpected test method {other:?}: {e}")),
    }
}

/// Live differential test against a locally installed `Rscript` (with the
/// Bioconductor `multtest` and `qvalue` packages).
///
/// Ignored by default so `cargo test` has no external runtime dependency.
/// Run explicitly with: `cargo test --test r -- --ignored`
#[test]
#[ignore = "requires Rscript and Bioconductor multtest and qvalue"]
fn live_differential_parity_with_r() {
    let output = Command::new("Rscript")
        .args(["-e", R_SCRIPT])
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
        let (label, level) = match parts[1].split_once('@') {
            Some((method, alpha)) => (method, Some(alpha.parse::<f64>().expect("valid alpha"))),
            None => (parts[1], None),
        };
        let method = parse_test_method(label);
        let n: usize = parts[2].parse().expect("valid n");
        let mut input: Vec<f64> = parts[3].split(',').map(parse_r_float).collect();
        let expected: Vec<f64> = parts[4].split(',').map(parse_r_float).collect();

        method.adjust_with_n(&mut input, n).expect("valid R input");
        assert_eq!(input.len(), expected.len(), "{name}/{label}");

        for (i, (&got, &want)) in input.iter().zip(expected.iter()).enumerate() {
            if want.is_nan() {
                assert!(got.is_nan(), "{name}/{label}[{i}]: expected NaN, got {got}");
            } else if let Some(alpha) = level {
                assert!(
                    got.is_finite() && (got <= alpha) == (want > 0.0),
                    "{name}/{label}[{i}] at {alpha}: got {got:?}, expected rejection {want}"
                );
            } else if method == Method::Hommel {
                // R multiplies and divides the largest p-value by the same
                // group size. Rounding can make `want` and `got` adjacent f64 values.
                assert!(
                    got.to_bits().abs_diff(want.to_bits()) <= 1,
                    "{name}/{label}[{i}]: got {got:?}, want {want:?}"
                );
            } else {
                let diff = (got - want).abs();
                let tol = 1e-13_f64.max(want.abs() * 1e-13);
                assert!(
                    diff <= tol,
                    "{name}/{label}[{i}]: got {got:.17e}, want {want:.17e}, diff {diff:.3e}"
                );
            }
        }
        checked_cases += 1;
    }

    // Seven stats methods, two Sidak methods, two fixed qvalue settings and six
    // two-stage decisions per input. Seven inputs also support both qvalue grid
    // estimators.
    let per_case = 7 + 2 + 2 + 6;
    assert_eq!(
        checked_cases,
        12 * per_case + 7 * 2,
        "unexpected case count"
    );
}

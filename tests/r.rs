//! Live differential integration test against a locally installed `Rscript`
//! (`stats::p.adjust`, base R `log1p`/`expm1`, and Bioconductor `qvalue::qvalue`).

use std::process::Command;

use padjust::{Alpha, Method, Pi0};

const R_SCRIPT: &str = r#"
suppressPackageStartupMessages(library(qvalue))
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
  list(name="hommel_threshold", p=c(0.00101, rep(0.021, 20), rep(0.041, 20), rep(1, 9)), n=50),
  list(name="smoother_empty_tail", p=c(0.75, 0.75), n=2)
)

r_sidak <- function(p, n) {
  out <- p
  ok <- !is.na(p)
  if (n > 1 && any(ok)) {
    out[ok] <- pmin(1, -expm1(n * log1p(-p[ok])))
  }
  out
}

r_holm_sidak <- function(p, n) {
  out <- p
  ok <- !is.na(p)
  lp <- sum(ok)
  if (n > 1 && lp > 0) {
    po <- p[ok]
    o <- order(po)
    ro <- order(o)
    exps <- n - seq_len(lp) + 1
    scaled <- ifelse(exps == 1, po[o], pmin(1, -expm1(exps * log1p(-po[o]))))
    adj <- pmin(1, cummax(scaled))
    out[ok] <- adj[ro]
  }
  out
}

# Bioconductor's grid estimators fail when no p-value reaches the last lambda.
r_qvalue <- function(p, n, mode) {
  out <- p
  ok <- !is.na(p)
  lp <- sum(ok)
  if (lp == 0) return(out)
  padded <- c(p[ok], rep(1.0, n - lp))
  if (max(padded) < 0.95) {
    if (mode == "smoother") return(p.adjust(p, method = "BH", n = n))
    if (mode == "bootstrap") return(NULL)
  }
  res <- switch(
    mode,
    "bootstrap" = qvalue::qvalue(padded, pi0.method = "bootstrap", lfdr.out = FALSE)$qvalues,
    "smoother"  = qvalue::qvalue(padded, pi0.method = "smoother",  lfdr.out = FALSE)$qvalues,
    "lambda05"  = qvalue::qvalue(padded, lambda = 0.5,             lfdr.out = FALSE)$qvalues,
    "fixed06"   = qvalue::qvalue(padded, pi0 = 0.6,                lfdr.out = FALSE)$qvalues
  )
  out[ok] <- res[seq_len(lp)]
  out
}

r_twostage <- function(p, n, alpha, bky) {
  out <- p
  ok <- !is.na(p)
  lp <- sum(ok)
  if (lp == 0) return(out)
  fact <- if (bky) 1 + alpha else 1
  alpha_prime <- alpha / fact
  po <- p[ok]
  o <- order(po)
  ro <- order(o)
  ps <- po[o]
  ecdf <- seq_len(lp) / n
  rej <- which(ps <= ecdf * alpha_prime)
  r1 <- if (length(rej) > 0) max(rej) else 0L
  bh <- pmin(1, rev(cummin(rev(ps / ecdf))))
  if (r1 > 0 && r1 < n) {
    bh <- bh * ((n - r1) / n)
  }
  if (bky) {
    bh <- pmin(1, bh * fact)
  }
  out[ok] <- bh[ro]
  out
}

padjust_methods <- c("bonferroni", "holm", "hochberg", "hommel", "BH", "BY", "none")
extra_methods <- c(
  "sidak", "holm-sidak",
  "qvalue-bootstrap", "qvalue-smoother", "qvalue-lambda05", "qvalue-fixed06",
  "tsbh", "tsbky"
)

fmt <- function(x) paste(sprintf("%.17g", x), collapse=",")
for (c in cases) {
  for (m in padjust_methods) {
    res <- p.adjust(c$p, method=m, n=c$n)
    cat(sprintf("CASE|%s|%s|%d|%s|%s\n", c$name, m, c$n, fmt(c$p), fmt(res)))
  }
  for (m in extra_methods) {
    res <- switch(
      m,
      "sidak" = r_sidak(c$p, c$n),
      "holm-sidak" = r_holm_sidak(c$p, c$n),
      "qvalue-bootstrap" = r_qvalue(c$p, c$n, "bootstrap"),
      "qvalue-smoother" = r_qvalue(c$p, c$n, "smoother"),
      "qvalue-lambda05" = r_qvalue(c$p, c$n, "lambda05"),
      "qvalue-fixed06" = r_qvalue(c$p, c$n, "fixed06"),
      "tsbh" = r_twostage(c$p, c$n, 0.05, FALSE),
      "tsbky" = r_twostage(c$p, c$n, 0.05, TRUE)
    )
    if (!is.null(res)) {
      cat(sprintf("CASE|%s|%s|%d|%s|%s\n", c$name, m, c$n, fmt(c$p), fmt(res)))
    }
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
        #[cfg(feature = "std")]
        "sidak" => Method::Sidak,
        #[cfg(feature = "std")]
        "holm-sidak" => Method::HolmSidak,
        "qvalue-bootstrap" => Method::QValue(Pi0::bootstrap()),
        "qvalue-smoother" => Method::QValue(Pi0::smoother()),
        "qvalue-lambda05" => Method::QValue(Pi0::lambda(0.5).expect("valid lambda")),
        "qvalue-fixed06" => Method::QValue(Pi0::fixed(0.6).expect("valid pi0")),
        "tsbh" => Method::TwoStageBH(Alpha::default()),
        "tsbky" => Method::TwoStageBKY(Alpha::default()),
        other => other
            .parse::<Method>()
            .unwrap_or_else(|e| panic!("unexpected test method {other:?}: {e}")),
    }
}

/// Live differential test against a locally installed `Rscript` (with the
/// Bioconductor `qvalue` package).
///
/// Ignored by default so `cargo test` has no external runtime dependency.
/// Run explicitly with: `cargo test --test r -- --ignored`
#[test]
#[ignore = "requires local Rscript and Bioconductor qvalue package"]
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
        let label = parts[1];
        #[cfg(not(feature = "std"))]
        if matches!(label, "sidak" | "holm-sidak") {
            continue;
        }
        let method = parse_test_method(label);
        let n: usize = parts[2].parse().expect("valid n");
        let mut input: Vec<f64> = parts[3].split(',').map(parse_r_float).collect();
        let expected: Vec<f64> = parts[4].split(',').map(parse_r_float).collect();

        method.adjust_with_n(&mut input, n).expect("valid R input");
        assert_eq!(input.len(), expected.len(), "{name}/{label}");

        for (i, (&got, &want)) in input.iter().zip(expected.iter()).enumerate() {
            if want.is_nan() {
                assert!(got.is_nan(), "{name}/{label}[{i}]: expected NaN, got {got}");
            } else if method == Method::Hommel {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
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

    // Four cases have no bootstrap reference because max(p) < 0.95.
    #[cfg(feature = "std")]
    assert_eq!(checked_cases, 11 * 15 - 4, "unexpected checked case count");
    #[cfg(not(feature = "std"))]
    assert_eq!(
        checked_cases,
        11 * 13 - 4,
        "unexpected no_std checked case count"
    );
}

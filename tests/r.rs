//! Live differential integration test against a locally installed `Rscript`
//! (`stats::p.adjust`).

use std::process::Command;

use padjust::{Method, adjust_with_n};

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
/// Run explicitly with: `cargo test --test r -- --ignored`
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

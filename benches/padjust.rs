use core::hint::black_box;
use std::env;

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use padjust::{Alpha, Method, Pi0};

const DEFAULT_SIZES: &[usize] = &[100, 1_000, 10_000, 100_000];

fn bench_sizes() -> Vec<usize> {
    let Ok(raw) = env::var("PADJUST_BENCH_SIZES") else {
        return DEFAULT_SIZES.to_vec();
    };
    let sizes: Vec<usize> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .unwrap_or_else(|e| panic!("invalid size {s:?} in PADJUST_BENCH_SIZES: {e}"))
        })
        .collect();
    assert!(
        !sizes.is_empty(),
        "PADJUST_BENCH_SIZES must contain at least one size"
    );
    sizes
}

fn generate_pvalues(len: usize) -> Vec<f64> {
    // Deterministic xorshift64* PRNG producing uniform values in (0, 1].
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let unit = ((bits >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
        out.push(unit);
    }
    out
}

fn bench_padjust(c: &mut Criterion) {
    let methods = [
        Method::Bonferroni,
        #[cfg(feature = "std")]
        Method::Sidak,
        Method::Holm,
        #[cfg(feature = "std")]
        Method::HolmSidak,
        Method::Hochberg,
        Method::Hommel,
        Method::BH,
        Method::BY,
        Method::QValue(Pi0::default()),
        Method::TwoStageBH(Alpha::default()),
        Method::TwoStageBKY(Alpha::default()),
    ];

    let mut group = c.benchmark_group("padjust");
    for size in bench_sizes() {
        let input = generate_pvalues(size);
        group.throughput(Throughput::Elements(size as u64));
        for method in methods {
            group.bench_with_input(BenchmarkId::new(method.as_str(), size), &input, |b, p| {
                b.iter_batched(
                    || p.clone(),
                    |mut buf| {
                        method.adjust(black_box(&mut buf)).expect("valid p-values");
                        buf
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_padjust);
criterion_main!(benches);

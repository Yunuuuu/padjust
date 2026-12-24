use core::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use padjust::{Method, adjust};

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
        Method::Holm,
        Method::Hochberg,
        Method::Hommel,
        Method::BH,
        Method::BY,
    ];

    for &size in &[100_usize, 1_000, 10_000, 100_000] {
        let input = generate_pvalues(size);
        let mut group = c.benchmark_group(format!("padjust_{size}"));
        for method in methods {
            group.bench_with_input(
                BenchmarkId::from_parameter(method.as_str()),
                &input,
                |b, p| {
                    b.iter_batched(
                        || p.clone(),
                        |mut buf| {
                            adjust(black_box(&mut buf), method).expect("valid p-values");
                            buf
                        },
                        BatchSize::SmallInput,
                    );
                },
            );
        }
        group.finish();
    }
}

criterion_group!(benches, bench_padjust);
criterion_main!(benches);

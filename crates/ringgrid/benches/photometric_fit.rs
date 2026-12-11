//! Per-fit cost of the photometric centre fit (`ring/photometric_center.rs`)
//! on synthetic markers: coded and plain, blur 1 and 3 px, fixed and free
//! print radii, outer print radius ≈ 20 and ≈ 45 px, plus the cubic-background
//! retry. Run with `cargo bench -p ringgrid --features study --bench
//! photometric_fit`.
//!
//! Measures the benchmark thread's CPU time, not wall time: a fit is
//! single-threaded, and on a shared machine wall time swings by 2x with the
//! load while CPU time does not include the time the thread waited.

use cpu_time::ThreadTime;
use criterion::measurement::{Measurement, ValueFormatter, WallTime};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use ringgrid::photometric_bench::SyntheticFit;
use std::hint::black_box;
use std::time::Duration;

/// CPU time of the calling thread.
struct ThreadCpu;

/// Wall time's formatter: both measure durations.
static WALL: WallTime = WallTime;

impl Measurement for ThreadCpu {
    type Intermediate = ThreadTime;
    type Value = Duration;

    fn start(&self) -> ThreadTime {
        ThreadTime::now()
    }
    fn end(&self, start: ThreadTime) -> Duration {
        start.elapsed()
    }
    fn add(&self, a: &Duration, b: &Duration) -> Duration {
        *a + *b
    }
    fn zero(&self) -> Duration {
        Duration::ZERO
    }
    fn to_f64(&self, value: &Duration) -> f64 {
        value.as_nanos() as f64
    }
    fn formatter(&self) -> &dyn ValueFormatter {
        WALL.formatter()
    }
}

/// Magnifications of the default scene (outer radius ≈ 18.5 px at 1).
const SIZES: [(&str, f64); 2] = [("r20", 1.1), ("r45", 2.45)];

fn bench_photometric_fit(c: &mut Criterion<ThreadCpu>) {
    let mut group = c.benchmark_group("photometric_fit");
    group.sample_size(20);
    let mut cases: Vec<(String, SyntheticFit)> = Vec::new();
    for (size, k) in SIZES {
        for coded in [true, false] {
            for blur in [1.0, 3.0] {
                for fit_radii in [false, true] {
                    let name = format!(
                        "{size}/{}/blur{blur}/{}",
                        if coded { "coded" } else { "plain" },
                        if fit_radii {
                            "free_radii"
                        } else {
                            "fixed_radii"
                        }
                    );
                    cases.push((name, SyntheticFit::new(coded, blur, fit_radii, false, k)));
                }
            }
        }
        cases.push((
            format!("{size}/coded/blur1.5/cubic"),
            SyntheticFit::new(true, 1.5, false, true, k),
        ));
    }
    for (name, case) in &cases {
        assert!(case.fit().is_some(), "{name}: fit failed");
        group.bench_with_input(BenchmarkId::from_parameter(name), case, |b, case| {
            b.iter(|| black_box(case.fit()));
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().with_measurement(ThreadCpu);
    targets = bench_photometric_fit
}
criterion_main!(benches);

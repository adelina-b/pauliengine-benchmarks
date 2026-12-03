//! Measuring frame shared by the Rust backends; the protocol is described in ../../README.md.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;
fn fixed_repeats() -> usize {
    std::env::var("PE_BENCH_REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
fn journal(sample: Option<f64>, batch: usize) {
    if let Ok(path) = std::env::var("PE_BENCH_SAMPLE_JOURNAL") {
        let mut f = OpenOptions::new().create(true).append(true).open(path).expect("journal");
        let line = match sample {
            Some(t) => format!("{{\"kind\":\"sample\",\"time_s\":{t:e},\"batch_size\":{batch}}}"),
            None => "{\"kind\":\"start\"}".to_string(),
        };
        writeln!(f, "{line}").expect("journal write");
    }
}

pub const VERIFY_MAX_TERMS: usize = 100;
pub const ZERO_TOL: f64 = 1e-14;

pub struct Term {
    pub label: String,
    pub coeff: f64,
}

pub struct Point {
    pub scan: String,
    pub n_terms: usize,
    pub n_qubits: usize,
    pub weight: i64,
    pub growth: f64,
    pub a: Vec<Term>,
    pub b: Vec<Term>,
}

/// Result terms, keyed like the JSON: sorted qubits, for example "0X,5Y".
#[derive(Default)]
pub struct Terms(BTreeMap<String, (f64, f64)>);

impl Terms {
    pub fn add(&mut self, mut ops: Vec<(usize, char)>, re: f64, im: f64) {
        ops.sort();
        let key = ops.iter().map(|(q, p)| format!("{q}{p}")).collect::<Vec<_>>().join(",");
        let entry = self.0.entry(key).or_insert((0.0, 0.0));
        entry.0 += re;
        entry.1 += im;
    }

    fn json(&self) -> String {
        let body = self
            .0
            .iter()
            .filter(|(_, (re, im))| re.hypot(*im) > 1e-12)
            .map(|(k, (re, im))| format!("\"{k}\":[{re:e},{im:e}]"))
            .collect::<Vec<_>>()
            .join(",");
        format!("{{{body}}}")
    }
}

pub struct Session {
    pub points: Vec<Point>,
    out: File,
    budget: f64,
    max_call: f64,
    threads: usize,
    stopped: HashSet<String>,
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 { sorted[n / 2] } else { 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]) }
}

fn base(p: &Point, op: &str) -> String {
    let weight = if p.weight < 0 { "null".to_string() } else { p.weight.to_string() };
    format!(
        "\"scan\":\"{}\",\"op\":\"{op}\",\"n_terms\":{},\"n_qubits\":{},\"weight\":{weight}",
        p.scan, p.n_terms, p.n_qubits
    )
}

fn samples_json(samples: &[f64]) -> String {
    let body = samples.iter().map(|s| format!("{s:e}")).collect::<Vec<_>>().join(",");
    format!("[{body}]")
}

fn panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
    let text = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "panic".to_string());
    text.replace('\\', "/").replace('"', "'").replace('\n', " ")
}

impl Session {
    /// Arguments: manifest, output file, budget in seconds, longest predicted call in seconds.
    pub fn from_args() -> Session {
        let args: Vec<String> = std::env::args().collect();
        assert!(args.len() == 5, "usage: <manifest> <out> <budget> <max-call>");
        let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let mut points = Vec::new();
        for line in fs::read_to_string(&args[1]).expect("manifest").lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            let text = fs::read_to_string(f[5]).expect("input file");
            let mut lines = text.lines();
            let mut sizes = lines.next().expect("sizes").split_whitespace();
            let n_a: usize = sizes.next().unwrap().parse().unwrap();
            let n_b: usize = sizes.next().unwrap().parse().unwrap();
            let mut read = |n: usize| -> Vec<Term> {
                (0..n)
                    .map(|_| {
                        let mut parts = lines.next().expect("term").split_whitespace();
                        Term { label: parts.next().unwrap().to_string(), coeff: parts.next().unwrap().parse().unwrap() }
                    })
                    .collect()
            };
            let a = read(n_a);
            let b = read(n_b);
            points.push(Point {
                scan: f[0].to_string(),
                n_terms: f[1].parse().unwrap(),
                n_qubits: f[2].parse().unwrap(),
                weight: f[3].parse().unwrap(),
                growth: f[4].parse().unwrap(),
                a,
                b,
            });
        }
        Session {
            points,
            out: OpenOptions::new().create(true).append(true).open(&args[2]).expect("output"),
            budget: args[3].parse().unwrap(),
            max_call: args[4].parse().unwrap(),
            threads,
            stopped: HashSet::new(),
        }
    }

    /// The points, which the session keeps out of the way of its own borrows while running.
    pub fn take_points(&mut self) -> Vec<Point> {
        std::mem::take(&mut self.points)
    }

    fn emit(&mut self, line: String) {
        writeln!(self.out, "{line}").expect("write");
        self.out.flush().expect("flush");
    }

    pub fn meta(&mut self, version: &str, string_type: &str, notes: &str) {
        self.emit(format!(
            "{{\"kind\":\"meta\",\"version\":\"{version}\",\"string_type\":\"{string_type}\",\"notes\":\"{notes}\"}}"
        ));
    }

    /// Raw samples within about the budget. A call slower than the budget gives its one
    /// sample. Each sample includes freeing the result, but not counting its terms.
    fn measure<R>(&self, call: &dyn Fn() -> R, count: &dyn Fn(&R) -> usize) -> (Vec<f64>, usize) {
        journal(None, 1);
        let start = Instant::now();
        let first = call();
        let mut one = start.elapsed().as_secs_f64();
        let terms = count(&first);
        let start = Instant::now();
        drop(first);
        one += start.elapsed().as_secs_f64();
        if fixed_repeats() == 0 && one > self.budget {
            return (vec![one], terms);
        }
        let most: f64 = if one < 1e-3 { 101.0 } else { 15.0 };
        let repeats = if fixed_repeats() > 0 { fixed_repeats() } else { most.min((self.budget / one.max(1e-9)).max(3.0)) as usize };
        if one < 0.05 {
            black_box(call());
        }
        let mut samples = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let start = Instant::now();
            drop(black_box(call()));
            samples.push(start.elapsed().as_secs_f64());
            journal(samples.last().copied(), 1);
        }
        (samples, terms)
    }

    fn run_op<R>(
        &mut self,
        p: &Point,
        op: &str,
        call: &dyn Fn() -> R,
        count: &dyn Fn(&R) -> usize,
        terms: &dyn Fn(&R, &mut Terms),
    ) {
        if let Ok(selected) = std::env::var("PE_BENCH_OP") { if selected != op { return; } }
        let key = format!("{}/{op}", p.scan);
        if self.stopped.contains(&key) {
            return;
        }
        let measured = catch_unwind(AssertUnwindSafe(|| self.measure(call, count)));
        let (samples, result_terms) = match measured {
            Ok(value) => value,
            Err(payload) => {
                self.stopped.insert(key);
                let line = format!(
                    "{{\"kind\":\"error\",\"where\":{{{}}},\"message\":\"{}\"}}",
                    base(p, op),
                    panic_text(payload)
                );
                self.emit(line);
                return;
            }
        };
        self.emit(format!(
            "{{\"kind\":\"time\",{},\"times_s\":{},\"result_terms\":{result_terms}}}",
            base(p, op),
            samples_json(&samples)
        ));
        let m = median(&samples);
        println!(
            "[t={}] {op:10} {:12} terms={:5} qubits={:5} {:12.3} ms ({}x)",
            self.threads, p.scan, p.n_terms, p.n_qubits, m * 1e3, samples.len()
        );
        if m * p.growth > self.max_call {
            self.stopped.insert(key);
            let after = if p.scan.starts_with("qubits") { p.n_qubits } else { p.n_terms };
            self.emit(format!("{{\"kind\":\"stopped\",\"scan\":\"{}\",\"op\":\"{op}\",\"after\":{after}}}", p.scan));
        }
        if (self.threads == 1 || std::env::var_os("PE_BENCH_VERIFY").is_some()) && p.n_terms <= VERIFY_MAX_TERMS {
            let mut out = Terms::default();
            terms(&call(), &mut out);
            self.emit(format!("{{\"kind\":\"verify\",{},\"terms\":{}}}", base(p, op), out.json()));
        }
    }

    /// Product and commutator of two sums; string points are skipped here.
    pub fn run_sums<A, R>(
        &mut self,
        p: &Point,
        build: impl Fn(&[Term], usize) -> A,
        product: impl Fn(&A, &A) -> R,
        commutator: impl Fn(&A, &A) -> R,
        count: impl Fn(&R) -> usize,
        terms: impl Fn(&R, &mut Terms),
    ) {
        if p.scan == "string" {
            return;
        }
        let a = build(&p.a, p.n_qubits);
        let b = build(&p.b, p.n_qubits);
        self.run_op(p, "product", &|| product(&a, &b), &count, &terms);
        self.run_op(p, "commutator", &|| commutator(&a, &b), &count, &terms);
    }

    /// One product of two single strings, timed in batches long enough for the clock.
    pub fn run_string<S, R>(
        &mut self,
        p: &Point,
        make: impl Fn(&str) -> S,
        product: impl Fn(&S, &S) -> R,
        terms: impl Fn(&R, &mut Terms),
    ) {
        if p.scan != "string" {
            return;
        }
        let a = make(&p.a[0].label);
        let b = make(&p.b[0].label);
        let mut batch = 1usize;
        loop {
            let start = Instant::now();
            for _ in 0..batch {
                drop(black_box(product(black_box(&a), black_box(&b))));
            }
            if start.elapsed().as_secs_f64() > 1e-3 || batch > 1 << 24 {
                break;
            }
            batch *= 4;
        }
        let mut samples = Vec::new();
        journal(None, batch);
        for _ in 0..if fixed_repeats() > 0 { fixed_repeats() } else { 15 } {
            let start = Instant::now();
            for _ in 0..batch {
                drop(black_box(product(black_box(&a), black_box(&b))));
            }
            samples.push(start.elapsed().as_secs_f64() / batch as f64);
            journal(samples.last().copied(), batch);
        }
        self.emit(format!(
            "{{\"kind\":\"time\",{},\"times_s\":{},\"result_terms\":1}}",
            base(p, "string"),
            samples_json(&samples)
        ));
        println!("[t={}] string {:5} qubits {:12.1} ns", self.threads, p.n_qubits, median(&samples) * 1e9);
        if self.threads == 1 || std::env::var_os("PE_BENCH_VERIFY").is_some() {
            let mut out = Terms::default();
            terms(&product(&a, &b), &mut out);
            self.emit(format!("{{\"kind\":\"verify\",{},\"terms\":{}}}", base(p, "string"), out.json()));
        }
    }
}

/// Backends that have no string type measure a sum of one term.
pub fn one_term(label: &str) -> Vec<Term> {
    vec![Term { label: label.to_string(), coeff: 1.0 }]
}

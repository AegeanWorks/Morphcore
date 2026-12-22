//! Zero-copy streaming tabular numeric reader (`BufRead`) supporting
//! CSV/whitespace rows (`D` features + `y`) and `--lags k` univariate time-series.

use std::io::BufRead;
use std::time::Instant;

use crate::graph::Graph;
use crate::{is_finite_sample, Predictor, D};

#[derive(Copy, Clone, Debug)]
pub struct StreamSummary {
    pub rows: u64,
    pub skipped_bad: u64,
    pub mean_mse: f64,
    pub final_nodes: u8,
    pub committed_mutations: u32,
    pub skill_count: u8,
    pub elapsed_us: u64,
}

/// Parse up to `D + 1` floats from a CSV or whitespace-delimited line without allocating a `Vec`.
fn parse_floats_into(line: &str, buf: &mut [f32; D + 1]) -> usize {
    let mut count = 0usize;
    for tok in line.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        if tok.is_empty() {
            continue;
        }
        if count >= D + 1 {
            break;
        }
        match tok.parse::<f32>() {
            Ok(v) if v.is_finite() => {
                buf[count] = v;
                count += 1;
            }
            _ => return 0,
        }
    }
    count
}

/// Stream a tabular numeric source online into `graph` with O(1) memory.
/// If `lags > 0`, treats the first column as a univariate series and constructs
/// a rolling lag feature vector `[y_{t-1}, ..., y_{t-lags}, 0...]` (clamped to `D`).
pub fn run_stream<R: BufRead>(graph: &mut Graph, reader: R, lags: usize) -> std::io::Result<StreamSummary> {
    let t0 = Instant::now();
    let lag_k = lags.min(D);
    let mut lag_buf = [0.0f32; D];
    let mut lag_filled = 0usize;

    let mut rows = 0u64;
    let mut skipped_bad = 0u64;
    let mut se_sum = 0.0f64;
    let mut parsed = [0.0f32; D + 1];

    let mut line = String::new();
    let mut br = reader;
    loop {
        line.clear();
        let n = br.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let got = parse_floats_into(trimmed, &mut parsed);
        if lag_k > 0 {
            if got < 1 {
                skipped_bad += 1;
                continue;
            }
            let y = parsed[0];
            if lag_filled >= lag_k {
                let y_hat = graph.predict(&lag_buf);
                let err = (y - y_hat) as f64;
                se_sum += err * err;
                graph.update(&lag_buf, y);
                rows += 1;
            }
            // Shift lag window right and insert newest value at index 0.
            for i in (1..lag_k).rev() {
                lag_buf[i] = lag_buf[i - 1];
            }
            lag_buf[0] = y;
            lag_filled = (lag_filled + 1).min(lag_k);
        } else {
            if got < D + 1 {
                skipped_bad += 1;
                continue;
            }
            let mut x = [0.0f32; D];
            x.copy_from_slice(&parsed[..D]);
            let y = parsed[D];
            if !is_finite_sample(&x, y) {
                skipped_bad += 1;
                continue;
            }
            let y_hat = graph.predict(&x);
            let err = (y - y_hat) as f64;
            se_sum += err * err;
            graph.update(&x, y);
            rows += 1;
        }
    }

    let mean_mse = if rows > 0 {
        se_sum / (rows as f64)
    } else {
        0.0
    };

    Ok(StreamSummary {
        rows,
        skipped_bad,
        mean_mse,
        final_nodes: graph.node_count,
        committed_mutations: graph.committed_mutations,
        skill_count: graph.skill_count,
        elapsed_us: t0.elapsed().as_micros() as u64,
    })
}

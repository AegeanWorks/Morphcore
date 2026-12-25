//! Zero-copy streaming tabular numeric reader (`BufRead`) supporting
//! CSV/whitespace rows (`D` features + `head_dim` targets) and `--lags k` univariate
//! time-series, with UTF-8 BOM tolerance and configurable missing-value policies.

use std::io::BufRead;
use std::time::Instant;

use crate::graph::Graph;
use crate::{Predictor, D, MAX_HEADS, MAX_RAW_IN};

/// Policy for rows/cells containing missing markers (`NaN`, `NA`, `null`, `?`, empty).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MissingPolicy {
    /// Drop any row or lag observation with a missing value (legacy behavior).
    Skip,
    /// Carry forward the last valid raw value for each missing feature/cell.
    Hold,
    /// Replace missing values with the current online mean (`OnlineScaler::mu`).
    Mean,
}

#[derive(Copy, Clone, Debug)]
pub struct StreamSummary {
    pub rows: u64,
    pub skipped_bad: u64,
    pub missing_imputed: u64,
    pub mean_mse: f64,
    pub final_nodes: u8,
    pub committed_mutations: u32,
    pub skill_count: u8,
    pub elapsed_us: u64,
}

#[inline]
pub(crate) fn is_missing_token(tok: &str) -> bool {
    let t = tok.trim();
    t.is_empty()
        || t.eq_ignore_ascii_case("nan")
        || t.eq_ignore_ascii_case("na")
        || t.eq_ignore_ascii_case("n/a")
        || t.eq_ignore_ascii_case("null")
        || t == "?"
        || t == "-"
}

#[inline]
pub(crate) fn parse_cell(tok: &str) -> f32 {
    let t = tok.trim();
    if is_missing_token(t) {
        return f32::NAN;
    }
    match t.parse::<f32>() {
        Ok(v) if v.is_finite() => v,
        _ => f32::NAN,
    }
}

/// Parse a CSV or whitespace-delimited line into `buf` (missing cells as `f32::NAN`),
/// returning the true number of logical columns parsed (even beyond `buf.len()`);
/// `0` means an invalid/unparseable row.
fn parse_row_into(line: &str, buf: &mut [f32; MAX_RAW_IN + MAX_HEADS]) -> usize {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let mut push = |tok: &str| -> bool {
        let missing = is_missing_token(tok);
        let v = parse_cell(tok);
        if !missing && !v.is_finite() {
            return false;
        }
        if count < buf.len() {
            buf[count] = v;
        }
        count += 1;
        true
    };
    if trimmed.contains(',') {
        for tok in trimmed.split(',') {
            if !push(tok) {
                return 0;
            }
        }
    } else {
        for tok in trimmed.split_ascii_whitespace() {
            if !push(tok) {
                return 0;
            }
        }
    }
    count
}

/// Stream a tabular numeric source online into `graph` with O(1) memory.
/// If `lags > 0`, treats the first column as a univariate series and constructs
/// a rolling lag feature vector `[y_{t-1}, ..., y_{t-lags}, 0...]` (clamped to `D`).
pub fn run_stream<R: BufRead>(
    graph: &mut Graph,
    reader: R,
    lags: usize,
) -> std::io::Result<StreamSummary> {
    run_stream_with_policy(graph, reader, lags, MissingPolicy::Skip)
}

/// Stream with an explicit missing-value policy. When `lags == 0`, each row is read as
/// `D` features followed by `head_dim` targets (trained via `update_multi` when
/// `head_dim > 1`). Rows wider than `D + head_dim` return an `InvalidData` error instead
/// of silently truncating extra columns.
pub fn run_stream_with_policy<R: BufRead>(
    graph: &mut Graph,
    reader: R,
    lags: usize,
    policy: MissingPolicy,
) -> std::io::Result<StreamSummary> {
    let t0 = Instant::now();
    let wide_rd = (graph.raw_dim as usize).clamp(D, MAX_RAW_IN);
    let wide = wide_rd > D;
    let lag_k = lags.min(D);
    if wide && lag_k > 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "--lags cannot be combined with a wide raw encoder (raw_dim={wide_rd}).\nWhy: lag windows are univariate 8-wide features.\nFix: omit --lags or omit --raw-dim."
            ),
        ));
    }
    let mut lag_buf = [0.0f32; D];
    let mut lag_filled = 0usize;
    let mut last_series: Option<f32> = None;
    let mut series_sum = 0.0f64;
    let mut series_n = 0u64;
    let mut last_x = [0.0f32; MAX_RAW_IN];
    let mut x_seen = [false; MAX_RAW_IN];

    let mut rows = 0u64;
    let mut skipped_bad = 0u64;
    let mut missing_imputed = 0u64;
    let mut se_sum = 0.0f64;
    let mut parsed = [0.0f32; MAX_RAW_IN + MAX_HEADS];

    let mut line = String::new();
    let mut br = reader;
    loop {
        line.clear();
        let n = br.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        let trimmed = trimmed.strip_prefix('\u{feff}').unwrap_or(trimmed).trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let got = parse_row_into(trimmed, &mut parsed);
        if lag_k > 0 {
            if got < 1 {
                skipped_bad += 1;
                continue;
            }
            let mut y = parsed[0];
            if !y.is_finite() {
                match policy {
                    MissingPolicy::Skip => {
                        skipped_bad += 1;
                        continue;
                    }
                    MissingPolicy::Hold => {
                        y = last_series.unwrap_or_else(|| {
                            if graph.scaler.count > 0 {
                                graph.scaler.mu_y as f32
                            } else {
                                0.0
                            }
                        });
                        missing_imputed += 1;
                    }
                    MissingPolicy::Mean => {
                        y = if series_n > 0 {
                            (series_sum / (series_n as f64)) as f32
                        } else if graph.scaler.count > 0 {
                            graph.scaler.mu_y as f32
                        } else {
                            0.0
                        };
                        missing_imputed += 1;
                    }
                }
            } else {
                last_series = Some(y);
                series_sum += y as f64;
                series_n += 1;
            }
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
            continue;
        }

        let k = (graph.head_dim as usize).clamp(1, MAX_HEADS);
        if wide && k > 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "wide raw encoder (raw_dim={wide_rd}) supports scalar graphs only (head_dim={k} is multi-head).\nWhy: the wide encoder is a single-output input stage.\nFix: use a scalar graph (omit --head-dim)."
                ),
            ));
        }
        let feat_cols = if wide { wide_rd } else { D };
        let expected = feat_cols + k;
        if got < expected {
            skipped_bad += 1;
            continue;
        }
        if got > expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "CSV row has {got} columns but this graph expects {feat_cols} feature column(s) + {k} target column(s) = {expected}.\nWhy: this graph consumes {feat_cols} raw input column(s){}\nFix: pass {expected} columns per row, use `--raw-dim <9..={MAX_RAW_IN}>` for wider inputs, or use `--lags <K>` for a univariate series.",
                    if wide {
                        " via its wide raw encoder"
                    } else {
                        " (D=8); wider raw input needs `--raw-dim`"
                    }
                ),
            ));
        }
        let mut xf = [0.0f32; MAX_RAW_IN];
        let mut y_vec = [0.0f32; MAX_HEADS];
        let mut target_missing = false;
        for i in 0..feat_cols {
            xf[i] = parsed[i];
        }
        for h in 0..k {
            y_vec[h] = parsed[feat_cols + h];
            if !y_vec[h].is_finite() {
                target_missing = true;
            }
        }
        if target_missing {
            skipped_bad += 1;
            continue;
        }
        let mut imputed_cells = 0u64;
        let mut skip_row = false;
        for i in 0..feat_cols {
            if xf[i].is_finite() {
                last_x[i] = xf[i];
                x_seen[i] = true;
            } else {
                match policy {
                    MissingPolicy::Skip => {
                        skip_row = true;
                        break;
                    }
                    MissingPolicy::Hold => {
                        xf[i] = if x_seen[i] {
                            last_x[i]
                        } else if wide {
                            if graph.raw_count > 0 {
                                graph.raw_mu[i] as f32
                            } else {
                                0.0
                            }
                        } else if graph.scaler.count > 0 {
                            graph.scaler.mu_x[i] as f32
                        } else {
                            0.0
                        };
                        imputed_cells += 1;
                    }
                    MissingPolicy::Mean => {
                        xf[i] = if wide {
                            if graph.raw_count > 0 {
                                graph.raw_mu[i] as f32
                            } else {
                                0.0
                            }
                        } else if graph.scaler.count > 0 {
                            graph.scaler.mu_x[i] as f32
                        } else {
                            0.0
                        };
                        imputed_cells += 1;
                    }
                }
            }
        }
        if skip_row {
            skipped_bad += 1;
            continue;
        }
        missing_imputed += imputed_cells;

        if wide {
            let y = y_vec[0];
            let y_hat = graph.predict_raw(&xf[..wide_rd], wide_rd);
            let err = (y - y_hat) as f64;
            se_sum += err * err;
            graph.update_raw(&xf[..wide_rd], wide_rd, y);
        } else if k > 1 {
            let mut x = [0.0f32; D];
            x.copy_from_slice(&xf[..D]);
            let y_hat = graph.predict_multi(&x);
            let mut mse = 0.0f64;
            for h in 0..k {
                let e = (y_vec[h] - y_hat[h]) as f64;
                mse += e * e;
            }
            se_sum += mse / (k as f64);
            graph.update_multi(&x, &y_vec);
        } else {
            let mut x = [0.0f32; D];
            x.copy_from_slice(&xf[..D]);
            let y = y_vec[0];
            let y_hat = graph.predict(&x);
            let err = (y - y_hat) as f64;
            se_sum += err * err;
            graph.update(&x, y);
        }
        rows += 1;
    }

    let mean_mse = if rows > 0 {
        se_sum / (rows as f64)
    } else {
        0.0
    };

    Ok(StreamSummary {
        rows,
        skipped_bad,
        missing_imputed,
        mean_mse,
        final_nodes: graph.node_count,
        committed_mutations: graph.committed_mutations,
        skill_count: graph.skill_count,
        elapsed_us: t0.elapsed().as_micros() as u64,
    })
}

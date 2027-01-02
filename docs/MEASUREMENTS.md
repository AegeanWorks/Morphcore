# MorphCore Measurements Log

- **Created**: 2027-01-02
- **Purpose**: append-only record of before/after numbers for milestones in
  [ROADMAP.md](ROADMAP.md). The README is near its 52,500-char cap, so detailed tables and
  probe results live here.
- **Caveat**: this host is noisy — the same workload varied `~1.0–2.2 µs/sample` between
  runs on 2027-01-02. Report medians of alternating repetitions (`bench --reps N`) and
  ratios measured in the same session; never gate on a single run.

## P15 baseline (code `99ad623`, P16 docs `e00f837`)

### Functional scoreboard

| Suite | Result |
| :--- | :--- |
| `sealed` (132) | `wins=90`, `mean_ratio=0.861 [0.827..0.896]`, `median=0.948`, `worst_decile=1.108`, `recovery=19.9`, `104.49 ms`, `21,288 B` |
| `sealed --rls` (132) | `wins=86`, `mean_ratio=0.864 [0.829..0.899]`, `median=0.968`, `worst_decile=1.120`, `recovery=28.2`, `88.99 ms` |
| `stress` (33) | `wins=24`, `mean_ratio=0.738`, `worst_decile_ratio=1.099`, `recovery=26.7`, `26.94 ms`, `21,288 B` |
| `stress --rls` (33) | `wins=25`, `mean_ratio=0.736`, `worst_decile_ratio=1.083`, `recovery=41.0`, `26.51 ms` |
| `bench` MSE | `1-comp 0.2634`, `2-multi 0.5029`, `3-overlap 0.1417`, `4-nested 0.7156`, `5-revisit 0.2035`, `6-long 0.4583`, `7-spikes 1.3525` |
| `realdata` | `1-diabetes 3387.2`, `2-co2 0.2064`, `3-sunspots 351.6`, `4-wide 3263.6`; RLS `5/6/7/8` = `3383.1 / 0.2071 / 324.8` |
| `heldout` | `airfoil 16.28`, `nile 22737` |
| `telemetry` | `1-drift 0.6775`, `2-coupled 0.5919` (alt two-graph `0.5262`), `3-lag 3.4840` |
| `memory` | XOR `0.0017`, velocity `0.0073`, delayed-cue (3 steps) `0.0936`, rule-flip `0.0039` |
| `fsm` | parity `100%`, stack `0.1325`, flip `0.0364` |
| `plan` | physics `0.0627`, routing `99%`, avoidance `0.0007` |
| `world` | MPC post-flip `0.0011` (linear/zero-action `16.0`), causal post-intervention `0.0064` (`fixed-nlms 0.0438`) |
| `train` | 22,000 problems in `40.70 ms`; final nodes 6, mutations 74, skills 16 |
| tests | `72` pass; `5/5` gates |

### Wall times (single core, captured 2027-01-02)

`bench 19.34 ms` · `sealed 104.49 ms` · `stress 26.94 ms` · `memory 14.38 ms` ·
`realdata 15.73 ms` · `heldout 7.32 ms` · `telemetry 12.83 ms` · `fsm 2.15 ms` ·
`plan 7.19 ms` · `world 6.82 ms` · `train 40.70 ms`

### Per-sample latency (`bench`, MorphCore)

`1-comp 2018 ns` · `2-multi 2507 ns` · `3-overlap 1266 ns` · `4-nested 2447 ns` ·
`5-revisit 1570 ns` · `6-long 1826 ns` · `7-spikes 1449 ns` (sum `13,083 ns`, mean
`1,869 ns` = `1.87 µs`). `reset-nlms` is `37–39 ns`, `flat-moe` `129–186 ns`.

### Speed audit probes (2027-01-02, temporary `examples/perf.rs`, reverted)

- Split on a trained 4-node graph: `predict ≈ 0.20–0.25 µs`, `update ≈ 1.26–1.65 µs`.
- `hedge_w = 0` (backbone/backward only): `≈ 0.51–0.58 µs/sample`; Hedge active
  `≈ 1.0–1.4 µs/sample`; `new_rls ≈ 0.9–1.3 µs`; `new_recurrent ≈ 1.1–1.9 µs`.
- Prototype fused `step` (one `normalize_x` + `forward` + `rls_phi` + dot shared across
  predict/update, `fwd` reused in `hedge_step` and `learn_normalized`):
  **bit-identical** (`to_bits` equality, MSE diff `0.0`) on 4000-sample linear/nonlinear
  streams for `Graph::new`, `new_rls`, `new_recurrent`; median-of-11 alternating microbench
  speedup `1.04–1.25x` on 4-node graphs (host jitter spread `0.81–1.54x` across repeats).
- Reciprocating `RLS_LAMBDA` division (`* (1.0 / RLS_LAMBDA)` instead of `/ RLS_LAMBDA` in
  the 169-element double loop): displayed `sealed` (`90 / 0.861 / 1.108 / 19.9`) and
  `stress` (`24 / 0.738 / 1.099 / 26.7`) headline metrics identical; full 72-test
  re-verification is part of M0 before promotion.
- Redundant work per default scalar tick while `hedge_w > 0`: 3 forwards, 3 `rls_phi`
  builds, 3 RLS dots, 2 `normalize_x` calls, 26 f64 square roots (`std_x`/`std_y` recomputed
  per call), 169 f64 divisions in `rls_update`. With `hedge_w == 0`: 2 forwards remain.
  M0 targets these directly.

## Milestone log

### M0 — P17: Bit-identical fused predict+update step (2027-01-02) — SHIPPED

- **Task**: `morphcore-m0-fused-hotpath-v1`
- **Change**: `Predictor::step(x, y) -> f32` default = `predict` + `update`; `Graph::step`
  fused scalar override sharing one `x_norm`, `y_norm`, `forward`, `rls_phi` and f64 RLS
  dot across the prediction, Hedge/RLS update and `learn_normalized_with_fwd`;
  `learn_normalized` split into wrapper + `learn_with_fwd`; `rls_update_with_dot`;
  `rls_phi` collects eligible candidates once (≤ `BACKBONE_NODES + K_SELECT = 7`, same
  `(err_ema, index)` order); suites routed through `step` (`stress.rs` shared by
  sealed/stress, `benchmark.rs`, `realdata.rs` scalar, `heldout.rs`, `telemetry.rs` scalar,
  `pomdp.rs`, `fsm.rs`, `world.rs` causal, `stream.rs` scalar, `reasoning.rs` train);
  `stress::eval_model` allocates the recovery error vector only for MorphCore;
  `ns_per_sample` from `as_nanos`; `bench --reps N` (default 5, median of N runs) and
  `bench --json` (`benchmark::run_full_suite_median_with_workers`); `fsm` gains
  `train_step_pred`. Multi-head, wide-raw and `serve` before/after reporting paths are
  unchanged (their predict/update calls are not paired or are variable-length).
- **Functional**: all suite outputs are **bit-identical** to the P15 baseline
  (`mc-m0-base` vs `mc-m0-final` text compare: only the bench footer `| median of 5 reps`
  suffix differs). New `to_bits` tests over 4000-sample linear/nonlinear streams (default,
  `--rls`, recurrent) and NaN/Inf streams pass; `tests`: `74` pass (`72` + 2 new M0 tests).
  `Graph` `21,288 B`, `MCRP0010`, six exact-size tests untouched.
- **Speed** (median of 25 alternating `bench` reps, 15 alternating suite reps, same host,
  P15 binary vs fused binary):

| Bench scenario | P15 ns/smp | fused ns/smp | speedup |
| :--- | ---: | ---: | ---: |
| `1-compositional-shift` | 2134.1 | 1810.4 | 1.18x |
| `2-multi-modal` | 2502.6 | 2113.3 | 1.18x |
| `3-overlapping-switch` | 1287.8 | 1015.5 | 1.27x |
| `4-nested-drift` | 2622.4 | 2292.8 | 1.14x |
| `5-revisit-transfer` | 1799.5 | 1437.5 | 1.25x |
| `6-long-horizon-20` | 1316.4 | 1129.0 | 1.17x |
| `7-stationary-spikes` | 1325.5 | 1079.7 | 1.23x |
| **mean of 7** | **1855.5** | **1554.0** | **1.19x** (min-ratio 1.19x) |

| Suite wall (ms) | P15 median | fused median | ratio | min ratio |
| :--- | ---: | ---: | ---: | ---: |
| `sealed` | 104.13 | 89.93 | 1.16x | 1.13x |
| `stress` | 25.85 | 20.34 | 1.27x | 1.13x |
| `memory` | 13.01 | 11.42 | 1.14x | 1.13x |
| `train` | 44.03 | 35.65 | 1.24x | 1.10x |

- **Gate verdict**: PASS — bit-identical suites; `bench` aggregate `1.19x ≥ 1.10x`; `sealed`
  wall `1.16x ≥ 1.10x`; no scenario regressed (all `≥ 1.14x`); `74` tests pass; state
  unchanged. Perf **target** `≤ 1.0 µs/sample` NOT reached (`1.55 µs/sample`, from `1.86`);
  remaining cost is the Autostep backward's per-weight `exp`, 32-slot forward/closure scans
  on specialist graphs, and 8 `std` square roots in `uncertainty_from_forward`.
- **Dropped**: reciprocal-λ hoist (`* (1.0 / RLS_LAMBDA)` in `rls_update`): full-suite
  outputs and full-precision `--json` bench MSEs identical, but measured `0.96x` on
  `sealed` (no speedup) and not provably bit-identical, so not included; shared `std`
  hoisting deferred.

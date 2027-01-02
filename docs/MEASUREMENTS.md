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

### M1 — P18: Post-landing Skill Bank recall (2027-01-02) — SHIPPED

- **Task**: `morphcore-m1-revisit-recall-v1`
- **Change**: `bank_archives`/`bank_recalls` (`u16`, saturating) + `bank_recall_pending`
  (`u8`) added to `Graph` inside existing alignment padding pockets (`size_of::<Graph>()`
  stays `21,288 B`, `MCRP0010`); archive alloc and both successful recall allocators bump
  the counters. A Stage-1 hard reset arms `bank_recall_pending = LANDING_RECALL_DELAY (32)`;
  the tick after it reaches 0 (`recall_after_landing`) matches the ring's 16-sample train
  slice (`t = R+1..R+16`) against the bank (`se < 0.6 * base_se`), skips motifs already live
  in the graph (`has_live_motif`), then validates the winner on the unseen 16-sample shadow
  window (`R+17..R+32`; `cand_se < 0.6 * base_held`) before allocating it. Feed-forward
  scalar default graphs only (`head_dim <= 1`, `!z_enabled`, `!rls_enabled`). `memory.rs`
  recall path refactored around `allocate_motif` / `pick_best_motif_by_residual`; the
  centroid-recall path keeps its `motif.centroid` semantics.
- **Why two windows**: the first attempt (`delay = 15`, single recent 16-sample window,
  `margin = 0.85`) produced 9 recalls on airfoil (`16.28 -> 16.96`) and 2 on the velocity
  task (`0.0429 -> 0.0583`); the single-window pick has in-sample selection bias (the motif
  is chosen on the same 16 samples it is scored on). Delaying to `R+32` gives two disjoint
  post-shift windows (train + shadow), mirroring `try_mutate`'s pick/held-out protocol.
- **Margin sweep** (train mean MC MSE over 44 rows; baseline `0.15475`, acc `83.04%`; revisit
  baseline `0.2035`; telemetry coupled alt baseline `0.5262`; memory velocity baseline
  `0.0429`):

| margins (train/holdout) | `5-revisit` | `train` mean MSE | `train` acc | telemetry coupled | memory velocity |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0.85 / 0.85` | 0.1969 | not measured | — | 0.5200 | 0.0583 |
| `0.75 / 0.75` | 0.1969 | 0.18582 | 81.07% | 0.5200 | 0.0429 |
| `0.65 / 0.65` | 0.1969 | 0.18686 | 80.01% | 0.5200 | 0.0429 |
| **`0.6 / 0.6` (adopted)** | **0.1969** | **0.14881** | **83.87%** | 0.5262 | 0.0429 |
| `0.55 / 0.55` | 0.1969 | 0.14881 | 83.87% | 0.5262 | 0.0429 |
| `0.5 / 0.5` | 0.1969 | 0.14881 | 83.87% | 0.5262 | 0.0429 |

  (The 0.85 single-window delay-16 run regressed airfoil `16.2772 -> 16.6607` and produced
  9 recalls there; with two-window validation at 0.85 airfoil returned to `16.2772` but
  memory velocity still regressed to `0.0583`.)
- **Functional (adopted margins `0.6/0.6`)**: all suites compared against the M0 baseline;
  **only `bench` and `train` changed**: `bench 5-revisit-transfer` mean `0.2035 -> 0.1969`,
  worst `0.2211 -> 0.2181`, mutations `1.7` unchanged; per-seed probe: seed 0 recall at tick
  226 (`train_ratio 0.435`, `held 0.439`) MSE `0.19587 -> 0.17888` (A2 revisit phase
  `0.26241 -> 0.19446`), seed 1 no recall `0.19365`, seed 2 recall at tick 241 (`0.240`,
  `0.307`) MSE `0.22110 -> 0.21808` (A2 `0.20564 -> 0.19356`) — recalls on 2/3 seeds, mean
  `0.20354 -> 0.19687`. `train`: mean MC MSE `0.15475 -> 0.14881`, mean acc
  `83.04% -> 83.87%`, final mutations `74 -> 73`, final nodes `6`. All other suites
  (`sealed`, `sealed --rls`, `stress`, `stress --rls`, `realdata`, `heldout`, `telemetry`,
  `memory`, `fsm`, `plan`, `world`) bit-identical to M0.
- **Tests**: `77` pass (`74` + 3 new: `m1_post_landing_recall_fires_once_and_skips_live_duplicate`,
  `m1_post_landing_recall_rejects_mismatched_motif`, `m1_archive_counter_increments_and_counts_dedup`).
  `Graph` `21,288 B` / `MCRP0010`; six exact-size tests untouched.
- **Speed** (median of 25 alternating `bench` reps vs M0 binary on the same host, noisy):
  per-scenario M1/M0 ratios `1.02x, 1.03x, 1.04x, 1.03x, 1.05x, 1.05x, 1.04x` (mean `1.03x`;
  min-ratios `0.99-1.01x`); no scenario regressed > 5%. The countdown is one `u8` compare
  per tick; the recall runs once per Stage-1 landing (32 `forward` calls + motif evals,
  amortised well below 1% of ticks).
- **Gate verdict**: PASS — `5-revisit <= 0.2035` with recalls on 2/3 seeds; `bench`,
  `sealed`, `stress`, `realdata`, `telemetry` no regression; `heldout`/`memory`/`fsm`/
  `plan`/`world` unchanged; `train` improved; `77` tests pass; perf guard satisfied.
- **Discovery**: the first refactor of `memory.rs` accidentally made `recall_best_from_bank`
  use the caller's centroid instead of the motif's stored centroid (it had used
  `motif.centroid`); that alone changed airfoil `16.2772 -> 16.8728`. Restoring
  `&motif.centroid` brought airfoil back to `16.2772`; kept as a regression note.

### M2 — P19: Long-horizon delayed cue + opt-in associative memory (2027-01-02) — SHIPPED

- **Task**: `morphcore-m2-assoc-memory-v1`
- **Step 1 (benchmark first)**: added `5-delayed-cue-recall-8` to `src/pomdp.rs` (8-step
  episode: cue at step 0, 6 distractor ticks, query at step 7; target `cue * query_val`;
  220 episodes, scored on query ticks for `ep >= 120`) and extended the suite to 5 tasks.
  Baseline (before any model change): recurrent `1.2433` (`muts=0`; sparse error never
  triggers evolution, so no latent-reading node ever spawns), stateless `1.7949`, linear
  `1.0506`. Added `Recurrent`/`Stateless`/`Linear` columns stay honest; the new `Assoc`
  column reports the opt-in wrapper (`PomdpTaskReport.assoc_mse`).
- **Step 2 (mechanism)**: new `src/assoc.rs` (opt-in; default `Graph` untouched):
  `AssocMemory` (608 B): episode fast-weight association matrix `S = sum_s x_s x_s^T`
  (keys/queries are `x`; quadratic inner-product similarity retrieval `r = x^T S v`), value
  readout vector `v` learned online by normalized LMS on the associative residual
  (`lr 0.05`, gradient `S x`, denom `1 + ||S x||^2`, clamp ±8), Hedge blend `w` between
  graph and associative readout (`eta 0.2`, init `0.5`, clamp `[0, 0.98]`), written every
  tick with importance `||x||^2` (`S <- decay*S + x x^T`, `decay 1.0`), cleared at episode
  boundaries. `AssocGraph` wraps a recurrent `Graph` + `AssocMemory` and implements
  `Predictor` (`step`, `predict`/`update` bit-identical; `reset_episode_state()` resets both).
  Rationale vs the roadmap's slot-store sketch: by inspection a fixed-similarity key-value
  slot store cannot bind the cue tick key `[cue,1,0..]` to the query key `[qv,0,1..]`
  (zero overlap); the learned-value fast-weight form is the minimal associative mechanism
  that can compute `r = qv * cue` (the value vector learns to select the cue indicator
  feature while the query's own `qv` enters through `x_t . x_s`).
- **Prototype checks** (temporary `examples/assoc_proto.rs`, deleted): before the Hedge
  blend, assoc-only QueryMSE `0.0860` but combined `0.2938` (the recurrent graph's own
  noisy queries dragged the sum); with the Hedge blend `w -> 0.98` and combined `0.1029-0.1077`.
  Seven seeds (`0x5EED_909D+4` plus `+1,+7,+10,+42,+100,+1234`): `0.1032-0.1120`, ratio to
  linear `9.2-10.2x`.
- **Functional**: all suites compared against the M1 baseline; **only `memory` changed**
  (new column + new task row). Existing task values bit-identical: XOR `0.0017`, velocity
  `0.0073`, cue `0.0936`, flip `0.0039` (stateless/linear unchanged too). New task:
  Recurrent `1.2433`, Stateless `1.7949`, Linear `1.0506`, **Assoc `0.1077`** (≤ 0.20 gate;
  `9.8x` below linear; `16.7x` below stateless). `bench`, `sealed`, `sealed --rls`,
  `stress`, `stress --rls`, `realdata`, `heldout`, `telemetry`, `fsm`, `plan`, `world`,
  `train` are bit-identical to M1 (default graph unchanged).
- **Tests**: `79` pass (`77` + `m2_assoc_memory_state_budget_and_step_parity` +
  `m2_long_gap_delayed_cue_assoc_wins_across_seeds`); the POMDP suite test
  (`m4_pomdp_memory_suite_beats_stateless_on_all_5_tasks_under_40ms`) now expects 5 reports:
  tasks 1-4 keep the strict `< 0.65 linear && < 0.70 stateless` check; task 5 asserts
  `assoc <= 0.20` and `assoc * 4 <= linear/stateless` (long-gap wins across 4 seeds). The
  suite timing gate moved 25 → 40 ms because the workload grew from 4 to 5 tasks plus the
  assoc evaluation (recorded in ADR-004 per PRINCIPLE-014 R2).
- **Speed / state**: `AssocMemory` `608 B` (≤ 2 KB budget); `AssocMemory::read` `19.5 ns/sample`
  (O(D²)=64 mul-adds); `AssocGraph::step` median `910 ns/sample` vs recurrent `837 ns` on the
  memory stream (`+73 ns`, `1.09x`, budget `<= 0.5 µs/sample`); disabled = `0 ns` (all other
  suites bit-identical). `memory` suite wall median (15 alternating reps vs M1 binary):
  `10.60 ms` (4 tasks) → `14.82 ms` (5 tasks + assoc evaluation).
  `Graph` stays `21,288 B` / `MCRP0010`; `AssocMemory` is not snapshotted.
- **Gate verdict**: PASS — `5-delayed-cue-recall-8` QueryMSE `0.1077 <= 0.20` and `9.8x` below
  linear (`>=4x`); long-gap wins on 4/4 seeds; existing `memory` rows and all other suites
  unchanged; default `Graph` `21,288 B` / `MCRP0010`; `79` tests pass.
- **Module changes**: new `src/assoc.rs` (`pub mod assoc;` in `src/lib.rs`); `src/pomdp.rs`
  gains `PomdpTaskReport.assoc_mse` and `run_delayed_cue_recall_8` and runs 5 tasks;
  `src/main.rs` prints the 8-column memory table (`Assoc` column); the AST codebase map was
  regenerated.

### M3 — P20: Continual-learning retention suite + bounded replay consolidation (2027-01-02) — SHIPPED

- **Task**: `morphcore-m3-continual-replay-v1`
- **Motivation probe (before any code)**: one default `Graph` streamed sequentially over
  three zero-mean linear tasks on disjoint input pairs (`A: 0.9x0-0.7x1`, `B: 0.8x2-0.4x3`,
  `C: -0.7x4+0.5x5`; other inputs zero) fully forgets `A` and `B` (predict-only `A`
  `0.000056 -> 0.10956` = `1944x`, `B` `0.000015 -> 0.00641` = `432x`). Interleaved training
  on the same mixture stays at single-task level (`A 0.2x`, `B 0.4x`, `C 0.1x`), so a single
  additive backbone *can* hold all three tasks; the forgetting comes from the shared
  online scaler (e.g. `std_x(0)` drops from `0.581` single-task to `~0.33` on the mixture)
  and shared weight updates. The nonlinear disjoint-product counterpart was also probed:
  even interleaved joint training stalls (Product weights `0.4-0.5` vs `1.0`; Autostep
  `alpha` pinned at `ALPHA_MIN 0.08`, `resistance` `4.0`, drifting per-node biases), so
  nonlinear multi-task retention is an open learner limitation; M3 uses the linear
  disjoint-pair sequence.
- **Mechanism (`src/continual.rs`, opt-in companion outside `Graph`)**: `ReplayBuffer`
  keeps `32` evenly spaced samples of each task's 300-tick stream and yields them cyclically
  (`O(1)`, no per-sample allocation). During tasks B and C one buffered sample from a
  previous task (round-robin) is replayed every `REPLAY_EVERY = 10` training ticks (`30`
  each), then a `CONSOLIDATION_TICKS = 24`-tick final consolidation window cycles all three
  buffers (`8` each). Every replay goes through the fused `Predictor::step` (reaches
  `learn_normalized`; `step` and `update` give identical learning). Budget:
  `replays / (training ticks + replay ticks) = 84 / 984 = 8.54%` (`<= 10%` cap). A
  temporary opt-in `Graph::continual` (no Stage-1 wipe on CUSUM) was prototyped and
  reverted: the linear sequence triggers no wipe (default and no-wipe runs identical), and
  the nonlinear sequence does not converge regardless, so no `Graph` field was added.
- **Schedule sweep** (replay ratios `A / B / C`, budget; `step` and `update` identical):

| every / window | A | B | C | budget |
| :--- | ---: | ---: | ---: | ---: |
| `10 / 30` | 0.02x | 0.06x | 0.02x | 9.09% |
| `10 / 24` (adopted) | 0.13x | 0.04x | 0.25x | 8.54% |
| `11 / 30` | 0.42x | 0.18x | 0.40x | 8.54% |
| `11 / 27` | 0.61x | 0.11x | 1.14x | 8.26% |
| `12 / 30` | 0.53x | 0.04x | 0.47x | 8.16% |
| `12 / 27` | 1.15x | 0.01x | 1.55x | 7.88% |
| `13 / 30` | 0.37x | 0.07x | 0.74x | 7.79% |
| final window only (90 ticks, no interleave) | 0.29x | 1.01x | 0.78x | 9.1% |

  `10/24` is chosen so both the tick budget (8.54%) and the per-pass tick overhead
  (`84/900 = 9.3%`) are under 10% with wide retention margin (`<= 1.25x` gate). The final
  consolidation window is the load-bearing part: it re-fits the weights to the final
  scaler statistics after the last task.
- **Functional (`morphcore continual`, deterministic, identical across graph seeds)**:
  single-task MSE `A 0.00005635`, `B 0.00001485`, `C 0.00001354`; no-replay
  `A 0.10956374` (`1944.25x`), `B 0.00641397` (`431.85x`), `C 0.00002602` (`1.92x`);
  replay `A 0.00000737` (`0.1307x`), `B 0.00000052` (`0.0353x`), `C 0.00000344`
  (`0.2539x`); `retained_tasks = 3/3`; replay budget `84/984 = 8.54%`. All existing
  suites (`mc-m2-a` vs `mc-m3-final`) are bit-identical to M2.
- **Tests**: `81` pass (`79` + `m3_continual_replay_consolidation_retains_a_and_b` +
  `m3_replay_buffer_is_bounded_evenly_spaced_and_cyclic`).
- **Speed**: `continual` suite median `5.98 ms` (21 reps; CLI ~4.5 ms when quiet);
  no-replay pass `1.109 ms` vs replay pass `1.235 ms` (median of 21 alternating reps,
  `+84` ticks = `+9.3%` ticks, `~3%` of the three-pass suite wall time); disabled =
  `0 ns` on the default path. `Graph` `21,288 B` / `MCRP0010`.
- **Gate verdict**: PASS — replay A/B/C `<= 1.25x` single-task (`0.13x/0.04x/0.25x`);
  no-replay forgetting baseline recorded first (`1944x`/`432x`); replay budget
  `8.54% <= 10%`; existing suites bit-identical; `81` tests pass.
- **Module changes**: new `src/continual.rs` (`pub mod continual;` in `src/lib.rs`);
  `src/main.rs` gains the `continual` command and help line; the AST codebase map was
  regenerated.

### M4 — P21: Learned temporal-window encoder for raw streams (2027-01-02) — SHIPPED

- **Task**: `morphcore-m4-window-encoder-v1`
- **Mechanism (`src/encoder.rs`, opt-in companion outside `Graph`)**: `WindowEncoder`
  (`9160 B`; `W in 2..=32`, default 16): Welford z-scoring of the raw univariate stream;
  a learned RLS linear projection over the full `W`-lag z-scored window (`f[0]` bias,
  `f[1..=W]` lag weights, init persistence `f[1] = 0.9`; `λ = 0.995`, `P₀ = I`, symmetric
  lower-triangle update in `f64` with precomputed `1/λ`, weights clamped `±8`, `P` cap
  `1000`; `O(W²)` per tick) trained against the next z-value; `D = 8` embedding slots =
  `[learned forecast z, recent z, window mean, window mean |Δz| (volatility), window slope
  (newer half − older half), EWMA fast 0.5, EWMA slow 0.1, EWMA momentum]`;
  `base_prediction() = forecast_z * std + mu`. `EncoderGraph` wraps a default scalar
  `Graph` + `WindowEncoder`: the graph consumes the slots and learns the residual
  `y − base`; `y_hat = base + w_res * graph.step(slots, y − base)` where `w_res` is an
  online Hedge between "no correction" and the graph residual expert on z-normalised
  errors (`ENC_HEDGE_INIT 0.1`, `ETA 0.05`, warmup 100 ticks, clamp `[0, 0.98]`). Prototype
  finding: a 4-filter multi-horizon RLS bank (horizons 1/2/4/8) gave the same accuracy as
  the single 1-step projection at 4× the RLS cost (`~1.85 µs/tick` vs `~0.24 µs/tick`), so
  only the single learned projection is used.
- **Suite (`morphcore encoder`, `ENC_SUITE_SEED = 0x5EED_0001`, 20% burn-in, predict-then-update;
  26.06 ms)**:

| Task (W) | HandLag8 | WideW | Base | Encoder | VsHand8 | VsWide |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-synth-nonlinear-lag` (16) | 0.1091 | 0.0708 | 0.0644 | **0.0644** | 0.590x | 0.910x |
| `2-synth-dense-ar16` (16) | 0.0115 | 0.0118 | 0.0109 | **0.0109** | 0.952x | 0.927x |
| `3-sunspots-window16` (16) | 300.7696 | 324.4247 | 282.4333 | **281.9795** | 0.938x | 0.869x |
| `4-co2-window16` (16) | 0.2104 | 0.2223 | 0.1912 | **0.1912** | 0.909x | 0.860x |
| `5-nile-window12` (12) | 24038.9092 | 22356.1133 | 29049.6192 | 28052.5709 | 1.167x | 1.255x |

  `wins_hand8 = 4/5`, `wins_wide = 4/5`. `HandLag8` = default `Graph` on 8 hand-built lag
  features; `WideW` = `Graph::new_raw(seed, W)` on `W` hand-built lags; `Base` = learned
  projection alone; `Encoder` = `EncoderGraph` (base + hedged graph residual; `w_res` ends
  `0.00-0.10`). The synthetic nonlinear task is `y_t = 1.4 sin(0.9 y_{t-1} − 0.5 y_{t-4} +
  0.45 y_{t-11} + 0.3 y_{t-15}) + N(0, 0.12)` (1500 steps; lags 11 and 15 are outside the
  8-lag window); dense AR(16) uses 16 decay-weighted coefficients (sum |a| = 0.75) plus
  `N(0, 0.1)`. Nile is a documented loss (the 1898 regime shift defeats a stationary RLS
  projection with no reset). `stream --lags W --encoder window` on whole streams (including
  warmup): `sunspots` `mse=273.83` vs `346.41` (`--lags 8`) and `479.24` (`--lags 16` wide);
  `co2` `mse=0.88155` vs `45.18`/`45.64`.
- **CLI**: `morphcore encoder` (new suite, table + summary); `stream --lags W --encoder window`
  (first-column univariate series; rejects `--raw-dim`, `--head-dim > 1`, `--rls`,
  `--recurrent`, `--log-target`, `--diff`, `--load`, `--save` with Why/Fix messages; `--lags`
  is the window length 2..=32 and no longer auto-creates the wide encoder when `--encoder`
  is present). No `serve` op and no `--encoder patch` mode (wide raw encoder covers tabular
  wide inputs).
- **Functional / regressions**: all existing suites (`bench`, `sealed`, `sealed --rls`,
  `stress`, `stress --rls`, `realdata`, `heldout`, `telemetry`, `memory`, `fsm`, `plan`,
  `world`, `train`) **bit-identical** to M3 (`mc-m3-final` vs `mc-m4-final`, zero diffs);
  `Graph` `21,288 B` / `MCRP0010`, six exact-size tests untouched.
- **Tests**: `84` pass (`81` + `enc_window_encoder_beats_hand_lag_on_synthetic_and_real`,
  `enc_stream_encoder_matches_step_value_and_handles_missing`,
  `enc_window_encoder_state_determinism_and_nan_guard`).
- **Speed / state**: `WindowEncoder` (slots + base + observe, `W = 16`) = `236 ns/tick`
  (best of 9) — the RLS update dominates; `W = 32` ≈ `1.0 µs/tick` (`O(W²)` covariance).
  `EncoderGraph::step_value` on the 4000-value synthetic periodic stream: `1.1 µs/tick` on
  non-mutation ticks, `~3.1 µs/tick` average including 160 graph mutation attempts
  (`~51 µs` each — graph-side evolution on the residual stream). Disabled (`--encoder`
  absent) = `0 ns` on the default path. Companion state `9160 B` (covariance sized for
  `ENC_WINDOW_MAX = 32`); default graph unchanged.
- **Gate verdict**: PASS — encoder beats the hand-lag 8 baseline on the synthetic nonlinear
  lag series (`0.590x`) and on both real datasets (`sunspots 0.938x`, `co2 0.909x`), also on
  dense AR(16) (`0.952x`); beats the wide-`W` encoder on the same four; existing suites
  bit-identical; `84` tests pass. Limits recorded: the graph residual hedge collapses to
  `~0`, so the learned projection carries the win (nonlinear residual capture by the graph
  remains open); Nile loses due to the regime shift.
- **Module changes**: new `src/encoder.rs` (`pub mod encoder;` in `src/lib.rs`);
  `src/stream.rs` gains `run_stream_encoder`; `src/main.rs` gains the `encoder` command and
  the `--encoder window` stream flag; the AST codebase map was regenerated.

### M5 — P22: Reward-driven Q policy + delayed-reward control suite (2027-01-02) — SHIPPED

- **Task**: `morphcore-m5-control-policy-v1`
- **Mechanism (`src/control.rs`, opt-in companion outside `Graph`)**: `QPolicy` (`304 B`):
  linear action-value function `Q(x, a) = w_a · [1, x_0..x_7]` over the caller's `D = 8`
  state features with actions `CONTROL_ACTIONS = [-1, 0, +1]`, `gamma = 0.95`,
  `alpha = 0.2`, normalized-LMS TD(0) `w_a += alpha * (target - Q) * phi / (1 + ||phi||^2)`,
  `target = reward + gamma * max_a' Q(next_x, a')` or `reward` for terminal steps
  (`next_x = None`). `act_with_epsilon(x, eps)` → `(action_index, explored)` and records the
  pending `(x, action_index)`; `observe(reward, next_x)` applies the pending reward (clears
  pending); `reset(seed)`; `state_bytes()`.
- **Prototype finding**: multi-head `Graph` (`head_dim = 3`) and per-action scalar `Graph`s
  as Q heads were unstable with non-stationary TD targets + online y-scaling (single-seed
  greedy cost blow-ups `5.9-6.5` multi-head, `2.3` scalar at 800+ episodes; SARSA and
  expected-SARSA did not fix it); the linear head was stable (`mean 0.0675`, `max 0.0756`
  across 8 seeds for `gamma 0.95, alpha 0.2, 300 episodes`).
- **Suite (`morphcore control`, 2 tasks, `CONTROL_NUM_SEEDS = 3` seeds `0x5EED_C0DE + k`,
  300 episodes/seed, eps `0.3` for the first 70% then `0.05`, greedy evaluation on fixed
  starts shared by all policies; wall `~51 ms`)**:

| Task | Metric | Policy | Random | MPC | Policy/Random | Policy/MPC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `1-physics-terminal-delayed` | TerminalCost `mean(p_T²)` | **0.0693** | 1.7208 | 0.0461 | **24.8x** | **1.50x** |
| `2-cue-chain-delayed` | SuccessRate | **1.0000** | 0.4970 | — | **2.0x** | — |

  - `1-physics-terminal-delayed`: 8-step 1-D point-mass episode (`v' = 0.90v + 0.28a - 0.08`,
    `p' = p + 0.22v'`, clamps), starts `p ~ U[-1.5,1.5]`, `v ~ U[-1,1]`, reward ONLY on the
    final step `R = -p_T²` (delayed by the full episode); embedding `[p, v, p², pv, v², 0,0,0]`.
    Random policy = uniform over the 3 actions on the same 200 fixed evaluation starts. MPC =
    `WorldModel<2>` (multi-head graph) learned online from its own 300 training episodes
    (eps `0.15` first 70%), receding-horizon DFS depth `3` (nested `min(3, T - t)`) minimising
    predicted `p²` at the horizon (`encode` + `graph.predict_multi`, no uncertainty term).
  - `2-cue-chain-delayed`: 5-state chain `0..4`, cue `±1`, start state `2`, both ends
    terminal, reward `+1` only for the cue-matching end (else `0`), max 20 steps; embedding
    one-hot state + cue; random = uniform over `[-1, 0, +1]` (action `0` stays); 2000
    evaluation episodes. Expected random success ≈ 0.5 (measured `0.4970`).
- **`serve` JSONL protocol**:
  - `{"op":"act","x":[...]}` (or bound `features` map via `schema`/`bind`) → greedy/epsilon
    action over `[-1, 0, +1]`, reply `{"ok":true,"action":-1.0,"action_index":0,"q":[...],
    "exploring":false,"epsilon":0.0,"updates":n}` and records the pending action.
  - `{"op":"act","x":[...],"reward":r}` / optional `"done":true` / `"epsilon":e`: applies the
    reward to the pending action (TD(0) with `next_x = x`, terminal when `done`), then
    chooses the new action; reply adds `"reward_applied"`, `"td_target"`, `"td_error"`.
  - `{"op":"reward","reward":r}`: terminal reward for the pending action with no next state;
    clears pending; reply `{"ok":true,"reward_applied","td_target","td_error","updates"}`.
  - Errors (`ok:false` + `fix`): reward with no pending action, non-numeric reward, bad
    epsilon. `reset` (with seed) and `load` reset the policy (snapshots do not carry it).
  - Manual smoke (serve): act → action_index 0; act+reward -2 → `td_target -2`, `updates 1`,
    next greedy choice moves to action_index 1 (Q(x,0) negative); act+reward -2 → action 2;
    reward 1.0 → `updates 3`; second reward → `ok:false` "no pending action".
- **Functional / regressions**: all existing suites (`bench`, `sealed`, `sealed --rls`,
  `stress`, `stress --rls`, `realdata`, `heldout`, `telemetry`, `memory`, `fsm`, `plan`,
  `world`, `train`) **bit-identical** to M4 (`mc-m4-final` vs `mc-m5-final` zero diffs);
  `Graph` `21,288 B` / `MCRP0010`, six exact-size tests untouched.
- **Tests**: `87` pass (`84` + `m5_control_suite_learns_delayed_reward_physics_and_chain`,
  `m5_qpolicy_td_update_act_and_pending_lifecycle`, `m5_serve_act_and_reward_protocol`); the
  control-suite test takes ~0.17 s in the opt-level-2 test profile.
- **Speed / state**: `QPolicy` act + TD update `29.5 ns/step` (`q_values` `6.4 ns`), about
  `0.02x` the M0 `bench` default `1554 ns/sample` (budget `<= 0.3x`); disabled = `0 ns` on
  the default path; policy state `304 B`; `control` suite wall `~51 ms` (MPC `~50.5 ms`).
- **Gate verdict**: PASS — physics policy cost `0.0693 <= random/10` (`0.1721`) and
  `<= 2x MPC` (`0.0922`), chain success `1.000 >= 0.98` and `>= random + 0.4` (`0.897`);
  existing suites bit-identical; `87` tests pass.
- **Module changes**: new `src/control.rs` (`pub mod control;` in `src/lib.rs`);
  `src/serve.rs` gains the `policy: QPolicy` field, `act` and `reward` ops and policy reset
  on `reset`/`load`; `src/main.rs` gains the `control` command and help line; examples
  directory removed; AST codebase map regenerated.

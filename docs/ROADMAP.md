# MorphCore Brain-Like Roadmap

- **Date**: 2027-01-02
- **Status**: M0 (P17) shipped (ADR-002); M1 (P18) shipped (ADR-003); M2 (P19) shipped (ADR-004); M3 (P20) shipped (ADR-005); M4 (P21) shipped (ADR-006); M5 (P22) shipped (ADR-007); M6 (P23) planned — see `docs/MEASUREMENTS.md` for all results
- **Goal**: move MorphCore from a compact online adaptive predictor to a brain-like learner —
  one that *represents* raw streams, *remembers* over long horizons and revisits, *retains*
  across tasks, and *acts* from reward — while staying **lightning fast**: L1-resident,
  deterministic, zero-dep, sub-microsecond per-sample default path.

This document is a working plan, not part of the measured contract. Every milestone is
pre-registered here with its hypothesis, acceptance gate, performance budget and rollback
before any code is written (the P14–P16 round established the negative-space discipline).

## 0. Verified starting point (P15 final code `99ad623`; P16 docs `e00f837`; audits 2027-01-02)

**What already exists — do not rebuild (audited against `src/`, Cargo files and captured P15
outputs on 2027-01-02):**
- Online single-pass scalar regression over `D = 8` inputs (`MAX_RAW_IN = 32` wide encoder);
  `Graph` = `21,288 B` (`<= 24 KiB` cap, enforced by a `const` assert and six exact
  `size_of::<Graph>() == 21_288` tests), `#[repr(C)]`, snapshot magic `MCRP0010`
  (`snapshot.rs:10`); `Cargo.toml` `[dependencies]` is empty and `Cargo.lock` lists only
  `morphcore` — zero dependencies confirmed.
- Shallow basis DAG: 6 bases (Linear, Abs, TanhLut, Product, Threshold, Sin), `MAX_NODES = 32`,
  `FANIN = 2`, `MAX_EDGES = 128`, depth `<= 2` (`plasticity.rs:84`); structural mutation with
  ridge residual-projection init and held-out acceptance (`evolver.rs`, `plasticity.rs`).
- Mixed 13-dim RLS readout (8 inputs + 4 node activations + bias, `RLS_DIM = 13`, `RLS_K = 4`)
  blended with the backbone by a Hedge weight; P15 caps the down-step on feed-forward graphs
  and reopens the readout on strong-surprise Stage-1 resets; pure `--rls` path unchanged.
- Gated recurrent working memory: 4 latent registers (`LATENT_DIM = 4`), diagonal RTRL and
  eligibility traces (`learner.rs:454-522`); `pomdp.rs` memory suite.
- Miniature episodic memory: 16-slot Skill Bank (`SKILL_BANK_CAP = 16`) of 1–2-node
  `SkillMotif`s. Archive call sites: surprise reset (`learner.rs:1209`), Stage-1 hard reset
  (`learner.rs:1624`), room eviction (`evolver.rs:713`) and mutation acceptance
  (`evolver.rs:1169`). Recall (`recall_best_from_bank` / `recall_best_by_residual[_cached]`,
  `memory.rs`) is called **only** as mutation candidate 3 (`evolver.rs:897`), never on a
  clean Stage-1 landing. Tier-2 per-node plasticity resistance gating (`memory.rs:10-23`).
- Shared-trunk multi-head (`K <= 4`, `MAX_HEADS = 4`) world model (`world.rs`) and per-tick
  receding-horizon DFS MPC lookahead `H <= 3` (`world.rs:257`, `planner.rs:208`); FSM
  `StateMachineLearner` (`fsm.rs`).
- Suites: `bench` (7 scenarios × 3 seeds × 5 models = 35 rows), `sealed` (11 families × 12
  seeds = 132), `stress` (11 families × 3 seeds = 33), `telemetry`, `realdata`, `heldout`,
  `memory` (4 tasks), `fsm`, `plan`, `world`, `train` (11 reasoning tasks), `swarm`, `stream`,
  `serve` (JSONL ops: `predict`, `teach`, `schema`, `bind`, `save`, `load`, `reset`), `chat`
  (English-intent REPL over graph ops, optional external LLM voice box), `inspect`
  (`explain_prediction` is exposed through `serve`/`chat`, not as a CLI command); `--workers`
  fans independent tasks/rollouts only (`parallel.rs`).

**Baseline scoreboard to guard (must not regress unless a milestone names it):**

| Suite | Result |
| :--- | :--- |
| `sealed` (132) | `wins=90`, `mean_ratio=0.861 [0.827..0.896]`, `worst_decile=1.108`, `recovery=19.9`, 104 ms, `21,288 B` |
| `sealed --rls` (132) | `wins=86`, `mean_ratio=0.864`, `worst_decile=1.120`, `recovery=28.2` |
| `stress` (33) | `wins=24`, `mean_ratio=0.738`, `worst_decile_ratio=1.099`, `recovery=26.7`, 27 ms |
| `stress --rls` (33) | `wins=25`, `mean_ratio=0.736`, `recovery=41.0` |
| `bench` (7×3 seeds) | `1-comp 0.2634`, `2-multi 0.5029`, `3-overlap 0.1417`, `4-nested 0.7156`, `5-revisit 0.2035`, `6-long 0.4583`, `7-spikes 1.3525` (all better than `reset-nlms`) |
| `realdata` | `diabetes 3387.2`, `co2 0.2064`, `sunspots 351.6`, `wide 3263.6`; RLS tasks `3383.1 / 0.2071 / 324.8` |
| `heldout` | airfoil `16.28`, nile `22737` |
| `telemetry` | drift `0.6775`, coupled `0.5919` (alt `0.5262`), lag `3.4840` |
| `memory` (recurrent) | XOR `0.0017`, velocity `0.0073`, delayed-cue (3 steps) `0.0936`, rule-flip `0.0039` |
| `fsm` / `plan` / `world` | parity 100%, stack `0.1325`, flip `0.0364`; physics `0.0627`, routing 99%, avoidance `0.0007`; MPC `0.0011`, causal `0.0064` |
| tests | 72 pass; 5/5 gates |

**Speed baseline (P15 final, captured 2027-01-02 on this host):**

| Metric | P15 final |
| :--- | :--- |
| `bench` ns/sample (MorphCore, 7 scenarios) | `1-comp 2018`, `2-multi 2507`, `3-overlap 1266`, `4-nested 2447`, `5-revisit 1570`, `6-long 1826`, `7-spikes 1449` (vs `reset-nlms` `37–39`, `flat-moe` `129–186`; full bench suite `19.34 ms`) |
| suite wall times (single core) | `sealed 104.49 ms`, `stress 26.94 ms`, `memory 14.38 ms`, `realdata 15.73 ms`, `heldout 7.32 ms`, `telemetry 12.83 ms`, `fsm 2.15 ms`, `plan 7.19 ms`, `world 6.82 ms`, `train 40.70 ms` (22,000 problems) |
| measured split (4-node default graph, noisy host, median of alternating reps; probe-reverted) | `predict ≈ 0.20–0.25 µs`, `update ≈ 1.26–1.65 µs` per sample; backbone-only (`hedge_w = 0`) `≈ 0.51–0.58 µs/sample`; Hedge-on `≈ 1.0–1.4 µs/sample`; `new_rls` `≈ 0.9–1.3 µs`; `new_recurrent` `≈ 1.1–1.9 µs` |
| host noise | same workload varied `≈ 1.0–2.2 µs/sample` between runs; one 11-rep alternating median showed `0.81–1.54x` spread on a 1.04–1.25x fused/no-fused ratio — **gates must use median-of-N and ratios, not single runs** |

**Known gaps with evidence (corrected by the 2027-01-02 audit):**
- `bench 5-revisit-transfer 0.2035`: **no recall counter exists in the current build**, so
  whether the Skill Bank fires on revisits is unmeasured. A reverted P11 M4 probe reported `0`
  recalls for its *regime-archive* probe (`README.md:225`) — that is a different mechanism from
  the Skill Bank and must not be cited as a Skill Bank result. Code inspection confirms
  `recall_best_by_residual[_cached]` is reachable only as mutation candidate 3
  (`evolver.rs:897`), and no recall is attempted on a clean Stage-1 landing without a mutation.
  M1 instruments first, then fixes the trigger.
- Delayed-cue recall is 3 steps (`pomdp.rs:121`: cue at step 0, two distractors, query at
  step 3). The recurrent state is 4 latent dims; the 64-sample ring (`RING_CAP = 64`,
  `SHADOW_WINDOW = 16`) is only a mutation/held-out evaluation buffer, not a prediction
  memory — nothing in the readout path holds a cue over tens of ticks.
- Sealed `8-lags` (`8%` wins, ratio `1.03`) and `11-periodic-switch` (`0%`, ratio `1.07`); stress
  `8-lags` (`0%`) and `11-periodic-switch` (`0%`) remain the unresolved linear-dynamics families.
- No learned representation: inputs must be hand-fed as `D` normalized floats (or packed by
  `typed_input`'s schema); `stream --lags` builds lag windows outside the model.
- No reward signal or learned policy: `world`/`plan` train a supervised dynamics model and run
  per-tick receding-horizon DFS MPC with a hand-written cost (`world.rs:256` adds heuristic
  exploration noise; `planner.rs:34`); nothing learns from reward.
- No cross-task retention benchmark exists. A Stage-1 reset archives some specialists to the
  Skill Bank and wipes the rest (`learner.rs:1624`), and plasticity resistance is per-node only
  (`memory.rs:10-23`); whether task A degrades after task B is unmeasured.

**Constraints carried by every milestone:** zero external crates; default `Graph` stays
`21,288 B` and `MCRP0010` (any larger state is an opt-in graph/companion struct with its own
magic via ADR); all existing suites compared before/after; README <= 52,500 chars; full
Phase 4 gates and `aikit check morphcore` clean.

**Audit findings affecting execution (2027-01-02):**
- `README.md` is **52,440 / 52,500 chars** (60 chars headroom), so the old "README section +
  measurements" step cannot fit a new table. Milestone measurements go in
  `docs/MEASUREMENTS.md` (tracked, tree-listed via `docs/`) and the README gets at most a
  one-line pointer or a trim-compensated edit.
- `size_of::<Graph>() == 21_288` is asserted in six tests (e.g. `tests/unit_tests.rs:1615`,
  `:2065`, `:2101`, `:2123`, `:2461`, `:2873`). Adding a `u8` to the tail fits existing padding
  (measured in the P16 probe), but there is only a few bytes of padding — small counters/flags
  can fit, a key-value memory cannot. Anything larger must live outside `Graph` (session wrapper
  or opt-in graph) or all exact-size tests and the contract must be updated by ADR.
- `serve` JSONL ops today are `predict`, `teach`, `schema`, `bind`, `save`, `load`, `reset`
  (`serve.rs:417-919`); `act`/`reward` (M5) and `consolidate` (M3) are new protocol ops and
  need schema docs + README/protocol notes in the same milestone.
- `bench` has only 3 seeds per scenario (`SEED_COUNT = 3`), and `sealed`/`stress` have no
  "regime-revisit" family; revisit work must target `bench 5-revisit-transfer`.

**Speed audit (2027-01-02, verified against `learner.rs`, `scaler.rs`, `benchmark.rs`, `stress.rs`):**
- Hot path: `benchmark.rs:194,204` and `stress.rs:397,409` (shared by `sealed` + `stress`)
  call `model.predict(&x)` then `model.update(&x, y)` per sample; the `Predictor` trait
  (`lib.rs:154-167`) has no fused `step`.
- Per default scalar tick **while the Hedge readout is active (`hedge_w > 0`)** this
  executes **3 forward passes** (`predict` → `forward`; `hedge_step` → `forward` at
  `learner.rs:1330`; `learn_normalized` → `forward` at `learner.rs:1563`), **3 RLS feature
  builds** (`rls_phi`: `predict` path via `scalar_readout_norm`; `hedge_step` via
  `rls_predict_norm` at `:1332`; direct `rls_phi` at `:1333`), **3 RLS dot products**
  (`rls_predict_norm` twice + `rls_update` recomputing `y_hat` at `:1346-1350`), **2
  `normalize_x`** calls plus `normalize_y`/`unscale_y`, and **8 `std_x`/`std_y` square roots
  per normalize/uncertainty call** (`scaler.rs:34-42` has no cached std;
  `uncertainty_from_forward` at `learner.rs:565-573` adds 8 more `sqrt`). After the weight
  collapses to 0 (`hedge_w == 0`) the RLS work drops to zero but **2 forwards remain**
  (`predict` + `learn_normalized`), so fusion still saves one forward on every tick.
- `rls_update` runs **169 f64 divisions** by `RLS_LAMBDA` in its inner double loop
  (`learner.rs:1432`). Prototype hoist to `inv_lambda = 1.0 / RLS_LAMBDA` gave identical
  displayed `sealed`/`stress` headline metrics (`90/0.861/1.108/19.9`, `24/0.738/1.099/26.7`);
  must be re-verified against all 72 tests and every suite in M0.
- Prototype fused `step` (one `normalize_x`/`forward`/`rls_phi`/dot shared between prediction
  and update, reusing `fwd` in `hedge_step` and `learn_normalized`) verified **bit-identical**
  (`to_bits` equality, MSE diff `0.0`) on 4000-sample linear/nonlinear streams for
  `Graph::new`, `new_rls` and `new_recurrent`; median-of-11 alternating microbench showed
  `1.04–1.25x` on 4-node hedge-active graphs. The 4-node graph is cheap, so the largest
  fusion gains should appear on specialist-bearing tasks (`telemetry`, `sealed` shifts) where
  `select_active`/forward/backward scan up to 32 nodes per pass — measure there in M0.
- `benchmark.rs:219-230` computes `ns_per_sample` from `as_micros()` (1 µs quantisation per
  model×scenario run); `evaluate_model` allocates `errs: Vec<f64>` for every baseline too
  though only MorphCore uses it (`stress.rs:390-414`). Both fixed in M0.
- `select_active` (`learner.rs:100-164`) runs a top-4 centroid prefilter over active
  specialists (up to 28 slots × 8-dim `dist2`) on every `forward` — 3× per tick today, 1×
  after fusion. `rls_phi` (`learner.rs:1246-1280`) scans all 32 nodes per slot (128
  iterations) on every call.
- **Optimization levers for M0 (measured, bit-identical preferred):** fused `step`; hoist
  `inv_lambda`; hoist `1.0 / std_x(i)` and `1.0 / std_y()` within one normalize/uncertainty
  call (local f64 vars, no state change); early-exit `rls_phi` once no selected candidate
  remains; allocate `errs` only for MorphCore; nanosecond timing plus median-of-N mode
  (`bench --reps`); `compute_topology_hash` is already per-run only. Release flags are
  already fast (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1` in `Cargo.toml`);
  a host-specific `target-cpu=native` `.cargo/config.toml` is not portable and is not
  planned. Anything that changes a single bit is a separate candidate that must pass the
  full suite comparison before promotion (e.g. symmetric-half `rls_p` update, f32 readout).

## 1. What "brain-like" means here (acceptance pillars)

1. **Memory that generalizes over time** — recall of cues across long gaps, reuse of
   previously learned regimes on revisit, retention of old tasks after new ones.
2. **Perception that is learned** — a front-end that turns raw streams (windows, bytes,
   patches) into the graph's inputs instead of relying on hand-lagged columns.
3. **Agency from reward** — an action policy improved by experienced reward, not only a
   supervised predictor scored on a target stream.
4. **Lightning-speed substrate (hard constraint on 1–3)** — every mechanism must earn its
   latency: the default path stays sub-microsecond per sample target (`≤ ~1 µs/sample` on
   `bench`, suites `sealed ≤ 80 ms`, `stress ≤ 20 ms`), no default-path regression > 5%
   (median of alternating reps), opt-in features state their per-sample cost and live behind
   flags until they clear their perf budget. Zero allocation per tick on the hot path.

Modalities beyond numeric/time-series (vision, audio) and language generation are follow-up
work after pillar 2's encoder exists; `chat` stays an intent REPL and the LLM voice box stays
external.

## 2. Milestones (dependency order)

### M0 — P17: Bit-identical fused hot path (lightning-fast foundation)
- **Gap**: every default scalar tick computes the prediction, the Hedge update and the
  backbone update from scratch — while the Hedge readout is active, 3 forwards, 3 `rls_phi`,
  3 RLS dots, 2 normalizations and 169 f64 divisions per RLS update (2 forwards even after
  the Hedge weight collapses to 0) — on the measured path of every suite (`benchmark.rs`,
  `stress.rs` shared by `sealed`/`stress`, `realdata`, `heldout`, `telemetry`, `pomdp`,
  `fsm`, `planner`, `world`, `stream`).
- **Plan**:
  1. Add `Predictor::step(&mut self, x: &[f32; D], y: f32) -> f32` with a default body
     `let p = self.predict(x); self.update(x, y); p` so baselines need no change; override in
     `Graph` with a fused scalar path sharing one `x_norm`, `y_norm`, `fwd`, `phi` and
     `y_hat` across prediction, Hedge update and `learn_normalized` (the prototype in the
     speed audit was bit-identical). Multi-head graphs fall back to `predict` + `update`.
  2. Route every suite/scoring loop (`eval_model` in `stress.rs`, `benchmark.rs`,
     `realdata.rs`, `heldout.rs`, `telemetry.rs`, `pomdp.rs`, `fsm.rs`, `planner.rs`,
     `world.rs`, `stream.rs`, `serve.rs`) through `step`; keep `predict`/`update` as
     public standalone methods for interactive use.
  3. Micro-opts with bit-identity proof: hoist `inv_lambda` out of the RLS double loop; hoist
     per-call `inv_std` locals in `normalize_x`/`normalize_y`/`unscale_y`/`uncertainty`
     (verify bit-equality; if not, drop); early-exit `rls_phi` when candidates are
     exhausted; allocate `errs` only for MorphCore; measure `ns_per_sample` from nanoseconds.
  4. Add `bench --reps N` (median of N alternating reps, default 5) and `--json` timing
     output so later gates compare medians, not single noisy runs.
- **Files**: `src/learner.rs`, `src/lib.rs`, `src/stress.rs`, `src/benchmark.rs`,
  `src/realdata.rs`, `src/heldout.rs`, `src/telemetry.rs`, `src/pomdp.rs`, `src/fsm.rs`,
  `src/planner.rs`, `src/world.rs`, `src/stream.rs`, `src/serve.rs`, `src/main.rs`,
  `tests/unit_tests.rs` (plus `docs/MEASUREMENTS.md`).
- **Gate**:
  - **Correctness**: a 4000-sample harness over `Graph::new`, `new_rls`, `new_recurrent`
    asserts `to_bits`-identical predictions and MSE for `step` vs `predict`+`update`; all
    suite outputs (`sealed`, `sealed --rls`, `stress`, `stress --rls`, `bench` MSEs,
    `realdata`, `heldout`, `telemetry`, `memory`, `fsm`, `plan`, `world`, `train`) **identical**
    to the P15 baseline table above; 72+ tests pass.
  - **Speed** (median of ≥11 alternating reps on the same host, P15 baseline captured
    immediately before in the same session): the default `step` path is `≥ 1.10x` faster
    than the P15 `predict`+`update` pair on `bench` aggregate ns/sample and on `sealed` wall
    time (the 4-node prototype measured `1.04–1.25x` on this noisy host; `≥ 1.25x` is the
    stretch target, savings grow with active node count); no `bench` scenario
    regresses `> 5%`; suite walls move toward `sealed ≤ 80 ms`, `stress ≤ 20 ms`,
    `memory ≤ 10 ms`, `train ≤ 30 ms` (target, not a hard cut if host is loaded — record
    both raw medians and ratios).
  - **State**: `Graph` `21,288 B`, `MCRP0010`, six exact-size tests untouched.
- **Perf budget**: `≤ 1.0 µs/sample` target on `bench` aggregate (P15: `~1.87 µs` mean of
  the 7 scenario values); `bench` total `≤ 15 ms`; zero heap allocation per tick.
- **Rollback**: pure internal refactor; if any metric changes or the speed gate fails,
  revert and record the negative result in ADR-002 + README.

### M1 — P18: Make the Skill Bank recall actually fire (revisit transfer)
- **Status**: SHIPPED 2027-01-02 (ADR-003). Post-landing recall after a Stage-1 hard reset: 32
  ticks later, the ring's post-shift 16-sample train slice picks the best bank motif and the
  unseen 16-sample shadow window must also cut the residual sum of squares below
  `LANDING_RECALL_MARGIN` = `HOLDOUT` = `0.6` (two-window pick + held-out validation); once per
  landing, live duplicates skipped. Gate: `5-revisit-transfer` `0.2035 -> 0.1969` (`recalls=1`
  on seeds 0 and 2, `0` on seed 1), `worst 0.2211 -> 0.2181`; every other suite bit-identical
  except `train` (mean MC MSE `0.1548 -> 0.1488`, acc `83.0% -> 83.9%`, better); `77` tests;
  `Graph` `21,288 B` (`MCRP0010`); `bench` medians within noise (`1.03x` vs M0).
- **Gap**: `bench 5-revisit-transfer` is the only revisit scenario (sealed/stress have no revisit
  family), and the current build has no recall counter. Archive happens at surprise reset
  (`learner.rs:1209`), Stage-1 reset (`learner.rs:1624`), room eviction (`evolver.rs:713`) and
  mutation acceptance (`evolver.rs:1169`), but recall is reachable only as mutation candidate 3
  (`evolver.rs:897`) and there is no recall attempt on a clean Stage-1 landing. The residual
  match uses the 16-sample train slice of the 64-sample ring (`SHADOW_WINDOW = 16`), which may
  not span the pre-reset regime.
- **Plan**: first add archive/recall counters and a trace hook (e.g. via `serve`/`inspect` JSON
  and a temporary probe) to measure the current build honestly. Keep counters in the existing
  `Graph` tail padding only if `size_of::<Graph>()` stays `21_288` (P16 measured that one `u8`
  fits); otherwise hold them in the session/inspect wrapper so the six exact-size tests stay
  green. Then, if recalls are absent, try a recall attempt once per Stage-1 landing after the
  cooldown (when `skill_count > 0`) rather than only inside candidate 3, and/or widen the
  residual-matching window to include pre-reset samples. Add a deterministic unit test that a
  returned regime produces a recall and a `5-revisit-transfer` probe.
- **Files**: `src/memory.rs`, `src/evolver.rs`, `src/learner.rs`, `src/inspect.rs`,
  `tests/unit_tests.rs` (plus `docs/MEASUREMENTS.md`).
- **Gate**: `5-revisit-transfer` MeanMSE `<= 0.2035` (or improves) with recall count `> 0` on
  `>= 2` of its `3` seeds; `bench`, `sealed`, `stress`, `realdata`, `telemetry` no regression
  (exact baseline numbers above); 72+ tests pass.
- **Perf budget**: default-path `bench` ns/sample within 5% of the M0 median; recall attempt
  only on Stage-1 landing (amortised `< 1%` of ticks); counters must fit the existing
  `Graph` tail padding or live in the session wrapper (no size change).
- **Rollback**: threshold/window tuning is a probe; if it regresses shift families, revert and
  record the negative result in ADR-002 + README.

### M2 — P19: Long-horizon memory benchmark + associative (attention-scale) recall
- **Gap**: the delayed-cue task queries after 3 steps (`pomdp.rs:121`), the recurrent state is
  4 latent dims, the 64-sample ring is only a mutation/held-out buffer, and there is no
  key-value retrieval over stored state. The existing P15 recurrent QueryMSE at 3 steps is
  `0.0936` (linear `1.0870`, stateless `1.7543`).
- **Status**: SHIPPED 2027-01-02 (ADR-004). `5-delayed-cue-recall-8` added first: baseline
  recurrent `1.2433` (0 mutations), stateless `1.7949`, linear `1.0506`. Opt-in `AssocGraph`
  (`src/assoc.rs`: episode fast-weight `S = Σ x_s x_s^T`, learned value vector `v` by
  normalized LMS, Hedge blend graph↔assoc; 608 B) gives Assoc QueryMSE `0.1077` (≤ 0.20,
  `9.8x` below linear; 7 seeds `0.103-0.112`); existing tasks 1-4 and every other suite
  bit-identical; `79` tests; enabled cost `+73 ns/sample` (`1.09x`), disabled `0 ns`.
  Design deviation from the sketch below: unlearned key-value cosine similarity cannot bind
  the cue tick key to the query tick key (zero overlap), so the value projection is learned
  and the matrix is a fast-weight accumulator with episode reset rather than a K-slot store.
- **Plan**:
  1. Extend `pomdp.rs` with a `5-delayed-cue-recall-8` task (and optional 16) **before**
     changing the model, and record the recurrent/stateless/linear baseline in
     `docs/MEASUREMENTS.md`.
  2. Add an opt-in bounded associative memory: key = normalized state/context, value = small
     readout vector, cosine/quadratic similarity retrieval with importance eviction, written
     on surprise and read into the prediction stream. The `Graph` tail padding is only a few
     bytes (P16 measured a single `u8` fits) — enough for counters, **not** for a store — so
     implement the store as an opt-in companion struct (`AssocMemory`) or an opt-in graph
     variant with its own state budget and snapshot magic; never a field that changes the
     default `Graph` (`21,288 B` / `MCRP0010`).
- **Files**: `src/pomdp.rs`, `src/memory.rs`, `src/learner.rs` (opt-in hooks), `src/serve.rs`
  (optional flags/ops), `src/main.rs`, `tests/unit_tests.rs` (plus `docs/MEASUREMENTS.md`).
- **Gate (pre-registered here, not adjustable after seeing results)**: `5-delayed-cue-recall-8`
  QueryMSE `<= 0.20`, at least `4x` below the linear baseline on the same task, and long-gap
  wins `> 0`; existing `memory`, `sealed`, `stress` unchanged or better; default `Graph` still
  `21,288 B` / `MCRP0010`; 72+ tests pass.
- **Perf budget**: default graphs pay **0 ns** (opt-in only); enabled `AssocMemory` retrieval
  must be `O(K·D)` with `K ≤ 16` and cost `≤ 0.5 µs/sample` on the memory suite; no heap
  allocation per tick when disabled; state budget for the companion struct documented
  (`≤ 2 KB` target).
- **Rollback**: if associative recall regresses default suites, it stays opt-in and the
  negative result is recorded in `docs/MEASUREMENTS.md` + ADR/README.

### M3 — P20: Continual learning — replay consolidation and retention
- **Status**: SHIPPED 2027-01-02 (ADR-005). `morphcore continual` streams three linear
  disjoint-input-pair tasks `A -> B -> C` (300 ticks each) through one graph; no-replay
  forgetting baseline `A 1944x` / `B 432x` (predict-only vs single-task). Bounded replay
  (`src/continual.rs`): 32-sample evenly spaced buffers per task, one previous-task sample
  replayed every 10 training ticks during B/C + 24-tick final consolidation window
  (84/984 ticks = 8.54% <= 10% cap); A/B/C `0.13x / 0.04x / 0.25x` of single-task MSE
  (<= 1.25x gate); all existing suites bit-identical; `81` tests. Opt-in companion outside
  `Graph` (`21,288 B` / `MCRP0010` unchanged); disabled = 0 ns. Findings: the final
  consolidation window is the load-bearing part (re-fits weights to the final scaler stats);
  nonlinear disjoint-product tasks do not jointly fit in this additive learner even when
  interleaved (Autostep alpha collapse + resistance freeze + drifting per-node biases) —
  nonlinear multi-task retention remains open. No `serve` op was added.
- **Gap**: no replay and no retention benchmark; a Stage-1 reset archives some specialists and
  wipes the rest (`learner.rs:1624`), and the Skill Bank is not re-consolidated into the
  backbone. Plasticity resistance is per-node only (`memory.rs:10-23`).
- **Plan**:
  1. Add `morphcore continual` (or a `train --continual` mode): streams a sequence of tasks
     A -> B -> C, then re-scores A and B; report single-task vs after-new-tasks MSE. Record
     the no-replay forgetting baseline **first**, before implementing replay.
  2. Implement bounded replay: during consolidation windows (quiet ticks or between tasks),
     feed a small budget of archived motifs/ring samples through `learn_normalized` (or a
     readout-only pass) with importance weighting; keep the budget cap explicit.
  3. If `serve` gains `{"op":"consolidate"}` or CLI flags, update the README protocol notes
     and schema docs in the same milestone.
- **Files**: new `src/continual.rs`, `src/memory.rs`, `src/main.rs`, `src/serve.rs`
  (`{"op":"consolidate"}`), `tests/unit_tests.rs` (plus `docs/MEASUREMENTS.md`).
- **Gate**: with replay enabled, post-sequence MSE on A and B `<= 1.25x` their single-task MSE
  (<=25% degradation) against the recorded no-replay baseline, replay budget `<= 10%` of ticks,
  existing suites no regression, 72+ tests pass.
- **Perf budget**: replay disabled → 0 ns on the default path; enabled → amortised overhead
  `≤ 10%` of `continual` wall time; replay pass must reuse `learn_normalized` (no new
  per-sample allocations).
- **Rollback**: replay stays opt-in; any regression blocks promotion.

### M4 — P21: Learned perception encoder for raw streams
- **Status**: SHIPPED 2027-01-02 (ADR-006). `src/encoder.rs`: `WindowEncoder` (9160 B; online
  RLS projection over a `W`-lag z-scored window, `λ=0.995`, plus pooled mean/volatility/
  slope/EWMA slots) + `EncoderGraph` (default graph learns the hedged residual on the slots);
  `morphcore encoder` suite (5 raw-window tasks) and `stream --lags W --encoder window`.
  Gate PASS: beats hand-lag 8 on `1-synth-nonlinear-lag` (0.590x), `2-synth-dense-ar16`
  (0.952x), `3-sunspots-window16` (0.938x), `4-co2-window16` (0.909x), also beats wide-`W`
  lags on the same four; loses `5-nile-window12` (1.167x, regime shift). Existing suites
  bit-identical; `84` tests; encoder cost `236 ns/tick` (W=16); companion outside `Graph`
  (`21,288 B` / `MCRP0010`). Findings: single 1-step RLS projection == 4-horizon bank at 1/4
  cost; the graph residual Hedge collapses (`w_res 0.00-0.10`), so the learned projection
  carries the win; no `--encoder patch` / `serve` op (wide raw encoder covers tabular wide).
- **Gap**: representation is hand-fed (`D = 8`, or wide 32 via `--raw-dim`, or lags built
  externally by `stream --lags`); no encoder learns from raw windows.
- **Plan**: add an opt-in encoder (`--encoder window|patch`) for `stream`/`serve` and a raw
  benchmark: temporal window embedding (learned projection + pooling) over raw inputs into `D`
  slots, trained online with the same readout (incremental ridge/projection). The encoder is an
  **alternative front-end** parallel to `typed_input`'s schema packing (which maps named fields
  to slots as num/cat/cyclic/missing at the wrapper layer, `+0 B` in `Graph`); compose with
  typed packing rather than stacking "before" it.
- **Files**: new `src/encoder.rs`, `src/stream.rs`, `src/serve.rs`, `src/heldout.rs` (new raw
  cases), `src/main.rs`, `tests/unit_tests.rs` (plus `docs/MEASUREMENTS.md`).
- **Gate**: on at least two raw-window tasks (synthetic nonlinear lag series and one real
  dataset) the encoder beats the hand-lag baseline; all existing suites unchanged; 72+ tests pass.
- **Perf budget**: disabled → 0 ns; enabled projection `O(W·D)` per sample and
  `≤ 1.2x` the default `bench` ns/sample with `W ≤ 64`; measured and recorded.
- **Rollback**: opt-in flag only; negative result recorded.

### M5 — P22: Reward-driven policy — act and learn from reward
- **Status**: SHIPPED 2027-01-02 (ADR-007). `src/control.rs`: `QPolicy` (304 B) linear TD(0) Q
  head over caller state features (`-1/0/+1`, `γ=0.95`, `α=0.2`, normalized LMS) with pending
  action + `observe(reward, next_x)`; `serve` gains `op:"act"` (optional `reward`/`done`/
  `epsilon`) and `op:"reward"`; `reset`/`load` reset the policy; snapshots unchanged.
  `morphcore control` (2 tasks × 300 eps/seed × 3 seeds): `1-physics-terminal-delayed`
  (8-step physics, terminal-only `R=-p_T²`, quadratic state basis) cost `0.0693` vs random
  `1.7208` (`24.8x`, gate 10x) vs model-based MPC `0.0461` (`1.50x`, gate 2x);
  `2-cue-chain-delayed` success `1.000` vs random `0.497` (gate 0.98 / +0.4). Existing suites
  bit-identical; `87` tests; policy act+TD `29.5 ns/step` (~0.02x default bench); suite
  `~51 ms` (MPC-dominated). Prototype finding: multi-head Graph and scalar-per-action Graph
  Q heads were unstable on moving TD targets (`5.9-6.5` / `2.3` cost blow-ups on single
  seeds), so the opt-in scalar linear Q head is used.
- **Gap**: no reward, no policy; `world`/`plan` train a supervised dynamics model and run
  per-tick receding-horizon DFS MPC with a hand-written cost plus heuristic exploration noise
  (`world.rs:256`, `planner.rs:208`). Nothing improves from experienced reward.
- **Plan**: extend `serve` JSONL with `op:"act"` and an optional `reward` field on the next
  step; add a small discrete-action policy head (Q-values over `A <= 4` actions) reusing the
  shared trunk (`MAX_HEADS = 4` slots or an opt-in scalar Q head), online TD(0) updates on
  `(s, a, r, s')`. Add a `control` suite with delayed reward, comparing learned policy vs
  random vs MPC lookahead (`planner.rs`); document the new protocol ops in README/schema docs.
- **Files**: new `src/control.rs`, `src/serve.rs`, `src/learner.rs`, `src/main.rs`,
  `tests/unit_tests.rs` (plus `docs/MEASUREMENTS.md`).
- **Gate**: after N episodes (N fixed in the checkpoint) the learned policy beats random by a
  pre-registered margin and approaches MPC lookahead cost; supervised suites bit-identical
  (policy is opt-in); 72+ tests pass.
- **Perf budget**: policy TD update `O(A)` per step (`A ≤ 4`) and `≤ 0.3x` the default
  per-sample cost when enabled; disabled → 0 ns; `control` suite wall time measured.
- **Rollback**: policy stays opt-in; negative result recorded.

### M6 — P23: Opt-in larger cortex graph (scale & composition)
- **Gap**: default caps (21,288 B, 4 latent dims, depth 2, 6 fixed bases, 16 skills) bound
  expressivity; P16 showed the default readout is at a local optimum.
- **Plan**: if M2/M4/M5 need more capacity, add an opt-in `Cortex` graph variant with its own
  snapshot magic (e.g. `MCRP0011`): wider latent registers (16), depth > 2 via sparse active
  subgraph evaluation, larger associative/skill store, optional batched evaluation. Default
  `Graph::new` remains byte-identical and the six exact-size tests stay green.
- **Files**: `src/graph.rs`, `src/snapshot.rs`, `src/learner.rs`, `src/main.rs`, ADR, README,
  `tests/unit_tests.rs` (round-trip + size tests).
- **Gate**: measured gains on M2/M3/M5 benchmarks justify the larger state and an ADR records
  the new contract; default suites unchanged; 72+ tests pass.
- **Perf budget**: opt-in only; explicit per-tick cost budget recorded against the default
  (`≤ 8x` default ns/sample and `≤ 10 µs/sample` target on the `Cortex` bench mode), plus
  wall-time comparison for the M2/M3/M5 benchmarks; default path `0 ns`.
- **Rollback**: opt-in only; default contract untouched.

## 3. Non-goals for this programme
- No external crates, no GPU, no neural-framework rewrite.
- No language generation; `chat` stays an intent REPL, the LLM voice box stays external.
- No vision/audio front-ends until M4 lands a generic window/patch encoder.
- Never break the default `Graph` (`21,288 B`, `MCRP0010`) contract; new capacity is opt-in
  until it clears all gates.
- **No numeric drift in the default path**: M0 optimizations must be bit-identical; any
  numeric-changing micro-opt (e.g. reciprocal-lambda, f32 RLS) is a separate candidate that
  must pass the full suite comparison and the 72 tests before promotion.
- **No per-tick heap allocation** on the default hot path; no per-sample logging/timing in
  release code (measurement lives in `bench --reps` and tests).
- **No timing gate by single run**: host jitter is `~±30–50%`; gates use median-of-N and
  ratios measured in the same session.

## 4. Execution protocol (every milestone)
1. `aikit disruption-recovery --workspace projects/morphcore --checkpoint <task-id> --phase-num 2`
   with hypothesis, acceptance gate, perf budget, files, and the baseline numbers above.
2. Capture all suites (`bench`, `sealed`, `sealed --rls`, `stress`, `stress --rls`, `realdata`,
   `heldout`, `telemetry`, `memory`, `fsm`, `plan`, `world`, `train`) and the speed set
   (`bench --reps 11`, wall times of every suite, median of 5) before/after; record in
   `docs/MEASUREMENTS.md`.
3. If the gate passes: update `docs/MEASUREMENTS.md` + measurements text (README has only
   ~60 chars headroom; add at most a one-line pointer, or trim README in the same change so
   `aikit update-kb --check` stays <= 52,500), `aikit update-kb`, checkpoint phase 4 with
   `--checklists passed`, commit, complete, ledger commit, `aikit push morphcore`.
4. If it fails: revert source, record the negative space in `.aikit/decisions.md` + README (or
   `docs/MEASUREMENTS.md` when README is full) as P14–P16 did, and move to the next milestone.
5. **Default-path perf guard (all milestones)**: `bench` ns/sample median must not regress
   `> 5%` versus the M0 final baseline for any of the 7 scenarios, and the aggregate
   `sealed`/`stress`/`memory` walls must not regress `> 5%` (median of 5); an opt-in feature
   must be behind its flag with zero cost when off. Violations block promotion regardless of
   MSE gains.

**Audit note (2027-01-02):** this roadmap was verified line-by-line against `src/`, `Cargo.toml`,
`Cargo.lock`, `serve.rs` op dispatch, `snapshot.rs`, `graph.rs`, `memory.rs`, `evolver.rs`,
`learner.rs`, `scaler.rs`, `pomdp.rs`, `benchmark.rs`, `stress.rs`, `world.rs`, `planner.rs`,
and the captured P15 final suite outputs. Corrections applied: bench run count (7 scenarios ×
3 seeds, not 35 scenarios); Skill Bank recall evidence (no counter in the current build; the
`0` recall figure came from a reverted M4 regime-archive probe and was mis-attributed);
`explain` is not a CLI command; MPC is per-tick receding-horizon, not open-loop;
sealed/stress have no revisit family; associative memory cannot fit in `Graph` tail padding;
the 8-step gate was made concrete; retention gate stated as an MSE ratio; M4 front-end
relationship to `typed_input` clarified; README headroom and exact-size test pins recorded as
execution constraints.
**Speed update (2027-01-02, second audit):** the hot path was read and micro-benchmarked
(`examples` probe, reverted): per default tick the code does 3 forwards, 3 `rls_phi` builds,
3 RLS dots, 2 normalizations, 26 f64 square roots, and 169 f64 divisions in `rls_update`;
the fused `step` prototype was **bit-identical** on 4000-sample streams (default/rls/recurrent)
and measured `~1.04–1.25x` on 4-node graphs on a noisy host; benchmark timing uses
`as_micros()` and allocates `errs` for every baseline. These findings created **M0 (P17)**
and the speed pillar/perf budgets above, and renumbered the former M1–M6 to P18–P23. The
default goal is now `≤ 1.0 µs/sample` on `bench` with no default-path regression `> 5%`.

**Order**: start with **M0 (P17)** — a bit-identical fused hot path is a prerequisite for
every later milestone (all new mechanisms are measured against its baseline and must fit its
budgets), it needs no new state or API break, and it makes every subsequent probe cheaper
because the suites share one `step`. Then **M1 (P18)** — the cheapest unresolved functional
defect, validates the Skill Bank archive/recall instrumentation that M2 and M3 depend on, and
tests whether existing episodic memory earns its place before building a larger one.

# MorphCore Brain-Like Roadmap

- **Date**: 2027-01-02
- **Status**: Planned (programme M1–M6, one AIKit task per milestone)
- **Goal**: move MorphCore from a compact online adaptive predictor to a brain-like learner —
  one that *represents* raw streams, *remembers* over long horizons and revisits, *retains*
  across tasks, and *acts* from reward — without giving up the L1-resident deterministic
  contract that defines the project.

This document is a working plan, not part of the measured contract. Every milestone is
pre-registered here with its hypothesis, acceptance gate and rollback before any code is
written (the P14–P16 round established the negative-space discipline).

## 0. Verified starting point (P15 final code `99ad623`; P16 docs `e00f837`; audit 2027-01-02)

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

## 1. What "brain-like" means here (acceptance pillars)

1. **Memory that generalizes over time** — recall of cues across long gaps, reuse of
   previously learned regimes on revisit, retention of old tasks after new ones.
2. **Perception that is learned** — a front-end that turns raw streams (windows, bytes,
   patches) into the graph's inputs instead of relying on hand-lagged columns.
3. **Agency from reward** — an action policy improved by experienced reward, not only a
   supervised predictor scored on a target stream.

Modalities beyond numeric/time-series (vision, audio) and language generation are follow-up
work after pillar 2's encoder exists; `chat` stays an intent REPL and the LLM voice box stays
external.

## 2. Milestones (dependency order)

### M1 — P17: Make the Skill Bank recall actually fire (revisit transfer)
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
- **Rollback**: threshold/window tuning is a probe; if it regresses shift families, revert and
  record the negative result in ADR-002 + README.

### M2 — P18: Long-horizon memory benchmark + associative (attention-scale) recall
- **Gap**: the delayed-cue task queries after 3 steps (`pomdp.rs:121`), the recurrent state is
  4 latent dims, the 64-sample ring is only a mutation/held-out buffer, and there is no
  key-value retrieval over stored state. The existing P15 recurrent QueryMSE at 3 steps is
  `0.0936` (linear `1.0870`, stateless `1.7543`).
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
- **Rollback**: if associative recall regresses default suites, it stays opt-in and the
  negative result is recorded in `docs/MEASUREMENTS.md` + ADR/README.

### M3 — P19: Continual learning — replay consolidation and retention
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
- **Rollback**: replay stays opt-in; any regression blocks promotion.

### M4 — P20: Learned perception encoder for raw streams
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
- **Rollback**: opt-in flag only; negative result recorded.

### M5 — P21: Reward-driven policy — act and learn from reward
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
- **Rollback**: policy stays opt-in; negative result recorded.

### M6 — P22: Opt-in larger cortex graph (scale & composition)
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
- **Rollback**: opt-in only; default contract untouched.

## 3. Non-goals for this programme
- No external crates, no GPU, no neural-framework rewrite.
- No language generation; `chat` stays an intent REPL, the LLM voice box stays external.
- No vision/audio front-ends until M4 lands a generic window/patch encoder.
- Never break the default `Graph` (`21,288 B`, `MCRP0010`) contract; new capacity is opt-in
  until it clears all gates.

## 4. Execution protocol (every milestone)
1. `aikit disruption-recovery --workspace projects/morphcore --checkpoint <task-id> --phase-num 2`
   with hypothesis, acceptance gate, files, and the baseline numbers above.
2. Capture all suites (`bench`, `sealed`, `sealed --rls`, `stress`, `stress --rls`, `realdata`,
   `heldout`, `telemetry`, `memory`, `fsm`, `plan`, `world`, `train`) before/after.
3. If the gate passes: write measurement detail to `docs/MEASUREMENTS.md` (README has only
   ~60 chars headroom; add at most a one-line pointer, or trim README in the same change so
   `aikit update-kb --check` stays <= 52,500), `aikit update-kb`, checkpoint phase 4 with
   `--checklists passed`, commit, complete, ledger commit, `aikit push morphcore`.
4. If it fails: revert source, record the negative space in `.aikit/decisions.md` + README (or
   `docs/MEASUREMENTS.md` when README is full) as P14–P16 did, and move to the next milestone.

**Audit note (2027-01-02):** this roadmap was verified line-by-line against `src/`, `Cargo.toml`,
`Cargo.lock`, `serve.rs` op dispatch, `snapshot.rs`, `graph.rs`, `memory.rs`, `evolver.rs`,
`learner.rs`, `pomdp.rs`, `benchmark.rs`, `world.rs`, `planner.rs`, and the captured P15 final
suite outputs. Corrections applied: bench run count (7 scenarios × 3 seeds, not 35 scenarios);
Skill Bank recall evidence (no counter in the current build; the `0` recall figure came from a
reverted M4 regime-archive probe and was mis-attributed); `explain` is not a CLI command;
MPC is per-tick receding-horizon, not open-loop; sealed/stress have no revisit family;
associative memory cannot fit in `Graph` tail padding; the 8-step gate was made concrete;
retention gate stated as an MSE ratio; M4 front-end relationship to `typed_input` clarified;
README headroom and exact-size test pins recorded as execution constraints.

**Order**: start with **M1 (P17)** — it is the cheapest unresolved defect, it validates the
archive/recall instrumentation that M2 and M3 depend on, and it directly tests whether the
existing episodic memory can earn its place before building a larger one.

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

## 0. Verified starting point (P15/P16, `e00f837`)

**What already exists — do not rebuild:**
- Online single-pass scalar regression over `D = 8` inputs (`MAX_RAW_IN = 32` wide encoder);
  `Graph` = `21,288 B` (`<= 24 KiB` cap), snapshot magic `MCRP0010`, zero dependencies.
- Shallow basis DAG: 6 bases (Linear, Abs, TanhLut, Product, Threshold, Sin), `MAX_NODES = 32`,
  `FANIN = 2`, depth `<= 2`; structural mutation with ridge residual-projection init and
  held-out acceptance (`evolver.rs`, `plasticity.rs`).
- Mixed 13-dim RLS readout (8 inputs + 4 node activations + bias) blended with the backbone by
  a Hedge weight; P15 caps the down-step on feed-forward graphs and reopens the readout on
  strong-surprise Stage-1 resets; pure `--rls` path unchanged.
- Gated recurrent working memory: 4 latent registers (`LATENT_DIM = 4`), diagonal RTRL and
  eligibility traces (`learner.rs:454-522`); `pomdp.rs` memory suite.
- Miniature episodic memory: 16-slot Skill Bank of 1–2-node motifs, archived on reset/evict
  and recalled by centroid or train-slice residual (`memory.rs`); Tier-2 plasticity
  resistance gating; recall is currently invoked only inside a mutation attempt
  (`evolver.rs:897`).
- Shared-trunk multi-head (`K <= 4`) world model (`world.rs`) and `H <= 3` DFS MPC planner
  (`planner.rs`); FSM `StateMachineLearner` (`fsm.rs`).
- Suites: `bench`, `sealed` (132 tasks), `stress` (33), `telemetry`, `realdata`, `heldout`,
  `memory`, `fsm`, `plan`, `world`, `train` (11 reasoning tasks), `swarm`, `stream`, `serve`,
  `chat` (English-intent REPL over graph ops, optional external LLM voice box), `inspect`,
  `explain`; `--workers` fans independent tasks/rollouts only.

**Baseline scoreboard to guard (must not regress unless a milestone names it):**

| Suite | Result |
| :--- | :--- |
| `sealed` (132) | `wins=90`, `mean_ratio=0.861 [0.827..0.896]`, `worst_decile=1.108`, `recovery=19.9`, 104 ms, `21,288 B` |
| `sealed --rls` (132) | `wins=86`, `mean_ratio=0.864`, `worst_decile=1.120`, `recovery=28.2` |
| `stress` (33) | `wins=24`, `mean_ratio=0.738`, `worst_decile_ratio=1.099`, `recovery=26.7`, 27 ms |
| `stress --rls` (33) | `wins=25`, `mean_ratio=0.736`, `recovery=41.0` |
| `bench` | `1-comp 0.2634`, `2-multi 0.5029`, `3-overlap 0.1417`, `4-nested 0.7156`, `5-revisit 0.2035`, `6-long 0.4583`, `7-spikes 1.3525` |
| `realdata` | `diabetes 3387.2`, `co2 0.2064`, `sunspots 351.6`, `wide 3263.6` |
| `memory` (recurrent) | XOR `0.0017`, velocity `0.0073`, delayed-cue (3 steps) `0.0936`, rule-flip `0.0039` |
| `fsm` / `plan` / `world` | parity 100%, stack `0.1325`, flip `0.0364`; physics `0.0627`, routing 99%, avoidance `0.0007`; MPC `0.0011`, causal `0.0064` |
| tests | 72 pass; 5/5 gates |

**Known gaps with evidence:**
- `bench 5-revisit-transfer 0.2035`: the Skill Bank records **0 recalls**; archived motifs never
  re-enter the graph because recall only runs inside a mutation attempt.
- Delayed-cue recall is 3 steps (`pomdp.rs`), latent capacity is 4 dims, and the history ring
  is 64 samples — nothing holds a cue over tens of ticks.
- Sealed `8-lags` (`8%` wins, ratio `1.03`) and `11-periodic-switch` (`0%`, ratio `1.07`); stress
  `8-lags` (`0%`) and `11-periodic-switch` (`0%`) remain the unresolved linear-dynamics families.
- No learned representation: inputs must be hand-fed as `D` normalized floats.
- No reward signal or policy: `world`/`plan` learn a supervised model and run open-loop MPC;
  nothing improves from reward.
- No cross-task retention: a Stage-1 wipe forgets; plasticity resistance is per-node only.

**Constraints carried by every milestone:** zero external crates; default `Graph` stays
`21,288 B` and `MCRP0010` (any larger state is an opt-in graph with a new magic, via ADR);
all existing suites compared before/after; README <= 52,500 chars; full Phase 4 gates and
`aikit check morphcore` clean.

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
- **Gap**: `bench 5-revisit-transfer` has 0 recall events; archive happens on Stage-1 reset /
  eviction, but recall sits only inside mutation (`evolver.rs:897`), and the residual match
  window may not include the pre-reset regime.
- **Plan**: add archive/recall counters (surfaced in `inspect` JSON and a probe flag), trace
  archive-to-recall on the 35 bench scenarios plus the sealed/stress regime-revisit tasks,
  and add a deterministic unit test that a returned regime is recalled. Fix the trigger
  (e.g. evaluate recall once per Stage-1 landing after cooldown, not only inside a mutation
  attempt) and/or the residual window used for matching.
- **Files**: `src/memory.rs`, `src/evolver.rs`, `src/learner.rs`, `src/inspect.rs`,
  `tests/unit_tests.rs`.
- **Gate**: `5-revisit-transfer` shows recalls on >= half the seeds and MSE improves or holds;
  `bench`, `sealed`, `stress`, `realdata`, `telemetry` no regression; 72+ tests pass.
- **Rollback**: threshold tuning is a probe; if it regresses shift families, record in ADR-002.

### M2 — P18: Long-horizon memory benchmark + associative (attention-scale) recall
- **Gap**: delayed-cue recall is 3 steps; 4 latent registers and a 64-sample ring cannot carry
  a cue over 8–32 ticks; there is no key-value retrieval over stored state.
- **Plan**:
  1. Extend `pomdp.rs` with a `5-delayed-cue-recall-8` (and optional 16) task before changing
     the model, to measure the gap honestly.
  2. Add an opt-in bounded associative memory: key = normalized state/context, value = small
     readout vector, cosine/quadratic similarity retrieval with importance eviction, written
     on surprise, read into the prediction stream. First try inside the existing `21,288 B`
     tail padding; if it needs state, gate it behind an opt-in graph (`Graph::new_assoc` or
     `--memory`) rather than changing the default.
- **Files**: `src/pomdp.rs`, `src/memory.rs`, `src/graph.rs`, `src/learner.rs`, `src/serve.rs`
  (optional flags), `tests/unit_tests.rs`.
- **Gate**: 8-step delayed cue reaches QueryMSE `< 0.15` (recurrent P15 is `0.0936` at 3 steps;
  define the exact target when the task exists) with long-gap wins > 0; existing `memory`,
  `sealed`, `stress` unchanged or better; state size within the opt-in contract.
- **Rollback**: if associative recall regresses default suites, it stays opt-in and the
  negative result is recorded.

### M3 — P19: Continual learning — replay consolidation and retention
- **Gap**: no replay and no cross-task retention; Stage-1 wipes forget, and the Skill Bank
  is not re-consolidated into the backbone.
- **Plan**:
  1. Add `morphcore continual` (or a `train --continual` mode): streams a sequence of tasks
     A -> B -> C, then re-scores A and B; report single-task vs after-new-tasks MSE.
  2. Implement bounded replay: during consolidation windows (quiet ticks or between tasks),
     feed a small budget of archived motifs/ring samples through `learn_normalized` (or a
     readout-only pass) with importance weighting; keep the budget cap explicit.
- **Files**: new `src/continual.rs`, `src/memory.rs`, `src/main.rs`, `src/serve.rs`
  (`{"op":"consolidate"}`), `tests/unit_tests.rs`.
- **Gate**: retention on A >= 80% of its single-task performance after B and C, replay budget
  <= 10% of ticks, and no regression on existing suites; forgetting baseline recorded first.
- **Rollback**: replay stays opt-in; any regression blocks promotion.

### M4 — P20: Learned perception encoder for raw streams
- **Gap**: representation is hand-fed (`D = 8` or wide 32); no encoder learns from raw windows.
- **Plan**: add an opt-in encoder (`--encoder window|patch`) for `stream`/`serve` and a raw
  benchmark: temporal window embedding (learned projection + pooling) over raw inputs into `D`
  slots, trained online with the same readout (incremental ridge/projection). `typed_input.rs`
  already covers numeric/cyclic/categorical/missing packing; the encoder sits before it.
- **Files**: new `src/encoder.rs`, `src/stream.rs`, `src/serve.rs`, `src/heldout.rs` (new raw
  cases), `tests/unit_tests.rs`.
- **Gate**: on at least two raw-window tasks (synthetic nonlinear lag series and one real
  dataset) the encoder beats the hand-lag baseline; all existing suites unchanged.
- **Rollback**: opt-in flag only; negative result recorded.

### M5 — P21: Reward-driven policy — act and learn from reward
- **Gap**: no reward, no policy; `world`/`plan` run open-loop MPC from a supervised model.
- **Plan**: extend `serve` JSONL with `op:"act"` and an optional `reward` field on the next
  step; add a small discrete-action policy head (Q-values over `A <= 4` actions) reusing the
  shared trunk (`head_dim` slots or a generated Q head), online TD(0) updates on
  `(s, a, r, s')`. Add a `control` suite with delayed reward, comparing learned policy vs
  random vs MPC lookahead (`planner.rs`).
- **Files**: new `src/control.rs`, `src/serve.rs`, `src/learner.rs`, `src/main.rs`,
  `tests/unit_tests.rs`.
- **Gate**: after N episodes the learned policy beats random by a pre-registered margin and
  approaches MPC lookahead cost; supervised suites bit-identical (policy is opt-in).
- **Rollback**: policy stays opt-in; negative result recorded.

### M6 — P22: Opt-in larger cortex graph (scale & composition)
- **Gap**: default caps (21,288 B, 4 latent dims, depth 2, 6 fixed bases, 16 skills) bound
  expressivity; P16 showed the default readout is at a local optimum.
- **Plan**: if M2/M4/M5 need more capacity, add an opt-in `Cortex` graph variant with its own
  snapshot magic (e.g. `MCRP0011`): wider latent registers (16), depth > 2 via sparse active
  subgraph evaluation, larger associative/skill store, optional SIMD-free batching. Default
  `Graph::new` remains byte-identical.
- **Files**: `src/graph.rs`, `src/snapshot.rs`, `src/learner.rs`, `src/main.rs`, ADR, README,
  `tests/unit_tests.rs` (round-trip + size tests).
- **Gate**: measured gains on M2/M3/M5 benchmarks justify the larger state and an ADR records
  the new contract; default suites unchanged.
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
3. If the gate passes: README section + measurements, `aikit update-kb`, checkpoint phase 4
   with `--checklists passed`, commit, complete, ledger commit, `aikit push morphcore`.
4. If it fails: revert source, record the negative space in `.aikit/decisions.md` + README as
   P14–P16 did, and move to the next milestone.

**Order**: start with **M1 (P17)** — it is the cheapest unresolved defect, it validates the
archive/recall instrumentation that M2 and M3 depend on, and it directly tests whether the
existing episodic memory can earn its place before building a larger one.

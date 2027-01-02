# Codebase Map & Symbol Catalog 🗺️

> **AUTO-GENERATED & VERIFIED BY `aikit update-kb`**
> This document catalogues source modules, types, and exported functions. See Map Coverage for any stack it does not index. Line counts exclude inline `#[cfg(test)]` modules at the end of Rust files.
<!-- codebase-map-format: 1 -->

---

## 📊 Codebase Metrics
- **Total Python Modules**: `3`
- **Total Rust Modules**: `37`
- **Total Python Classes**: `2`
- **Total Python Top-Level Functions**: `5`
- **Total Python Class Methods**: `12`
- **Total Python Source Lines**: `203`
- **Total Rust Types**: `83`
- **Total Rust Public Functions**: `274`
- **Total Rust Source Lines**: `18103`

## 🧭 Map Coverage
- **Indexed**: python (`3` module(s)), rust (`37` module(s))
- **Not indexed by this map**: rust test sources (`1` file(s) under `tests/`, skipped by design)

---

## 📦 Modules & Exported Symbols

### [`demo.py`](demo.py)
> *Headless scripted drive: prints WORLD-DELTA lines, no input, exits 0.*

**Size**: `22` lines

**Functions:**
- `def _parse_seed(argv)`

---

### [`inventory.py`](inventory.py)
> *Project-owned UI inventory: one `kind|name|locator` line per control.*

**Size**: `6` lines

---

### [`morphcore_client.py`](morphcore_client.py)
> *Zero-dependency Python client for `morphcore serve` (JSONL protocol).*

**Size**: `175` lines

**Classes:**
- `class MorphCoreError` - *Transport or protocol error from a MorphCore server session.*
- `class MorphCoreClient` - *Thin JSONL client bound to a running `morphcore serve` process.*
  - Method `.__init__(proc, timeout)`
  - Method `._request(payload)`
  - Method `.bind(features, target)`
  - Method `.predict(x)`
  - Method `.teach(x, y)`
  - Method `.teach_batch(rows)`
  - Method `.inspect()`
  - Method `.reset(seed, head_dim, recurrent)`
  - Method `.reset_episode()`
  - Method `.save(path)`
  - Method `.load(path)`
  - Method `.quit()`

**Functions:**
- `def default_binary()` - *Locate target/release or target/debug morphcore next to this script.*
- `def connect(binary, load, recurrent, head_dim, timeout)` - *Start `morphcore serve`, yield a JSONL client, and terminate with a bounded wait.*
- `def _self_test(binary)`
- `def main(argv)`

---

## 🦀 Rust Modules

### `src/assoc.rs` (246 lines)
> Bounded associative (attention-style) memory companion for recurrent graphs (M2/P19).
- **Types**: `AssocRead`, `AssocMemory`, `AssocGraph`
- **Functions**: `new`, `with_params`, `reset`, `blend`, `value_weights`, `state_bytes`, `read`, `blend_out`, `observe`, `new`, `with_graph`, `reset_episode_state`

### `src/backend.rs` (102 lines)
> Pluggable execution backend boundary (PRINCIPLE-009).
- **Types**: `ReasoningBackend`, `CpuL1Backend`
- **Functions**: `new`, `new_recurrent`, `new_multi`, `new_recurrent_multi`, `from_graph`

### `src/baselines.rs` (912 lines)
> Comparison baselines sharing the `Predictor` trait:
- **Types**: `NoOpMeanBaseline`, `FixedNlmsBaseline`, `ResetNlmsBaseline`, `FlatMoeBaseline`, `StdNlmsBaseline`, `StdResetNlmsBaseline`, `PersistenceBaseline`, `OnlineRlsBaseline`, `OnlineMlpBaseline`, `WideStdNlmsBaseline`, `WideOnlineRlsBaseline`
- **Functions**: `new`, `new`, `new`, `predict_wide`, `update_wide`, `state_bytes`, `new`, `predict_wide`, `update_wide`, `state_bytes`

### `src/benchmark.rs` (311 lines)
> Seven deterministic, anti-gaming continual-learning benchmark scenarios
- **Types**: `ScenarioId`, `Sample`, `ModelScenarioResult`
- **Functions**: `generate_stream`, `evaluate_model`, `run_full_suite_with_workers`, `run_full_suite_median_with_workers`, `run_full_suite`, `run_baselines_suite`

### `src/chat.rs` (494 lines)
> Offline zero-GPU conversational REPL (`morphcore chat`).
- **Types**: `ChatSession`
- **Functions**: `new`, `handle_message`, `parse_feature_vector`, `run_chat_loop`

### `src/continual.rs` (329 lines)
> Continual-learning retention protocol with bounded replay consolidation (M3/P20).
- **Types**: `ReplayBuffer`, `ContinualTaskReport`, `ContinualReport`
- **Functions**: `train_stream_seed`, `eval_stream_seed`, `task_name`, `sample_continual_task`, `generate_continual_stream`, `predict_only_mse`, `from_stream`, `len`, `is_empty`, `cursor`, `next_sample`, `no_replay_ratio`, `replay_ratio`, `run_continual_suite`

### `src/control.rs` (679 lines)
> Reward-driven control policy and delayed-reward control suite (M5/P22).
- **Types**: `QPolicy`, `ControlTaskReport`, `ControlSuiteReport`
- **Functions**: `new`, `reset`, `state_bytes`, `pending`, `q_values`, `argmax`, `act_with_epsilon`, `act`, `td_update`, `observe`, `control_physics_step`, `physics_features`, `physics_reward`, `chain_features`, `chain_step`, `chain_is_terminal`, `chain_terminal_reward`, `beats_random`, `improvement_over_random`, `ratio_to_mpc`, `run_control_suite`

### `src/detector.rs` (66 lines)
> Per-node and global `f64` EMA/Welford/CUSUM surprise momentum detector
- **Functions**: `observe_surprise`

### `src/encoder.rs` (661 lines)
> Opt-in learned temporal-window encoder for raw univariate streams (M4/P21).
- **Types**: `WindowEncoder`, `EncoderGraph`, `EncoderTaskReport`, `EncoderSuiteReport`
- **Functions**: `new`, `window`, `count`, `mean`, `std`, `forecast_z`, `base_prediction`, `slots`, `observe`, `state_bytes`, `new`, `with_graph`, `predict_next`, `step_value`, `state_bytes`, `ratio_hand8`, `ratio_wide`, `base_ratio_hand8`, `wins_hand8`, `wins_wide`, `run_encoder_suite`

### `src/evolver.rs` (1183 lines)
> Transactional self-improvement meta-loop (`try_mutate`):
- **Functions**: `try_mutate`

### `src/fsm.rs` (275 lines)
> Stateful algorithmic reasoning engine (`StateMachineLearner`) & closed-loop
- **Types**: `StateMachineLearner`, `FsmTaskReport`
- **Functions**: `new`, `reset_state`, `train_step`, `train_step_pred`, `step_autonomous`, `run_autonomous_parity_benchmark`, `run_stack_depth_benchmark`, `run_running_minmax_benchmark`, `run_fsm_suite_with_workers`, `run_fsm_suite`

### `src/graph.rs` (646 lines)
> L1-cache-resident flat-arena compositional DAG (`Copy`, `#[repr(C)]`, zero hot-loop allocs).
- **Types**: `BasisId`, `PortRef`, `MotifPort`, `Node`, `Edge`, `MotifNode`, `SkillMotif`, `RingSample`, `Graph`
- **Functions**: `dist2`, `new`, `new_recurrent`, `new_rls`, `new_raw`, `new_multi`, `new_recurrent_multi`, `head_mu_y_at`, `head_std_y_at`, `normalize_y_head`, `unscale_y_head`, `reset_episode_state`, `reset_episode_state_transient`, `alloc_node`, `free_node`, `add_edge_checked`, `push_ring`, `push_ring_multi`, `compute_topology_hash`

### `src/heldout.rs` (221 lines)
> Held-out real-world validation suite (`morphcore heldout`, P11 follow-up M1).
- **Functions**: `fnv1a64`, `run_heldout_suite`

### `src/inspect.rs` (635 lines)
> Human-readable DAG-to-Math & English brain narrator (`morphcore inspect`).
- **Types**: `FeatureSchema`, `NodeContribution`, `PredictionTrace`, `NodeSummary`, `SkillSummary`, `BrainReport`
- **Functions**: `default_indexed`, `bind`, `resolve_feature`, `feature_name`, `is_default`, `sidecar_path`, `save_sidecar`, `load_sidecar`, `json_escape`, `confidence_label`, `format_node_formula`, `format_motif_formula`, `explain_prediction`, `narrate_graph`, `render_text`, `render_json`

### `src/learner.rs` (1848 lines)
> Sparse DAG forward pass, hybrid routing, Jacobi reverse-topological backward pass,
- **Types**: `ForwardPass`
- **Functions**: `forward`, `backward_and_update`, `uncertainty_from_forward`, `observe_calibration`, `interval_half_width`, `predict_with_interval`, `predict_with_uncertainty`, `step_latent`, `step_latent_eval`, `seed_centroids_if_needed`, `readout_multi`, `forward_multi`, `predict_multi`, `predict_multi_with_uncertainty`, `backward_and_update_multi`, `update_multi`, `rls_phi`, `rls_predict_norm`, `scalar_readout_norm`, `rls_update`, `raw_encoder_active`, `predict_raw`, `update_raw`

### `src/lib.rs` (203 lines)
> MorphCore: L1-cache-resident, zero-dependency self-reshaping compositional
- **Types**: `Predictor`
- **Functions**: `is_finite_sample`

### `src/llm_bridge.rs` (361 lines)
> Pure-`std` HTTP/1.1 split-brain bridge to OpenAI-compatible local LLM servers
- **Types**: `HttpEndpoint`, `LlmVoiceBox`
- **Functions**: `parse_http_endpoint`, `decode_chunked_body`, `post_chat_completion`, `new`, `chat_turn`, `run_llm_chat_loop`

### `src/lut.rs` (46 lines)
> Deterministic 257-entry Tanh lookup table over `[-4.0, 4.0]`
- **Functions**: `tanh_lut`, `tanh_lut_deriv_from_val`

### `src/main.rs` (1618 lines)

### `src/memory.rs` (553 lines)
> Tier 2 deconsolidatable plasticity gating and Tier 3 self-contained
- **Functions**: `update_consolidation`, `archive_node_to_bank`, `recall_best_from_bank`, `recall_best_by_residual`, `recall_best_by_residual_cached`, `recall_after_landing`

### `src/parallel.rs` (82 lines)
> Deterministic, order-preserving parallel execution backend (Pillar #4).
- **Functions**: `available_workers`, `resolve_workers`, `map_ordered`

### `src/planner.rs` (451 lines)
> Active Multi-Step World-Model Planner (`H = 3` tree-shared stack DFS) and
- **Types**: `PlanTaskReport`
- **Functions**: `plan_action_dfs`, `run_plan_suite_with_workers`, `run_plan_suite`

### `src/plasticity.rs` (683 lines)
> Structural plasticity operators (`spawn_feature`, `split_region`, `add_edge`,
- **Functions**: `ring_sample_at`, `ring_is_episode_start`, `spawn_feature`, `spawn_feature_for_head`, `spawn_feature_with_residuals`, `ridge_init_node`, `ridge_init_node_for_head`, `split_region`, `add_edge_op`, `find_reclaimable_node`, `recycle_low_utility`

### `src/pomdp.rs` (291 lines)
> Hidden-State POMDP & Working-Memory Benchmark Suite (`morphcore memory`).
- **Types**: `PomdpTaskReport`
- **Functions**: `run_zero_echo_temporal_xor`, `run_velocity_hidden_physics`, `run_delayed_cue_recall`, `run_delayed_cue_recall_8`, `run_hidden_rule_flip`, `run_pomdp_suite_with_workers`, `run_pomdp_suite`

### `src/prng.rs` (54 lines)
> Zero-dependency deterministic SplitMix64 PRNG.
- **Types**: `SplitMix64`
- **Functions**: `next_u64`, `next_f32_unit`, `next_f32_signed`, `next_normal`

### `src/realdata.rs` (394 lines)
> Real-world prequential validation suite (`morphcore realdata`).
- **Types**: `RealDataModelResult`, `RealDataTaskReport`
- **Functions**: `run_realdata_suite`

### `src/reasoning.rs` (330 lines)
> Pure-reasoning, math, and coding algorithmic curriculum trainer (zero trivia, zero memorization).
- **Types**: `TaskSuite`, `ReasoningTask`, `TaskEvalReport`, `CurriculumSummary`
- **Functions**: `for_suite`, `sample_reasoning_problem`, `train_reasoning_curriculum`

### `src/scaler.rs` (89 lines)
> Online Welford/EMA input & target standardization (M2 contract).
- **Types**: `OnlineScaler`
- **Functions**: `std_x`, `std_y`, `normalize_x`, `normalize_y`, `unscale_y`, `observe`

### `src/sealed.rs` (632 lines)
> Sealed randomized evaluation protocol (`morphcore sealed`, P11 follow-up M0).
- **Types**: `SealedFamily`, `SealedFamilyReport`, `SealedSummary`
- **Functions**: `generate_task`, `run_sealed_suite_seeds_with_options`, `run_sealed_suite_with_options`, `run_sealed_suite`

### `src/serve.rs` (1097 lines)
> Zero-dependency line-delimited JSON (JSONL) live protocol (`morphcore serve`)
- **Types**: `JsonVal`, `ServeSession`
- **Functions**: `get`, `as_str`, `as_f64`, `as_arr`, `as_obj`, `parse_json`, `new`, `handle_line`, `run_serve`

### `src/snapshot.rs` (125 lines)
> CLI-only atomic snapshot save/load (`temp + fsync + rename`, checksummed).
- **Functions**: `save_snapshot_atomic`, `load_snapshot`

### `src/stream.rs` (547 lines)
> Zero-copy streaming tabular numeric reader (`BufRead`) supporting
- **Types**: `MissingPolicy`, `StreamSummary`, `StreamOptions`
- **Functions**: `run_stream_encoder`, `run_stream`, `run_stream_with_policy`, `run_stream_with_options`

### `src/stress.rs` (596 lines)
> Generated unseen-task stress protocol (`morphcore stress`, P11 M0).
- **Types**: `StressFamily`, `StressTask`, `StressOptions`, `StressFamilyReport`, `StressSummary`
- **Functions**: `generate_task`, `run_stress_suite_with_options`, `run_stress_suite_with_workers`, `run_stress_suite`

### `src/swarm.rs` (118 lines)
> Multi-world parallel swarm evaluation (`morphcore swarm`, Pillar #4).
- **Types**: `SwarmMetric`, `SwarmReport`
- **Functions**: `world_seed`, `run_swarm`

### `src/telemetry.rs` (465 lines)
> Real-world telemetry validation suite (`morphcore telemetry`):
- **Types**: `TelemetryTaskReport`
- **Functions**: `run_drift_sensor_missing`, `run_coupled_multi_sensor`, `run_lag_series_drift`, `run_telemetry_suite_with_workers`, `run_telemetry_suite`

### `src/typed_input.rs` (373 lines)
> Typed input schema for `serve` and the schema sidecar (P11 M1).
- **Types**: `FieldKind`, `TypedField`, `TypedInput`
- **Functions**: `parse`, `period`, `width`, `end_slot`, `reservation_end`, `is_empty`, `len`, `next_free_slot`, `find`, `names`, `declare`, `hash_token`, `cyclic_pair`, `encode`, `serialize_lines`, `parse_line`

### `src/world.rs` (387 lines)
> Shared-trunk `WorldModel<S>` physics dynamics engine, microsecond action-sequence
- **Types**: `WorldModel`, `PhysicsControlReport`, `CausalInvarianceReport`
- **Functions**: `new`, `encode`, `predict_next`, `observe_transition`, `state_bytes`, `total_mutations`, `plan_action`, `run_physics_flip_benchmark`, `run_causal_invariance_benchmark`, `run_world_suite_with_workers`

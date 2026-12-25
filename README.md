# Morphcore

<!-- aegean:media:start -->
<p align="center"><img src="assets/social-preview.svg" alt="Morphcore social preview" width="100%"></p>
<p align="center"><a href="LICENSE"><img src="https://img.shields.io/badge/license-ASL--1.1-1c7ed6" alt="License"></a> <a href="https://github.com/AegeanWorks/AIKit"><img src="https://img.shields.io/badge/AIKit-integrated-6f42c1" alt="AIKit Integrated"></a></p>
<!-- aegean:media:end -->


L1-cache-resident, zero-dependency Rust self-reshaping compositional feature graph for continual online prediction under shifting regimes.

## ⚡ 30-Second Cold-Start Quick Reference

- **Runtime Prerequisites**: Rust >= 1.75 (Cargo, single-core CPU, zero GPU, zero external runtime crates)
- **Canonical Regression Shield Gate**:
```bash
cargo test --quiet -- --test-threads=1
```
- **Run Full Benchmark Suite (~10 ms single-core, ~4.3 ms with `--workers auto`; 7 scenarios × 5 models × 3 seeds)**:
```bash
cargo run --release -- bench
cargo run --release -- bench --workers auto
```
- **Train Pure Logic, Math & Coding Curriculum (~53 ms, 22,000 problems)**:
```bash
cargo run --release -- train --suite all --rounds 4 --samples 500 --save reasoning_brain.mcrp
```
- **Run Physics World-Model MPC & Causal Invariance (~6 ms)**:
```bash
cargo run --release -- world
```
- **Run Stateful Algorithmic FSM Suite (Autonomous 32-bit Parity, Stack Depth, Running Min/Max)**:
```bash
cargo run --release -- fsm
```
- **Run Hidden-State POMDP Working-Memory Suite (Zero-Echo Temporal XOR, Velocity-Hidden Physics, Delayed-Cue Recall, Hidden-Rule Flip)**:
```bash
cargo run --release -- memory
```
- **Interactive Chat (Offline Zero-GPU `<1 ms`, or Optional Local-LLM Voice Box)**:
```bash
# Offline zero-GPU English REPL (bind names, teach, predict, why, explain, train)
cargo run --release -- chat --load reasoning_brain.mcrp --save reasoning_brain.mcrp

# Split-Brain mode: attach a local llama-server / Ollama voice box over HTTP
cargo run --release -- chat --llm http://127.0.0.1:8080 --model local --load reasoning_brain.mcrp
```
- **Multi-Output Shared-Trunk & Active `H=3` World-Model Planning Suite (`18.7 KB`, 1 CPU core, `< 20 ms`)**:
```bash
cargo run --release -- plan
```
- **Real-World Telemetry Validation Suite (~8 ms: drift/missing/spikes sensor fusion, coupled K=2 multi-sensor, nonlinear lag series)**:
```bash
cargo run --release -- telemetry
```
- **Parallel Backend & Multi-World Swarm (`--workers <N|auto>` on every suite; K-seed robustness with mean/worst/best)**:
```bash
cargo run --release -- swarm --worlds 8 --workers auto   # ~197 ms -> ~38 ms on 16 logical cores
cargo run --release -- telemetry --workers 4             # deterministic, bit-identical to single-core
```
- **Inspect Live DAG Formulas & Skill Bank (`--json` supported)**:
```bash
cargo run --release -- inspect --load reasoning_brain.mcrp
```
- **Live JSONL Protocol Server (for Python / external apps; supports `--head-dim <1..=4>`, `--recurrent`, `{"op":"reset_episode"}`, multi-head `"y":[...]` / `"y_hat_vec":[...]`, `null`/omitted feature mean-imputation, and `{"op":"reset","head_dim":K}`)**:
```bash
cargo run --release -- serve --recurrent --load reasoning_brain.mcrp --save reasoning_brain.mcrp
```
- **Stream Any Numeric CSV / Univariate Time-Series (UTF-8 BOM safe; `--head-dim <1..=4>`, `--missing skip|hold|mean`, `--recurrent` supported)**:
```bash
cargo run --release -- stream --file data.csv --lags 4 --recurrent --save state.mcrp
cargo run --release -- stream --file sensors.csv --head-dim 2 --missing hold --save multi.mcrp
```
- **Thin Zero-Dependency Python Client (`morphcore_client.py`, stdlib only)**:
```bash
python morphcore_client.py --self-test
```
```python
from morphcore_client import connect
with connect(recurrent=True) as mc:
    mc.bind(["temp", "humidity", "load"], "power")
    mc.teach([35.0, None, 5.2], 101.0)
    print(mc.predict([35.0, 52.0, 5.2]))
```

## 🧠 Architecture & Measured Results

MorphCore is an L1-cache-resident (**~18.7 KB** live state, `<= 24 KB`) compositional feature DAG with internal gated recurrent working memory and shared-trunk multi-output heads (`K <= 4`) combining:
- **Online Welford Input/Target Normalization** (`OnlineScaler`) so arbitrary unscaled streams stay bounded.
- **Paired Linear Backbone + Sparse Top-K Plastic Specialists** (`Linear`, `Abs`, `TanhLut`, `Product`, `Threshold` up to depth-2 DAG).
- **Jacobi Reverse-Topological Autostep** (`f64` traces + exact `f64::exp()`, `f32` weights, NaN/Inf firewall).
- **Two-Stage Plasticity Hierarchy**: fast synaptic deconsolidation on abrupt CUSUM shifts + transactional structural mutation (`Box<Graph>` snapshot, ridge residual-projection init, leak-free held-out + probe-ring eval, ≥ 8% structural gain margin).
- **Activation-Gated CBP Utility & Self-Contained Skill Bank** (`MotifPort::{Raw, Local}` — zero slot aliasing, dormant specialist protection).

| Scenario (3-seed Mean MSE) | `fixed-nlms` | `reset-nlms` | `flat-moe` (ablation) | **`morphcore`** |
| :--- | :---: | :---: | :---: | :---: |
| `1-compositional-shift` | 0.3689 | 0.3192 | 0.4114 | **0.2870** |
| `2-multi-modal` | 0.5133 | 0.5573 | 0.6145 | **0.5354** |
| `3-overlapping-switch` | 0.3145 | 0.1211 | 0.6215 | **0.1614** |
| `4-nested-drift` | 0.6630 | 0.6612 | 0.8190 | **0.7418** |
| `5-revisit-transfer` | 0.2981 | 0.2529 | 0.4211 | **0.2115** |
| `6-long-horizon-20` | 0.8565 | 0.5047 | 1.2630 | **0.4644** |
| `7-stationary-spikes` | 1.5198 | 1.6462 | 1.5929 | **1.4631** (`≤1` mut) |

*Full 7-scenario × 5-model × 3-seed suite runs in **~21 ms** on 1 CPU core (0 GPU); `morphcore` beats the fair `flat-moe` ablation on **7/7 scenarios** and beats every baseline (including `reset-nlms`) on `1-compositional-shift`, `5-revisit-transfer`, `6-long-horizon-20`, and `7-stationary-spikes`.*

### Real-World Telemetry (`morphcore telemetry`, unscaled sensors, 3 seeds, ~8 ms)

Linear baselines are scale-normalized (`StdNlmsBaseline` / `StdResetNlmsBaseline`: online Welford z-score + NLMS) so unscaled physical units stay fair; `Alt` is task-specific.

| Telemetry Task | Metric | **`morphcore`** | Best normalized linear | `Alt` |
| :--- | :---: | :---: | :---: | :---: |
| `1-drift-sensor-missing` (4% missing, 2% spikes, drift, regime shift) | MSE | **0.7361** | 0.8224 | 1.0831 (`flat-moe`) |
| `2-coupled-multi-sensor` (shared `z0*z1`, 1× `18,728 B` K=2 graph) | MSE | **0.5926** | 1.2135 (2× linear) | 0.4680 (2× scalar `Graph`, `37,456 B`) |
| `3-lag-series-drift` (nonlinear oscillator, 4% missing, regime shift) | PostShiftMSE | **4.1061** | 4.4974 (AR(4)) | 6.2020 (persistence) |

*On Task 2 the shared K=2 trunk beats two scale-normalized linear heads (~2× lower MSE) using one `18,728 B` graph; two independent scalar graphs reach lower MSE (`0.4680`) at twice the state (`37,456 B`), so the shared trunk trades some accuracy for 44% smaller memory. Multi-head graphs emit the zero prior mean before their first observation (`scaler.count == 0`), avoiding unscaled cold-start extrapolation.*

### Shared-Trunk Physics World Model & Action-Sequence MPC (`morphcore world`, ~5 ms)

`WorldModel<S>` now uses one shared-trunk `Graph` (`head_dim = S`, single forward pass per predicted transition) and plans over true action sequences (`|A| = 3`, `H = 4`, `γ = 0.90`, 120 DFS transitions per tick) instead of two independent scalar graphs with a decaying repeated-action rollout.

| Metric | Before (2 graphs, fixed decay rollout) | **After (1 shared trunk + DFS)** |
| :--- | :---: | :---: |
| Phase1 MSE | 0.0139 | **0.0013** |
| Post-Flip MSE | 0.0089 | **0.0003** |
| Linear / Zero-Action MPC Post-Flip MSE | 16.0000 | 16.0000 |
| World-model live state | 37,456 B (`2 × Graph`) | **18,728 B** (`1 × Graph`) |
| Multi-Environment Causal Invariance | 0.0301 | 0.0301 |

### ⚡ Parallel Backend & Multi-World Swarm (`Pillar #4`, zero external crates)

`src/parallel.rs` provides a deterministic, order-preserving scoped-thread executor (`std::thread::scope` + atomic work queue) with no shared mutable state. Every benchmark suite accepts `--workers <N|auto>` (default `1` = single-core contract); results are **bit-identical** regardless of worker count. `morphcore swarm` fans out `worlds × 9` independent `(world, metric)` tasks (4 POMDP memory, 3 telemetry, physics-flip MPC, causal invariance) and reports mean / worst / best per metric across seeds.

| Workload (release, 16 logical cores) | `--workers 1` | `--workers auto` | Speedup |
| :--- | :---: | :---: | :---: |
| `bench --workers auto` (35 scenario-model runs) | 9.90 ms | **4.32 ms** | **2.3×** |
| `plan --workers auto` (3 tasks) | 6.22 ms | **2.91 ms** | **2.1×** |
| `memory --workers auto` (4 POMDP tasks) | 9.34 ms | **6.13 ms** | **1.5×** |
| `telemetry --workers auto` (3 tasks) | 7.58 ms | **5.86 ms** | **1.3×** |
| `fsm --workers auto` (3 tasks) | 1.06 ms | **0.83 ms** | **1.3×** |
| `world --workers auto` (2 tasks) | 6.12 ms | **5.58 ms** | **1.1×** |
| `swarm --worlds 4` (36 independent tasks) | 109.16 ms | **21.72 ms** | **5.0×** |
| `swarm --worlds 8` (72 independent tasks) | 197.40 ms | **38.34 ms** | **5.1×** |
| `swarm --worlds 16` (144 independent tasks) | 415.65 ms | **63.43 ms** | **6.6×** |

*Single-task-heavy suites (`world`, `telemetry`, `memory`) are bounded by their slowest single task (physics MPC ~5.4 ms, coupled multi-sensor ~4.8 ms, delayed-cue recall ~4.6 ms). `morphcore swarm --worlds 4` also exposes honest multi-seed variance: e.g. `memory:3-delayed-cue-recall` mean `0.4597` (worst `1.2641`, best `0.0291`) and `world:shifting-physics-flip` mean `0.0339` (worst `0.0603`, best `0.0020`) — the default single-seed suite runs on one world, while `swarm` quantifies worst-case behavior across seeds.*

### 🛠️ AIKit Commands (run from the AIKit folder)
| Role | Command |
|---|---|
| Status, task and gates | `aikit status morphcore` |
| Phase 4: every gate | `aikit check morphcore` |
| Repair memory and map, then check | `aikit fix morphcore` |
| Resume an interrupted task | `aikit resume morphcore` |

## 🧾 Evidence Capture

- Capture the command, UTC timestamp, commit/HEAD, exit code and raw log under `evidence/<YYYY-MM-DD>-<topic>/` before claiming a result.
- Record the folder's retention rule in `.gitignore` when it is not meant to be published; keep text logs byte-exact.

## 📦 What's Inside

```text
morphcore/
├── .gitattributes            <- LF line endings on every platform
├── .gitignore                <- transient AIKit state excluded
├── LICENSE                   <- Aegean Science License 1.1 (ASL-1.1): free non-commercial research
├── COMMERCIAL.md             <- Commercial licensing terms
├── ASSETS.md                 <- Asset/data manifest: what the license covers
├── LICENSES/                 <- REUSE license texts
├── REUSE.toml                <- Machine-readable SPDX metadata
├── README.md
├── Cargo.toml                <- Zero-dependency Rust crate ([profile.test] opt-level = 2)
├── Cargo.lock                <- Reproducible Rust lockfile
├── assets/                   <- Brand SVG logo and social preview
├── src/                      <- Core library, baselines, benchmarks & CLI
├── tests/                    <- Deterministic unit & benchmark gates
├── morphcore_client.py       <- Thin zero-dependency Python JSONL client for `serve`
├── inventory.py              <- AI-compat inventory: kind|name|locator lines (ADR-315)
├── demo.py                   <- AI-compat scripted drive: WORLD-DELTA lines (ADR-315)
└── .aikit/                   <- this project's memory: record, ledger, decisions
```

<!-- aegean:brand-assets:start -->
## 🎨 Brand Assets

> **AIKit-Generated Brand Artwork.** The banner and logo are **generated by AIKit** from procedural artwork. They are illustrative and may not literally depict every feature or the full project scope.
<!-- aegean:brand-assets:end -->

## 📜 License

Free for non-commercial research and teaching under the Aegean Science License 1.1 (ASL-1.1); see [LICENSE](LICENSE). It allows publication, reproducibility sharing, text/data mining and non-commercial ML training. Commercial or industry-sponsored use needs the Aegean Commercial License 1.0 (ACL-1.0); see [COMMERCIAL.md](COMMERCIAL.md).

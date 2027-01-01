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
- **Run Full Benchmark Suite (~10.6 ms single-core, ~4.7 ms with `--workers auto`; 7 scenarios × 5 models × 3 seeds)**:
```bash
cargo run --release -- bench
cargo run --release -- bench --workers auto
```
- **Train Pure Logic, Math & Coding Curriculum (~26 ms, 22,000 problems)**:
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
- **Multi-Output Shared-Trunk & Active `H=3` World-Model Planning Suite (`21.1 KB`, 1 CPU core, `< 20 ms`)**:
```bash
cargo run --release -- plan
```
- **Real-World Telemetry Validation Suite (~8 ms: drift/missing/spikes sensor fusion, coupled K=2 multi-sensor, nonlinear lag series)**:
```bash
cargo run --release -- telemetry
```
- **Real-World Prequential Datasets (`diabetes-8`, `co2-lag4`, `sunspots-lag8`) with zero-dep linear/MLP baselines (~5 ms)**:
```bash
cargo run --release -- realdata
```
- **Held-Out Real Datasets (`1-airfoil-5`, `2-nile-lag4`; vendored after sealed baseline; ~6 ms)**:
```bash
cargo run --release -- heldout
```
- **Generated Unseen-Task Stress Protocol (11 families x 3 seeds = 33 tasks at run time, `--rls` opt-in readout, `--workers <N|auto>`, ~17 ms)**:
```bash
cargo run --release -- stress
cargo run --release -- stress --rls                         # opt-in mixed RLS readout on the same 33 tasks
```
- **Sealed Randomized Evaluation (11 families x 12 seeds = 132 tasks with structure sampled per seed, per-seed spread + bootstrap 90% CI, `--rls` opt-in, `--workers <N|auto>`, ~60 ms)**:
```bash
cargo run --release -- sealed
cargo run --release -- sealed --rls                         # opt-in mixed RLS readout on the sealed protocol
```
- **Parallel Backend & Multi-World Swarm (`--workers <N|auto>` on every suite; K-seed robustness with mean/worst/best)**:
```bash
cargo run --release -- swarm --worlds 8 --workers auto   # ~179 ms -> ~34 ms on 16 logical cores
cargo run --release -- telemetry --workers 4             # deterministic, bit-identical to single-core
```
- **Inspect Live DAG Formulas & Skill Bank (`--json` supported)**:
```bash
cargo run --release -- inspect --load reasoning_brain.mcrp
```
- **Live JSONL Protocol Server (for Python / external apps; supports `--head-dim <1..=4>`, `--recurrent`, `{"op":"reset_episode"}`, multi-head `"y":[...]` / `"y_hat_vec":[...]`, `null`/omitted feature mean-imputation, `{"op":"reset","head_dim":K}`, and typed input schema via `{"op":"schema","fields":[...]}` for cyclic timestamps, categorical hashing and missingness indicators)**:
```bash
cargo run --release -- serve --recurrent --load reasoning_brain.mcrp --save reasoning_brain.mcrp
```
- **Stream Any Numeric CSV / Univariate Time-Series (UTF-8 BOM safe; `--head-dim <1..=4>`, `--raw-dim <9..=32>` wide raw encoder, `--missing skip|hold|mean`, `--recurrent`, `--rls`, `--log-target`, `--diff` supported)**:
```bash
cargo run --release -- stream --file data.csv --lags 4 --recurrent --save state.mcrp
cargo run --release -- stream --file sensors.csv --head-dim 2 --missing hold --save multi.mcrp
cargo run --release -- stream --file wide12.csv --raw-dim 12 --missing hold --save wide.mcrp
cargo run --release -- stream --file levels.csv --lags 4 --diff --save levels.mcrp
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

MorphCore is an L1-cache-resident (**~21.1 KB** live state, `<= 24 KB`) compositional feature DAG with internal gated recurrent working memory and shared-trunk multi-output heads (`K <= 4`) combining:
- **Online Welford Input/Target Normalization** (`OnlineScaler`) so arbitrary unscaled streams stay bounded.
- **Paired Linear Backbone + Sparse Top-K Plastic Specialists** (`Linear`, `Abs`, `TanhLut`, `Product`, `Threshold`, `Sin` up to depth-2 DAG).
- **Jacobi Reverse-Topological Autostep** (`f64` traces + exact `f64::exp()`, `f32` weights, NaN/Inf firewall).
- **Two-Stage Plasticity Hierarchy**: fast synaptic deconsolidation on abrupt CUSUM shifts + transactional structural mutation (`Box<Graph>` snapshot, ridge residual-projection init, leak-free held-out + probe-ring eval, ≥ 8% structural gain margin).
- **Activation-Gated CBP Utility & Self-Contained Skill Bank** (`MotifPort::{Raw, Local}` — zero slot aliasing, dormant specialist protection).

| Scenario (3-seed Mean MSE) | `fixed-nlms` | `reset-nlms` | `flat-moe` (ablation) | **`morphcore`** |
| :--- | :---: | :---: | :---: | :---: |
| `1-compositional-shift` | 0.3689 | 0.3192 | 0.4114 | **0.2870** |
| `2-multi-modal` | 0.5133 | 0.5573 | 0.6145 | **0.5354** |
| `3-overlapping-switch` | 0.3145 | 0.1211 | 0.6215 | **0.1614** |
| `4-nested-drift` | 0.6630 | 0.6612 | 0.8190 | **0.7321** |
| `5-revisit-transfer` | 0.2981 | 0.2529 | 0.4211 | **0.2115** |
| `6-long-horizon-20` | 0.8565 | 0.5047 | 1.2630 | **0.4644** |
| `7-stationary-spikes` | 1.5198 | 1.6462 | 1.5929 | **1.4631** (`≤1` mut) |

*Full 7-scenario × 5-model × 3-seed suite runs in **~10.6 ms** on 1 CPU core (0 GPU), or **~4.7 ms** with `--workers auto`; `morphcore` beats the fair `flat-moe` ablation on **7/7 scenarios** and beats every baseline (including `reset-nlms`) on `1-compositional-shift`, `5-revisit-transfer`, `6-long-horizon-20`, and `7-stationary-spikes`.*

### Real-World Telemetry (`morphcore telemetry`, unscaled sensors, 3 seeds, ~8 ms)

Linear baselines are scale-normalized (`StdNlmsBaseline` / `StdResetNlmsBaseline`: online Welford z-score + NLMS) so unscaled physical units stay fair; `Alt` is task-specific.

| Telemetry Task | Metric | **`morphcore`** | Best normalized linear | `Alt` |
| :--- | :---: | :---: | :---: | :---: |
| `1-drift-sensor-missing` (4% missing, 2% spikes, drift, regime shift) | MSE | **0.7361** | 0.8224 | 1.0831 (`flat-moe`) |
| `2-coupled-multi-sensor` (shared `z0*z1`, 1× `21,280 B` K=2 graph) | MSE | **0.5926** | 1.2135 (2× linear) | 0.4680 (2× scalar `Graph`, `42,560 B`) |
| `3-lag-series-drift` (nonlinear oscillator, 4% missing, regime shift) | PostShiftMSE | **4.1061** | 4.4974 (AR(4)) | 6.2020 (persistence) |

*On Task 2 the shared K=2 trunk beats two scale-normalized linear heads (~2× lower MSE) using one `21,280 B` graph; two independent scalar graphs reach lower MSE (`0.4680`) at twice the state (`42,560 B`), so the shared trunk trades some accuracy for 44% smaller memory. Multi-head graphs emit the zero prior mean before their first observation (`scaler.count == 0`), avoiding unscaled cold-start extrapolation.*

### 📊 Real-World Prequential Datasets (`morphcore realdata`, 3 vendored public datasets / 4 tasks, ~6 ms)

Protocol: every model predicts then updates online on every row, but MSE is scored only after a 20% burn-in (so cold-start scaler priors on unscaled targets do not dominate). All models share the same `OnlineScaler` Welford z-scoring as `Graph`. Baselines are zero-dependency: `std-nlms` (lr 0.25), `std-reset-nlms` (lr 0.35), `online-rls` (ridge RLS, λ=1, P₀=I, residual clipped ±8), `online-mlp` (8→16 tanh→1, SGD lr 0.02, residual clipped ±3), plus the trivial floor (online mean for `diabetes-8`; persistence `y_{t-1}` for lag tasks). `4-diabetes-10-wide` feeds all 10 raw diabetes columns through `Graph::new_raw` against matching wide zero-dep baselines (`WideStdNlmsBaseline` / `WideOnlineRlsBaseline`: same Welford z-scoring and hyperparameters on `raw_dim` columns). Data: see `ASSETS.md`.

| Task (rows / scored) | **MorphCore** | StdNLMS | StdReset | OnlineRLS | OnlineMLP | Floor | MC muts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1-diabetes-8` (442 / 354) | **3986.6** | 4443.3 | 4902.2 | 3624.6 | 3547.0 | 6231.9 (mean) | 1 |
| `2-co2-lag4` (2280 / 1824) | 0.2895 | 0.2478 | 0.7868 | **0.2440** | 0.3251 | 0.2487 (persist) | 0 |
| `3-sunspots-lag8` (301 / 241) | 752.6 | 424.2 | 432.6 | 401.8 | **336.5** | 643.7 (persist) | 3 |
| `4-diabetes-10-wide` (442 / 354) | **3728.9** | 3983.2 (wide) | — | **3408.4** (wide) | — | 6231.9 (mean) | 1 |

**Honest verdict:** MorphCore beats both normalized linear baselines and the mean floor on `diabetes-8`, but loses to online RLS/MLP there; the opt-in wide encoder on all 10 columns beats both the 8-wide task (3728.9 vs 3986.6) and wide NLMS (3983.2) but still loses to wide RLS (3408.4). A scalar-only stricter mutation gate (`0.90` vs `0.92`; multi-head keeps `0.92`) rejects one spurious wide-encoder mutation (`4 → 1`) with `+0 B`, `bench`/`world`/`fsm`/`plan`/`telemetry` MSEs unchanged; `train` mutations `74 → 72`. On both lagged time series it loses to NLMS/RLS/MLP and even to the persistence floor (the 3 sunspots mutations are mostly spurious and are later recycled). Root causes: (a) hard CUSUM forgetting fires on mild drift — `co2-lag4` wipes at 4 ticks (`|r|` 0.45–0.86), `sunspots-lag8` at 2 ticks (`|r|` 0.87, 1.21), resetting weights to 5%; (b) blocking mutations cuts `sunspots-lag8` MSE `752.6 → 666.3`. Evidence: the 8-D core is not the bottleneck on ≤8-feature real data — the online linear/robust learner and mutation gating are.

### 🧬 Wide Raw-Input Encoder (`P8`, opt-in for >8 raw features, `21,280 B`)

Hard-coded `D = 8` input width was lifted for real schemas without touching any 8-wide benchmark:
- **Boundary hardening (M1):** `MAX_RAW_IN = 32`; `stream`/`serve`/`chat` reject wider inputs with explicit `Why/Fix` errors instead of silently truncating (stream exits 2; `parse_row_into` counts true CSV columns into a 36-float stack buffer).
- **Real-data validation (M2):** `morphcore realdata` runs four tasks over three vendored public datasets against zero-dep baselines (`std-nlms`, `std-reset-nlms`, `online-rls`, `online-mlp`, floor) with a 20% burn-in, including `4-diabetes-10-wide` for the wide encoder. Results above: MorphCore wins `diabetes-8` over both NLMS baselines and the mean floor but loses to RLS/MLP; on `co2-lag4` and `sunspots-lag8` it loses to NLMS/RLS/MLP and persistence. Tested learner tweaks (higher `G_MAX`, backbone alpha floor, softer/disabled CUSUM reset, adaptive clip, detector EMA, delayed mutations, graded/soft/retained pre-reset variants) all regressed synthetic suites and were reverted — the 8-D learner's robustness trade-off stands; the encoder was scoped as **input capacity** rather than an accuracy fix. Analysis shows the promotion clause fires on `|r|` 0.45–1.21 in real data while genuine synthetic shifts include `|r|` 0.75–0.90, so no stateless residual/EMA threshold separates them; the gap is left documented rather than traded against synthetic robustness.
- **Wide encoder (M3):** `Graph::new_raw(seed, raw_dim)` (9..=32) stores per-column Welford stats and EWMA relevance moments, selects the top `D = 8` raw columns by `|corr(raw_i, y)|` once at 24 observations (before any structural mutation is allowed), resets the backbone/ring on mapping change, and exposes `predict_raw`/`update_raw`. Inactive when `raw_dim <= D` (all existing suites verified bit-identical, `0.0000` MSE diff).
- **Exposed via:** `stream --raw-dim K` (CSV with `K` features + targets, or long-lag window `--lags K` with `K > 8`: one raw column per lag, auto-creates the wide encoder; mismatched `--lags`/`--raw-dim` rejected), `inspect` text/JSON (`raw_dim`, `raw_encoder_active`, `raw_selected`, `raw_sel`). Snapshot magic `MCRP0009`; `size_of::<Graph>() = 21,280 B` (3,296 B under the 24 KB L1 cap). `--rls` composes with the wide encoder/long-lag windows (`--raw-dim 10` diabetes `3926.9 → 3659.5`; lag-12 `--lags 16` `0.0046 → 0.0040`); `--rls` with `--head-dim > 1` or a non-RLS snapshot exits 2.

| Wide encoder probe (12 raw features, only cols 9 & 11 informative) | Value |
| :--- | :---: |
| Selected columns after 24 observations | `[9, 11, 5, 3, 0, 7, 2, 4]` (includes both informative) |
| Post-selection online MSE (300 rows, last 200) | `< 0.12` vs `~1.05` zero baseline (test #55) |
| `stream --raw-dim 12` on 13-col CSV (200 rows) | `rows=200 mse=0.324` (includes 24-obs warmup); reload second pass `mse=0.00009` |
| Default graph on 13-col CSV / mismatched `--lags` / `--head-dim 2` | exit 2 with clear Why/Fix errors |
| Lag-12 synthetic series `--lags 16` (wide encoder, picks lag 12) | `mse=0.0048` vs `0.0080` at `--lags 8` |

### 🎯 Mixed Ridge-RLS Readout (`P10`, opt-in scalar head, `21,280 B`)

The real-data gap was traced to the online learner rather than input width; `Graph::new_rls(seed)` adds an opt-in mixed ridge-RLS readout (`f64`, λ = 0.99, P₀ = I, residual clipped ±8, adaptive outlier skip) over `D = 8` normalized inputs + 4 selected node activations + bias (`RLS_DIM = 13`, `+1,464 B`: `w[13]` + symmetric `P[13][13]`). It replaces the scalar readout only; the DAG backbone still trains with Autostep, and when the flag is off (`default`) `predict`/`update` bit-identically use the legacy path. On a strong-surprise CUSUM trigger (`global_surprise > 3.0 × global_err_ema.max(0.05)`) the readout re-opens: covariance diagonal `P[i][i] += 0.5` (keeps `P` SPD) and weights `w *= 0.2`; mild/seasonal drift leaves the mapping intact (`RLS_REOPEN_RATIO/ADD/W_SCALE` in `lib.rs`). High-EMA triggers without a CUSUM shift propose structural mutations so the readout gets nonlinear specialist activation columns (`RLS_MUTATION_MARGIN = 0.50`: half the scalar margin so only large nonlinear gains commit); the activation columns are filled by the `RLS_K = 4` selected active nodes with the **lowest slow `err_ema`** (tie: lowest index), not by current output magnitude, so each column stays bound to the same node across ticks (ranking by output magnitude swaps column identities whenever activations reorder, which scrambled the learned weights once specialist nodes were active). The covariance diagonal is capped at `RLS_P_DIAG_MAX = 1000` (whole matrix rescaled, preserving SPD): without it the λ = 0.99 covariance grows exponentially under weak/collinear excitation on long streams, loses SPD through round-off and weights saturate at the ±8 clamp — a twice-repeated CO2 stream gave MSE `15903` vs `1.34` with the cap (`0.1971 → 0.2071` on the single-pass `co2-lag4-rls`).
- **Exposed via:** `Graph::new_rls`, `stream --rls`, `stress --rls`, `realdata` tasks `5-diabetes-8-rls` / `6-co2-lag4-rls` / `7-sunspots-lag8-rls`, `inspect` (`rls_enabled`, text line), `explain_prediction` synthetic RLS contribution. Snapshot magic `MCRP0009`; `size_of::<Graph>() = 21,280 B` (`3,296 B` under the 24 KB L1 cap; `2 × Graph = 42,560 B`).
- **Pre-flight probe (λ sweep, 8 inputs + 3 activations):** λ=1.0/0.995/0.99 gave `diabetes-8` `3515 / 3416 / 3429`, `co2-lag4` `0.259 / 0.210 / 0.209`, `sunspots-lag8` `436 / 391 / 367` — beating plain `online-rls` on all three real tasks at λ ≤ 0.995. A robust adaptive gate skips RLS updates when `|residual| > 3 × running |residual| EMA` (`rls_err_ema`, `+8 B`); on synthetic `bench` the gated head now matches or beats the plain graph on `4-nested-drift` and `7-stationary-spikes` (e.g. seed 0 spikes `2.313 → 2.142`) while slightly trailing on some regime-shift scenarios, so it stays **opt-in** (not the default).

| `realdata` task | MorphCore | **MorphCore+RLS** | OnlineRLS |
| :--- | :---: | :---: | :---: |
| `1-diabetes-8` / `5-diabetes-8-rls` | 3986.6 | **3383.1** | 3624.6 |
| `2-co2-lag4` / `6-co2-lag4-rls` | 0.2895 | **0.2071** | 0.2440 |
| `3-sunspots-lag8` / `7-sunspots-lag8-rls` | 752.6 | **324.8** | 401.8 |

*Suite wall times are unchanged when RLS is off (`bench` ~11 ms, `realdata` ~7 ms incl. the new task); the RLS `13×13` update costs ~`0.12 µs/sample`.*

**Regime-shift reopen + nonlinear mutations (`P11`, `stress --rls`):** without the reopen, the opt-in RLS readout wins 19/33 generated stress tasks (`mean_ratio 0.891`, `worst_decile_ratio 1.288`, recovery `53.1 ticks`) and trails the plain graph on `9-abrupt-flip` (`0.3094` vs `0.0997`). With the strong-surprise reopen (`RLS_REOPEN_RATIO = 3.0`, `P += 0.5 I`, `w *= 0.2`), it wins `22/33` (`mean_ratio 0.791`, `worst_decile_ratio 1.083`, recovery `41.0 ticks`); `9-abrupt-flip` drops `0.3094 → 0.0773` (100% wins) and `10-gradual-drift` `0.0827 → 0.0736`. Adding mutations-under-RLS (stable `err_ema`-ranked activation columns + `RLS_MUTATION_MARGIN = 0.50`) lifts it to **25/33** (`mean_ratio 0.736`, `worst_decile_ratio 1.083`, recovery `41.0 ticks`): `2-nonlinear-mixture` `0.1158 → 0.0357` (0% → 100% wins), `5-label-noise` `0.9548 → 0.9525`, every other family MSE identical to the reopen-only run; real-data RLS tasks are `5` `3383.1`, `6` `0.2071` (covariance cap below), `7` `324.8` and all default-path suites are bit-identical. Margins `0.60–0.70` let one spurious sunspots mutation through (`324.8 → 327.7`); `0.50` keeps it out. RLS still loses `8-lags` (`0.0026` vs `0.0025`) and `11-periodic-switch` (`0.7333` vs `0.6797`).

### 🧪 Generated Unseen-Task Stress Protocol (`P11 M0`, `morphcore stress`, ~17 ms)

`morphcore stress` generates 11 families x 3 seeds = 33 tasks at run time from parameterized families (no fixed bench scenarios), with a shared 20% burn-in and online mean-imputation of NaN inputs, and scores MorphCore against `std-nlms`, `online-rls`, `online-mlp` and the mean floor. `--rls` evaluates `Graph::new_rls` instead of the default graph; `--workers <N|auto>` is supported; rows are bit-identical across worker counts. `Win%` is the fraction of seeds where MorphCore MSE is at most the best of the three model baselines; `RecTicks` is mean ticks to recover to `1.5 x pre-shift MSE + 0.05` after a regime change (gradual drift measured after the 64-tick transition completes).

| Family | MorphCore | StdNLMS | OnlineRLS | OnlineMLP | Floor | Win% | RecTicks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-linear-mixture` | **0.0064** | 0.0085 | 0.0081 | 0.0684 | 0.7449 | 33% | — |
| `2-nonlinear-mixture` | **0.0359** | 0.1228 | 0.1131 | 0.1193 | 0.2020 | 100% | — |
| `3-scale-shift` | **225182.7** | 1494019.7 | 364960.7 | 254887.4 | 1007615.0 | 67% | — |
| `4-heavy-tail` | 0.4776 | 0.4926 | **0.4648** | 0.5185 | 1.5792 | 33% | — |
| `5-label-noise` | 1.1330 | 1.0594 | **1.0084** | 1.0915 | 1.9082 | 0% | — |
| `6-missingness` | **0.3316** | 0.2955 | **0.2841** | 0.3412 | 1.1847 | 0% | — |
| `7-collinear` | 0.0048 | **0.0044** | 0.0174 | 0.0403 | 1.3910 | 33% | — |
| `8-lags` | 0.0034 | 0.0030 | **0.0025** | 0.0029 | 0.0039 | 0% | — |
| `9-abrupt-flip` | **0.0997** | 0.2266 | 0.9991 | 0.3157 | 0.9971 | 100% | 45.7 |
| `10-gradual-drift` | **0.0751** | 0.1247 | 0.7139 | 0.2243 | 0.9801 | 100% | 19.0 |
| `11-periodic-switch` | 0.7892 | **0.6797** | 0.6936 | 0.6929 | 1.0560 | 0% | 23.3 |

*Suite total ~`16 ms` (single core; ~`7.5 ms` on `--workers 4`), `state=21280 B`, `tasks=33 wins=14 mean_ratio=0.940 worst_decile_ratio=1.378 recovery=29.3 ticks`. MorphCore clearly wins the nonlinear-mixture, scale-shift, abrupt-flip and gradual-drift families, but loses label-noise, missingness, lags and periodic-switch to RLS/NLMS — the M0 scoreboard M1-M5 target.*

**Diagnostics (measured, reverted):**
- Stage-1 resets across the 33 stress tasks: `lags 8`, `label-noise 3`, `missingness 2`, `abrupt-flip 3`, `gradual-drift 2`, `heavy-tail 1`; suppressing resets/mutations helps noisy families (`label-noise 1.133→1.075`, `missingness 0.407→0.314`, `lags 0.0034→0.0029`, `periodic 0.850→0.783`) but hurts `linear` (`0.0064→0.0099`), `nonlinear` (`0.038→0.131`), `abrupt-flip` (`0.100→0.212`), wins `13→8`.
- Post-reset credit gate: thresholds barely moved (2.28–2.37), stress bit-identical. Post-trigger confirmation window (2 hits/4 ticks): helps `label-noise 1.133→1.079`, `missingness 0.407→0.389`, `co2-lag4 0.290→0.234` but regresses `abrupt-flip 0.100→0.112`, `gradual-drift 0.075→0.091`, `bench` (`1-compositional 0.287→0.321`, `6-long-horizon 0.464→0.899`) and `telemetry:1/3`; reverted.
- RLS stress: no reopen `19/33` (`0.891`), strong-surprise reopen `22/33` (`0.791`), + mutations under RLS `25/33` (`0.736`); realdata RLS tasks unchanged.
- M4 probes (reverted): ring-window evidence gate improved `sunspots-lag8 752.6→473.3` and stress `0.967→0.943` but regressed `co2-lag4 0.290→0.418`, `6-long-horizon 0.464→0.535`, `train 6-math-polynomial 0.267→0.944`, `telemetry:1`; regime archive never recalled (ring window at wipe spans the old regime; `0` recalls on `5-revisit-transfer`).
- `11-periodic-switch` (reverted): per-seed default `0.8165/0.9845/0.7481` (`0.8497`) vs NLMS `0.6993/0.7246/0.6153` (`0.6797`); seed 0 `muts=0`, seeds 1–2 `3`; no hard reset (CUSUM peaks only during cooldown, decays via failed-mutation `cusum*=0.5`). Oracle flip-synchronized reset `0.4468/0.6065/0.4150` (`0.4894`). NLMS `lr 0.18–0.6` all `~0.70`; fixed backbone alpha `0.25/0.35/0.5` worse (`0.82/0.89/0.94`); normalized-gradient clamp `0.835` regressed bench; cooldown bypass `0.801`/`0.805` (`K=3.0`) regressed `label-noise` `1.215` or bench; fast/slow ratio `0/27` flips, residual–prediction anti-correlation fires 55 ticks on label-noise, gradient coherence / recent-min / failed-mutation reopen / error-EMA-0.08 regressed other families.

### 🔒 Sealed Randomized Evaluation (`P11 follow-up M0`, `morphcore sealed`, ~60 ms)

Unlike `stress` (fixed family structure: fixed columns, lag depth, shift tick, 32-tick period, fixed scale table, ...), `sealed` samples the *structure* itself per seed from a distribution with its own seed namespace (`SEALED_SEED_TAG = 0x5EA1_ED17_BA5E_0001`), so a single hand-tuned family win cannot read as systemic adaptivity:
- sample length `180..=299` (tabular) / `260..=419` (series); fresh 8-slot feature permutation; noise sigma `0.01..=0.25` (15% heavy-tail on linear); 15% chance of light extra missingness (`3..=8%`);
- nonlinear form/columns/coeffs/frequency (`1.0/1.5/2.0`)/threshold drawn per task; scale-shift scales `{0.01, 0.1, 1, 10, 100, 1000}` with random offsets and target scale/offset; random Cauchy scale/clip; label noise `5..=20%`; missingness `10..=28%`; collinear pattern (zero/constant/copied columns, sources) randomized;
- lags: `2..=8` distinct offsets sampled from `1..=16`, order shuffled, AR coefficients `c1 0.55..0.85`, `c2 -0.4..=-0.1`, `c3 0..=0.25`;
- abrupt-flip at `40..60%`; gradual drift from `35..55%` over `24..=96` ticks; periodic switch with period `16..=48`.

`morphcore sealed` runs 12 seeds per family (132 tasks) with the same 20% burn-in, mean imputation and baselines as `stress`; per family it reports `Ratio med[min..max]` over seeds and a deterministic bootstrap 90% CI of the overall mean ratio (`1000` resamples). Rows are bit-identical across reruns and `--workers`; suite time `60.5 ms` single core (`20.3 ms` on `--workers 4`).

**Baseline at `7efda94` (default graph, no tuning against sealed):**

| Family | MorphCore | StdNLMS | OnlineRLS | OnlineMLP | Floor | Win% | Ratio med [min..max] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1-linear-mixture` | 0.2084 | 0.2287 | 0.2245 | 0.2552 | 1.1260 | 17% | 1.64 [0.98..3.12] |
| `2-nonlinear-mixture` | 0.0885 | 0.1176 | 0.1100 | 0.1194 | 0.2519 | 33% | 1.13 [0.25..1.46] |
| `3-scale-shift` | **931.3** | 9378.8 | 1622.1 | 1127.1 | 3356.8 | 50% | 1.01 [0.33..1.75] |
| `4-heavy-tail` | **1.0576** | 1.1311 | 1.1280 | 1.1110 | 2.2564 | 75% | 0.98 [0.90..1.12] |
| `5-label-noise` | 0.7557 | 0.7093 | 0.6929 | 0.7539 | 1.5204 | 0% | 1.11 [1.01..1.22] |
| `6-missingness` | 0.3956 | 0.3338 | 0.3197 | 0.3800 | 1.2180 | 0% | 1.30 [1.03..1.64] |
| `7-collinear` | 0.0410 | 0.0332 | 0.0345 | 0.0528 | 0.7374 | 33% | 1.04 [0.97..3.37] |
| `8-lags` | 0.0058 | 0.0055 | 0.0050 | 0.0053 | 0.0069 | 0% | 1.17 [1.09..1.38] |
| `9-abrupt-flip` | **0.1262** | 0.1748 | 0.6644 | 0.2457 | 1.2021 | 92% | 0.73 [0.52..1.09] |
| `10-gradual-drift` | **0.0840** | 0.1171 | 0.5529 | 0.1945 | 1.0509 | 75% | 0.80 [0.31..1.49] |
| `11-periodic-switch` | 0.7961 | 0.6275 | 0.6118 | 0.6424 | 1.1805 | 0% | 1.27 [1.09..1.95] |

*Summary: `tasks=132 wins=45 mean_ratio=1.133 [90% CI 1.073..1.196] median=1.089 worst_decile=2.033 recovery=17.0 ticks` — default graph is behind the best baseline on 6/11 families; this is the pre-registered reference. After P11 gates (uncertainty-gated resets, `MULTI_NODE_MIN_RING`, `CUSUM_THRESHOLD=2.4`): `wins=46 mean_ratio=1.086 [1.038..1.138] worst_decile=1.747`.*

**M3 diagnostics (resolved):** the `1-linear-mixture` loss was cold-start mutation: at tick 32 the under-converged base let a 2-node `Threshold+Product` gate commit, trapping the backbone (`0.158` vs no-mut `0.052` vs NLMS `0.0505`); `MULTI_NODE_MIN_RING=48` fixes it.
- Gating probes (reverted): `MIN_RING_FOR_MUTATION 48/64` -> sealed `1.133 -> 1.072/1.103`, `wd 2.033 -> 1.810/2.014` but bench `5-revisit 0.2115 -> 0.2401/0.2263`, stress wins `14 -> 13/11`; non-shift margin `0.6/0.7` -> sealed `1.097/1.117`, stress `0.964/0.942` but bench `2-multi-modal 0.5354 -> 0.5556` and `train`/`memory`/`telemetry` regress.
- RLS probes (reverted): `11-periodic-switch` never reaches CUSUM (high EMA); strong-ratio reopen outside the CUSUM branch at `2.5/3.0/4.0` leaves periodic `0.658/0.649/0.647` and cuts `stress --rls` wins `25 -> 21/22/24`; flip gradient coherence `0.28-0.32` < off-phase `0.35-0.37`; specialists-only `rls_phi` regresses sealed `86 -> 82`, `0.864 -> 0.996` (sunspots-rls `324.8 -> 309.6`).

**M3 follow-up (reverted):** `MU=0.05` improves sealed `45 -> 54` wins, `1.133 -> 1.095`, stress `0.961 -> 0.919` but regresses `train` R4 (`0.1331 -> 0.1390`, `11-code-loop-invar 0.0117 -> 0.2545`). `MATURITY_TICKS=24` (sealed `1.052`) regresses `train`/`plan`/`memory`/`fsm`/`telemetry`. `NU`/`ALPHA_MIN`/`ALPHA_MAX`/`ALPHA_FLOOR_YOUNG`/`E_CLAMP`/`ALPHA_MAX_YOUNG`/`M_FLOOR` sweeps did not clear the gate; warmed-baseline variants regress `plan`/`telemetry`/`train` or bench/co2.

**Cold-start/composite acceptance:** cold margin `0.86-0.88` or multi-node margin `0.85` regress `train` R4 / telemetry `Alt` / the 16-world seed test (reverted). **Shipped `MULTI_NODE_MIN_RING = 48`:** multi-node (>=2 added) scalar non-recurrent mutations wait until ring 48. Sealed `1.126 -> 1.088 [1.040..1.140]`, `wd 2.033 -> 1.747` (linear median `1.64 -> 1.41`, collinear max `3.37 -> 1.79`), stress `0.961 -> 0.940` (`missingness 0.407 -> 0.332`, `periodic 0.850 -> 0.789`), bench `1-compositional 0.2870 -> 0.2804`, `3-overlap 0.1614 -> 0.1566`, fsm `3-flip 0.0356 -> 0.0353`; memory/plan/world/heldout/RLS identical. Trade-offs: telemetry `1-drift 0.7211 -> 0.7328`, train mean `0.1859 -> 0.1779`.

**`morphcore sealed --rls` (same 132 tasks):** `wins=86/132`, `mean_ratio=0.864 [0.829..0.899]`, `median=0.968`, `worst_decile=1.120`, `recovery=28.2 ticks`. Wins 9/11 families (100% linear/scale-shift/heavy-tail/abrupt-flip; 83% label-noise, 75% missingness/gradual-drift, 58% collinear; partial nonlinear 25%); trails `8-lags` and `11-periodic-switch`. RLS is the stronger configuration on unseen structures (86 vs 45 wins).

**Perturbation robustness (`M2`, baseline `7efda94`):** each tuned constant patched alone (rebuild, `sealed` + `sealed --rls`, restore). Over 12 single-constant perturbations RLS mean `0.854..0.893` (all CI upper `<= 0.929`), default `1.119..1.139`: the advantage is architectural, not knife-edge tuning. `ALPHA_MAX_BACKBONE`/`MUTATION_COOLDOWN` headroom (`48-49` wins) not adopted.

| Perturbation | RLS wins / mean [CI] | Default wins / mean [CI] |
| :--- | :---: | :---: |
| `RLS_LAMBDA=0.97` / `0.995` | 78 / 0.854 [0.808..0.900]; 83 / 0.893 [0.858..0.929] | same |
| `RLS_REOPEN_RATIO=2.5` / `3.5` | 82 / 0.880 [0.843..0.915]; 84 / 0.883 [0.846..0.919] | same |
| `RLS_MUTATION_MARGIN=0.40` / `0.60` | 85 / 0.865 [0.830..0.900]; 86 / 0.867 [0.832..0.903] | same |
| `ALPHA_MAX_BACKBONE=0.55` / `0.80` | 88 / 0.864 [0.828..0.900]; 87 / 0.864 [0.829..0.900] | 44 / 1.137 [1.078..1.200]; 48 / 1.123 [1.060..1.189] |
| `CUSUM_THRESHOLD=1.8` / `2.6` | 85 / 0.871 [0.836..0.905]; 86 / 0.864 [0.829..0.899] | 46 / 1.139 [1.079..1.204]; 46 / 1.120 [1.057..1.184] |
| `MUTATION_COOLDOWN=18` / `30` | 85 / 0.868 [0.833..0.903]; 86 / 0.864 [0.829..0.899] | 49 / 1.119 [1.056..1.185]; 48 / 1.122 [1.060..1.188] |

### 🎯 Held-Out Real Datasets (`P11 follow-up M1`, `morphcore heldout`, ~6 ms)

Two datasets vendored after the sealed protocol and never used for tuning (provenance in `ASSETS.md`; FNV-1a checksums in `p12_m1_heldout_checksums_and_baselines`): `1-airfoil-5` (UCI Airfoil Self-Noise, 1,503 rows, 5 features -> SPL, zero-padded to 8) and `2-nile-lag4` (Nile annual flow, 100 years, 4-lag window, ~1898 shift). Same protocol as `realdata`; `MorphRLS` = `Graph::new_rls`.

| Task | MorphCore | MorphRLS | StdNLMS | OnlineRLS | OnlineMLP | Floor |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-airfoil-5` | 17.60 | 20.23 | 17.66 | 29.34 | **16.77** | 51.72 (mean) |
| `2-nile-lag4` | 22024 | 24294 | 131695 | 36047 | **21662** | 25439 (persist) |

*Honest read: both configs lose to `online-mlp` (best on both), default trails `std-nlms` on airfoil; MorphCore beats `online-rls` and the floor on both. Guardrail only.*

### 🧾 Input Adaptation Wrapper (`P11 M1`, `stream --log-target` / `--diff`, `serve` typed schema, `+0 B` Graph)

Purely wrapper-level (`+0 B` in `Graph`, `21,280 B`, snapshot magic `MCRP0009`); with no flags/typed schema the stream and serve paths are bit-identical to the legacy numeric path (asserted in `p11_m1_stream_wrapper_transforms_and_parity` and `p11_m1_serve_typed_schema_and_sidecar`).
- `--log-target`: signed log1p target transform `sign(y) * ln(1 + |y|)` with exact inverse `sign(z) * (exp(min(|z|, 20)) - 1)`; MSE is reported back on the original scale. Applies to scalar, multi-head and wide-raw targets.
- `--diff` (requires `--lags <1..=32>`): first-differences the univariate series in the (transformed) value space, predicts `d_t = v_t - v_{t-1}` and reconstructs `y_hat = v_{t-1} + d_hat` before scoring (no `y_t` leakage; the first observation has no target). Composes with `--log-target` and long-lag windows. `--diff` without `--lags` exits `2` with a `Why:`/`Fix:` message.
- **`serve` typed schema** (`{"op":"schema","fields":[...]}` in [typed_input.rs](src/typed_input.rs), persisted in the `<snap>.schema` sidecar as `@type` lines): pack named fields into the fixed `D = 8` slots. `num` = 1 slot; `cyclic` (with `period`) = 2 slots (`<name>_sin`, `<name>_cos`, `sin/cos(2π·v/period)`); `cat` = 1 slot (stable FNV-1a hash in `[-1, 1]`); `"indicator":true` reserves one trailing `<name>_missing` slot (`1.0` when `null`/omitted, `0.0` present; missing values stay mean-imputed). `predict`, `teach`, `teach_batch` route `features` maps through the encoder; over-allocating past 8 slots returns an `ok:false` error and leaves the active schema unchanged; `{"op":"schema","reset":true}` clears the layout. Legacy `bind` + numeric `features`/`x` sessions are unchanged.

| Pipeline (release, single core) | Default | With wrapper flag |
| :--- | ---: | ---: |
| `data/sunspots.csv --lags 8` | 704.39 | **337.88** (`--diff`) |
| `data/co2.csv --lags 4 --missing hold` | 44.23 | **0.2594** (`--diff`) / **0.2427** (`--log-target --diff`) |
| synthetic heavy-tailed 8-feature target (400 rows) | 73.53 | **69.27** (`--log-target`) |
| synthetic random-walk series `--lags 4` (500 rows) | 1.4965 | **0.0121** (`--diff`) |

*Honest scope: `--log-target` is beneficial on heavy-tailed targets but not universal (`sunspots` `--lags 8` 704.39 → 746.83, `diabetes --raw-dim 10` 3926.9 → 4550.6); it is opt-in, not auto-selected. The serve typed schema covers cyclic timestamps, categorical hashing and missingness indicators; the `stream` CLI remains numeric CSV (use `--raw-dim` for wider inputs).*

### 🌊 Sin Basis & Frequency-Consistency Gate (`P11 M2`, `+0 B`, `BasisId::Sin = 5`)

The 5-basis set (`Linear, Abs, TanhLut, Product, Threshold`) could not represent periodic residuals such as `sin(2·x)`. Added `BasisId::Sin`: a unit-amplitude sinusoid `sin(w0·v0 + b)` over the unclamped argument (learned frequency `w0` and phase `b`, derivative `(cos, 0, cos)`), summed like every other basis. It stays a `u8` enum variant, so `Graph` layout (`21,280 B`), snapshot magic (`MCRP0009`) and hot-path cost are unchanged.
- **Initialisation:** grid frequency search `w0 ∈ {0.5, 1.0, 1.5, 2.0, 2.5, 3.0}` maximizing residual projection amplitude `sqrt(S² + C²)` with phase `atan2(C, S)`, in all three ridge-init paths (`spawn_feature_with_residuals`, `ridge_init_node`, `ridge_init_node_for_head`). Rendered as `sin(w0*x b)` in `inspect`/motif formulas and evaluated in `memory::eval_motif_output`.
- **Evolver candidate (scalar: index 5, recurrent: index 7):** proposes a `Sin` feature on the top residual raw feature once per feature (`find_raw_sin` dedupe), **gated by `sin_frequency_consistent`** — the best grid frequency on the first and second halves of the cached train window must agree. This rejects transient-arc proposals where two halves disagree.
- **Measured before/after (release):**
  - `stress 2-nonlinear-mixture`: `0.0381 → 0.0359` (win rate `67% → 100%`, seed 0: `TanhLut(f1) 0.0376 → Sin(f1) 0.0309`); stress totals `wins 13 → 14`, `mean_ratio 0.967 → 0.961`; every other stress family unchanged (`11-periodic-switch` stays `0.8497`).
  - `bench`, `fsm`, `plan`, `realdata`, `train` metric rows: **bit-identical** to before; `memory` `2-velocity` `0.0440 → 0.0430` and `3-delayed-cue` `1.3320 → 1.2905` improved; `telemetry 1-drift-sensor-missing` `0.7361 → 0.7211` improved.
  - **Why the gate matters (ungated probe):** without frequency consistency the evolver accepted a `Sin(f1)` node on `sunspots-lag8` at t=107 (held-out `0.1122 → 0.0383`) that later inflated MSE `752.6 → 911.3` (+21%) and `11-periodic-switch` `0.8497 → 0.8756`; a plain stricter acceptance margin (`0.5 × base_held`) did not reject it (the accept had a 66% local gain). The consistency gate rejects exactly those transient-arc proposals.

### 📏 Calibrated Uncertainty Intervals (`P11 M5`, `+8 B`, snapshot `MCRP0009`)

The existing `uncertainty` scalar is an epistemic heuristic (`mean_err.sqrt() + immat + radial/centroid OOD`) and is over-conservative as an interval width. `Graph` now tracks an online quantile multiplier `unc_q: f32` (+ `unc_n: u32`, `+8 B`; `size_of::<Graph>() = 21,280 B`, `3,296 B` under the 24 KiB cap) updated per call by a Robbins-Monro rule on `|e_norm| <= unc_q * unc`: covered observations shrink it (`t = 0.8 - 1`), misses grow it (`t = 0.8`), annealing `lr = max(0.01, 1/(8 + n))`, clamped to `[0.1, 20]`. It observes the pre-update `forward` + residual in `learn_normalized` (default scalar and wide path), `update_multi` (RMS across heads), and pre-update for the RLS readout (`Predictor::update` / `update_raw`). Prediction and all MSE scores are untouched (calibration only reads `fwd`/residual).
- **API:** `Graph::observe_calibration(unc, abs_err_norm)`, `Graph::interval_half_width(unc) -> f32` (original target units: `unc_q · unc · std_y`), `Graph::predict_with_interval(x) -> (y_hat, half_width)` targeting `UNC_TARGET_COVERAGE = 0.8`. `serve` `predict` replies include `"half_width_80"`; `inspect` text prints `Uncertainty Calibration: q=… (target 80% interval coverage, n=…)` and JSON includes `"unc_q"`.
- **Measured (`p11_m5_uncertainty_calibrates_to_target_coverage`):** on a 1500-sample noisy linear stream, raw uncalibrated widths (`q = 1`) over-cover while calibrated coverage in the late window (t ≥ 1100) is `0.800` against the `0.80` target; `unc_q` converges `1.0 → ~0.53`, shrinking mean half-width below `std_y`. RLS graphs calibrate on the same schedule (`unc_n` advances, `unc_q < 1`).
- **All suites unchanged:** `bench`, `train`, `world`, `fsm`, `memory`, `plan`, `telemetry`, `realdata`, `stress` metric outputs are bit-identical to before P11 M5.
- **Uncertainty-driven reset gate (`P11` gap C, `RESET_UNCERTAINTY_Z = 0.75`):** calibrated `unc_q` now gates Stage-1 hard resets: a CUSUM trigger is cancelled (CUSUM cleared, cooldown 12) unless normalized `|err| >= 0.75 * unc_q * unc`. Result: `sealed` default `wins 45 -> 46`, `mean_ratio 1.133 -> 1.126 [1.064..1.190]`, recovery `17.0 -> 16.7`, `10-gradual-drift 0.0840 -> 0.0806`; `sunspots-lag8 752.6 -> 656.3`; `memory 2-velocity 0.0199 -> 0.0073`; `bench 6-long-horizon-20 0.4644 -> 0.4623`; stress/train/fsm/plan/telemetry/world/heldout unchanged. Sensitivity: 0.6 no change, 0.7-0.8 plateau, 1.0 regresses bench. Test `p15_reset_calibrated_uncertainty_gate`. Stage-2 z-gate reverted (bench `1-compositional 0.287 -> 0.327`). Rejected: VFF-RLS and RLS-error detector (stress `25 -> 22`), lam=1.0 (`gradual-drift 0.075 -> 0.127`). **`CUSUM_THRESHOLD 2.2 -> 2.4`** (shipped, plateau 2.3-2.4; 2.6+ regresses co2/airfoil): sealed `1.088 -> 1.086`, airfoil `18.51 -> 17.60`, sunspots `706.2 -> 656.3`, `4-nested 0.7418 -> 0.7321`, telemetry `1-drift 0.7342 -> 0.7328`, memory `2-velocity 0.0078 -> 0.0073`; all else equal. Rejected: `K_SELECT 1/2/4/5` (3 best), Autostep outlier-skip (`1.088 -> 1.134+`), residual clamp `RCL`, Stage-2 z-mutation gate (`1.088 -> 1.097+`), VFF-RLS/RLS-error detector (stress `25 -> 22`), lam=1.0 (`gradual-drift 0.075 -> 0.127`), RLS-as-default (memory `0.0016 -> 0.258`, `6-long-horizon 0.46 -> 0.98`), `MUTATION_COOLDOWN 16/18/20` (realdata/5-revisit regress).
**P12 rejected sweeps:** `CUSUM_SLACK 0.60` (sealed `1.076` but bench long-horizon `0.486`, co2 `0.292`, telemetry `0.746`, `stress --rls` `0.770`); promotion `clipped_err2>0.50` (sealed `1.082`, co2 `0.270`, train r2-r4 `0.20-0.21`, `stress --rls` `0.746`); `ema>=0.50`, ratio `2.8` (bench/telemetry/airfoil/memory/plan regress); `SHADOW_WINDOW 12/20/24`, `MUTATION_WARMUP_TICKS 0/2/3`, `MIN_RING_FOR_MUTATION 24/28/36/40` each regress a suite. Hedge of default+RLS predictions beats both on nonlinear/gradual-drift/bench-1comp but trails RLS on linear/scale and needs 2x state — not adopted.


### 🧪 Telemetry Mutation Robustness (`P7`)

Seed-averaged swarm evaluation exposed two feature-discovery weaknesses on noisy real-world streams (2%/5% target spikes, drift):
- **Huber-capped held-out evaluation (`evolver.rs`):** `eval_heldout_mse` now caps each squared normalized error at `9.0` (`|r| <= 3σ`). A single ±4/±6 target spike lands inside the 16-sample shadow window with probability `1 - 0.95^16 = 56%` on 5% spikes and previously dominated structural acceptance, letting spurious features pass the 8% gate.
- **Gated `|x|`-correlation Abs selection (`evolver.rs`):** a symmetric magnitude law `|x_i|` has `E[x_i |x_i|] == 0`, so the scalar path's linear `feat_corr` could not see it and `Abs(Raw(4))` was admitted instead of `Abs(Raw(2))` on the drift-sensor task. `analyze_residuals` now tracks `(|x_i| - 0.8) * r` and switches to its winner only when it beats the best linear correlation by `1.5×` (keeps every linear-driven suite bit-identical).

| Metric | Before | **After** |
| :--- | :---: | :---: |
| `swarm --worlds 16` `telemetry:1` mean / worst / best | 0.6875 / 0.8962 / 0.5797 | **0.6724 / 0.7928 / 0.5506** |
| `swarm --worlds 16` `telemetry:1` seed wins vs best linear | 4/16 | **6/16** |
| `swarm --worlds 16` `telemetry:2` mean / best | 0.5757 / 0.3576 | **0.5599 / 0.3590** |
| `morphcore telemetry` default task 2 MSE | 0.5926 | **0.5919** |
| `bench` (35 rows), `train` (44 rows), `world`, `fsm`, `memory`, `plan` | — | **bit-identical (`0.0000` MSE diff)** |

*Task 3 (lagged nonlinear oscillator) and the remaining task-1 seed losses vs scale-normalized linear baselines are unchanged by P7; see `swarm` for the honest per-seed variance.*

### Shared-Trunk Physics World Model & Action-Sequence MPC (`morphcore world`, ~5 ms)

`WorldModel<S>` now uses one shared-trunk `Graph` (`head_dim = S`, single forward pass per predicted transition) and plans over true action sequences (`|A| = 3`, `H = 4`, `γ = 0.90`, 120 DFS transitions per tick) instead of two independent scalar graphs with a decaying repeated-action rollout.

| Metric | Before (2 graphs, fixed decay rollout) | **After (1 shared trunk + DFS, P6-hardened)** |
| :--- | :---: | :---: |
| Phase1 MSE | 0.0139 | **0.0003** |
| Post-Flip MSE | 0.0089 | **0.0011** |
| Linear / Zero-Action MPC Post-Flip MSE | 16.0000 | 16.0000 |
| World-model live state | 42,560 B (`2 × Graph`) | **21,280 B** (`1 × Graph`) |
| Multi-Environment Causal Invariance | 0.0301 | 0.0301 |

### 🛡️ Physics World-Model Seed Robustness (`P6`)

Swarm evaluation exposed seed-dependent failures in shifting-physics control (16-world mean `1.1738`, worst `16.0` pegged at the position wall). Two targeted fixes eliminate them:
- **On-policy local exploration (`world.rs`):** surprise probes now perturb the greedy plan (`±0.20`) instead of taking uniform global random actions, so exploration excites the dynamics without driving the plant into saturated walls.
- **Collinear product guard (`evolver.rs`, multi-head):** multi-head feature discovery skips product pairs whose correlation with one of their own factors exceeds `0.98` on the train window. On a two-level action window `a²` is collinear with `a`; admitting `Product(Raw(4), Raw(4))` let a transient linear re-scaling masquerade as a quadratic action law that mispredicted at the wall.

| Metric | Before | **After** |
| :--- | :---: | :---: |
| 128 fresh random seeds: Post-Flip MSE mean / worst | 1.6449 / 16.0000 | **0.0006 / 0.0014** |
| 128 fresh random seeds: failures (`> 0.1` / `> 0.5`) | 30/128 / 21/128 | **0/128 / 0/128** |
| 128 fresh random seeds: Phase1 MSE mean / worst | 0.1362 / 11.9558 | **0.0006 / 0.0022** |
| `swarm --worlds 16` `world:shifting-physics-flip` mean / worst | 1.1738 / 16.0000 | **0.0007 / 0.0011** |
| `morphcore world` default Phase1 / Post-Flip MSE | 0.0013 / 0.0003 | **0.0003 / 0.0011** |
| `morphcore world` default wall time | 8.81 ms | **5.88 ms** |

*All scalar suites (`bench`, `train`, `fsm`, `memory`, `telemetry` tasks 1 & 3), `plan`, and causal invariance are bit-identical (`0.0000` MSE diff); only the shifting-physics control and swarm world metric changed.*

### ⚡ Parallel Backend & Multi-World Swarm (`Pillar #4`, zero external crates)

`src/parallel.rs` provides a deterministic, order-preserving scoped-thread executor (`std::thread::scope` + atomic work queue) with no shared mutable state. Every benchmark suite accepts `--workers <N|auto>` (default `1` = single-core contract); results are **bit-identical** regardless of worker count. `morphcore swarm` fans out `worlds × 9` independent `(world, metric)` tasks (4 POMDP memory, 3 telemetry, physics-flip MPC, causal invariance) and reports mean / worst / best per metric across seeds.

| Workload (release, 3-run avg, 16 logical cores) | `--workers 1` | `--workers auto` | Speedup |
| :--- | :---: | :---: | :---: |
| `bench` (35 scenario-model runs) | 10.63 ms | **4.68 ms** | **2.3×** |
| `plan` (3 tasks) | 6.37 ms | **3.17 ms** | **2.0×** |
| `memory` (4 POMDP tasks) | 9.34 ms | **5.52 ms** | **1.7×** |
| `telemetry` (3 tasks) | 7.55 ms | **6.01 ms** | **1.3×** |
| `fsm` (3 tasks) | 1.10 ms | **0.89 ms** | **1.2×** |
| `world` (2 tasks) | 6.30 ms | **6.32 ms** | 1.0× (physics task dominates) |
| `swarm --worlds 8` (72 independent tasks, 1 vs 16 workers) | 196.98 ms | **32.90 ms** | **6.0×** |

*Single-task-heavy suites (`world`, `telemetry`, `memory`) are bounded by their slowest single task (physics MPC ~6 ms, coupled multi-sensor ~4.8 ms, delayed-cue recall ~4.6 ms). `morphcore swarm` also exposes honest multi-seed variance — see the next section.*

### 🧩 Episodic Memory Correctness & Multi-Seed Robustness (`Pillar #5`)

Two general fixes hardened recurrent working memory across seeds:
- **Episode-boundary-aware offline rolls:** `Graph` records a 64-bit `ring_ep_start` / `probe_ep_start` mask when `reset_episode_state()` precedes a pushed sample, and all evolver rolls (`analyze_residuals`, `warmup_train_slice`, `eval_heldout_mse`, pre-train snapshots) reset persistent `z` at those boundaries. Previously offline rolls carried `z` across independent episodes, so latent feature discovery and the held-out gate evaluated the wrong state trajectory (`+24 B` state at that time: `18,728 → 18,752 B`, snapshot `MCRP0004`; current layout `21,280 B`, snapshot `MCRP0009`).
- **Anti-dead-gate floor (`0.03`):** gated latent registers now clamp `gate ∈ [0.03, 0.97]`, preventing the `g(1-g)` vanishing-gradient trap where a register closes permanently before discovering a temporal cue.

| Multi-seed metric (cue recall `QueryMSE`, lower is better) | Before | **After** |
| :--- | :---: | :---: |
| `swarm --worlds 16` mean / worst / >0.5 failures | 0.6135 / 1.2938 / 10/16 | **0.1437 / 0.2346 / 0/16** |
| Independent 24-seed set mean / worst / >0.5 failures | 0.3029 / 1.3445 / 6/24 | **0.1106 / 0.4230 / 0/24** |
| `swarm --worlds 16` velocity-hidden mean / worst | 0.0561 / 0.2176 | **0.0422 / 0.0686** |
| Default single-seed suite (`memory`): XOR / Vel / Cue / Flip | 0.0017 / 0.0302 / 0.0211 / 0.0039 | 0.0017 / **0.0199** / 0.0936 / 0.0039 |

*The default-seed `3-delayed-cue-recall` value (`0.0211 → 0.0936`) was a lucky draw: 10/16 seeds previously failed near chance (`~1.2` MSE). After the fix the worst seed is `0.2346` (4.3× better than chance) and `bench` / `train` / `fsm` / `plan` / `telemetry` / `world` were all bit-identical in MSE (`0.0000` diff) for this change. `swarm --worlds 4` now reports `memory:3-delayed-cue-recall` mean `0.1586` (worst `0.2346`, best `0.0916`); `world:shifting-physics-flip` (hardened further in P6 below) is mean `0.0006` (worst `0.0010`, best `0.0003`).*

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
├── .github/                  <- GitHub Actions CI workflow (cargo test)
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
├── data/                     <- Vendored public real-world datasets (see ASSETS.md)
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

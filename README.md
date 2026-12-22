# Morphcore

[![Built with AIKit](https://img.shields.io/badge/built%20with-AIKit-6f42c1)](https://github.com/AegeanWorks/AIKit)

L1-cache-resident, zero-dependency Rust self-reshaping compositional feature graph for continual online prediction under shifting regimes.

## ⚡ 30-Second Cold-Start Quick Reference

- **Runtime Prerequisites**: Rust >= 1.75 (Cargo, single-core CPU, zero GPU, zero external runtime crates)
- **Canonical Regression Shield Gate**:
```bash
cargo test --quiet
```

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
├── src/                      <- Core library, baselines, benchmarks & CLI
├── tests/                    <- Deterministic unit & benchmark gates
├── inventory.py              <- AI-compat inventory: kind|name|locator lines (ADR-315)
├── demo.py                   <- AI-compat scripted drive: WORLD-DELTA lines (ADR-315)
└── .aikit/                   <- this project's memory: record, ledger, decisions
```

## 📜 License

Free for non-commercial research and teaching under the Aegean Science License 1.1 (ASL-1.1); see [LICENSE](LICENSE). It allows publication, reproducibility sharing, text/data mining and non-commercial ML training. Commercial or industry-sponsored use needs the Aegean Commercial License 1.0 (ACL-1.0); see [COMMERCIAL.md](COMMERCIAL.md).

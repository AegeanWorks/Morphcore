# Data and Asset Manifest

Project Data listed here is offered under the Aegean Science License 1.1 (ASL-1.1) for
non-commercial research. Third-party data and model weights keep their own licenses. Personal data
must have a lawful basis and a dataset-specific notice.

| Path or pattern | Type | Rights holder | License | Personal data | Notes |
|---|---|---|---|---|---|
| `data/diabetes.csv` | dataset | Efron et al. (2004); bundled via scikit-learn 1.9.1 | BSD-3-Clause | yes (de-identified) | 442 rows × 10 raw features (age, sex, bmi, bp, s1..s6) + disease-progression target; `load_diabetes(scaled=False)` |
| `data/co2.csv` | dataset | Mauna Loa Observatory / Scripps CO2 program; bundled via statsmodels 0.15.0 | BSD-3-Clause | no | Weekly atmospheric CO2 (1958-03-29..2001-12-29), 2,284 rows; 59 missing weeks marked `NaN` |
| `data/sunspots.csv` | dataset | Solar Influences Data Analysis Center (SILSO); bundled via statsmodels 0.15.0 | BSD-3-Clause | no | Yearly mean sunspot number (1700-2008), 309 rows |
| `data/airfoil.csv` | dataset | UCI Machine Learning Repository, Airfoil Self-Noise (Brooks, Pope & Marcolini 1989) | CC BY 4.0 | no | 1,503 rows × 5 numeric features (frequency, angle of attack, chord length, free-stream velocity, suction-side displacement thickness) + scaled sound pressure level; original `airfoil_self_noise.dat` (tab-separated) converted to comma-separated; https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat |
| `data/nile.csv` | dataset | Nile river annual flow 1871-1970 (Cobb 1978); bundled via statsmodels 0.15.0 (`nile.csv`, tag v0.15.0) | BSD-3-Clause | no | 100 rows (year, volume); known regime shift around 1898 |

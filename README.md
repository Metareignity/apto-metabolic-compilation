# Metabolic Compilation: Distilling Plastic Neural Policies into Verified Native-VM Reflexes for Continual Control

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25596174"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25596174.svg" alt="DOI: 10.5281/zenodo.25596174"></a>
  <a href="paper1_draft.pdf"><img src="https://img.shields.io/badge/Paper-Preprint%20PDF-b31b1b?style=flat-square" alt="Paper PDF"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-0072B2?style=flat-square" alt="Code License: MIT"></a>
  <a href="LICENSE-DATA"><img src="https://img.shields.io/badge/Paper%20%26%20Data-CC--BY--4.0-009E73?style=flat-square" alt="Data License: CC-BY-4.0"></a>
  <img src="https://img.shields.io/badge/Stack-Rust%20%2B%20Python-D55E00?style=flat-square" alt="Rust + Python">
  <img src="https://img.shields.io/badge/Tests-22%2F22%20passing-009E73?style=flat-square" alt="Tests: 22/22">
  <img src="https://img.shields.io/badge/OS%20Fault%20Soak-20%2F20%20contained-0072B2?style=flat-square" alt="Faults: 20/20">
  <img src="https://img.shields.io/badge/Platform-Windows%2011%20(1t%20CPU)-555555?style=flat-square" alt="Platform">
</p>

<p align="center">
  <strong>M Hammad Masood</strong> · <a href="https://metareignity.com"><strong>Metareignity</strong></a> · December 2026<br>
  <a href="https://doi.org/10.5281/zenodo.25596174">Zenodo DOI</a> ·
  <a href="paper1_draft.pdf">PDF Preprint</a> ·
  <a href="paper1_draft.md">Markdown Summary</a> ·
  <a href="paper1_draft.tex">LaTeX Source</a> ·
  <a href="#quickstart-30-second-verification">Quickstart</a> ·
  <a href="REPRODUCE.md">Full Reproduction</a> ·
  <a href="#citation">BibTeX</a>
</p>

Standard continual reinforcement learning (CRL) agents pay an **always-on neural rent**: even during long stationary intervals, they keep executing Python orchestration, neural inference, and gradient updates on every step.

**APTO-v6** eliminates that rent through **Metabolic Compilation** — distilling converged plastic neural policies into compact, fixed-budget **interpreted Rust-VM bytecode reflexes** (≤ 128 ops, ≤ 32 constants) verified inline (**In-VM Verify** + live shadow trial), watched continuously by a decoupled native dynamics monitor with zero-wake 8-slot archive recall.

---

## Architecture & Lifecycle

![APTO-v6 Metabolic Compilation Lifecycle](figures/fig1_architecture_lifecycle.png)
*Figure 1: APTO-v6 lifecycle separating Python learning (`ADAPT`/`PTGE`) from the Native Rust Reflex & Monitor Boundary (zero learner wakeups). A standalone out-of-process OS sandbox prototype for future native-code backends is documented in Appendix D of `paper1_draft.pdf`.*

### Three-Mode Amdahl's Law

With mutually exclusive mode fractions $f_{\mathrm{adapt}} + f_{\mathrm{shadow}} + f_{\mathrm{cruise}} = 1$:

$$T_{\mathrm{total}} = T_{\mathrm{env}} + f_{\mathrm{adapt}}\,T_{\mathrm{plastic}} + (f_{\mathrm{cruise}} + f_{\mathrm{shadow}})\,T_{\mathrm{reflex}} + T_{\mathrm{compile}}$$

Because both *Shadow* and *Cruise* execute at reflex cost, the exact theoretical ceiling is $1 / f_{\mathrm{adapt}}$:
- **Track 1** (`f_adapt = 13.3%`, `f_shadow = 1.3%`, `f_cruise = 85.4%`): ceiling **`7.52×`** → measured **`6.75×` FLOPs**, **`2.81×` env-subtracted OS CPU**, **`2.35×` total OS CPU**.
- **Track 2** (`f_adapt = 77.7%`, `f_shadow = 2.0%`, `f_cruise = 20.4%`): ceiling **`1.29×`** → measured **`1.27×` FLOPs**, **`1.07×` total OS CPU** (non-significant).

---

## Headline Verified Results

All runs use single-threaded (`1t`) Win32 Job Object CPU accounting (`QueryInformationJobObject`) on AC power (Ryzen 7 7730U). Across all 55 runs, `TF ∈ [0.919, 0.998]`, `ssTF ∈ [0.980, 1.001]`, and **`ActivePIDs = 0`**. Statistics report 10,000-resample paired bootstrap 95% CIs, exact paired Student-*t* 95% CIs (`df = 4`), and exact two-sided paired sign-flip permutation *p*-values (`2^5 = 32`; min `p_perm = 0.0625`).

| Benchmark | Result |
| --- | --- |
| **Cruising Cost (`100k` ticks)** | **`0.734 s` standalone (`87.7×`)** / **`0.469 s` marginal (`137.2×`)** vs. `64.359 s` PPO budget; `0.125 s` pure Rust VM (`1.132 µs/tick`) |
| **Track 1 (`InvertedPendulum-v5`, 5 seeds)** | **`5.97×`** faster (`2.54×` framework gap + **`2.35×`** same-learner compilation) & **`22.37×`** fewer falls vs. SB3 `PPO`; **`7.38×`** faster & **`6.89×`** fewer falls vs. `PPO-Archive` (`p_perm = 0.0625`); `t_cross = 2k` vs. `PPO`, `10k` vs. `NoCruise` |
| **Track 2 (`UnderactuatedPend-v6`, 5 seeds)** | **`2.0×`** reward over `Linear-LQR-Best` (`raw_r = 0.417`), **`4.03×`** faster than `PPO` (`3.77×` framework gap + `1.07×` same-learner), **`3.91×` / `2.79×`** on polarity-inverted `B` / `B2`; `-16.2%` deficit vs. `PPO` (CI crosses zero) |
| **Appendix D Sandbox Prototype (`100k`)** | **`20/20`** injected faults isolated out-of-process (`0` host crashes, `+536 KB` max RSS, `0` leaked PIDs) |

![Track 1 Silicon Crossover and Three-Mode Amdahl's Law](figures/fig1_metabolic_crossover.png)
*Figure 2: (A) Track 1 cumulative OS CPU-seconds (5-seed mean ± 1 SD). (B) Exact three-mode Amdahl's Law (`1 / f_adapt`) bounding both Track 1 and Track 2.*

![Track 1 Sleep/Wake Timeline and Speedup Breakdown](figures/fig4_timeline_and_breakdown.png)
*Figure 3: (A) Mean time spent in `FULL_CRUISE` (`85.4%`), `SHADOW_VERIFY` (`1.3%`), and `ADAPT` (`13.3%`) across Track 1 with exact zero-wake recall counts. (B) OS CPU breakdown separating PyTorch-vs.-NumPy framework overhead from compilation speedup on both tracks.*

### Track 1 — `InvertedPendulum-v5` (`100k`, 5 abrupt flips, seeds `0..4`, Mean ± SD)

| Agent | Falls ↓ | CumRew ↑ | OS CPU (s) ↓ | Rew/CPU-s ↑ | FLOPs/step | Cruise% | Rec/ZWR | WD | TF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **`APTO-v6` (ours)** | **307.2 ± 123.7** | **99,692.8 ± 123.7** | **12.63 ± 1.35** | **7,985.6 ± 875.8** | **80,828** | **85.4%** | **2.4/2.4** | **0.0** | 0.954 |
| `APTO-v6-NoArchive` | 650.4 ± 94.0 | 99,349.6 ± 94.0 | 16.45 ± 1.15 | 6,067.1 ± 411.7 | 158,643 | 71.0% | 0.0/0.0 | 0.0 | 0.970 |
| `APTO-v6-NoCruise` | 1,177.6 ± 245.4 | 98,822.4 ± 245.4 | 29.69 ± 1.41 | 3,336.5 ± 162.8 | 545,485 | 0.0% | 0.0/0.0 | 0.0 | 0.983 |
| `PPO` (untouched SB3) | 6,871.2 ± 229.8 | 92,776.4 ± 316.9 | 75.35 ± 5.98 | 1,238.0 ± 86.2 | 335,938 | 0.0% | 0.0/0.0 | 0.0 | 0.983 |
| `PPO-Archive` | 2,117.0 ± 657.0 | 97,811.6 ± 618.4 | 93.19 ± 6.13 | 1,054.1 ± 69.7 | 338,192 | 0.0% | 4.2/0.0 | 0.0 | 0.986 |

*Dev-seed note:* `seed = 0` served as the development seed (`460` falls, `14.17 s` CPU, `2` ZWR); held-out `seeds 1–4` averaged **`269.0` falls, `12.25 s` CPU, `2.50` ZWR, `86.9%` cruise**.

### Track 2 — `UnderactuatedPend-v6` (Non-LQR, `raw_r = 0.417`, seeds `0..4`, Mean ± SD)

![Track 2 Non-LQR Per-Regime Returns](figures/fig2_track2_returns.png)
*Figure 4: Track 2 per-regime returns highlighting polarity-inverted `B`/`B2` (`3.91×` / `2.79×` vs. `PPO`).*

| Agent | CumRew ↑ | `B` / `B2` | OS CPU (s) ↓ | Rew/CPU-s ↑ | FLOPs/step | Cruise% | Rec/ZWR | TF |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **`APTO-v6` (ours)** | 51,571.3 ± 14,973.7 | 85.3 / 95.0 | 21.17 ± 3.65 | **2,631.7 ± 1,164.0** | 419,079 | 20.4% | 1.8/0.2 | 0.992 |
| `APTO-v6-NoArchive` | 45,179.9 ± 5,944.8 | 85.3 / 36.6 | 23.45 ± 2.30 | 1,959.4 ± 385.3 | 465,524 | 11.8% | 0.0/0.0 | 0.993 |
| `APTO-v6-NoCruise` | 43,968.9 ± 1,712.8 | 69.6 / 69.8 | 22.68 ± 2.25 | 1,953.4 ± 165.8 | 530,318 | 0.0% | 0.0/0.0 | 0.993 |
| `PPO` (untouched SB3) | 61,528.7 ± 26,290.3 | 21.8 / 34.0 | 85.40 ± 0.83 | 720.9 ± 307.5 | 326,201* | 0.0% | 0.0/0.0 | 0.987 |
| `PPO-Archive` | 51,307.0 ± 19,393.9 | 118.6 / 104.1 | 100.51 ± 0.97 | 510.4 ± 192.6 | 327,474* | 0.0% | 0.4/0.0 | 0.990 |
| `Linear-LQR-Best` | 25,913.4 ± 1,643.3 | -11.1 / -11.1 | 2.72 ± 0.26 | 9,650.6 ± 1,212.5 | 6 | 100.0% | 0.0/0.0 | 0.973 |

*\*Inherited FLOPs tracker callback defaulted to `n_epochs = 6`; true 10-epoch SB3 PPO FLOPs are `≈ 543,668`/step.*

---

## Quickstart (30-Second Verification)

```powershell
git clone https://github.com/Metareignity/apto-metabolic-compilation.git
cd apto-metabolic-compilation

# Verify all integrity gates & regenerate Figures 1-3 + verified LaTeX tables
python -m pip install numpy matplotlib
python scripts/make_paper1_artifacts.py
```

For Rust crate builds, all **`22/22`** tests, the standalone fault soak, and 5-seed benchmarks, see **[REPRODUCE.md](REPRODUCE.md)**.

---

## Repository Layout

```text
apto-metabolic-compilation/
├── paper1_draft.pdf                  # Compiled 12-page preprint PDF (0 overfull/undefined)
├── paper1_draft.tex                  # Complete LaTeX source (Appendices A, B, C)
├── paper1_draft.md                   # Readable Markdown summary
├── references.bib                    # Verified BibTeX bibliography (24 entries)
├── REPRODUCE.md                      # Build, test, fault soak & benchmark commands
├── LICENSE / LICENSE-DATA            # MIT (code) + CC-BY-4.0 (paper/figures/telemetry)
├── scripts/
│   └── make_paper1_artifacts.py      # Figure, table & summary stats generator
├── figures/
│   ├── fig1_architecture_lifecycle.{pdf,png}
│   ├── fig1_metabolic_crossover.{pdf,png}
│   ├── fig2_track2_returns.{pdf,png}
│   ├── fig3_architecture_lifecycle.{pdf,png}
│   └── fig4_timeline_and_breakdown.{pdf,png}
├── tables/
│   ├── paper1_tables.tex             # Generated Tables 1–5 (Boot + t CIs + p_perm)
│   ├── paper1_perseed_tables.tex     # Generated Appendix C (55 per-seed rows)
│   ├── paper1_sandbox_table.tex      # Generated Appendix D (OS sandbox prototype)
│   └── audit_manifest.json           # Machine-readable summary stats
├── telemetry/                        # Raw benchmark JSONL/JSON logs
├── apto-stage6/                      # Rust VM, Win32 fault sandbox, Python agent & tests
└── apto-bench/                       # Minimal Win32 Job Object & SB3 tracker helpers
```

## Limitations & Future Work

- **Missing Inference-Only Freeze ablation (`NoBackprop-NoCompile`)** separating gradient-update savings from bytecode-VM savings.
- **Standalone Tier-2 fault soak** vs. inline out-of-process IPC latency; no systematic sensitivity sweep across `DynMonitor` thresholds yet.
- **Small sample & scope:** `N = 5` seeds (`seed = 0` dev seed), `act_dim = 1`, `MAX_OPS = 128`, `MAX_CONSTS = 32`, `1t` CPU metering.
- **Linux Portability:** Win32 Job Objects ↔ `cgroups v2`, `PAGE_READONLY` SHM ↔ `mprotect(PROT_READ)`, syscall limits ↔ `seccomp-bpf`.

## Citation

```bibtex
@misc{masood2026metabolic,
  author       = {Masood, M Hammad},
  title        = {Metabolic Compilation: Distilling Plastic Neural Policies into Verified Native-VM Reflexes for Continual Control},
  publisher    = {Zenodo},
  organization = {Metareignity},
  year         = {2026},
  doi          = {10.5281/zenodo.25596174},
  url          = {https://doi.org/10.5281/zenodo.25596174}
}
```

## Connect & License

<p>
  <a href="https://metareignity.com">Website</a> ·
  <a href="https://github.com/Metareignity">GitHub</a> ·
  <a href="https://huggingface.co/metareignity">Hugging Face</a> ·
  <a href="https://x.com/metareignity">X</a> ·
  <a href="https://linkedin.com/in/metareignity">LinkedIn</a> ·
  <a href="https://youtube.com/@metareignity">YouTube</a> ·
  <a href="https://t.me/metareignity">Telegram</a> ·
  <a href="https://instagram.com/metareignity">Instagram</a>
</p>

Code is licensed under the **MIT License** ([LICENSE](LICENSE)). Paper manuscripts, figures, tables, and telemetry artifacts are licensed under **CC-BY-4.0** ([LICENSE-DATA](LICENSE-DATA)).

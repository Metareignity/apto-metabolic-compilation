# Metabolic Compilation: Compressing Plastic Neural Policies into OS-Isolated Native Reflexes for Continual Control

<p align="center">
  <a href="paper1_draft.md"><img src="https://img.shields.io/badge/Paper-Preprint%20Draft%20(arXiv%20v1)-b31b1b?style=flat-square" alt="Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-0072B2?style=flat-square" alt="Code License: MIT"></a>
  <a href="LICENSE-DATA"><img src="https://img.shields.io/badge/Paper%20%26%20Data-CC--BY--4.0-009E73?style=flat-square" alt="Data License: CC-BY-4.0"></a>
  <img src="https://img.shields.io/badge/Stack-Rust%20%2B%20Python-D55E00?style=flat-square" alt="Rust + Python">
  <img src="https://img.shields.io/badge/Tests-22%2F22%20passing-009E73?style=flat-square" alt="Tests: 22/22">
  <img src="https://img.shields.io/badge/OS%20Fault%20Soak-20%2F20%20contained-0072B2?style=flat-square" alt="Faults: 20/20">
  <img src="https://img.shields.io/badge/Platform-Windows%2011%20(1t%20CPU)-555555?style=flat-square" alt="Platform">
</p>

<p align="center">
  <strong>M Hammad Masood</strong> · <a href="https://metareignity.com"><strong>Metareignity</strong></a> · December 2026<br>
  <a href="paper1_draft.md">Read Preprint (MD)</a> ·
  <a href="paper1_draft.tex">LaTeX Source</a> ·
  <a href="#quickstart-30-second-verification">Quickstart</a> ·
  <a href="REPRODUCE.md">Full Reproduction</a> ·
  <a href="#citation">BibTeX</a>
</p>

Continual reinforcement learning (CRL) agents normally pay an **always-on neural rent**: even when environment dynamics stabilize for tens of thousands of steps, they keep executing Python dispatch, neural inference, and gradient updates on every tick.

**APTO-v6** eliminates that rent through **Metabolic Compilation** — dynamically compiling converged plastic neural policies into compact, fixed-budget native Rust bytecode reflexes (≤ 128 ops, ≤ 32 constants), monitored continuously by a decoupled native dynamics sensor with zero-wake `GermlineArchive(8)` recall, and guarded prior to promotion by a live Win32 OS fault sandbox.

---

## Architecture & Lifecycle

![APTO-v6 Metabolic Compilation Lifecycle](figures/fig3_architecture_lifecycle.png)
*Figure 1 (matches PDF): Five-stage APTO-v6 lifecycle separating mutable learning (`ADAPT`) from immutable native execution (`FULL_CRUISE`).*

### How It Works

1. **`ADAPT` (Plastic Teacher):** A pluggable pure-NumPy `[64, 64]` `tanh` PPO teacher learns novel regimes online and emits noise-free deterministic mean targets $\mu(s)$ over up to 2,000 diverse regime states.
2. **`PTGE` Compiler (Multi-Family Pareto):** Competes sparse linear, nonlinear STLSQ, branchless 1-split `IF_GT` trees, and a fixed-budget 1-hidden-layer `compact_tanh_mlp` (with analytically folded obs norm) on an 80/20 held-out split (`val_nmse <= 0.08`, exact Python-vs-Rust parity `< 1e-4`).
3. **Tier-2 Win32 OS Sandbox:** Isolates untrusted candidates inside a Job Object (`KILL_ON_JOB_CLOSE`, 50 ms CPU watchdog, 64 MB commit cap) with `PAGE_READONLY` shared memory protecting host state, plus extreme `±1e6` / `NaN` / `Inf` fuzzing on a disposable VM handle.
4. **`SHADOW_VERIFY` (Live Trial):** Episode-aligned live verification (`500` steps Track 1; `600` steps = 3 full episodes Track 2) requiring `>= 88%` teacher reward/step, strict fall-count cap, and `0` VM faults before archiving.
5. **`FULL_CRUISE` + Decoupled `DynMonitor`:** Zero-allocation Rust VM executes at **`0.125 s / 100k ticks`** (`1.132 µs/tick`). A decoupled native 1-step dynamics monitor (peak-variance floor, `3.5σ` outlier skip, 14/16 trimmed linear recall + persistence-relative skill check) runs every tick and hot-swaps recurring regimes from `GermlineArchive(8)` with **zero Python/teacher wakeups**.

### Amdahl's Law of Metabolic Compilation

$$T_{\mathrm{total}} = T_{\mathrm{env}} + (1 - f)\,T_{\mathrm{plastic}} + f\,T_{\mathrm{reflex}} + T_{\mathrm{compile}}$$

Routine cruise fraction $f$ governs real-world speedup: high-$f$ streams (Track 1, $f = 85.4\%$) approach the $1/(1-f) = 6.84\times$ compute ceiling (`6.75×` FLOPs, `2.81×` env-subtracted algorithmic CPU, `2.35×` total OS CPU), while low-$f$ streams (Track 2, $f = 20.4\%$, ceiling `1.26×`) confirm modest speedup (`1.27×` FLOPs, `1.07×` total OS CPU).

---

## Headline Verified Results

All numbers come from single-threaded (`1t`) Win32 Job Object CPU accounting (`QueryInformationJobObject`) on AC power (Ryzen 7 7730U, CPU-only). Automated integrity assertions verify `TF ∈ [0.919, 0.998]`, `ssTF ∈ [0.980, 1.001]`, and **`ActivePIDs = 0`** across every run.

| Benchmark | Verified Result |
| --- | --- |
| **M6.0 Silicon Floor (`100k` ticks)** | **`0.469 s`** marginal cruise vs. `64.359 s` untouched SB3 `PPO` budget (**`137.2×`** marginal savings); `0.125 s` pure Rust VM (`1.132 µs/tick`) |
| **Track 1 (`InvertedPendulum-v5`, 5 seeds)** | **`5.97×`** faster & **`22.37×`** fewer falls vs. SB3 `PPO`; **`7.38×`** faster & **`6.89×`** fewer falls vs. `PPO-Archive`; **`2.35×`** total CPU (**`2.81×`** env-subtracted, **`6.75×`** FLOPs) vs. same-teacher `NoCruise`; `t_cross = 2k` vs. `PPO`, `10k` vs. `NoCruise` |
| **Track 2 (`UnderactuatedPend-v6`, 5 seeds)** | **`2.0×`** reward over `Linear-LQR-Best` (`raw_r = 0.417` anti-rigging gate), **`4.03×`** faster than `PPO`, **`3.91×` / `2.79×`** on polarity-inverted `B` / `B2`; honest Amdahl check at `f = 20.4%` |
| **M6.2 Live OS Fault Soak (`100k`, `0.457 s`)** | **`20/20` (`100%`) contained** (`0xC0000005`, `0xDEADC0DE`, `0xC0000017`, `0x00000002`), **`0`** host crashes, max RSS `Δ = +536 KB`, **`0`** leaked PIDs |

![Track 1 Silicon Crossover and Empirical Amdahl's Law](figures/fig1_metabolic_crossover.png)
*Figure 2 (matches PDF): (A) Track 1 cumulative OS CPU-seconds (5-seed mean ± 1 SD) with both external (`2k`) and same-teacher (`10k`) crossover points. (B) Empirical Amdahl's Law validation across high-$f$ Track 1 and low-$f$ Track 2.*

### Track 1 — `InvertedPendulum-v5` (`100k` steps, 5 abrupt flips, seeds `0..4`, Mean ± SD)

| Agent | Falls ↓ | CumRew ↑ | OS CPU (s) ↓ | Rew/CPU-s ↑ | FLOPs/step | Cruise% | Rec/ZWR | WD | TF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **`APTO-v6` (ours)** | **307.2 ± 123.7** | **99,692.8 ± 123.7** | **12.63 ± 1.35** | **7,985.6 ± 875.8** | **80,828** | **85.4%** | **2.4/2.4** | **0.0** | 0.954 |
| `APTO-v6-NoArchive` | 650.4 ± 94.0 | 99,349.6 ± 94.0 | 16.45 ± 1.15 | 6,067.1 ± 411.7 | 158,643 | 71.0% | 0.0/0.0 | 0.0 | 0.970 |
| `APTO-v6-NoCruise` | 1,177.6 ± 245.4 | 98,822.4 ± 245.4 | 29.69 ± 1.41 | 3,336.5 ± 162.8 | 545,485 | 0.0% | 0.0/0.0 | 0.0 | 0.983 |
| `PPO` (untouched SB3) | 6,871.2 ± 229.8 | 92,776.4 ± 316.9 | 75.35 ± 5.98 | 1,238.0 ± 86.2 | 335,938 | 0.0% | 0.0/0.0 | 0.0 | 0.983 |
| `PPO-Archive` *(killer ablation)* | 2,117.0 ± 657.0 | 97,811.6 ± 618.4 | 93.19 ± 6.13 | 1,054.1 ± 69.7 | 338,192 | 0.0% | 4.2/0.0 | 0.0 | 0.986 |

**Why not just add an archive to PPO?** Paired bootstrap 95% CIs (10,000 resamples, `APTO-v6` minus baseline):
- vs. `PPO`: `ΔFalls = -6,564.0 [-6,705.6, -6,388.2]` (**`22.37×`** fewer), `ΔCPU = -62.72 s [-68.78, -57.79]` (**`5.97×`** faster)
- vs. `PPO-Archive`: `ΔFalls = -1,809.8 [-2,521.4, -1,411.0]` (**`6.89×`** fewer), `ΔCPU = -80.56 s [-86.38, -74.48]` (**`7.38×`** faster)
- vs. `APTO-v6-NoCruise` *(same teacher)*: `ΔFalls = -870.4 [-1,105.4, -663.4]` (**`3.83×`** fewer), `ΔCPU = -17.06 s [-19.33, -14.71]` (**`2.35×`** faster)
- vs. `APTO-v6-NoArchive`: `ΔFalls = -343.2 [-466.6, -249.6]` (**`2.12×`** fewer), `ΔCPU = -3.82 s [-5.47, -2.17]` (**`1.30×`** faster)

### Track 2 — `UnderactuatedPend-v6` (Non-LQR, `raw_r = 0.417`, seeds `0..4`, Mean ± SD)

![Track 2 Non-LQR Continual Adaptation and Live Win32 OS Fault Containment](figures/fig2_nonlqr_and_faults.png)
*Figure 3 (matches PDF): (A) Track 2 per-regime returns highlighting polarity-inverted `B`/`B2` (`3.91×` / `2.79×` vs. `PPO`). (B) Live 100k-tick OS & VM fault containment recovery latency (`20/20`, `0` host crashes, max RSS `Δ = +536 KB`).*

| Agent | CumRew ↑ | `B` / `B2` | OS CPU (s) ↓ | Rew/CPU-s ↑ | FLOPs/step | Cruise% | Rec/ZWR | TF |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **`APTO-v6` (ours)** | 51,571.3 ± 14,973.7 | 85.0 / 95.0 | 21.17 ± 3.65 | **2,631.7 ± 1,164.0** | 419,079 | 20.4% | 1.8/0.2 | 0.992 |
| `APTO-v6-NoArchive` | 45,179.9 ± 5,944.8 | 85.0 / 37.0 | 23.45 ± 2.30 | 1,959.4 ± 385.3 | 465,524 | 11.8% | 0.0/0.0 | 0.993 |
| `APTO-v6-NoCruise` | 43,968.9 ± 1,712.8 | 70.0 / 70.0 | 22.68 ± 2.25 | 1,953.4 ± 165.8 | 530,318 | 0.0% | 0.0/0.0 | 0.993 |
| `PPO` (untouched SB3) | 61,528.7 ± 26,290.3 | 22.0 / 34.0 | 85.40 ± 0.83 | 720.9 ± 307.5 | 326,201 | 0.0% | 0.0/0.0 | 0.987 |
| `PPO-Archive` | 51,307.0 ± 19,393.9 | 119.0 / 104.0 | 100.51 ± 0.97 | 510.4 ± 192.6 | 327,474 | 0.0% | 0.4/0.0 | 0.990 |
| `Linear-LQR-Best` | 25,913.4 ± 1,643.3 | -11.0 / -11.0 | 2.72 ± 0.26 | 9,650.6 ± 1,212.5 | 6 | 100.0% | 0.0/0.0 | 0.973 |

*Honest scope note:* On Track 2, `APTO-v6` beats `Linear-LQR-Best` by **`+25,658.0`** (95% CI `[+11,846.3, +39,566.3]`), runs **`4.03×` faster** than `PPO`, and promotes **`15/15` non-LQR `compact_tanh_mlp(84)` programs**. Untouched SB3 `PPO` retains a non-significant raw reward edge (`-9,957.4`, 95% CI `[-20,659.2, +744.4]`) due to `PPOAdaptTeacher` variance inside 15k-step swing-up blocks, limiting `f` to `20.4%`.

---

## Quickstart (30-Second Verification)

```powershell
git clone https://github.com/Metareignity/apto-metabolic-compilation.git
cd apto-metabolic-compilation

# Verify all integrity gates & regenerate Figures 1-3 + verified LaTeX tables
python -m pip install numpy matplotlib
python scripts/make_paper1_artifacts.py
```

To build both Rust crates (`rust-ptge-vm`, `rust-fault-sandbox`), run all **`22/22`** unit/integration tests, execute the 100k-tick fault soak, or re-run the 5-seed benchmarks from scratch, see **[REPRODUCE.md](REPRODUCE.md)**.

---

## Repository Layout

```text
apto-metabolic-compilation/
├── paper1_draft.tex                  # Complete LaTeX preprint (~9 pages, twocolumn)
├── paper1_draft.md                   # Readable Markdown mirror
├── references.bib                    # Verified BibTeX bibliography (17 entries)
├── REPRODUCE.md                      # Build, test, fault soak & benchmark commands
├── RELEASE_CHECKLIST.md              # Pre-upload arXiv verification checklist
├── LICENSE / LICENSE-DATA            # MIT (code) + CC-BY-4.0 (paper/figures/telemetry)
├── scripts/
│   └── make_paper1_artifacts.py      # Integrity-checked figure & table generator
├── figures/
│   ├── fig1_metabolic_crossover.{pdf,png}
│   ├── fig2_nonlqr_and_faults.{pdf,png}
│   └── fig3_architecture_lifecycle.{pdf,png}
├── tables/
│   ├── paper1_tables.tex             # Auto-generated verified LaTeX tables
│   └── audit_manifest.json           # Machine-readable stats & bootstrap 95% CIs
├── telemetry/                        # Locked read-only M6.0–M6.3 benchmark artifacts
├── apto-stage6/                      # Rust VM, Win32 fault sandbox, Python agent & tests
└── apto-bench/                       # Minimal Win32 Job Object & SB3 tracker helpers
```

## Limitations & What's Next (Paper 2 Roadmap)

- **Current Scope:** Single-actuator (`act_dim = 1`) low-dimensional Markov control on `1t` CPU (`MAX_OPS = 128`, `MAX_CONSTS = 32`). Track 2 confirms compilation cannot mask a high-variance teacher inside short non-stationary blocks.
- **Linux Portability:** Win32 Job Objects, `PAGE_READONLY` SHM, and kill-on-close map 1-to-1 to Linux `cgroups v2`, `memfd_create`/`mprotect(PROT_READ)`, and `seccomp-bpf`.
- **Paper 2 Roadmap:** Vectorized multi-actuator (`act_dim >= 2`) contact locomotion, partially observable recurrent skills, stronger sample-efficient `ADAPT` teachers to lift low-$f$ tasks, and compiling recurring LLM/tool-use workflows into OS-sandboxed native routines.

## Citation

```bibtex
@misc{masood2026metabolic,
  author       = {Masood, M Hammad},
  title        = {Metabolic Compilation: Compressing Plastic Neural Policies into OS-Isolated Native Reflexes for Continual Control},
  organization = {Metareignity},
  year         = {2026},
  howpublished = {\url{https://github.com/Metareignity/apto-metabolic-compilation}}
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

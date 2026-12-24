# Metabolic Compilation: Distilling Plastic Neural Policies into Verified Native-VM Reflexes for Continual Control

**M Hammad Masood** · **[Metareignity](https://metareignity.com)** · December 2026 · Public Preprint Draft (`arXiv v1`)
**Code & Data:** [github.com/Metareignity/apto-metabolic-compilation](https://github.com/Metareignity/apto-metabolic-compilation)

---

## Abstract

Standard continual reinforcement learning (CRL) agents run full neural inference, Python orchestration, and gradient updates on every step even during long stationary periods—an overhead we call *always-on neural rent*. We introduce **Metabolic Compilation** in **APTO-v6** (Autopoietic Phase-Transition Organism). Once an online learner stabilizes, APTO-v6 distills its deterministic policy into compact, interpreted Rust virtual-machine (VM) bytecode (≤ 128 instructions), verifies it inline before deployment, archives it, and parks the learner. A lightweight native dynamics monitor stays active to detect physics shifts and hot-swap archived reflexes directly inside Rust without waking the learner.

Under single-threaded Windows Job Object CPU metering across five seeds per benchmark: (1) compiled Rust-VM cruising cuts compute **`87.7×` standalone (`137.2×` marginal)** below PPO's learning budget; (2) on MuJoCo inverted pendulum balancing (`f_adapt = 13.3%`), APTO-v6 lowers OS CPU by **`5.97×`** (`2.35×` from compilation alone) and falls by **`22.37×`** versus untouched PPO; and (3) on an underactuated nonlinear pendulum (`f_adapt = 77.7%`), APTO-v6 doubles the best linear controller's return (**`2.0×`**) and runs **`4.03×`** faster than PPO while confirming three-mode Amdahl's Law—with a non-significant **`-16.2%`** raw reward deficit versus PPO.

![APTO-v6 Metabolic Compilation Lifecycle](figures/fig1_architecture_lifecycle.png)

## 1. Three-Mode Amdahl's Law

With mutually exclusive mode fractions $f_{\mathrm{adapt}} + f_{\mathrm{shadow}} + f_{\mathrm{cruise}} = 1$:

$$T_{\mathrm{total}} = T_{\mathrm{env}} + f_{\mathrm{adapt}}\,T_{\mathrm{plastic}} + (f_{\mathrm{cruise}} + f_{\mathrm{shadow}})\,T_{\mathrm{reflex}} + T_{\mathrm{compile}}$$

Because both *Shadow* and *Cruise* execute at reflex cost, the exact theoretical ceiling is $1 / f_{\mathrm{adapt}}$: **`7.52×`** on Track 1 (`f_adapt = 13.3%`) and **`1.29×`** on Track 2 (`f_adapt = 77.7%`).

![Metabolic Crossover and Three-Mode Amdahl's Law](figures/fig1_metabolic_crossover.png)

![Track 1 Sleep/Wake Timeline and Speedup Breakdown](figures/fig4_timeline_and_breakdown.png)

## 2. Key Results

### Track 1 — `InvertedPendulum-v5` (`100k`, `1t`, seeds `0..4`, Mean ± SD)

| Agent | Falls ↓ | CumRew ↑ | OS CPU (s) ↓ | Rew/CPU-s ↑ | FLOPs/step | Cruise% | Rec/ZWR | WD | TF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `APTO-v6` | **307.2 ± 123.7** | **99,692.8 ± 123.7** | **12.63 ± 1.35** | **7,985.6 ± 875.8** | **80,828** | **85.4%** | **2.4/2.4** | **0.0** | 0.954 |
| `APTO-v6-NoArchive` | 650.4 ± 94.0 | 99,349.6 ± 94.0 | 16.45 ± 1.15 | 6,067.1 ± 411.7 | 158,643 | 71.0% | 0.0/0.0 | 0.0 | 0.970 |
| `APTO-v6-NoCruise` | 1,177.6 ± 245.4 | 98,822.4 ± 245.4 | 29.69 ± 1.41 | 3,336.5 ± 162.8 | 545,485 | 0.0% | 0.0/0.0 | 0.0 | 0.983 |
| `PPO` | 6,871.2 ± 229.8 | 92,776.4 ± 316.9 | 75.35 ± 5.98 | 1,238.0 ± 86.2 | 335,938 | 0.0% | 0.0/0.0 | 0.0 | 0.983 |
| `PPO-Archive` | 2,117.0 ± 657.0 | 97,811.6 ± 618.4 | 93.19 ± 6.13 | 1,054.1 ± 69.7 | 338,192 | 0.0% | 4.2/0.0 | 0.0 | 0.986 |

### Track 2 — `UnderactuatedPend-v6` (`100k`, `1t`, seeds `0..4`, Mean ± SD)

| Agent | CumRew ↑ | `B` / `B2` | OS CPU (s) ↓ | Rew/CPU-s ↑ | FLOPs/step | Cruise% | Rec/ZWR | TF |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `APTO-v6` | 51,571.3 ± 14,973.7 | 85.3 / 95.0 | 21.17 ± 3.65 | **2,631.7 ± 1,164.0** | 419,079 | 20.4% | 1.8/0.2 | 0.992 |
| `APTO-v6-NoArchive` | 45,179.9 ± 5,944.8 | 85.3 / 36.6 | 23.45 ± 2.30 | 1,959.4 ± 385.3 | 465,524 | 11.8% | 0.0/0.0 | 0.993 |
| `APTO-v6-NoCruise` | 43,968.9 ± 1,712.8 | 69.6 / 69.8 | 22.68 ± 2.25 | 1,953.4 ± 165.8 | 530,318 | 0.0% | 0.0/0.0 | 0.993 |
| `PPO` | 61,528.7 ± 26,290.3 | 21.8 / 34.0 | 85.40 ± 0.83 | 720.9 ± 307.5 | 326,201* | 0.0% | 0.0/0.0 | 0.987 |
| `PPO-Archive` | 51,307.0 ± 19,393.9 | 118.6 / 104.1 | 100.51 ± 0.97 | 510.4 ± 192.6 | 327,474* | 0.0% | 0.4/0.0 | 0.990 |
| `Linear-LQR-Best` | 25,913.4 ± 1,643.3 | -11.1 / -11.1 | 2.72 ± 0.26 | 9,650.6 ± 1,212.5 | 6 | 100.0% | 0.0/0.0 | 0.973 |

*\*Tracker callback defaulted to `n_epochs = 6`; true 10-epoch SB3 PPO FLOPs are `≈ 544k`/step.*

![Track 2 Non-LQR Per-Regime Returns](figures/fig2_track2_returns.png)

*Reward comparison:* On Track 2, `APTO-v6` beats `Linear-LQR-Best` by **`+25,658.0`** (`p_perm = 0.0625`), runs **`4.03×` faster** than `PPO` (`3.77×` framework gap; `1.07×` same-learner, `p_perm = 0.4375`), and retains **`3.91×` / `2.79×`** higher return on inverted blocks (`B, B2`). Against untouched `PPO`, `APTO-v6` trails by **`-16.2%`** (non-significant), reflecting high swing-up variance and the 70%/30% positive-vs.-inverted schedule asymmetry.

## 3. Limitations & Out-of-Process Sandbox Prototype

- Missing inference-only freeze (`NoBackprop-NoCompile`) control; no sensitivity sweep over drift-monitor thresholds yet; `N = 5` seeds (`seed = 0` dev seed), `act_dim = 1`, single-threaded CPU metering.
- **Appendix D (future native-code backends):** Standalone Win32 Job Object containment prototype isolates **20/20** injected faults (`0` host crashes, `+536 KB` max RSS, `0` leaked PIDs).

See [`paper1_draft.pdf`](paper1_draft.pdf), [`paper1_draft.tex`](paper1_draft.tex), [`references.bib`](references.bib), [`tables/paper1_tables.tex`](tables/paper1_tables.tex), [`tables/paper1_perseed_tables.tex`](tables/paper1_perseed_tables.tex), and [`REPRODUCE.md`](REPRODUCE.md).

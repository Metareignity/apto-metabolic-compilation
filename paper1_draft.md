# Metabolic Compilation: Distilling Plastic Neural Policies into Verified Native-VM Reflexes for Continual Control

**M Hammad Masood** · **[Metareignity](https://metareignity.com)** · December 2026 · Public Preprint Draft (`arXiv v1`)
**Code & Telemetry:** [github.com/Metareignity/apto-metabolic-compilation](https://github.com/Metareignity/apto-metabolic-compilation)

---

## Abstract

Standard continual reinforcement learning (CRL) agents run full neural inference, Python orchestration, and gradient updates on every step even during long stationary periods—an overhead we call *always-on neural rent*. We introduce **Metabolic Compilation** in **APTO-v6** (Autopoietic Phase-Transition Organism). Once an online learner stabilizes, APTO-v6 distills its deterministic policy into compact Rust virtual-machine (VM) bytecode (≤ 128 instructions), verifies it inline before deployment, archives it, and parks the learner. A lightweight native dynamics monitor stays active to detect physics shifts and hot-swap archived reflexes directly inside Rust without waking the learner.

Under single-threaded Windows Job Object CPU metering across five seeds per benchmark: (1) compiled Rust-VM cruising cuts compute **`87.7×` standalone (`137.2×` marginal)** below PPO's learning budget; (2) on MuJoCo inverted pendulum balancing (`f_adapt = 13.3%`), APTO-v6 lowers OS CPU by **`5.97×`** (`2.35×` from compilation alone) and falls by **`22.37×`** versus untouched PPO; (3) on an underactuated nonlinear pendulum (`f_adapt = 77.7%`), APTO-v6 doubles linear control (**`2.0×`**) and runs **`4.03×`** faster than PPO while confirming Amdahl's Law—with a non-significant **`-16.2%`** raw reward deficit versus PPO; and (4) in a standalone out-of-process OS fault soak, **`20/20`** injected faults are contained with zero host crashes.

![APTO-v6 Metabolic Compilation Lifecycle](figures/fig1_architecture_lifecycle.png)

## 1. Three-Mode Amdahl's Law

With mutually exclusive mode fractions $f_{\mathrm{adapt}} + f_{\mathrm{shadow}} + f_{\mathrm{cruise}} = 1$:

$$T_{\mathrm{total}} = T_{\mathrm{env}} + f_{\mathrm{adapt}}\,T_{\mathrm{plastic}} + (f_{\mathrm{cruise}} + f_{\mathrm{shadow}})\,T_{\mathrm{reflex}} + T_{\mathrm{compile}}$$

Because both *Shadow* and *Cruise* execute at reflex cost, the exact theoretical ceiling is $1 / f_{\mathrm{adapt}}$: **`7.52×`** on Track 1 (`f_adapt = 13.3%`, measured `6.75×` FLOPs, `2.81×` env-subtracted CPU, `2.35×` total CPU) and **`1.29×`** on Track 2 (`f_adapt = 77.7%`, measured `1.27×` FLOPs, `1.07×` total CPU).

![Metabolic Crossover and Three-Mode Amdahl's Law](figures/fig1_metabolic_crossover.png)

## 2. Key Results

> **Execution-tier note:** Tracks 1–2 execute **interpreted bounded Rust-VM bytecode** in-process via `ctypes` with inline Tier-1 verification. **Tier-2 Win32 OS Sandbox** containment is validated independently in the standalone out-of-process fault soak using adversarial native test binaries.
>
> **Seed & FLOPs disclosures:** `seed = 0` served as the development seed; `seeds 1–4` were unseen held-out seeds (full 55-row per-seed tables in Appendix C of `paper1_draft.pdf`). On Track 2, SB3 `PPO`/`PPO-Archive` ran `n_epochs = 10` (`lr = 1e-3`), though the inherited FLOPs tracker logged default `n_epochs = 6` (`≈ 326k` vs. true `≈ 543,668` FLOPs/step).

### Track 1 — `InvertedPendulum-v5` (`100k`, `1t`, seeds `0..4`, Mean ± SD)

| Agent | Falls ↓ | CumRew ↑ | OS CPU (s) ↓ | Rew/CPU-s ↑ | FLOPs/step | Cruise% | Rec/ZWR | WD | TF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `APTO-v6` | **307.2 ± 123.7** | **99,692.8 ± 123.7** | **12.63 ± 1.35** | **7,985.6 ± 875.8** | **80,828** | **85.4%** | **2.4/2.4** | **0.0** | 0.954 |
| `APTO-v6-NoArchive` | 650.4 ± 94.0 | 99,349.6 ± 94.0 | 16.45 ± 1.15 | 6,067.1 ± 411.7 | 158,643 | 71.0% | 0.0/0.0 | 0.0 | 0.970 |
| `APTO-v6-NoCruise` | 1,177.6 ± 245.4 | 98,822.4 ± 245.4 | 29.69 ± 1.41 | 3,336.5 ± 162.8 | 545,485 | 0.0% | 0.0/0.0 | 0.0 | 0.983 |
| `PPO` | 6,871.2 ± 229.8 | 92,776.4 ± 316.9 | 75.35 ± 5.98 | 1,238.0 ± 86.2 | 335,938 | 0.0% | 0.0/0.0 | 0.0 | 0.983 |
| `PPO-Archive` | 2,117.0 ± 657.0 | 97,811.6 ± 618.4 | 93.19 ± 6.13 | 1,054.1 ± 69.7 | 338,192 | 0.0% | 4.2/0.0 | 0.0 | 0.986 |

All Track 1 paired differences achieve exact two-sided sign-flip `p_perm = 0.0625` (minimum at `N = 5`). Framework gap `PPO / NoCruise = 2.54×`; same-learner compilation speedup `NoCruise / APTO-v6 = 2.35×` total (`2.81×` env-subtracted, `6.75×` FLOPs).

### Track 2 — `UnderactuatedPend-v6` (`100k`, `1t`, seeds `0..4`, Mean ± SD)

| Agent | CumRew ↑ | `B` / `B2` | OS CPU (s) ↓ | Rew/CPU-s ↑ | FLOPs/step | Cruise% | Rec/ZWR | TF |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `APTO-v6` | 51,571.3 ± 14,973.7 | 85.3 / 95.0 | 21.17 ± 3.65 | **2,631.7 ± 1,164.0** | 419,079 | 20.4% | 1.8/0.2 | 0.992 |
| `APTO-v6-NoArchive` | 45,179.9 ± 5,944.8 | 85.3 / 36.6 | 23.45 ± 2.30 | 1,959.4 ± 385.3 | 465,524 | 11.8% | 0.0/0.0 | 0.993 |
| `APTO-v6-NoCruise` | 43,968.9 ± 1,712.8 | 69.6 / 69.8 | 22.68 ± 2.25 | 1,953.4 ± 165.8 | 530,318 | 0.0% | 0.0/0.0 | 0.993 |
| `PPO` | 61,528.7 ± 26,290.3 | 21.8 / 34.0 | 85.40 ± 0.83 | 720.9 ± 307.5 | 326,201* | 0.0% | 0.0/0.0 | 0.987 |
| `PPO-Archive` | 51,307.0 ± 19,393.9 | 118.6 / 104.1 | 100.51 ± 0.97 | 510.4 ± 192.6 | 327,474* | 0.0% | 0.4/0.0 | 0.990 |
| `Linear-LQR-Best` | 25,913.4 ± 1,643.3 | -11.1 / -11.1 | 2.72 ± 0.26 | 9,650.6 ± 1,212.5 | 6 | 100.0% | 0.0/0.0 | 0.973 |

*\*Tracker callback defaulted to `n_epochs = 6`; true 10-epoch SB3 PPO FLOPs are `≈ 543,668`/step.*

![Track 2 Non-LQR and OS Fault Containment](figures/fig2_nonlqr_and_faults.png)

![Track 1 Sleep/Wake Timeline and Speedup Breakdown](figures/fig4_timeline_and_breakdown.png)

*Reward comparison:* On Track 2, `APTO-v6` beats `Linear-LQR-Best` by **`+25,658.0`** (`p_perm = 0.0625`), runs **`4.03×` faster** than `PPO` (`3.77×` framework gap; `1.07×` same-learner, `p_perm = 0.4375`), retains **`3.91×` / `2.79×`** higher return on inverted blocks (`B, B2`), and promotes `15/15` non-LQR `compact_tanh_mlp(84)` reflexes. Against untouched `PPO`, `APTO-v6` trails by **`-16.2%`** (`-9,957.4`, Boot CI `[-20,659.2, +744.4]`, *t* CI `[-27,558.3, +7,643.5]`, `p_perm = 0.2500`), reflecting high swing-up variance and the 70%/30% positive-vs.-inverted schedule asymmetry.

## 3. Limitations & Portability

- Missing **Inference-Only Freeze** (`NoBackprop-NoCompile`) ablation isolating stopping SGD from bytecode compilation.
- Standalone Tier-2 OS fault soak vs. inline out-of-process IPC cost; no systematic sensitivity sweep over `DynMonitor` thresholds yet.
- `N = 5` seeds (`seed = 0` dev seed), single-actuator (`act_dim = 1`) control under `MAX_OPS = 128`, `MAX_CONSTS = 32`, and single-threaded CPU metering.
- Win32 ↔ Linux 1-to-1 mapping: Job Objects ↔ `cgroups v2`, `PAGE_READONLY` SHM ↔ `mprotect(PROT_READ)`, syscall limits ↔ `seccomp-bpf`.

See [`paper1_draft.pdf`](paper1_draft.pdf), [`paper1_draft.tex`](paper1_draft.tex), [`references.bib`](references.bib), [`tables/paper1_tables.tex`](tables/paper1_tables.tex), [`tables/paper1_perseed_tables.tex`](tables/paper1_perseed_tables.tex), and [`REPRODUCE.md`](REPRODUCE.md).

# Metabolic Compilation: Compressing Plastic Neural Policies into OS-Isolated Native Reflexes for Continual Control

**M Hammad Masood** · **Metareignity** ([metareignity.com](https://metareignity.com)) · December 2026 · Public Preprint Draft (`arXiv v1`)
**Code & Telemetry:** [github.com/Metareignity/apto-metabolic-compilation](https://github.com/Metareignity/apto-metabolic-compilation)

---

## Abstract

Continual reinforcement learning (CRL) agents commonly pay an *always-on neural rent*: even during long stationary plateaus, they keep executing Python dispatch, neural inference, and gradient updates on every step. We introduce **Metabolic Compilation** and implement it in **APTO-v6**, dynamically separating plastic learning (`ADAPT`) from routine execution (`FULL_CRUISE`) by compiling converged neural policies into compact, bounded native bytecode reflexes (≤ 128 ops, ≤ 32 constants) inside a zero-allocation Rust virtual machine, monitored continuously by a decoupled native dynamics sensor with zero-wake `GermlineArchive(8)` recall and guarded prior to promotion by a live Win32 OS fault sandbox.

Under single-threaded (`1t`) Win32 Job Object metering on a CPU-only Ryzen 7 7730U (AC power, all `TF ∈ [0.919, 0.998]`, `ActivePIDs = 0`):

- **M6.0 Silicon Floor (`100k` ticks):** `0.469 s` marginal cruise compute vs. `64.359 s` untouched SB3 `PPO` compute budget (**`137.2×` marginal savings**).
- **Track 1 (`InvertedPendulum-v5`, 100k, 5 flips, 5 seeds):** **`5.97×` lower OS CPU** & **`22.37×` fewer falls** vs. SB3 `PPO`; **`7.38×` lower OS CPU** & **`6.89×` fewer falls** vs. `PPO-Archive`; **`2.35×` total OS CPU** (**`2.81×`** env-subtracted algorithmic, **`6.75×`** FLOPs) & **`3.83×` fewer falls** vs. same-teacher `APTO-v6-NoCruise` (`f = 85.4%`, `2.4/3` zero-wake recalls, `0.0` watchdog demotions, `t_cross = 2k` vs. `PPO`, `10k` vs. `NoCruise`).
- **Track 2 (`UnderactuatedPend-v6`, non-LQR `raw_r = 0.417`, 5 seeds):** **`2.0×` higher reward** than `Linear-LQR-Best` (`+25,658.0` `[+11,846.3, +39,566.3]`), **`4.03×` lower OS CPU** than `PPO`, **`3.91×` / `2.79×`** survival leads on polarity-inverted `B`/`B2`, honestly validating Amdahl's Law at low routine fraction (`f = 20.4%`, `1.27×` FLOPs, `1.07×` total OS CPU).
- **M6.2 Live OS Fault Soak (`100k` ticks, `0.457 s`):** **`20/20` (`100%`) contained**, `0` host crashes, max host RSS delta **`+536 KB`**, **`ActivePIDs = 0`**.

![APTO-v6 Lifecycle](figures/fig3_architecture_lifecycle.png)

## 1. Amdahl's Law of Metabolic Compilation

$$T_{\mathrm{total}} = T_{\mathrm{env}} + (1 - f)\,T_{\mathrm{plastic}} + f\,T_{\mathrm{reflex}} + T_{\mathrm{compile}}$$

Routine cruise fraction $f$ governs metabolic return: high-$f$ streams (Track 1, $f = 85.4\%$) approach the Amdahl ceiling $1/(1-f) = 6.84\times$ on compute (`6.75×` FLOPs, `2.81×` env-subtracted algorithmic CPU, `2.35×` total CPU), whereas low-$f$ streams (Track 2, $f = 20.4\%$, ceiling `1.26×`) yield modest speedup (`1.27×` FLOPs, `1.07×` total CPU).

![Metabolic Crossover and Amdahl's Law](figures/fig1_metabolic_crossover.png)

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
| `APTO-v6` | 51,571.3 ± 14,973.7 | 85.0 / 95.0 | 21.17 ± 3.65 | **2,631.7 ± 1,164.0** | 419,079 | 20.4% | 1.8/0.2 | 0.992 |
| `APTO-v6-NoArchive` | 45,179.9 ± 5,944.8 | 85.0 / 37.0 | 23.45 ± 2.30 | 1,959.4 ± 385.3 | 465,524 | 11.8% | 0.0/0.0 | 0.993 |
| `APTO-v6-NoCruise` | 43,968.9 ± 1,712.8 | 70.0 / 70.0 | 22.68 ± 2.25 | 1,953.4 ± 165.8 | 530,318 | 0.0% | 0.0/0.0 | 0.993 |
| `PPO` | 61,528.7 ± 26,290.3 | 22.0 / 34.0 | 85.40 ± 0.83 | 720.9 ± 307.5 | 326,201 | 0.0% | 0.0/0.0 | 0.987 |
| `PPO-Archive` | 51,307.0 ± 19,393.9 | 119.0 / 104.0 | 100.51 ± 0.97 | 510.4 ± 192.6 | 327,474 | 0.0% | 0.4/0.0 | 0.990 |
| `Linear-LQR-Best` | 25,913.4 ± 1,643.3 | -11.0 / -11.0 | 2.72 ± 0.26 | 9,650.6 ± 1,212.5 | 6 | 100.0% | 0.0/0.0 | 0.973 |

![Track 2 Non-LQR and OS Fault Containment](figures/fig2_nonlqr_and_faults.png)

*Honest note:* On Track 2, untouched `PPO` retains a non-significant cumulative reward edge (`-9,957.4`, 95% CI `[-20,659.2, +744.4]`) because `PPOAdaptTeacher` variance inside 15k-step swing-up blocks limits `f` to `20.4%`, while `APTO-v6` beats `Linear-LQR-Best` by **`+25,658.0`** (CI strictly > 0), runs **`4.03×` faster** than `PPO`, and promotes `15/15` non-LQR `compact_tanh_mlp(84)` programs.

## 3. Limitations & Portability

- Single-actuator (`act_dim = 1`), low-dimensional Markov control under `MAX_OPS = 128`, `MAX_CONSTS = 32`.
- Track 2 teacher variance limits routine fraction `f = 20.4%`.
- Single-threaded CPU metering (GPU-bound perception requires async ring buffers + NVML/RAPL).
- Win32 ↔ Linux 1-to-1 mapping: Job Objects ↔ `cgroups v2`, `PAGE_READONLY` SHM ↔ `mprotect(PROT_READ)`, syscall limits ↔ `seccomp-bpf`.

See [`paper1_draft.tex`](paper1_draft.tex), [`references.bib`](references.bib), [`tables/paper1_tables.tex`](tables/paper1_tables.tex), and [`REPRODUCE.md`](REPRODUCE.md).

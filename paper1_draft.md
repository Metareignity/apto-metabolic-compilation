# Metabolic Compilation: Compressing Plastic Neural Policies into OS-Isolated Native Reflexes for Continual Control

**M Hammad Masood** · **Metareignity** ([metareignity.com](https://metareignity.com)) · December 2026 · Public Preprint Draft (`arXiv v1`)
**Code & Telemetry:** [github.com/Metareignity/apto-metabolic-compilation](https://github.com/Metareignity/apto-metabolic-compilation)

---

## Abstract

When you learn to ride a bike, you think hard at first—then your brain hands balance off to autopilot. Today's continual reinforcement learning (CRL) agents never make that handoff. Even when the world stops changing for thousands of steps, they keep running heavy Python code, full neural networks, and gradient updates on every single tick. We call this wasted overhead *always-on neural rent*.

We introduce **Metabolic Compilation** and build it into **APTO-v6** (Autopoietic Phase-Transition Organism). Whenever a learned policy stabilizes, APTO-v6 translates it into a tiny, fixed-size Rust bytecode reflex (≤ 128 instructions), verifies it inside an operating-system sandbox, and parks the slow learner. A lightweight native monitor keeps watching the physics so that if the world suddenly changes—or returns to an earlier regime—the agent can switch back immediately without waking the learner.

Measured with single-threaded Windows Job Object CPU accounting across five seeds per benchmark: (1) pure compiled cruising uses **`137.2×`** less compute than PPO's learning budget; (2) on MuJoCo inverted pendulum balancing, APTO-v6 cuts OS CPU by **`5.97×`** and falls by **`22.37×`** compared to untouched PPO—and stays **`2.35×`** faster than an identical learner without compilation; (3) on a harder non-linear underactuated pendulum, APTO-v6 doubles the best linear controller's reward (**`2.0×`**) and runs **`4.03×`** faster than PPO while honestly confirming Amdahl's Law when learning dominates runtime (`f = 20.4%`); and (4) in a live stress test, **`20/20` (`100%`)** injected memory, loop, RAM, and non-finite faults are safely contained with zero host crashes and `+536 KB` maximum memory growth.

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

# APTO-v6 Paper 1 — Public Release & Reproducibility Pack

**Metabolic Compilation: Compressing Plastic Neural Policies into OS-Isolated Native Reflexes for Continual Control**

**Author:** M Hammad Masood · **Organization:** [Metareignity](https://metareignity.com)
**Repository:** [github.com/Metareignity/apto-metabolic-compilation](https://github.com/Metareignity/apto-metabolic-compilation)

This repository contains the complete, frozen arXiv preprint package, publication-grade vector/300-DPI figures, auto-verified LaTeX tables, locked read-only Milestone 6.0–6.3 telemetry, and deterministic reproducibility scripts.

## Headline Verified Results (`1t` Win32 Job Object CPU, AC Power, `ActivePIDs = 0`)

| Benchmark | Key Result |
| --- | --- |
| **M6.0 Silicon Floor (`100k` ticks)** | **`0.469 s`** marginal cruise vs. `64.359 s` untouched SB3 `PPO` budget (**`137.2×`** marginal savings); `0.125 s` pure Rust VM |
| **Track 1 (`InvertedPendulum-v5`, 5 seeds)** | **`5.97×`** faster & **`22.37×`** fewer falls vs. SB3 `PPO`; **`7.38×`** faster & **`6.89×`** fewer falls vs. `PPO-Archive`; **`2.35×`** total CPU (**`2.81×`** env-subtracted, **`6.75×`** FLOPs) vs. same-teacher `NoCruise`; `f = 85.4%`, `2.4/3` zero-wake recalls, `0.0` WD demotions |
| **Track 2 (`UnderactuatedPend-v6`, 5 seeds)** | **`2.0×`** reward over `Linear-LQR-Best` (`raw_r = 0.417` anti-rigging gate), **`4.03×`** faster than `PPO`, **`3.91×` / `2.79×`** on polarity-inverted `B` / `B2`; honest Amdahl check at `f = 20.4%` (`1.27×` FLOPs, `1.07×` CPU) |
| **M6.2 Live OS Fault Soak (`100k`, `0.457 s`)** | **`20/20` (`100%`) contained** (`0xC0000005`, `0xDEADC0DE`, `0xC0000017`, `0x00000002`), **`0`** host crashes, max RSS `Δ = +536 KB`, **`0`** leaked PIDs |

## Figures

| Lifecycle & Hard Boundary | Silicon Crossover & Amdahl's Law | Non-LQR Control & OS Fault Containment |
| :---: | :---: | :---: |
| ![Figure 3](figures/fig3_architecture_lifecycle.png) | ![Figure 1](figures/fig1_metabolic_crossover.png) | ![Figure 2](figures/fig2_nonlqr_and_faults.png) |

## Package Layout

```text
apto-metabolic-compilation/
├── paper1_draft.tex                  # arXiv-ready LaTeX preprint (~9 pages, twocolumn)
├── paper1_draft.md                   # Readable Markdown mirror
├── references.bib                    # Verified BibTeX bibliography
├── README.md                         # Public overview & headline results
├── REPRODUCE.md                      # Exact build, test, soak & figure regeneration commands
├── RELEASE_CHECKLIST.md              # Pre-submission arXiv & GitHub audit checklist
├── LICENSE / LICENSE-DATA            # MIT (code) + CC-BY-4.0 (paper/figures/telemetry)
├── scripts/
│   └── make_paper1_artifacts.py      # Deterministic integrity-checked generator
├── figures/
│   ├── fig1_metabolic_crossover.{pdf,png}
│   ├── fig2_nonlqr_and_faults.{pdf,png}
│   └── fig3_architecture_lifecycle.{pdf,png}
├── tables/
│   ├── paper1_tables.tex             # Auto-generated verified LaTeX tables
│   └── audit_manifest.json           # Machine-readable audit & bootstrap CI manifest
├── telemetry/                        # Locked read-only M6.0–M6.3 benchmark artifacts
└── apto-stage6/                      # Rust VM, Win32 fault sandbox, Python agent & tests
```

## Honest Scope Statement

APTO-v6 targets single-actuator (`act_dim = 1`), low-dimensional continuous Markov control on single-threaded CPU (`MAX_OPS = 128`, `MAX_CONSTS = 32`). On Track 2, untouched SB3 `PPO` retains a non-significant raw reward edge (`-9,957.4`, 95% CI crosses zero) due to `PPOAdaptTeacher` variance inside 15k-step swing-up blocks. All OS containment experiments run on Windows 11 via Win32 Job Objects and `PAGE_READONLY` shared memory; Linux equivalents (`cgroups v2`, `mprotect(PROT_READ)`, `seccomp-bpf`) are documented in Section 6 of the paper.

## Author & Organization Links

- **Author:** M Hammad Masood
- **Website:** [https://metareignity.com](https://metareignity.com)
- **GitHub:** [https://github.com/Metareignity](https://github.com/Metareignity)
- **Hugging Face:** [https://huggingface.co/metareignity](https://huggingface.co/metareignity)
- **X (Twitter):** [https://x.com/metareignity](https://x.com/metareignity)
- **LinkedIn:** [https://linkedin.com/in/metareignity](https://linkedin.com/in/metareignity)
- **YouTube:** [https://youtube.com/@metareignity](https://youtube.com/@metareignity)
- **Telegram:** [https://t.me/metareignity](https://t.me/metareignity)
- **Instagram:** [https://instagram.com/metareignity](https://instagram.com/metareignity)

## License

Code is licensed under the **MIT License** (`LICENSE`). Paper drafts, figures, tables, and telemetry artifacts are licensed under **CC-BY-4.0** (`LICENSE-DATA`).

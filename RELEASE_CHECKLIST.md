# Paper 1 Release & arXiv Submission Checklist

## Data Integrity & Frozen Isolation
- [x] Zero edits made to `apto-stage6/`, `telemetry/`, or locked Stage 0–5 files during release packaging.
- [x] `scripts/make_paper1_artifacts.py` passed all assertions (`25/25` Track 1, `30/30` Track 2, all `TF >= 0.90`, `ActivePIDs == 0`, `20/20` faults contained, `0` host crashes, RSS `Δ = +536 KB < 1024 KB`).
- [x] All `tables/paper1_tables.tex` numeric tokens cross-checked verbatim against computed telemetry (`0` mismatches).
- [x] Both external (`vs. PPO = 2k`) and same-teacher (`vs. APTO-v6-NoCruise = 10k`) `t_cross` computed programmatically from `bins[]`.
- [x] Track 2 honest limitation (non-significant `-9,957.4` reward vs. `PPO`, `f = 20.4%` Amdahl bound) stated explicitly in Abstract, Results, Limitations, and README.

## Figures & Visual Polish
- [x] Figure 1 (`fig1_metabolic_crossover.{pdf,png}`): vector PDF + 300 DPI PNG, Okabe-Ito colorblind-safe, visually verified (zero overlaps).
- [x] Figure 2 (`fig2_nonlqr_and_faults.{pdf,png}`): vector PDF + 300 DPI PNG, Okabe-Ito colorblind-safe, visually verified (zero clipped error bars).
- [x] Figure 3 (`fig3_architecture_lifecycle.{pdf,png}`): clean matplotlib vector diagram (no ASCII art), visually verified (zero crossing text).

## Public Hygiene & Licensing
- [x] No personal absolute filesystem paths inside `README.md`, `REPRODUCE.md`, `paper1_draft.tex`, `paper1_draft.md`, or `RELEASE_CHECKLIST.md` (verified programmatically).
- [x] Author & affiliation updated in `paper1_draft.tex`, `paper1_draft.md`, and `README.md` (M Hammad Masood, Metareignity, `https://metareignity.com`, `https://github.com/Metareignity/apto-metabolic-compilation`).
- [x] Full author lists filled for `pusch2026stabilitygapcrl`, `lillo2026telapa`, and `tang2025cchain` in `references.bib` (including `arXiv:2506.00592`).
- [x] Dual licensing added: `MIT` (`LICENSE`) for code and `CC-BY-4.0` (`LICENSE-DATA`) for paper/figures/telemetry.
- [ ] Compile `paper1_draft.tex` via Overleaf or local TeX Live (`pdflatex` not installed on build host — brace/environment/citation syntax verified programmatically).

## arXiv Tarball Checklist
Include ONLY:
- `paper1_draft.tex`
- `references.bib` (or generated `.bbl`)
- `tables/paper1_tables.tex`
- `figures/fig1_metabolic_crossover.pdf`
- `figures/fig2_nonlqr_and_faults.pdf`
- `figures/fig3_architecture_lifecycle.pdf`

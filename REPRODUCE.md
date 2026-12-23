# Reproducing APTO-v6 Paper 1

```powershell
git clone https://github.com/Metareignity/apto-metabolic-compilation.git
cd apto-metabolic-compilation
```

All commands assume you are in the repository root with a Python 3.13 virtual environment at `.venv/` and Rust (`rustc` / `cargo`) installed on Windows 11 (x86_64).

## 1. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: numpy matplotlib pytest gymnasium mujoco stable-baselines3 torch
```

*(PyTorch CPU wheels are sufficient; zero GPU required.)*

## 2. Build Both Native Rust Crates (Zero Warnings)

```powershell
Push-Location apto-stage6\rust-ptge-vm
cargo build --release
cargo test --release
Pop-Location

Push-Location apto-stage6\rust-fault-sandbox
cargo build --release
cargo test --release
Pop-Location
```

Expected: `5/5` tests pass in `rust-ptge-vm`, `1/1` test passes in `rust-fault-sandbox`.

## 3. Run the Python Unit & Integration Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v apto-stage6\tests\test_stage6_0.py apto-stage6\tests\test_stage6_1.py apto-stage6\tests\test_stage6_2.py
```

Expected: `16/16` passed (**`22/22` total Rust + Python tests**).

## 4. Regenerate Figures, Tables & Integrity Manifest from Locked Telemetry

```powershell
.\.venv\Scripts\python.exe scripts\make_paper1_artifacts.py
```

This script reads strictly read-only from `telemetry/`:
- `stage6_0_audit.jsonl`
- `stage6_2_fault_soak.jsonl`
- `stage6_2_track2_bounds.json`
- `stage6_3_track1_5seed.jsonl`
- `stage6_3_track2_5seed.jsonl`

Before emitting any figure or table, it asserts: `25/25` Track 1 rows, `30/30` Track 2 rows, all `TF >= 0.90`, all `ActivePIDs == 0`, `20/20` fault containment, `host_crashes == 0`, `max_host_rss_delta_kb < 1024`, and verbatim token consistency between computed metrics and `tables/paper1_tables.tex`.

## 5. (Optional) Re-Run Raw Benchmarks from Scratch (AC Power Recommended)

```powershell
# Track 2 pre-run anti-rigging bounds
.\.venv\Scripts\python.exe apto-stage6\python\track2_bounds.py

# Track 1 (25 runs, ~18 min unthrottled on AC power)
.\.venv\Scripts\python.exe apto-stage6\python\continual_runner_v6.py --env InvertedPendulum-v5 --seeds 0,1,2,3,4 --resume --out telemetry\stage6_3_track1_5seed.jsonl

# Track 2 (30 runs, ~20 min unthrottled on AC power)
.\.venv\Scripts\python.exe apto-stage6\python\track2_runner_v6.py --seeds 0,1,2,3,4 --resume --single-thread --out telemetry\stage6_3_track2_5seed.jsonl

# Live 100k-tick, 20-fault OS containment soak
.\apto-stage6\rust-fault-sandbox\target\release\fault_sandbox_host.exe
```

## 6. Compile the arXiv Preprint

```powershell
Push-Location apto-paper1
pdflatex paper1_draft.tex
bibtex paper1_draft
pdflatex paper1_draft.tex
pdflatex paper1_draft.tex
Pop-Location
```

Alternatively, upload `paper1_draft.tex`, `references.bib`, `tables/paper1_tables.tex`, and `figures/*.pdf` directly to Overleaf or arXiv.

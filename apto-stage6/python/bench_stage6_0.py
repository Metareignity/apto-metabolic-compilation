"""Runs all five Milestone 6.0 100k-step Job-Object-metered measurements into telemetry/stage6_0_audit.jsonl."""

import json
import os
from pathlib import Path
import sys
from typing import Dict, List

_STAGE6_ROOT = Path(__file__).resolve().parent.parent
_AGI_ROOT = _STAGE6_ROOT.parent
_BENCH_ROOT = _AGI_ROOT / "apto-bench"
for p in (str(_BENCH_ROOT), str(_STAGE6_ROOT / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

from apto_bench.meter_proc import run_metered_subprocess

PYTHON_EXE = str(_AGI_ROOT / ".venv" / "Scripts" / "python.exe")
WORKER_SCRIPT = str(_STAGE6_ROOT / "python" / "env_floor_audit.py")
RUST_BENCH_EXE = str(_STAGE6_ROOT / "rust-ptge-vm" / "target" / "release" / "bench_cruise_100k.exe")
OUT_JSONL = _AGI_ROOT / "telemetry" / "stage6_0_audit.jsonl"

ST_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
}


def _metered_py(mode: str, steps: int = 100_000, seed: int = 0) -> Dict:
    env_vars = os.environ.copy()
    env_vars.update(ST_ENV)
    cmd = [PYTHON_EXE, WORKER_SCRIPT, "--mode", mode, "--steps", str(steps), "--seed", str(seed), "--single-thread"]
    res = run_metered_subprocess(cmd, env=env_vars, timeout_sec=360.0)
    if res.exit_code != 0:
        raise RuntimeError(f"Worker {mode} failed: {res.stderr}")
    marker = "STAGE6_0_JSON:"
    payload = json.loads([ln[len(marker):] for ln in res.stdout.splitlines() if ln.startswith(marker)][0])
    cpu_s = max(res.cpu_seconds, 1e-4)
    wall_s = max(res.wall_seconds, 1e-4)
    payload.update(
        {
            "cpu_seconds": round(cpu_s, 3),
            "wall_seconds": round(wall_s, 3),
            "thread_factor": round(cpu_s / wall_s, 3),
            "active_procs_after_exit": res.active_job_processes,
        }
    )
    return payload


def _metered_rust() -> Dict:
    env_vars = os.environ.copy()
    env_vars.update(ST_ENV)
    res = run_metered_subprocess([RUST_BENCH_EXE], env=env_vars, timeout_sec=120.0)
    if res.exit_code != 0:
        raise RuntimeError(f"Rust bench failed: {res.stderr}")
    marker = "PURE_RUST_JSON:"
    payload = json.loads([ln[len(marker):] for ln in res.stdout.splitlines() if ln.startswith(marker)][0])
    cpu_s = max(res.cpu_seconds, 1e-4)
    wall_s = max(res.wall_seconds, 1e-4)
    return {
        "mode": "Pure_Rust_100k",
        "steps": payload["ticks"],
        "prog_ops": payload["prog_ops"],
        "p50_ms": round(payload["us_per_tick"] / 1000.0, 4),
        "p99_ms": None,
        "steady_state_tf": round(cpu_s / wall_s, 3),
        "cpu_seconds": round(cpu_s, 3),
        "wall_seconds": round(wall_s, 3),
        "rust_inner_wall_s": round(payload["wall_s"], 4),
        "rust_us_per_tick": round(payload["us_per_tick"], 3),
        "thread_factor": round(cpu_s / wall_s, 3),
        "faults": payload["faults"],
        "active_procs_after_exit": res.active_job_processes,
    }


def main() -> int:
    rows: List[Dict] = []
    rows.append(_metered_py("env_floor"))
    rows.append(_metered_py("ppo_100k"))
    rows.append(_metered_rust())
    rows.append(_metered_py("ctypes_only"))
    rows.append(_metered_py("ctypes_env"))

    env_cpu = rows[0]["cpu_seconds"]
    ppo_cpu = rows[1]["cpu_seconds"]
    paired_cpu = rows[4]["cpu_seconds"]
    crossover_budget = round(ppo_cpu - env_cpu, 3)
    marginal_cpu = round(paired_cpu - env_cpu, 3)

    rows[1]["throttle_warn"] = bool(ppo_cpu > 110.0)
    rows[4]["marginal_cpu_s"] = marginal_cpu
    rows[4]["ppo_minus_env_budget_s"] = crossover_budget

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    print("\n| Benchmark (100k steps, `1t`, seed 0) | OS CPU (s) | Wall (s) | `TF` | `ssTF` | `p50/p99 ms` | Extra | ActivePIDs |")
    print("| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |")
    for r in rows:
        p99_s = "-" if r["p99_ms"] is None else f"{r['p99_ms']:.4f}"
        ms = f"{r['p50_ms']:.4f}/{p99_s}"
        extra = ""
        if r["mode"] == "PPO_1t_100k":
            extra = f"torch={r['torch_threads']}, cum={r['cum_reward']}, thr={r['throttle_warn']}"
        elif r["mode"] == "Pure_Rust_100k":
            extra = f"ops={r['prog_ops']}, inner={r['rust_inner_wall_s']}s ({r['rust_us_per_tick']} us/tick)"
        elif r["mode"] == "Py_ctypes_Plus_Env_100k":
            extra = f"marginal={r['marginal_cpu_s']:.3f}s"
        print(
            f"| `{r['mode']}` | {r['cpu_seconds']:.3f} | {r['wall_seconds']:.3f} | "
            f"{r['thread_factor']:.3f} | {r['steady_state_tf']:.3f} | {ms} | {extra} | {r['active_procs_after_exit']} |"
        )
    print(f"\nExact Crossover Budget (`PPO_CPU(100k) - EnvFloor_CPU(100k)`): **{crossover_budget:.3f}s**")
    print(f"Marginal FULL_CRUISE Cost (`Paired_CPU(100k) - EnvFloor_CPU(100k)`): **{marginal_cpu:.3f}s** (target `< 2.0s`)")
    if crossover_budget > 0:
        print(f"Savings Factor vs PPO Algorithmic Compute: **{crossover_budget / max(marginal_cpu, 1e-4):.1f}×**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

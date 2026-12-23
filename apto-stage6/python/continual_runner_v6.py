"""Sequential Win32 Job-Object-metered runner for Milestone 6.1 (`100k` steps, `1t`).

Anchors each agent's `2,000`-step Figure 1 `cum_cpu_s` curve to the exact out-of-band
Job Object `OS CPU-s`, reports Amdahl's Law routine fraction `f`, exact Crossover Step
`t_cross` vs. `PPO`, fold reductions, and the per-flip diagnostic table across
`20k, 35k, 50k, 65k, 80k`.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional

_STAGE6_PY = Path(__file__).resolve().parent
_AGI_ROOT = _STAGE6_PY.parent.parent
_BENCH_ROOT = _AGI_ROOT / "apto-bench"
for p in (str(_STAGE6_PY), str(_BENCH_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from apto_bench.meter_proc import run_metered_subprocess
from continual_envs_v6 import CONTINUAL_SPECS_V6

PY_EXE = str(_AGI_ROOT / ".venv" / "Scripts" / "python.exe")
WORKER = str(_STAGE6_PY / "continual_worker_v6.py")
DEFAULT_OUT = _AGI_ROOT / "telemetry" / "stage6_1_smoke.jsonl"


def _st_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    return env


def _anchor_bins(row: Dict) -> None:
    """Scale internal monotonic `cum_cpu_s_raw` curve linearly so final bin == exact Job Object `cpu_seconds`."""
    bins = row.get("bins", [])
    if not bins:
        return
    final_raw = max(float(bins[-1].get("cum_cpu_s_raw", 0.0)), 1e-6)
    scale = float(row["cpu_seconds"]) / final_raw
    for b in bins:
        b["cum_cpu_s"] = round(float(b["cum_cpu_s_raw"]) * scale, 4)


def _run_one(agent: str, env_id: str, seed: int) -> Dict:
    cmd = [PY_EXE, WORKER, "--agent", agent, "--env", env_id, "--seed", str(seed), "--single-thread"]
    res = run_metered_subprocess(cmd, env=_st_env(), timeout_sec=1200)
    if res.exit_code != 0:
        raise RuntimeError(f"{agent} seed={seed} failed (rc={res.exit_code}):\n{res.stderr}\n{res.stdout[-1000:]}")
    line = [l for l in res.stdout.splitlines() if l.startswith("STAGE6_1_JSON:")][-1]
    payload = json.loads(line.split("STAGE6_1_JSON:", 1)[1])

    cpu_s = round(float(res.cpu_seconds), 3)
    wall_s = round(float(res.wall_seconds), 3)
    tf = round(cpu_s / max(wall_s, 1e-6), 3)
    payload["cpu_seconds"] = cpu_s
    payload["wall_seconds"] = wall_s
    payload["thread_factor"] = tf
    payload["rew_per_cpu_s"] = round(float(payload["cum_reward"]) / max(cpu_s, 1e-6), 2)
    payload["active_procs_after_exit"] = int(res.active_job_processes)
    payload["throttle_warn"] = bool(agent == "PPO" and cpu_s > 110.0)
    _anchor_bins(payload)
    return payload


def _print_summary(rows: List[Dict], env_id: str) -> None:
    spec = CONTINUAL_SPECS_V6[env_id]
    print("\n| Agent (`100k`, `1t`) | Falls | CumRew | Full (A1/B/C/A2/B2/A3) | OS CPU (s) | Wall (s) | TF/ssTF | Rew/CPU-s | FLOPs/step | Cruise% | Melts | Rec/ZWR | Arch | ActivePIDs |")
    print("| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
    for r in rows:
        full_s = "/".join(f"{r.get(f'ret_full_{n}', 0):.0f}" for n, _, _ in spec.boundaries)
        tf_s = f"{r['thread_factor']:.2f}/{r['steady_state_tf']:.2f}"
        rec_s = f"{r['recalls_total']}/{r['zero_wake_recalls']}"
        print(
            f"| `{r['agent']}` | {r['total_falls']} | {r['cum_reward']:.1f} | {full_s} | "
            f"{r['cpu_seconds']:.2f} | {r['wall_seconds']:.2f} | {tf_s} | {r['rew_per_cpu_s']:.1f} | "
            f"{r['active_flops_per_step']:,.0f} | {100.0 * r['cruise_fraction']:.1f}% | "
            f"{r['melts_total']} | {rec_s} | {r['archive_len']} | {r['active_procs_after_exit']} |"
        )

    by_ag = {r["agent"]: r for r in rows}
    if "APTO-v6" in by_ag and "PPO" in by_ag:
        v6 = by_ag["APTO-v6"]
        ppo = by_ag["PPO"]
        t_cross: Optional[int] = None
        for b6, bp in zip(v6["bins"], ppo["bins"]):
            if b6["cum_cpu_s"] < bp["cum_cpu_s"]:
                t_cross = int(b6["step_end"])
                break
        f_routine = float(v6["cruise_steps"]) / float(v6["total_steps"])
        amdahl_ceil = 1.0 / max(1.0 - f_routine, 1e-6)
        print("\n### Amdahl's Law & Figure 1 Crossover Summary")
        print(f"- Realized routine fraction `f = cruise_steps / 100k`: **{100.0 * f_routine:.2f}%** (`{v6['cruise_steps']:,}` cruise / `{v6['adapt_steps']:,}` adapt / `{v6['shadow_steps']:,}` shadow)")
        print(f"- Theoretical Amdahl Ceiling `1 / (1 - f)`: **{amdahl_ceil:.2f}×**")
        print(f"- Crossover Step `t_cross` (first 2k bin where `APTO-v6 cum_cpu_s < PPO cum_cpu_s`): **{t_cross if t_cross is not None else 'NONE'}**")
        print(f"- CPU Fold Reduction vs `PPO`: **{ppo['cpu_seconds'] / max(v6['cpu_seconds'], 1e-6):.2f}×** (`{v6['cpu_seconds']:.2f}s` vs `{ppo['cpu_seconds']:.2f}s`)")
        if "PPO-Archive" in by_ag:
            pa = by_ag["PPO-Archive"]
            print(f"- CPU Fold Reduction vs `PPO-Archive`: **{pa['cpu_seconds'] / max(v6['cpu_seconds'], 1e-6):.2f}×** (`{v6['cpu_seconds']:.2f}s` vs `{pa['cpu_seconds']:.2f}s`)")
        if "APTO-v6-NoCruise" in by_ag:
            nc = by_ag["APTO-v6-NoCruise"]
            print(f"- CPU Fold Reduction vs `APTO-v6-NoCruise`: **{nc['cpu_seconds'] / max(v6['cpu_seconds'], 1e-6):.2f}×** (`{v6['cpu_seconds']:.2f}s` vs `{nc['cpu_seconds']:.2f}s`)")
        if "APTO-v6-NoArchive" in by_ag:
            na = by_ag["APTO-v6-NoArchive"]
            print(f"- CPU Fold Reduction vs `APTO-v6-NoArchive`: **{na['cpu_seconds'] / max(v6['cpu_seconds'], 1e-6):.2f}×** (`{v6['cpu_seconds']:.2f}s` vs `{na['cpu_seconds']:.2f}s`)")
        print(f"- `APTO-v6` `jax_wakeups={v6['jax_wakeups']}`, `watchdog_demotions={v6['watchdog_demotions']}`, `distill_attempts={v6['distill_attempts']}`, `distill_passes={v6['distill_passes']}`, `shadow_passes={v6['shadow_passes']}`, `shadow_fails={v6['shadow_fails']}`")

        # Per-flip table across boundaries
        print("\n### `APTO-v6` Per-Flip & Distillation Diagnostics")
        print("| Flip | Boundary | Reg | Det Step | `confirm` | Recalled | `zero_wake` | `jax_steps` in block | Distilled Family (ops) |")
        print("| --- | ---: | --- | ---: | ---: | --- | --- | ---: | --- |")
        b_list = spec.boundaries
        for i, (rname, lo, hi) in enumerate(b_list):
            if i == 0:
                det_s, conf_s, rec_s, zw_s = "init", "-", "-", "-"
            else:
                # Match first melt event inside [lo, hi)
                hits = [m for m in v6["melt_events"] if lo <= m["step"] < hi]
                if hits:
                    m0 = hits[0]
                    det_s = str(m0["step"])
                    conf_s = f"{m0['confirm_ratio']:.2f}"
                    rec_s = str(m0["recalled"])
                    zw_s = str(m0["zero_wake"])
                else:
                    det_s, conf_s, rec_s, zw_s = "MISS", "-", "-", "-"
            jax_in_blk = sum(b["jax_steps"] for b in v6["bins"] if lo < b["step_end"] <= hi)
            proms = [d for d in v6["distill_events"] if d.get("event") == "shadow_promote" and lo <= d["step"] < hi]
            fam_s = ", ".join(f"{d['family']}({d['n_ops']})" for d in proms) if proms else "(recalled/none)"
            bnd_s = f"{lo//1000}k" if i > 0 else "0"
            print(f"| `{rname}` | {bnd_s} | {rname} | {det_s} | {conf_s} | {rec_s} | {zw_s} | {jax_in_blk:,} | {fam_s} |")

        if v6["melt_events"]:
            print("\nRaw `APTO-v6` melt events:")
            for m in v6["melt_events"]:
                print(f"  {m}")
        if v6["distill_events"]:
            print("\nRaw `APTO-v6` distill/shadow/watchdog events:")
            for d in v6["distill_events"]:
                print(f"  {d}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="InvertedPendulum-v5")
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--include-sac", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agents = ["APTO-v6", "APTO-v6-NoArchive", "PPO", "PPO-Archive", "APTO-v6-NoCruise"]
    if args.include_sac:
        agents.append("SAC")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    done_keys = set()
    rows: List[Dict] = []
    if args.resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(r)
                done_keys.add((r["agent"], r["env_id"], int(r["seed"])))

    mode = "a" if (args.resume and out_path.exists()) else "w"
    with out_path.open(mode, encoding="utf-8") as fh:
        for seed in seeds:
            for ag in agents:
                if (ag, args.env, seed) in done_keys:
                    print(f"[SKIP] {ag} seed={seed}")
                    continue
                print(f"[RUN ] {ag} env={args.env} seed={seed} (100k, 1t)...", flush=True)
                r = _run_one(ag, args.env, seed)
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                rows.append(r)
                print(
                    f"[DONE] {ag} seed={seed}: falls={r['total_falls']} cpu={r['cpu_seconds']:.2f}s "
                    f"cruise={100.0*r['cruise_fraction']:.1f}% melts={r['melts_total']} "
                    f"zwr={r['zero_wake_recalls']} pids={r['active_procs_after_exit']}",
                    flush=True,
                )

    for seed in seeds:
        s_rows = [r for r in rows if int(r["seed"]) == seed and r["env_id"] == args.env]
        if s_rows:
            _print_summary(s_rows, args.env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

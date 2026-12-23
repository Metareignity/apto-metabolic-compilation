r"""Milestone 6.2 Track 2 (`UnderactuatedPend-v6`) 6-Entry `100k` (`1t`) Smoke Runner & Worker.

Compares sequentially under Win32 Job Object metering (`--single-thread`, zero oracle leaks):
- `APTO-v6` (raw `[theta, theta_dot]` teacher -> general `ptge_distiller.py` -> Rust VM + archive)
- `APTO-v6-NoArchive`
- `APTO-v6-NoCruise` (same Pure-NumPy PPO teacher)
- `PPO` (untouched SB3 `1t`)
- `PPO-Archive` (killer ablation)
- `Linear-LQR-Best` (clipped affine bound from `stage6_2_track2_bounds.json`)

Writes `c:\AGI\telemetry\stage6_2_track2_smoke.jsonl`.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

_SINGLE_THREAD_PRE = "--single-thread" in sys.argv
if _SINGLE_THREAD_PRE:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

_STAGE6_PY = Path(__file__).resolve().parent
_AGI_ROOT = _STAGE6_PY.parent.parent
_BENCH_ROOT = _AGI_ROOT / "apto-bench"
for p in (str(_STAGE6_PY), str(_BENCH_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from apto_agent_v6 import APTOAgentV6
from hybrid_env_v6 import make_hybrid_env_v6
from track2_bounds import make_track2_ppo_teacher

PY_EXE = str(_AGI_ROOT / ".venv" / "Scripts" / "python.exe")
DEFAULT_OUT = _AGI_ROOT / "telemetry" / "stage6_2_track2_smoke.jsonl"
BOUNDS_PATH = _AGI_ROOT / "telemetry" / "stage6_2_track2_bounds.json"


def _regime_metrics(ep_rewards: List[Tuple[int, float]], bounds: List[Tuple[str, int, int]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name, lo, hi in bounds:
        eps = [r for (t, r) in ep_rewards if lo < t <= hi]
        out[f"ret_full_{name}"] = round(float(np.mean(eps)), 2) if eps else 0.0
        out[f"ret_final5_{name}"] = round(float(np.mean(eps[-5:])), 2) if eps else 0.0
    return out


def _percentiles_ms(vals: List[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 99))


def _run_worker_linear(seed: int) -> Dict:
    b = json.loads(BOUNDS_PATH.read_text(encoding="utf-8"))
    w = np.asarray(b["w_linear_best"], dtype=np.float32)
    bias = float(b["b_linear_best"])

    env, spec = make_hybrid_env_v6(seed=seed, continual=True)
    obs, _ = env.reset(seed=seed)
    ep_rewards: List[Tuple[int, float]] = []
    cur_r = 0.0
    step_ms: List[float] = []
    ss_w0 = ss_c0 = None
    for t in range(1, spec.total_steps + 1):
        sw0 = time.perf_counter()
        if t == 10:
            ss_w0, ss_c0 = sw0, time.process_time()
        u = float(np.clip(float(np.dot(w, obs)) + bias, -2.0, 2.0))
        obs, r, te, tr, _ = env.step([u])
        step_ms.append((time.perf_counter() - sw0) * 1000.0)
        cur_r += float(r)
        if te or tr:
            ep_rewards.append((t, cur_r)); cur_r = 0.0
            obs, _ = env.reset()
    env.close()
    ss_tf = (time.process_time() - ss_c0) / max(time.perf_counter() - ss_w0, 1e-6)
    p50, p99 = _percentiles_ms(step_ms)
    out = {
        "agent": "Linear-LQR-Best", "env_id": spec.env_id, "seed": seed,
        "total_steps": spec.total_steps, "cum_reward": round(sum(r for _, r in ep_rewards) + cur_r, 2),
        "steady_state_tf": round(float(ss_tf), 3), "active_flops_per_step": 6.0,
        "p50_ms": round(p50, 4), "p99_ms": round(p99, 4),
        "cruise_steps": spec.total_steps, "cruise_fraction": 1.0, "adapt_steps": 0, "shadow_steps": 0,
        "melts_total": 0, "recalls_total": 0, "zero_wake_recalls": 0, "archive_len": 0,
        "distill_events": [], "melt_events": [],
    }
    out.update(_regime_metrics(ep_rewards, spec.boundaries))
    return out


def _run_worker_sb3(agent_name: str, seed: int) -> Dict:
    import torch
    from stable_baselines3 import PPO
    from apto_bench.continual_worker_v5 import _PPOArchiveCallback, _SB3InstrumentedTracker

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    env, spec = make_hybrid_env_v6(seed=seed, continual=True)
    model = PPO(
        "MlpPolicy", env, n_steps=256, batch_size=64, n_epochs=10,
        learning_rate=1e-3, policy_kwargs={"net_arch": [64, 64]},
        device="cpu", seed=seed, verbose=0,
    )
    if agent_name == "PPO":
        cb = _SB3InstrumentedTracker("PPO", 2, 1, spec.bin_size, spec.total_steps)
    else:
        cb = _PPOArchiveCallback(2, 1, spec.bin_size, spec.total_steps, seed=seed)
    model.learn(total_timesteps=spec.total_steps, callback=cb, progress_bar=False)
    env.close()
    cum_rew = float(sum(r for _, r in cb.ep_rewards))
    p50, p99 = _percentiles_ms(cb.step_ms)
    out = {
        "agent": agent_name, "env_id": spec.env_id, "seed": seed,
        "total_steps": spec.total_steps, "cum_reward": round(cum_rew, 2),
        "steady_state_tf": round(float(cb.steady_state_tf()), 3),
        "active_flops_per_step": round(float(cb.total_flops) / float(spec.total_steps), 1),
        "p50_ms": round(p50, 4), "p99_ms": round(p99, 4),
        "cruise_steps": 0, "cruise_fraction": 0.0, "adapt_steps": spec.total_steps, "shadow_steps": 0,
        "melts_total": int(getattr(cb, "melt_count", 0)),
        "recalls_total": int(getattr(cb, "recall_hits", 0)),
        "zero_wake_recalls": 0,
        "archive_len": int(len(getattr(cb, "archive", []))),
        "distill_events": [],
        "melt_events": getattr(cb, "melt_events", []),
    }
    out.update(_regime_metrics(cb.ep_rewards, spec.boundaries))
    return out


def _run_worker_apto(agent_name: str, seed: int) -> Dict:
    env, spec = make_hybrid_env_v6(seed=seed, continual=True)
    teacher = make_track2_ppo_teacher(2, 1, env.action_space.low, env.action_space.high, seed=seed)
    ag = APTOAgentV6(
        obs_dim=2, act_dim=1,
        act_low=env.action_space.low, act_high=env.action_space.high,
        max_episode_steps=spec.max_episode_steps, seed=seed,
        enable_cruise_bytecode=(agent_name != "APTO-v6-NoCruise"),
        enable_archive=(agent_name == "APTO-v6"),
        teacher=teacher,
        mastery_ep_ret_bar=240.0,
        plateau_ep_ret_bar=210.0,
        min_shadow_ep_len=150,
        shadow_steps=600,
        align_shadow_to_episode=True,
        watchdog_win=600,
    )
    obs, _ = env.reset(seed=seed)
    ep_rewards: List[Tuple[int, float]] = []
    cur_r = 0.0
    total_flops = 0.0
    step_ms: List[float] = []
    ss_w0 = ss_c0 = None
    for t in range(1, spec.total_steps + 1):
        sw0 = time.perf_counter()
        if t == 10:
            ss_w0, ss_c0 = sw0, time.process_time()
        act = ag.select_action(obs)
        no, r, te, tr, _ = env.step(act)
        ag.observe(obs, act, r, no, te, tr)
        step_ms.append((time.perf_counter() - sw0) * 1000.0)
        total_flops += float(ag.last_step_flops)
        cur_r += float(r)
        if te or tr:
            ep_rewards.append((t, cur_r)); cur_r = 0.0
            obs, _ = env.reset()
        else:
            obs = no
    ss_tf = (time.process_time() - ss_c0) / max(time.perf_counter() - ss_w0, 1e-6)
    arch_len = int(ag.rt.archive_len())
    ag.close()
    env.close()
    p50, p99 = _percentiles_ms(step_ms)
    out = {
        "agent": agent_name, "env_id": spec.env_id, "seed": seed,
        "total_steps": spec.total_steps, "cum_reward": round(sum(r for _, r in ep_rewards) + cur_r, 2),
        "steady_state_tf": round(float(ss_tf), 3),
        "active_flops_per_step": round(total_flops / float(spec.total_steps), 1),
        "p50_ms": round(p50, 4), "p99_ms": round(p99, 4),
        "adapt_steps": int(ag.adapt_steps), "shadow_steps": int(ag.shadow_steps),
        "cruise_steps": int(ag.cruise_steps),
        "cruise_fraction": round(ag.cruise_steps / float(spec.total_steps), 4),
        "distill_attempts": int(ag.distill_attempts), "distill_passes": int(ag.distill_passes),
        "shadow_passes": int(ag.shadow_passes), "shadow_fails": int(ag.shadow_fails),
        "watchdog_demotions": int(ag.watchdog_demotions),
        "melts_total": int(ag.melts_total), "recalls_total": int(ag.recalls_total),
        "zero_wake_recalls": int(ag.zero_wake_recalls), "archive_len": arch_len,
        "blacklisted_recalls_blocked": int(ag.blacklisted_recalls_blocked),
        "severe_collapse_resets": int(ag.severe_collapse_resets),
        "melt_events": ag.melt_events, "distill_events": ag.distill_events,
    }
    out.update(_regime_metrics(ep_rewards, spec.boundaries))
    return out


def _st_env() -> Dict[str, str]:
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    return env


def _run_suite(seeds: List[int], out_path: Path, agents: Optional[List[str]] = None, resume: bool = False) -> int:
    from apto_bench.meter_proc import run_metered_subprocess

    if agents is None:
        agents = ["APTO-v6", "APTO-v6-NoArchive", "APTO-v6-NoCruise", "PPO", "PPO-Archive", "Linear-LQR-Best"]
    done_keys = set()
    rows: List[Dict] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(r)
                done_keys.add((r["agent"], int(r["seed"])))

    mode = "a" if (resume and out_path.exists()) else "w"
    with out_path.open(mode, encoding="utf-8") as fh:
        for seed in seeds:
            for ag in agents:
                if (ag, int(seed)) in done_keys:
                    print(f"[SKIP] {ag} seed={seed}", flush=True)
                    continue
                print(f"[RUN ] {ag} (Track 2, 100k, 1t, seed={seed})...", flush=True)
                cmd = [PY_EXE, __file__, "--worker", ag, "--seed", str(seed), "--single-thread"]
                res = run_metered_subprocess(cmd, env=_st_env(), timeout_sec=600)
                if res.exit_code != 0:
                    raise RuntimeError(f"{ag} seed={seed} failed:\n{res.stderr}\n{res.stdout[-800:]}")
                line = [l for l in res.stdout.splitlines() if l.startswith("TRACK2_JSON:")][-1]
                row = json.loads(line.split("TRACK2_JSON:", 1)[1])
                cpu_s = round(float(res.cpu_seconds), 3)
                wall_s = round(float(res.wall_seconds), 3)
                row["cpu_seconds"] = cpu_s
                row["wall_seconds"] = wall_s
                row["thread_factor"] = round(cpu_s / max(wall_s, 1e-6), 3)
                row["rew_per_cpu_s"] = round(float(row["cum_reward"]) / max(cpu_s, 1e-6), 2)
                row["active_procs_after_exit"] = int(res.active_job_processes)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                rows.append(row)
                print(f"[DONE] {ag} seed={seed}: cum={row['cum_reward']:.1f} cpu={cpu_s:.2f}s cruise={100*row['cruise_fraction']:.1f}% melts={row['melts_total']} rec/zwr={row['recalls_total']}/{row['zero_wake_recalls']} pids={row['active_procs_after_exit']}", flush=True)

    _, spec = make_hybrid_env_v6(0, True)
    for seed in seeds:
        s_rows = [r for r in rows if int(r["seed"]) == int(seed)]
        if not s_rows:
            continue
        print(f"\n| Agent (Track 2, seed={seed}, `100k`, `1t`) | CumRew | Full (A1/B/C/A2/B2/A3) | OS CPU (s) | Wall (s) | TF/ssTF | Rew/CPU-s | FLOPs/step | Cruise% | Melts | Rec/ZWR | Arch | Distilled Family (ops) | PIDs |")
        print("| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |")
        for r in s_rows:
            fs = "/".join(f"{r.get(f'ret_full_{n}', 0):.0f}" for n, _, _ in spec.boundaries)
            proms = [d for d in r.get("distill_events", []) if d.get("event") == "shadow_promote"]
            fam = ", ".join(f"{d['family']}({d['n_ops']})" for d in proms) if proms else "-"
            print(
                f"| `{r['agent']}` | {r['cum_reward']:.1f} | {fs} | {r['cpu_seconds']:.2f} | {r['wall_seconds']:.2f} | "
                f"{r['thread_factor']:.2f}/{r['steady_state_tf']:.2f} | {r['rew_per_cpu_s']:.1f} | "
                f"{r['active_flops_per_step']:,.0f} | {100*r['cruise_fraction']:.1f}% | {r['melts_total']} | "
                f"{r['recalls_total']}/{r['zero_wake_recalls']} | {r['archive_len']} | {fam} | {r['active_procs_after_exit']} |"
            )
    if len(seeds) == 1:
        v6_list = [r for r in rows if r["agent"] == "APTO-v6" and int(r["seed"]) == int(seeds[0])]
        if v6_list:
            v6 = v6_list[0]
            print("\n`APTO-v6` melt events:")
            for m in v6.get("melt_events", []):
                print(" ", m)
            print("`APTO-v6` distill/shadow/watchdog events:")
            for d in v6.get("distill_events", []):
                print(" ", d)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=str, default=None, help="Comma-separated seed list (overrides --seed)")
    ap.add_argument("--agents", type=str, default=None, help="Comma-separated agent subset")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--single-thread", action="store_true")
    args = ap.parse_args()
    if args.worker is None:
        ag_list = [a.strip() for a in args.agents.split(",") if a.strip()] if args.agents else None
        seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [int(args.seed)]
        return _run_suite(seed_list, Path(args.out), agents=ag_list, resume=bool(args.resume))
    if args.worker == "Linear-LQR-Best":
        payload = _run_worker_linear(args.seed)
    elif args.worker in ("PPO", "PPO-Archive"):
        payload = _run_worker_sb3(args.worker, args.seed)
    else:
        payload = _run_worker_apto(args.worker, args.seed)
    print("TRACK2_JSON:" + json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

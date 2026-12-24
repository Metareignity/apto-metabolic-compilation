"""Cruising-Cost Worker & Audit: 100k-step EnvFloor vs. untouched 1t SB3 PPO + 100k FULL_CRUISE benches."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict

_SINGLE_THREAD_PRE = "--single-thread" in sys.argv
if _SINGLE_THREAD_PRE:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

import gymnasium as gym
import numpy as np

_STAGE6_PY = Path(__file__).resolve().parent
_AGI_ROOT = _STAGE6_PY.parent.parent
if str(_STAGE6_PY) not in sys.path:
    sys.path.insert(0, str(_STAGE6_PY))


def _percentiles_ms(arr):
    a = np.asarray(arr, dtype=np.float64)
    return round(float(np.percentile(a, 50)), 4), round(float(np.percentile(a, 99)), 4)


def run_env_floor(steps: int, seed: int) -> Dict:
    env = gym.make("InvertedPendulum-v5")
    env.reset(seed=seed)
    zero_a = np.zeros((1,), dtype=np.float32)
    step_ms = []
    t0_ss = c0_ss = None
    for i in range(steps):
        t0 = time.perf_counter()
        if i == 100:
            t0_ss, c0_ss = t0, time.process_time()
        _obs, _r, term, trunc, _ = env.step(zero_a)
        if term or trunc:
            env.reset()
        step_ms.append((time.perf_counter() - t0) * 1000.0)
    dw = max(time.perf_counter() - t0_ss, 1e-6)
    dc = max(time.process_time() - c0_ss, 0.0)
    env.close()
    p50, p99 = _percentiles_ms(step_ms)
    return {
        "mode": "EnvFloor_Dummy_100k",
        "steps": steps,
        "p50_ms": p50,
        "p99_ms": p99,
        "steady_state_tf": round(dc / dw, 3),
        "torch_threads": None,
    }


def run_ppo_100k(steps: int, seed: int, single_thread: bool) -> Dict:
    import torch
    if single_thread:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    t_intra, t_interop = int(torch.get_num_threads()), int(torch.get_num_interop_threads())
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    class _Cb(BaseCallback):
        def __init__(self):
            super().__init__()
            self.step_ms = []
            self.last_t = None
            self.t0_ss = None
            self.c0_ss = None
            self.cum = 0.0

        def _on_step(self) -> bool:
            now = time.perf_counter()
            if self.num_timesteps == 100:
                self.t0_ss, self.c0_ss = now, time.process_time()
            if self.last_t is not None:
                self.step_ms.append((now - self.last_t) * 1000.0)
            self.last_t = now
            self.cum += float(self.locals["rewards"][0])
            return True

    env = gym.make("InvertedPendulum-v5")
    env.reset(seed=seed)
    cb = _Cb()
    # Exact untouched baselines.py PPO hyperparameters!
    model = PPO(
        "MlpPolicy", env, learning_rate=3e-4, n_steps=256, batch_size=64,
        n_epochs=6, gamma=0.99, policy_kwargs={"net_arch": [64, 64]},
        seed=seed, device="cpu", verbose=0,
    )
    model.learn(total_timesteps=steps, callback=cb, progress_bar=False)
    dw = max(time.perf_counter() - cb.t0_ss, 1e-6)
    dc = max(time.process_time() - cb.c0_ss, 0.0)
    env.close()
    p50, p99 = _percentiles_ms(cb.step_ms)
    return {
        "mode": "PPO_1t_100k",
        "steps": steps,
        "p50_ms": p50,
        "p99_ms": p99,
        "steady_state_tf": round(dc / dw, 3),
        "torch_threads": [t_intra, t_interop],
        "cum_reward": round(cb.cum, 1),
    }


def run_ctypes_standalone(steps: int, seed: int) -> Dict:
    from ptge_ctypes import RustPtgeRuntime, build_non_lqr_program
    rt = RustPtgeRuntime(obs_dim=4, act_dim=1, seed=seed)
    prog, consts = build_non_lqr_program()
    assert rt.load_bytecode(prog, consts) == 0
    obs = [0.02, 0.05, 0.01, -0.02]
    step_ms = []
    t0_ss = c0_ss = None
    sink = 0.0
    for i in range(steps):
        ph = i * 0.02
        obs[0] = float(np.sin(ph * 0.7) * 0.4)
        obs[1] = float(np.sin(ph) * 0.18)
        obs[2] = float(np.cos(ph * 0.7) * 0.3)
        obs[3] = float(np.cos(ph) * 0.5)
        t0 = time.perf_counter()
        if i == 100:
            t0_ss, c0_ss = t0, time.process_time()
        a, _tel = rt.cruise_tick(obs, is_reset=(i % 1000 == 0))
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        sink += a
    dw = max(time.perf_counter() - t0_ss, 1e-6)
    dc = max(time.process_time() - c0_ss, 0.0)
    faults = rt.fault_count()
    rt.close()
    p50, p99 = _percentiles_ms(step_ms)
    return {
        "mode": "Py_ctypes_Standalone_100k",
        "steps": steps,
        "prog_ops": len(prog),
        "p50_ms": p50,
        "p99_ms": p99,
        "steady_state_tf": round(dc / dw, 3),
        "faults": faults,
        "sink": round(sink, 3),
    }


def run_ctypes_paired_env(steps: int, seed: int) -> Dict:
    from ptge_ctypes import RustPtgeRuntime, build_non_lqr_program
    env = gym.make("InvertedPendulum-v5")
    obs, _ = env.reset(seed=seed)
    rt = RustPtgeRuntime(obs_dim=4, act_dim=1, seed=seed)
    prog, consts = build_non_lqr_program()
    assert rt.load_bytecode(prog, consts) == 0
    is_reset = True
    act_arr = np.zeros((1,), dtype=np.float32)
    step_ms = []
    t0_ss = c0_ss = None
    for i in range(steps):
        t0 = time.perf_counter()
        if i == 100:
            t0_ss, c0_ss = t0, time.process_time()
        a, _tel = rt.cruise_tick(obs, is_reset=is_reset)
        act_arr[0] = a
        obs, _r, term, trunc, _ = env.step(act_arr)
        is_reset = term or trunc
        if is_reset:
            obs, _ = env.reset()
        step_ms.append((time.perf_counter() - t0) * 1000.0)
    dw = max(time.perf_counter() - t0_ss, 1e-6)
    dc = max(time.process_time() - c0_ss, 0.0)
    faults = rt.fault_count()
    rt.close()
    env.close()
    p50, p99 = _percentiles_ms(step_ms)
    return {
        "mode": "Py_ctypes_Plus_Env_100k",
        "steps": steps,
        "prog_ops": len(prog),
        "p50_ms": p50,
        "p99_ms": p99,
        "steady_state_tf": round(dc / dw, 3),
        "faults": faults,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["env_floor", "ppo_100k", "ctypes_only", "ctypes_env"])
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--single-thread", action="store_true")
    args = p.parse_args()

    if args.mode == "env_floor":
        out = run_env_floor(args.steps, args.seed)
    elif args.mode == "ppo_100k":
        out = run_ppo_100k(args.steps, args.seed, args.single_thread)
    elif args.mode == "ctypes_only":
        out = run_ctypes_standalone(args.steps, args.seed)
    else:
        out = run_ctypes_paired_env(args.steps, args.seed)
    print("STAGE6_0_JSON:" + json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

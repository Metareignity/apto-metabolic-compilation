"""Mandatory Pre-Run Fairness & Anti-Rigging Bounds for Track 2 (`UnderactuatedPend-v6`).

Verifies on pure raw `[theta, theta_dot]` coordinates:
1. Clipped affine bound `u = clip(W @ obs + b, -2, 2)` strictly `< 45%` of mastered neural
   return on BOTH raw return and zero-action-normalized `(R - R_zero) / (R_mastered - R_zero)`.
2. Untouched `1t` SB3 `PPO` and `PPOAdaptTeacher` cleanly learn stationary `A1`, `B`, `C` <= 15k.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
from pathlib import Path
import sys
import time
from typing import Tuple

import numpy as np

_STAGE6_PY = Path(__file__).resolve().parent
if str(_STAGE6_PY) not in sys.path:
    sys.path.insert(0, str(_STAGE6_PY))

from hybrid_env_v6 import make_hybrid_env_v6
from ppo_adapt_teacher import PPOAdaptTeacher

EVAL_SEEDS = tuple(range(101, 113))


class _IdentityNorm:
    """Preserves raw angular wrap geometry on `[-pi, pi]` (no Welford distortion)."""
    def __init__(self, dim: int):
        self.dim = dim
    def reset(self): pass
    def update(self, x): pass
    def normalize(self, x): return np.asarray(x, dtype=np.float32)
    def snapshot(self): return np.zeros(self.dim, dtype=np.float32), np.ones(self.dim, dtype=np.float32)


def make_track2_ppo_teacher(obs_dim: int, act_dim: int, low, high, seed: int) -> PPOAdaptTeacher:
    ag = PPOAdaptTeacher(obs_dim, act_dim, low, high, seed=seed, lr=1e-3, n_epochs=10, init_log_std=0.0)
    ag.norm = _IdentityNorm(obs_dim)
    return ag


def eval_linear(w: np.ndarray, b: float, regime_idx: int = 0) -> float:
    rets = []
    for sd in EVAL_SEEDS:
        env, _ = make_hybrid_env_v6(seed=sd, continual=False, regime_idx=regime_idx)
        obs, _ = env.reset(seed=sd)
        er = 0.0
        for _ in range(200):
            u = float(np.clip(np.dot(w, obs) + b, -2.0, 2.0))
            obs, r, te, tr, _ = env.step([u])
            er += r
            if te or tr:
                break
        rets.append(er)
        env.close()
    return float(np.mean(rets))


def optimize_linear_affine(n_evals: int = 250, seed: int = 0) -> Tuple[float, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_w = np.zeros((2,), dtype=np.float64)
    best_b = 0.0
    best_r = eval_linear(best_w, best_b)
    for k in range(1, n_evals):
        sig = 3.0 if k < 120 else (0.9 if k < 190 else 0.35)
        if k < 120:
            w = rng.normal(0.0, sig, size=(2,))
            b = float(rng.normal(0.0, 1.5))
        else:
            w = best_w + rng.normal(0.0, sig, size=(2,))
            b = best_b + float(rng.normal(0.0, 0.4 * sig))
        r = eval_linear(w, b)
        if r > best_r:
            best_r, best_w, best_b = r, w.copy(), b
    return best_r, best_w, best_b


_TORCH_CONFIGURED = False


def eval_regime_ppo(regime_idx: int, steps: int = 15_000, seed: int = 0) -> Tuple[float, float]:
    global _TORCH_CONFIGURED
    import torch
    from stable_baselines3 import PPO

    if not _TORCH_CONFIGURED:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        _TORCH_CONFIGURED = True

    ev_s, _ = make_hybrid_env_v6(seed=seed, continual=False, regime_idx=regime_idx)
    m = PPO(
        "MlpPolicy", ev_s, n_steps=256, batch_size=64, n_epochs=10,
        learning_rate=1e-3, policy_kwargs={"net_arch": [64, 64]},
        device="cpu", seed=seed, verbose=0,
    )
    m.learn(total_timesteps=steps, progress_bar=False)
    ev_s.close()

    rs_sb3 = []
    for sd in EVAL_SEEDS:
        e, _ = make_hybrid_env_v6(seed=sd, continual=False, regime_idx=regime_idx)
        o, _ = e.reset(seed=sd); er = 0.0
        for _ in range(200):
            a, _ = m.predict(o, deterministic=True)
            o, r, te, tr, _ = e.step(a); er += r
            if te or tr: break
        rs_sb3.append(er); e.close()

    ev_n, _ = make_hybrid_env_v6(seed=seed, continual=False, regime_idx=regime_idx)
    ag = make_track2_ppo_teacher(2, 1, ev_n.action_space.low, ev_n.action_space.high, seed=seed)
    o, _ = ev_n.reset(seed=seed)
    for _ in range(steps):
        a = ag.act(o)
        no, r, te, tr, _ = ev_n.step(a)
        ag.observe(o, a, r, no, te, episode_ended=(te or tr))
        o = ev_n.reset()[0] if (te or tr) else no
    ev_n.close()

    rs_np = []
    for sd in EVAL_SEEDS:
        e, _ = make_hybrid_env_v6(seed=sd, continual=False, regime_idx=regime_idx)
        o, _ = e.reset(seed=sd); er = 0.0
        for _ in range(200):
            a = ag.act(o, deterministic=True)
            o, r, te, tr, _ = e.step(a); er += r
            if te or tr: break
        rs_np.append(er); e.close()

    return float(np.mean(rs_sb3)), float(np.mean(rs_np))


def main() -> int:
    t0 = time.perf_counter()
    r_zero = eval_linear(np.zeros(2), 0.0, regime_idx=0)
    r_lin, w_lin, b_lin = optimize_linear_affine(n_evals=250, seed=0)
    sb3_a, np_a = eval_regime_ppo(0, 15_000, 0)
    sb3_b, np_b = eval_regime_ppo(1, 15_000, 0)
    sb3_c, np_c = eval_regime_ppo(2, 15_000, 0)

    r_master = max(sb3_a, np_a)
    raw_ratio = r_lin / max(r_master, 1e-6)
    norm_ratio = (r_lin - r_zero) / max(r_master - r_zero, 1e-6)

    out = {
        "env_id": "UnderactuatedPend-v6",
        "obs_coords": "[theta, theta_dot]",
        "r_zero": round(r_zero, 2),
        "r_linear_best": round(r_lin, 2),
        "w_linear_best": [round(float(x), 4) for x in w_lin],
        "b_linear_best": round(float(b_lin), 4),
        "sb3_15k_A1": round(sb3_a, 2),
        "np_15k_A1": round(np_a, 2),
        "sb3_15k_B": round(sb3_b, 2),
        "np_15k_B": round(np_b, 2),
        "sb3_15k_C": round(sb3_c, 2),
        "np_15k_C": round(np_c, 2),
        "raw_lqr_ratio": round(raw_ratio, 4),
        "norm_lqr_ratio": round(norm_ratio, 4),
        "lqr_impossible_pass": bool(raw_ratio < 0.45 and norm_ratio < 0.45),
        "ppo_learnable_pass": bool(sb3_a > 200.0 and np_a > 200.0 and sb3_b > 180.0 and np_b > 180.0 and sb3_c > 120.0 and np_c > 120.0),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_path = _STAGE6_PY.parent.parent / "telemetry" / "stage6_2_track2_bounds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("TRACK2_BOUNDS:" + json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Single-threaded isolated child-process worker for Milestone 6.1 (`100k` steps, `1t`).

Supports:
- `APTO-v6`
- `APTO-v6-NoCruise` (keeps v5 internal WM_CRUISE active; disables Rust bytecode FULL_CRUISE)
- `APTO-v6-NoArchive` (identical to APTO-v6, except `archive_save()` disabled)
- `PPO` (untouched SB3 PPO `n_steps=256, n_epochs=6`)
- `PPO-Archive` (exact `v5e` parity: imported `_PPOArchiveCallback`)
- `SAC` (optional via `--include-sac`)

Logs `50` × `2,000`-step Figure 1 bins anchored linearly at exit to the exact Win32 Job Object
`OS CPU-s` (never self-reported internal timers alone!).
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
_BENCH_ROOT = _STAGE6_PY.parent.parent / "apto-bench"
for p in (str(_STAGE6_PY), str(_BENCH_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from stable_baselines3 import PPO, SAC

from apto_bench.continual_worker_v5 import _PPOArchiveCallback, _SB3InstrumentedTracker
from apto_agent_v6 import APTOAgentV6
from continual_envs_v6 import make_continual_env_v6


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


def _finalize_sb3_bins(
    tracker: _SB3InstrumentedTracker,
    bin_size: int,
    total_steps: int,
    raw_bin_cpu: List[float],
    raw_bin_falls: List[int],
    raw_bin_ret_sum: List[float],
    raw_bin_ret_cnt: List[int],
) -> List[Dict]:
    n_bins = total_steps // bin_size
    bins = []
    cum_f = 0.0
    for b in range(n_bins):
        bf = float(tracker.bin_flops.get(b, 0.0))
        cum_f += bf
        rr = raw_bin_ret_sum[b] / raw_bin_ret_cnt[b] if raw_bin_ret_cnt[b] > 0 else 0.0
        bins.append(
            {
                "bin_idx": b,
                "step_end": (b + 1) * bin_size,
                "cum_cpu_s_raw": round(float(raw_bin_cpu[b]), 6),
                "cum_flops": round(cum_f, 1),
                "rolling_ret": round(float(rr), 2),
                "falls_in_bin": int(raw_bin_falls[b]),
                "mode_frac_adapt": 1.0,
                "mode_frac_shadow": 0.0,
                "mode_frac_cruise": 0.0,
                "jax_steps": 0,
                "rust_cruise_steps": 0,
                "zero_wake_recalls": 0,
            }
        )
    return bins


class _SB3Fig1Mixin:
    """Adds per-2000-step CPU/fall/return bin recording around an existing v5 SB3 callback."""

    def __init__(self, base_cb, bin_size: int, total_steps: int):
        self.base_cb = base_cb
        self.bin_size = int(bin_size)
        self.total_steps = int(total_steps)
        n_bins = total_steps // bin_size
        self._cpu_t0 = time.process_time()
        self.bin_cpu = [0.0] * n_bins
        self.bin_falls = [0] * n_bins
        self.bin_ret_sum = [0.0] * n_bins
        self.bin_ret_cnt = [0] * n_bins
        self._ep_ret = 0.0
        self._ep_len = 0

    def record_step(self, t: int, rew: float, done: bool, truncated: bool) -> None:
        b = min((t - 1) // self.bin_size, len(self.bin_cpu) - 1)
        self._ep_ret += rew
        self._ep_len += 1
        if done and not truncated:
            self.bin_falls[b] += 1
        if done:
            self.bin_ret_sum[b] += self._ep_ret
            self.bin_ret_cnt[b] += 1
            self._ep_ret = 0.0
            self._ep_len = 0
        if t % self.bin_size == 0 or t == self.total_steps:
            self.bin_cpu[b] = time.process_time() - self._cpu_t0


def _make_fig1_sb3_callback(cls, fig1: _SB3Fig1Mixin, *args, **kwargs):
    class _Wrapped(cls):  # type: ignore[valid-type,misc]
        def _on_step(self) -> bool:
            ok = super()._on_step()
            t = int(self.num_timesteps)
            r = float(self.locals["rewards"][0])
            d = bool(self.locals["dones"][0])
            infos = self.locals.get("infos", [{}])
            trunc = bool(infos[0].get("TimeLimit.truncated", False)) if infos else False
            fig1.record_step(t, r, d, trunc)
            return ok

    return _Wrapped(*args, **kwargs)


def run_sb3(agent_name: str, env_id: str, seed: int, single_thread: bool) -> Dict:
    import torch

    if single_thread:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    torch_threads = [int(torch.get_num_threads()), int(torch.get_num_interop_threads())]

    env, spec = make_continual_env_v6(env_id, seed=seed)
    total_steps = spec.total_steps
    bin_size = spec.bin_size
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    fig1 = _SB3Fig1Mixin(None, bin_size=bin_size, total_steps=total_steps)

    if agent_name == "PPO":
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=256,
            batch_size=64,
            n_epochs=6,
            learning_rate=3e-4,
            policy_kwargs={"net_arch": [64, 64]},
            device="cpu",
            seed=seed,
            verbose=0,
        )
        cb = _make_fig1_sb3_callback(_SB3InstrumentedTracker, fig1, "PPO", obs_dim, act_dim, bin_size, total_steps)
    elif agent_name == "PPO-Archive":
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=256,
            batch_size=64,
            n_epochs=6,
            learning_rate=3e-4,
            policy_kwargs={"net_arch": [64, 64]},
            device="cpu",
            seed=seed,
            verbose=0,
        )
        cb = _make_fig1_sb3_callback(_PPOArchiveCallback, fig1, obs_dim, act_dim, bin_size, total_steps, seed=seed)
    elif agent_name == "SAC":
        model = SAC(
            "MlpPolicy",
            env,
            learning_starts=100,
            batch_size=64,
            tau=0.02,
            learning_rate=3e-4,
            policy_kwargs={"net_arch": [64, 64]},
            device="cpu",
            seed=seed,
            verbose=0,
        )
        cb = _make_fig1_sb3_callback(_SB3InstrumentedTracker, fig1, "SAC", obs_dim, act_dim, bin_size, total_steps)
    else:
        raise ValueError(f"Unknown SB3 agent: {agent_name}")

    t0_w = time.perf_counter()
    model.learn(total_timesteps=total_steps, callback=cb, progress_bar=False)
    wall_s = time.perf_counter() - t0_w
    env.close()

    cum_rew = float(sum(r for _, r in cb.ep_rewards))
    total_falls = int(sum(fig1.bin_falls))
    p50, p99 = _percentiles_ms(cb.step_ms)
    bins = _finalize_sb3_bins(cb, bin_size, total_steps, fig1.bin_cpu, fig1.bin_falls, fig1.bin_ret_sum, fig1.bin_ret_cnt)

    out = {
        "agent": agent_name,
        "env_id": env_id,
        "seed": int(seed),
        "total_steps": int(total_steps),
        "cum_reward": round(cum_rew, 2),
        "total_falls": total_falls,
        "worker_wall_seconds": round(wall_s, 4),
        "steady_state_tf": round(float(cb.steady_state_tf()), 3),
        "torch_threads": torch_threads,
        "active_flops_per_step": round(float(cb.total_flops) / float(total_steps), 1),
        "p50_ms": round(p50, 4),
        "p99_ms": round(p99, 4),
        "adapt_steps": int(total_steps),
        "shadow_steps": 0,
        "cruise_steps": 0,
        "cruise_fraction": 0.0,
        "jax_steps": 0,
        "jax_wakeups": 0,
        "distill_attempts": 0,
        "distill_passes": 0,
        "shadow_passes": 0,
        "shadow_fails": 0,
        "watchdog_demotions": 0,
        "melts_total": int(getattr(cb, "melt_count", 0)),
        "cancelled_transients": 0,
        "recalls_total": int(getattr(cb, "recall_hits", 0)),
        "zero_wake_recalls": 0,
        "archive_len": int(len(getattr(cb, "archive", []))),
        "melt_events": getattr(cb, "melt_events", []),
        "distill_events": [],
        "bins": bins,
    }
    out.update(_regime_metrics(cb.ep_rewards, spec.boundaries))
    return out


def run_apto_v6(agent_name: str, env_id: str, seed: int) -> Dict:
    env, spec = make_continual_env_v6(env_id, seed=seed)
    total_steps = spec.total_steps
    bin_size = spec.bin_size
    n_bins = total_steps // bin_size
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])

    if agent_name == "APTO-v6":
        agent = APTOAgentV6(
            obs_dim, act_dim, env.action_space.low, env.action_space.high,
            max_episode_steps=spec.max_episode_steps, seed=seed,
            enable_cruise_bytecode=True, enable_archive=True, enable_v5_internal_cruise=True,
        )
    elif agent_name == "APTO-v6-NoCruise":
        # Conservative ablation: keeps v5 internal WM_CRUISE active, disables Rust bytecode FULL_CRUISE
        agent = APTOAgentV6(
            obs_dim, act_dim, env.action_space.low, env.action_space.high,
            max_episode_steps=spec.max_episode_steps, seed=seed,
            enable_cruise_bytecode=False, enable_archive=True, enable_v5_internal_cruise=True,
        )
    elif agent_name == "APTO-v6-NoArchive":
        agent = APTOAgentV6(
            obs_dim, act_dim, env.action_space.low, env.action_space.high,
            max_episode_steps=spec.max_episode_steps, seed=seed,
            enable_cruise_bytecode=True, enable_archive=False, enable_v5_internal_cruise=True,
        )
    else:
        raise ValueError(f"Unknown APTO agent: {agent_name}")

    obs, _info = env.reset(seed=seed)
    ep_rewards: List[Tuple[int, float]] = []
    cur_ep_rew = 0.0
    total_falls = 0
    total_flops = 0.0
    step_ms: List[float] = []

    bins: List[Dict] = []
    b_adapt = b_shadow = b_cruise = b_jax = b_rcruise = b_zwr = b_falls = 0
    b_flops = 0.0
    b_ep_rets: List[float] = []

    cpu_t0 = time.process_time()
    t0_w = time.perf_counter()
    ss_w0: Optional[float] = None
    ss_c0: Optional[float] = None

    for t in range(1, total_steps + 1):
        sw0 = time.perf_counter()
        if t == 10:
            ss_w0 = sw0
            ss_c0 = time.process_time()

        act = agent.select_action(obs)
        next_obs, rew, term, trunc, _info = env.step(act)
        mode_used = agent.last_mode
        agent.observe(obs, act, rew, next_obs, term, trunc)
        dt_ms = (time.perf_counter() - sw0) * 1000.0
        step_ms.append(dt_ms)

        cur_ep_rew += float(rew)
        sf = float(agent.last_step_flops)
        total_flops += sf
        b_flops += sf

        if mode_used == "ADAPT":
            b_adapt += 1
            b_jax += 1
        elif mode_used == "SHADOW_VERIFY":
            b_shadow += 1
        else:
            b_cruise += 1
            b_rcruise += 1
        if agent.last_zero_wake_flag:
            b_zwr += 1

        is_fall = bool(term and not trunc)
        if is_fall:
            total_falls += 1
            b_falls += 1

        if term or trunc:
            ep_rewards.append((t, cur_ep_rew))
            b_ep_rets.append(cur_ep_rew)
            cur_ep_rew = 0.0
            obs, _info = env.reset()
        else:
            obs = next_obs

        if t % bin_size == 0 or t == total_steps:
            b_idx = (t - 1) // bin_size
            cnt = max(b_adapt + b_shadow + b_cruise, 1)
            bins.append(
                {
                    "bin_idx": b_idx,
                    "step_end": t,
                    "cum_cpu_s_raw": round(float(time.process_time() - cpu_t0), 6),
                    "cum_flops": round(total_flops, 1),
                    "rolling_ret": round(float(np.mean(b_ep_rets)) if b_ep_rets else float(cur_ep_rew), 2),
                    "falls_in_bin": b_falls,
                    "mode_frac_adapt": round(b_adapt / cnt, 4),
                    "mode_frac_shadow": round(b_shadow / cnt, 4),
                    "mode_frac_cruise": round(b_cruise / cnt, 4),
                    "jax_steps": b_jax,
                    "rust_cruise_steps": b_rcruise,
                    "zero_wake_recalls": b_zwr,
                }
            )
            b_adapt = b_shadow = b_cruise = b_jax = b_rcruise = b_zwr = b_falls = 0
            b_flops = 0.0
            b_ep_rets.clear()

    wall_s = time.perf_counter() - t0_w
    ss_tf = (
        max(time.process_time() - ss_c0, 0.0) / max(time.perf_counter() - ss_w0, 1e-6)
        if (ss_w0 is not None and ss_c0 is not None)
        else 1.0
    )
    arch_len = int(agent.rt.archive_len())
    agent.close()
    env.close()

    cum_rew = float(sum(r for _, r in ep_rewards)) + cur_ep_rew
    p50, p99 = _percentiles_ms(step_ms)

    out = {
        "agent": agent_name,
        "env_id": env_id,
        "seed": int(seed),
        "total_steps": int(total_steps),
        "cum_reward": round(cum_rew, 2),
        "total_falls": int(total_falls),
        "worker_wall_seconds": round(wall_s, 4),
        "steady_state_tf": round(float(ss_tf), 3),
        "torch_threads": None,
        "active_flops_per_step": round(total_flops / float(total_steps), 1),
        "p50_ms": round(p50, 4),
        "p99_ms": round(p99, 4),
        "adapt_steps": int(agent.adapt_steps),
        "shadow_steps": int(agent.shadow_steps),
        "cruise_steps": int(agent.cruise_steps),
        "cruise_fraction": round(agent.cruise_steps / float(total_steps), 4),
        "jax_steps": int(agent.jax_steps),
        "jax_wakeups": int(agent.jax_wakeups),
        "distill_attempts": int(agent.distill_attempts),
        "distill_passes": int(agent.distill_passes),
        "shadow_passes": int(agent.shadow_passes),
        "shadow_fails": int(agent.shadow_fails),
        "watchdog_demotions": int(agent.watchdog_demotions),
        "melts_total": int(agent.melts_total),
        "adapt_ignored_spikes": int(agent.adapt_ignored_spikes),
        "cancelled_transients": int(agent.cancelled_transients),
        "recalls_total": int(agent.recalls_total),
        "zero_wake_recalls": int(agent.zero_wake_recalls),
        "archive_len": arch_len,
        "melt_events": agent.melt_events,
        "distill_events": agent.distill_events,
        "bins": bins,
    }
    out.update(_regime_metrics(ep_rewards, spec.boundaries))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--env", default="InvertedPendulum-v5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single-thread", action="store_true")
    args = ap.parse_args()

    if args.agent in ("PPO", "PPO-Archive", "SAC"):
        payload = run_sb3(args.agent, args.env, args.seed, args.single_thread)
    else:
        payload = run_apto_v6(args.agent, args.env, args.seed)
    print("STAGE6_1_JSON:" + json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

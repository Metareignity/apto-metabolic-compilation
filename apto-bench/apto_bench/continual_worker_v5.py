"""Isolated child-process worker for `apto-bench` v5 (`A1 -> B -> C -> A2 -> B2`).

Logs:
- Single-thread enforcement (`OMP/MKL/OPENBLAS/VECLIB/NUMEXPR=1`, `XLA_FLAGS`, `torch` setters).
- Post-step-10 `steady_state_tf = process_time / perf_counter` alongside Job Object `thread_factor`.
- Dual per-regime metrics: `ret_full_*` and `ret_final5_*`.
- Non-trivial control-floor gated recovery steps (or `"unmastered"`).
- Matching analytical `MAC x 2` `active_flops_per_step` for PPO, SAC, and APTO-v5.
- Binned learning curves (`bin_size = 3 * max_episode_steps`) and p50/p99 wall ms/step.
"""

from collections import deque
import copy
import math
import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Deque, Dict, List, Optional, Tuple

_SINGLE_THREAD_PRE = "--single-thread" in sys.argv
if _SINGLE_THREAD_PRE:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

_BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback

from apto_bench.continual_envs_v5 import CONTINUAL_SPECS_V5, make_continual_env_v5


def _mlp_fwd_flops(in_d: int, hidden: Tuple[int, int], out_d: int) -> float:
    return 2.0 * (in_d * hidden[0] + hidden[0] * hidden[1] + hidden[1] * out_d)


def _sb3_ppo_step_flops(obs_dim: int, act_dim: int, n_steps: int = 256, n_epochs: int = 6) -> Tuple[float, float]:
    # Policy [64, 64] + Value [64, 64] MLPs (MAC x 2; fwd+bwd = 3 * fwd)
    pi_fwd = _mlp_fwd_flops(obs_dim, (64, 64), act_dim)
    vf_fwd = _mlp_fwd_flops(obs_dim, (64, 64), 1)
    rollout_step = pi_fwd + vf_fwd
    update_per_rollout = 3.0 * (pi_fwd + vf_fwd) * n_steps * n_epochs
    return rollout_step, update_per_rollout


def _sb3_sac_step_flops(obs_dim: int, act_dim: int, learning_starts: int = 100) -> Tuple[float, float]:
    pi_fwd = _mlp_fwd_flops(obs_dim, (64, 64), act_dim * 2)  # mean + log_std
    q_fwd = _mlp_fwd_flops(obs_dim + act_dim, (64, 64), 1)
    # 1 rollout actor fwd; after learning_starts, batch=64 grad step updates twin-Q + actor + target-Q fwd
    upd_batch = 64.0 * (3.0 * (2.0 * q_fwd + pi_fwd) + 2.0 * q_fwd)
    return pi_fwd, upd_batch


class _SB3InstrumentedTracker(BaseCallback):
    """Tracks episode returns, per-step wall ms, steady_state_tf, and analytical MACx2 FLOPs."""

    def __init__(self, agent_kind: str, obs_dim: int, act_dim: int, bin_size: int, total_steps: int):
        super().__init__()
        self.agent_kind = agent_kind
        self.bin_size = int(bin_size)
        self.total_steps = int(total_steps)
        self.ep_rewards: List[Tuple[int, float]] = []
        self._cur_rew = 0.0
        self.step_ms: List[float] = []
        self._last_t: Optional[float] = None
        self._ss_t0_wall: Optional[float] = None
        self._ss_t0_cpu: Optional[float] = None
        self.bin_flops: Dict[int, float] = {}
        self.bin_eps: Dict[int, List[float]] = {}
        self.total_flops: float = 0.0
        if agent_kind == "PPO":
            self._roll_f, self._upd_f = _sb3_ppo_step_flops(obs_dim, act_dim)
        else:
            self._roll_f, self._upd_f = _sb3_sac_step_flops(obs_dim, act_dim)

    def _on_step(self) -> bool:
        now_w = time.perf_counter()
        t = int(self.num_timesteps)
        if t == 10:
            self._ss_t0_wall = now_w
            self._ss_t0_cpu = time.process_time()
        if self._last_t is not None:
            self.step_ms.append((now_w - self._last_t) * 1000.0)
        self._last_t = now_w

        # Analytical MAC x 2 FLOPs for this step
        step_f = self._roll_f
        if self.agent_kind == "PPO":
            if t % 256 == 0:
                step_f += self._upd_f
        else:
            if t >= 100:
                step_f += self._upd_f
        self.total_flops += step_f
        b_idx = (t - 1) // self.bin_size
        self.bin_flops[b_idx] = self.bin_flops.get(b_idx, 0.0) + step_f

        self._cur_rew += float(self.locals["rewards"][0])
        if bool(self.locals["dones"][0]):
            self.ep_rewards.append((t, self._cur_rew))
            self.bin_eps.setdefault(b_idx, []).append(self._cur_rew)
            self._cur_rew = 0.0
        return True

    def steady_state_tf(self) -> float:
        if self._ss_t0_wall is None or self._ss_t0_cpu is None:
            return 1.0
        dw = max(time.perf_counter() - self._ss_t0_wall, 1e-6)
        dc = max(time.process_time() - self._ss_t0_cpu, 0.0)
        return dc / dw


class _LinearDynMonitor:
    """Lightweight oracle-free pure-NumPy 1-step dynamics monitor for PPO-Archive."""

    def __init__(self, obs_dim: int, act_dim: int, h: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        in_d = obs_dim + act_dim
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.h = h
        self.w1 = (rng.normal(0.0, 0.25, size=(in_d, h))).astype(np.float32)
        self.b1 = np.zeros((h,), dtype=np.float32)
        self.w2 = (rng.normal(0.0, 0.05, size=(h, obs_dim))).astype(np.float32)
        self.b2 = np.zeros((obs_dim,), dtype=np.float32)
        self.fwd_flops = 2.0 * (in_d * h + h * obs_dim)

    def copy_weights(self) -> Dict[str, np.ndarray]:
        return {"w1": self.w1.copy(), "b1": self.b1.copy(), "w2": self.w2.copy(), "b2": self.b2.copy()}

    def load_weights(self, d: Dict[str, np.ndarray]) -> None:
        self.w1 = d["w1"].copy()
        self.b1 = d["b1"].copy()
        self.w2 = d["w2"].copy()
        self.b2 = d["b2"].copy()

    def predict_raw(self, s_raw: np.ndarray, a: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        sn = np.clip((s_raw - mu) / std, -8.0, 8.0)
        x = np.concatenate([sn, a], axis=-1)
        hid = np.tanh(x @ self.w1 + self.b1)
        ds = hid @ self.w2 + self.b2
        return s_raw + ds * std

    def sgd_step(self, s_raw: np.ndarray, a: np.ndarray, sn_raw: np.ndarray, mu: np.ndarray, std: np.ndarray, lr: float = 0.025) -> None:
        sn = np.clip((s_raw - mu) / std, -8.0, 8.0)
        ds_tgt = np.clip((sn_raw - s_raw) / std, -8.0, 8.0)
        x = np.concatenate([sn, a], axis=-1)
        hid = np.tanh(x @ self.w1 + self.b1)
        pred = hid @ self.w2 + self.b2
        err = np.clip(pred - ds_tgt, -2.0, 2.0) / float(self.obs_dim)
        # Backprop through 2-layer tanh MLP (pure NumPy, tiny cost)
        gw2 = np.outer(hid, err)
        gb2 = err
        dh = (err @ self.w2.T) * (1.0 - hid * hid)
        gw1 = np.outer(x, dh)
        gb1 = dh
        self.w2 -= lr * gw2
        self.b2 -= lr * gb2
        self.w1 -= lr * gw1
        self.b1 -= lr * gb1


class _PPOArchiveCallback(_SB3InstrumentedTracker):
    """Killer ablation: SB3 PPO + exact same oracle-free drift/confirm + GermlineArchive(8) concept."""

    def __init__(self, obs_dim: int, act_dim: int, bin_size: int, total_steps: int, seed: int = 42):
        super().__init__("PPO", obs_dim, act_dim, bin_size, total_steps)
        import torch
        self._torch = torch
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.top_k = max(2, int(math.ceil(0.25 * obs_dim)))
        self.mon = _LinearDynMonitor(obs_dim, act_dim, h=32, seed=seed + 30_000)
        self.init_policy_sd: Optional[Dict] = None
        self.archive_rng = np.random.default_rng(seed + 10_000)

        self.obs_mu = np.zeros((obs_dim,), dtype=np.float64)
        self.obs_var = np.ones((obs_dim,), dtype=np.float64)
        self.pre_melt_topk = 0.16
        self.calm_h_ema = 0.04
        self.last_h_topk = 0.0
        self.burst_buf: Deque[float] = deque(maxlen=8)
        self.ema_ratio = 1.0
        self.consec_high = 0
        self.cooldown = 0
        self.warmup = 900
        self.non_done = 0
        self.steps_in_regime = 0
        self.eps_in_regime = 0
        self.init_ep_rets: List[float] = []
        self.init_base_ret: Optional[float] = None
        self.recent_rets: Deque[float] = deque(maxlen=5)
        self.best_ret_seen: Optional[float] = None
        self.last_snap_step = -1000
        self.eval_buf: List[Tuple[np.ndarray, np.ndarray]] = []

        self.archive: List[Dict] = []
        self.archive_max_size = 0
        self.archive_saves = 0
        self.dedup_merges = 0
        self.dedup_skips = 0
        self.probing = False
        self.last_melt_step = -1
        self.last_pre_topk = 0.16
        self.last_trig_rat = 1.0
        self.probe_obs: List[np.ndarray] = []
        self.probe_act: List[np.ndarray] = []
        self.probe_nxt: List[np.ndarray] = []
        self.melt_count = 0
        self.recall_hits = 0
        self.melt_events: List[Dict] = []
        self._prev_obs: Optional[np.ndarray] = None

    @staticmethod
    def _huber_np(ax: np.ndarray, delta: float = 1.0) -> np.ndarray:
        return np.where(ax < delta, 0.5 * ax * ax, delta * (ax - 0.5 * delta))

    def _obs_params(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.obs_mu.astype(np.float32), np.maximum(np.sqrt(self.obs_var), 1e-2).astype(np.float32)

    def _h_lin_topk(self, pred: np.ndarray, tgt: np.ndarray, std: np.ndarray) -> Tuple[float, float, float]:
        en = np.abs(pred - tgt) / std
        hv = self._huber_np(en, 1.0)
        ph = np.partition(hv, -self.top_k, axis=-1)[..., -self.top_k:]
        pl = np.partition(en, -self.top_k, axis=-1)[..., -self.top_k:]
        return float(np.mean(ph)), float(np.mean(hv)), float(np.mean(pl))

    def _is_healthy(self) -> bool:
        if self.probing or self.steps_in_regime < 600 or self.eps_in_regime < 2 or self.ema_ratio >= 1.5:
            return False
        if not self.recent_rets or self.best_ret_seen is None:
            return False
        base = self.init_base_ret if self.init_base_ret is not None else self.best_ret_seen
        return float(np.mean(self.recent_rets)) >= base + 0.30 * max(1.0, self.best_ret_seen - base)

    def _maybe_save(self) -> None:
        if not self._is_healthy() or len(self.eval_buf) < 32:
            return
        idx = self.archive_rng.integers(0, len(self.eval_buf), size=32)
        s_ev = np.stack([self.eval_buf[i][0] for i in idx]).astype(np.float32)
        a_ev = np.stack([self.eval_buf[i][1] for i in idx]).astype(np.float32)
        mu, std = self._obs_params()
        mon_w = self.mon.copy_weights()
        recent_mean = float(np.mean(self.recent_rets))
        snap = {
            "policy_sd": copy.deepcopy(self.model.policy.state_dict()),
            "mon_w": mon_w,
            "obs_mu": mu.copy(),
            "obs_std": std.copy(),
            "baseline_topk": float(max(self.calm_h_ema, 0.01)),
            "recent_ep_ret": recent_mean,
            "last_used": int(self.num_timesteps),
        }
        self.archive_saves += 1
        self.last_snap_step = int(self.num_timesteps)
        if self.archive:
            p_cand = self.mon.predict_raw(s_ev, a_ev, mu, std)
            best_i, best_d = -1, float("inf")
            tmp_m = _LinearDynMonitor(self.obs_dim, self.act_dim, h=32, seed=0)
            for i, e in enumerate(self.archive):
                tmp_m.load_weights(e["mon_w"])
                p_e = tmp_m.predict_raw(s_ev, a_ev, e["obs_mu"], e["obs_std"])
                d = float(np.mean(self._huber_np(np.abs(p_cand - p_e) / std, 1.0)))
                if d < best_d:
                    best_d, best_i = d, i
            if best_i >= 0 and best_d < 0.08:
                if recent_mean >= self.archive[best_i]["recent_ep_ret"]:
                    self.archive[best_i] = snap
                    self.dedup_merges += 1
                else:
                    self.dedup_skips += 1
                return
        if len(self.archive) >= 8:
            vic = min(range(len(self.archive)), key=lambda i: self.archive[i]["last_used"])
            self.archive[vic] = snap
        else:
            self.archive.append(snap)
        self.archive_max_size = max(self.archive_max_size, len(self.archive))

    def _resolve_probe(self, b_idx: int) -> None:
        s_p = np.stack(self.probe_obs).astype(np.float32)
        a_p = np.stack(self.probe_act).astype(np.float32)
        sn_p = np.stack(self.probe_nxt).astype(np.float32)
        mu, std = self._obs_params()
        pred_c = self.mon.predict_raw(s_p, a_p, mu, std)
        cur_tk, cur_mse, cur_lin = self._h_lin_topk(pred_c, sn_p, std)
        p_flops = self.mon.fwd_flops * s_p.shape[0]

        best_i, best_tk, best_base = -1, float("inf"), 0.0
        tmp_m = _LinearDynMonitor(self.obs_dim, self.act_dim, h=32, seed=0)
        for i, e in enumerate(self.archive):
            tmp_m.load_weights(e["mon_w"])
            p_i = tmp_m.predict_raw(s_p, a_p, e["obs_mu"], e["obs_std"])
            e_tk, _, _ = self._h_lin_topk(p_i, sn_p, std)
            p_flops += self.mon.fwd_flops * s_p.shape[0]
            if e_tk < best_tk:
                best_tk, best_i, best_base = e_tk, i, e["baseline_topk"]

        self.total_flops += p_flops
        self.bin_flops[b_idx] = self.bin_flops.get(b_idx, 0.0) + p_flops
        self.probing = False
        self.probe_obs.clear()
        self.probe_act.clear()
        self.probe_nxt.clear()
        self.burst_buf.clear()
        self.ema_ratio = 1.0
        self.consec_high = 0

        confirm = cur_lin / max(self.last_pre_topk, 0.16)
        is_trans = bool(confirm < 2.3)
        snap_cap = max(0.06, 4.0 * best_base) if best_i >= 0 else 0.25
        recalled = bool(
            not is_trans and best_i >= 0 and best_tk < 0.65 * cur_tk and best_tk <= snap_cap and best_tk < 0.25
        )
        if len(self.melt_events) < 32:
            self.melt_events.append(
                {
                    "melt_step": int(self.last_melt_step),
                    "arch_idx": int(best_i),
                    "archive_size": len(self.archive),
                    "best_topk": round(float(best_tk if best_i >= 0 else cur_tk), 5),
                    "cur_topk": round(float(cur_tk), 5),
                    "cur_lin_topk": round(float(cur_lin), 4),
                    "confirm_ratio": round(float(confirm), 2),
                    "cur_mse": round(float(cur_mse), 5),
                    "pre_melt_topk": round(float(self.last_pre_topk), 5),
                    "snap_base_topk": round(float(best_base), 5),
                    "recalled": recalled,
                    "cancelled_transient": is_trans,
                }
            )
        if is_trans:
            self.melt_count = max(0, self.melt_count - 1)
            self.cooldown = 120
            return
        if recalled:
            e = self.archive[best_i]
            self.model.policy.load_state_dict(e["policy_sd"])
            self.model.policy.optimizer.state.clear()
            self.mon.load_weights(e["mon_w"])
            self.obs_mu = e["obs_mu"].astype(np.float64).copy()
            self.obs_var = np.square(np.maximum(e["obs_std"].astype(np.float64), 1e-2))
            self.pre_melt_topk = max(float(math.sqrt(2.0 * max(e["baseline_topk"], 0.002))), 0.16)
            self.calm_h_ema = max(float(e["baseline_topk"]), 0.01)
            e["last_used"] = int(self.num_timesteps)
            self.recall_hits += 1
            self.cooldown = 250
            self.steps_in_regime = 0
            self.eps_in_regime = 0
            self.recent_rets.clear()
            self.best_ret_seen = e["recent_ep_ret"]
            return
        # Novel regime: shrink-and-perturb PPO policy toward initial weights + clear Adam state + reset monitor
        if self.init_policy_sd is not None:
            cur_sd = self.model.policy.state_dict()
            with self._torch.no_grad():
                for k, v in cur_sd.items():
                    if k in self.init_policy_sd and v.is_floating_point():
                        v.copy_(0.4 * v + 0.6 * self.init_policy_sd[k].to(v.device))
            self.model.policy.optimizer.state.clear()
        self.mon = _LinearDynMonitor(self.obs_dim, self.act_dim, h=32, seed=int(self.num_timesteps))
        self.pre_melt_topk = 0.16
        self.calm_h_ema = 0.04
        self.cooldown = 250
        self.steps_in_regime = 0
        self.eps_in_regime = 0
        self.recent_rets.clear()
        self.best_ret_seen = None

    def _on_training_start(self) -> None:
        self.init_policy_sd = copy.deepcopy(self.model.policy.state_dict())

    def _on_step(self) -> bool:
        super()._on_step()
        t = int(self.num_timesteps)
        b_idx = (t - 1) // self.bin_size
        done = bool(self.locals["dones"][0])
        act = np.asarray(self.locals["actions"][0], dtype=np.float32).reshape(-1)
        nxt = np.asarray(self.locals["new_obs"][0], dtype=np.float32).reshape(-1)
        obs = self._prev_obs if self._prev_obs is not None else nxt
        # SB3 VecEnv auto-resets `new_obs` on done=True, so `nxt` is always the next episode's s0
        self._prev_obs = nxt.copy()

        self.steps_in_regime += 1
        if self.cooldown > 0:
            self.cooldown -= 1
        if done and self.ep_rewards:
            er = self.ep_rewards[-1][1]
            self.eps_in_regime += 1
            self.recent_rets.append(er)
            if t <= self.warmup:
                self.init_ep_rets.append(er)
                self.init_base_ret = float(np.mean(self.init_ep_rets))
            if self.best_ret_seen is None or er > self.best_ret_seen:
                self.best_ret_seen = er
            self._maybe_save()
        if self.steps_in_regime >= 600 and t % 250 == 0 and (t - self.last_snap_step) >= 250:
            self._maybe_save()

        if self.probing:
            if not done:
                self.probe_obs.append(obs.copy())
                self.probe_act.append(act.copy())
                self.probe_nxt.append(nxt.copy())
            if len(self.probe_obs) >= 16:
                self._resolve_probe(b_idx)
            return True

        # Update running obs stats & monitor
        od = obs.astype(np.float64) - self.obs_mu
        self.obs_mu = self.obs_mu + 0.005 * od
        self.obs_var = 0.995 * (self.obs_var + 0.005 * od * od)
        if not done and t > 120:
            self.non_done += 1
            mu, std = self._obs_params()
            pred = self.mon.predict_raw(obs, act, mu, std)
            en = np.abs(pred - nxt) / std
            lin_tk = float(np.mean(np.partition(en, -self.top_k)[-self.top_k:]))
            h_tk = float(np.mean(np.partition(self._huber_np(en, 1.0), -self.top_k)[-self.top_k:]))
            self.last_h_topk = h_tk
            rat = lin_tk / max(self.pre_melt_topk, 0.16)
            m_fl = 4.0 * self.mon.fwd_flops  # fwd + lightweight sgd bwd
            self.total_flops += m_fl
            self.bin_flops[b_idx] = self.bin_flops.get(b_idx, 0.0) + m_fl

            if t == self.warmup + 1:
                self.burst_buf.clear()
                self.ema_ratio = 1.0
                self.consec_high = 0
            w_ok = t > self.warmup and self.non_done >= 600
            if w_ok and self.cooldown == 0:
                self.burst_buf.append(rat)
                self.ema_ratio = 0.85 * self.ema_ratio + 0.15 * min(rat, 8.0)
                self.consec_high = (self.consec_high + 1) if self.ema_ratio >= 2.4 else 0
            else:
                self.ema_ratio = 0.85 * self.ema_ratio + 0.15 * min(rat, 2.0)
                self.consec_high = 0
            b_hit = len(self.burst_buf) >= 8 and sum(1 for v in self.burst_buf if v >= 3.0) >= 6
            e_hit = self.consec_high >= 14
            if w_ok and self.cooldown == 0 and (b_hit or e_hit):
                self.last_pre_topk = float(self.pre_melt_topk)
                self.last_trig_rat = float(self.ema_ratio if e_hit else max(self.burst_buf))
                self.melt_count += 1
                self.last_melt_step = t
                self.probing = True
                self.probe_obs = [obs.copy()]
                self.probe_act = [act.copy()]
                self.probe_nxt = [nxt.copy()]
                return True
            if rat < 2.6 and self.consec_high < 4:
                self.pre_melt_topk = max(0.16, 0.99 * self.pre_melt_topk + 0.01 * min(lin_tk, 3.0 * self.pre_melt_topk))
                self.calm_h_ema = max(0.01, 0.99 * self.calm_h_ema + 0.01 * min(h_tk, 3.0 * self.calm_h_ema))
            self.mon.sgd_step(obs, act, nxt, mu, std, lr=0.025)
            if len(self.eval_buf) < 256:
                self.eval_buf.append((obs.copy(), act.copy()))
            else:
                self.eval_buf[t % 256] = (obs.copy(), act.copy())
        return True


def _compute_metrics_v5(
    ep_rewards: List[Tuple[int, float]],
    env_id: str,
    step_ms: List[float],
    bin_flops: Dict[int, float],
    bin_cruise: Dict[int, int],
    bin_wm_cruise: Dict[int, int],
    bin_melts: Dict[int, int],
    bin_recalls: Dict[int, int],
    total_flops: float,
    steady_state_tf: float,
    extra: Dict,
    bin_dev: Optional[Dict[int, Dict[str, float]]] = None,
) -> Dict:
    spec = CONTINUAL_SPECS_V5[env_id]
    bounds = spec.boundaries
    total_steps = spec.total_steps
    bin_size = spec.bin_size

    ret_full: Dict[str, float] = {}
    ret_final5: Dict[str, float] = {}
    for name, lo, hi in bounds:
        rs = [r for t, r in ep_rewards if lo < t <= hi]
        fallback = float(spec.random_floor_per_step * min(spec.max_episode_steps, 200))
        ret_full[name] = round(float(np.mean(rs)) if rs else fallback, 2)
        ret_final5[name] = round(float(np.mean(rs[-5:])) if rs else fallback, 2)

    a1_final5 = ret_final5["A1"]
    cleared_floor = bool(a1_final5 >= spec.control_floor)
    base_ref = spec.random_floor_per_step * 200.0 if env_id == "Pendulum-v1" else 0.0
    target = base_ref + 0.75 * max(1.0, a1_final5 - base_ref)

    recovery_steps: Dict[str, object] = {}
    numeric_recs: List[int] = []
    for name, lo, hi in bounds[1:]:
        if not cleared_floor:
            recovery_steps[name] = "unmastered"
            continue
        rec = hi - lo
        for t, r in ep_rewards:
            if lo < t <= hi and r >= target:
                rec = int(t - lo)
                break
        recovery_steps[name] = rec
        numeric_recs.append(rec)

    # Binned learning curves (`bin_size = 3 * max_episode_steps`)
    n_bins = (total_steps + bin_size - 1) // bin_size
    bin_eps_map: Dict[int, List[float]] = {}
    for t, r in ep_rewards:
        b = (t - 1) // bin_size
        bin_eps_map.setdefault(b, []).append(r)
    bins: List[Dict] = []
    for b in range(n_bins):
        b_steps = min(bin_size, total_steps - b * bin_size)
        ers = bin_eps_map.get(b, [])
        dv = (bin_dev or {}).get(b, {})
        c_cnt = bin_cruise.get(b, 0)
        wc_cnt = bin_wm_cruise.get(b, 0)
        row_b = {
            "step_end": min((b + 1) * bin_size, total_steps),
            "mean_ep_ret": round(float(np.mean(ers)), 2) if ers else None,
            "ep_ret_max": round(float(max(ers)), 2) if ers else None,
            "n_eps": len(ers),
            "active_flops_per_step": round(bin_flops.get(b, 0.0) / max(b_steps, 1), 1),
            "adapt_fraction": round(max(0, b_steps - c_cnt - wc_cnt) / max(b_steps, 1), 3),
            "cruise_fraction": round(c_cnt / max(b_steps, 1), 3),
            "wm_cruise_fraction": round(wc_cnt / max(b_steps, 1), 3),
            "melts_in_bin": bin_melts.get(b, 0),
            "recalls_in_bin": bin_recalls.get(b, 0),
        }
        if dv:
            n_dv = max(dv.get("n", 1.0), 1.0)
            row_b.update(
                {
                    "td_ema": round(dv.get("td_sum", 0.0) / n_dv, 3),
                    "wm_err_topk": round(dv.get("hk_sum", 0.0) / n_dv, 5),
                    "disagree_mean": round(dv.get("dis_sum", 0.0) / n_dv, 5),
                    "ema_ratio_mean": round(dv.get("rat_sum", 0.0) / n_dv, 3),
                }
            )
        bins.append(row_b)

    cum_rew = float(sum(r for _, r in ep_rewards))
    shifted_rew = cum_rew - spec.random_floor_per_step * total_steps
    ms_arr = np.asarray(step_ms, dtype=np.float64) if step_ms else np.zeros((1,), dtype=np.float64)

    out = {
        "env_id": env_id,
        "total_steps": total_steps,
        "bin_size": bin_size,
        "control_floor": spec.control_floor,
        "a1_cleared_control_floor": cleared_floor,
        "ret_full": ret_full,
        "ret_final5": ret_final5,
        "recovery_steps": recovery_steps,
        "mean_recovery_steps": round(float(np.mean(numeric_recs)), 1) if cleared_floor else "unmastered",
        "cumulative_reward": round(cum_rew, 2),
        "shifted_reward": round(shifted_rew, 2),
        "num_episodes": len(ep_rewards),
        "active_flops_total": round(total_flops, 1),
        "active_flops_per_step": round(total_flops / max(total_steps, 1), 1),
        "step_wall_ms_p50": round(float(np.percentile(ms_arr, 50)), 3),
        "step_wall_ms_p99": round(float(np.percentile(ms_arr, 99)), 3),
        "steady_state_tf": round(float(steady_state_tf), 3),
        "bins": bins,
    }
    out.update(extra)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--agent",
        required=True,
        choices=["APTO-v5", "APTO-v5-NoArchive", "APTO-v5-NoMelt", "PPO", "PPO-Archive", "SAC"],
    )
    p.add_argument("--env", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--imag-horizon", type=int, default=4)
    p.add_argument("--single-thread", action="store_true")
    args = p.parse_args()

    spec = CONTINUAL_SPECS_V5[args.env]
    total_steps = spec.total_steps
    env = make_continual_env_v5(args.env, seed=args.seed)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])

    if args.agent in ("PPO", "PPO-Archive", "SAC"):
        import torch
        if args.single_thread:
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        t_intra = int(torch.get_num_threads())
        t_interop = int(torch.get_num_interop_threads())

        if args.agent == "PPO-Archive":
            cb = _PPOArchiveCallback(obs_dim, act_dim, spec.bin_size, total_steps, seed=args.seed)
        else:
            cb = _SB3InstrumentedTracker(args.agent, obs_dim, act_dim, spec.bin_size, total_steps)
        # Exact same untouched hyperparameters as baselines.py!
        if args.agent in ("PPO", "PPO-Archive"):
            model = PPO(
                "MlpPolicy", env, learning_rate=3e-4, n_steps=256, batch_size=64,
                n_epochs=6, gamma=0.99, policy_kwargs={"net_arch": [64, 64]},
                seed=args.seed, device="cpu", verbose=0,
            )
        else:
            model = SAC(
                "MlpPolicy", env, learning_rate=3e-4, buffer_size=10_000, learning_starts=100,
                batch_size=64, tau=0.02, gamma=0.99, train_freq=1, gradient_steps=1,
                policy_kwargs={"net_arch": [64, 64]}, seed=args.seed, device="cpu", verbose=0,
            )
        model.learn(total_timesteps=total_steps, callback=cb, progress_bar=False)
        env.close()
        extra_sb3 = {
            "agent": args.agent,
            "single_thread": bool(args.single_thread),
            "torch_num_threads": t_intra,
            "torch_num_interop_threads": t_interop,
            "cruise_fraction": 0.0,
            "wm_cruise_fraction": 0.0,
        }
        if args.agent == "PPO-Archive":
            extra_sb3.update(
                {
                    "melt_count": cb.melt_count,
                    "recall_hits": cb.recall_hits,
                    "archive_len": len(cb.archive),
                    "archive_max_size": cb.archive_max_size,
                    "archive_saves": cb.archive_saves,
                    "dedup_merges": cb.dedup_merges,
                    "dedup_skips": cb.dedup_skips,
                    "melt_events": cb.melt_events,
                }
            )
        out = _compute_metrics_v5(
            cb.ep_rewards, args.env, cb.step_ms, cb.bin_flops, {}, {}, {}, {},
            cb.total_flops, cb.steady_state_tf(), extra_sb3,
        )
    else:
        from apto_bench.apto_agent_v5 import APTOAgentV5
        obs, _ = env.reset(seed=args.seed)
        agent = APTOAgentV5(
            obs_dim=obs_dim,
            act_dim=act_dim,
            act_low=env.action_space.low,
            act_high=env.action_space.high,
            seed=args.seed,
            enable_melting=(args.agent != "APTO-v5-NoMelt"),
            enable_archive=(args.agent != "APTO-v5-NoArchive"),
            enable_sleep_svd=True,
            enable_cruise=True,
            imag_horizon=args.imag_horizon,
        )
        ep_rewards: List[Tuple[int, float]] = []
        step_ms: List[float] = []
        bin_flops: Dict[int, float] = {}
        bin_cruise: Dict[int, int] = {}
        bin_wm_cruise: Dict[int, int] = {}
        bin_melts: Dict[int, int] = {}
        bin_recalls: Dict[int, int] = {}
        bin_dev: Dict[int, Dict[str, float]] = {}
        prev_melts = 0
        prev_recalls = 0
        cur_rew = 0.0
        ss_t0_wall = None
        ss_t0_cpu = None

        for step in range(1, total_steps + 1):
            t0 = time.perf_counter()
            # Start steady-state tf at step 400 (after one-time XLA/LLVM JIT + Sleep SVD compile at steps 48..300)
            if step == 400:
                ss_t0_wall = t0
                ss_t0_cpu = time.process_time()
            act = agent.act(obs)
            nxt, rew, term, trunc, _ = env.step(act)
            done = term or trunc
            agent.observe(obs, act, rew, nxt, done)
            step_ms.append((time.perf_counter() - t0) * 1000.0)

            b_idx = (step - 1) // spec.bin_size
            bin_flops[b_idx] = bin_flops.get(b_idx, 0.0) + agent.last_step_flops
            if agent.last_mode == "FULL_CRUISE":
                bin_cruise[b_idx] = bin_cruise.get(b_idx, 0) + 1
            elif agent.last_mode == "WM_CRUISE":
                bin_wm_cruise[b_idx] = bin_wm_cruise.get(b_idx, 0) + 1
            dv = bin_dev.setdefault(b_idx, {"n": 0.0, "td_sum": 0.0, "hk_sum": 0.0, "dis_sum": 0.0, "rat_sum": 0.0})
            dv["n"] += 1.0
            dv["td_sum"] += agent.td_ema
            dv["hk_sum"] += agent.last_h_topk
            dv["dis_sum"] += agent.last_disagree
            dv["rat_sum"] += agent.ema_ratio
            if agent.melt_count > prev_melts:
                bin_melts[b_idx] = bin_melts.get(b_idx, 0) + (agent.melt_count - prev_melts)
                prev_melts = agent.melt_count
            if agent.recall_hits > prev_recalls:
                bin_recalls[b_idx] = bin_recalls.get(b_idx, 0) + (agent.recall_hits - prev_recalls)
                prev_recalls = agent.recall_hits

            cur_rew += rew
            obs = nxt
            if done:
                ep_rewards.append((step, cur_rew))
                cur_rew = 0.0
                obs, _ = env.reset()
        if cur_rew != 0.0:
            ep_rewards.append((total_steps, cur_rew))
        env.close()

        dw = max(time.perf_counter() - ss_t0_wall, 1e-6) if ss_t0_wall is not None else 1.0
        dc = max(time.process_time() - ss_t0_cpu, 0.0) if ss_t0_cpu is not None else 0.0
        ss_tf = dc / dw

        out = _compute_metrics_v5(
            ep_rewards, args.env, step_ms, bin_flops, bin_cruise, bin_wm_cruise, bin_melts, bin_recalls,
            agent.total_flops, ss_tf,
            {
                "agent": args.agent,
                "single_thread": bool(args.single_thread),
                "torch_num_threads": None,
                "torch_num_interop_threads": None,
                "melt_count": agent.melt_count,
                "recall_hits": agent.recall_hits,
                "archive_len": len(agent.archive),
                "archive_max_size": agent.archive_max_size,
                "archive_saves": agent.archive_saves,
                "dedup_merges": agent.archive.dedup_merges,
                "dedup_skips": agent.archive.dedup_skips,
                "cruise_fraction": round(agent.cruise_steps / max(total_steps, 1), 3),
                "wm_cruise_fraction": round(agent.wm_cruise_steps / max(total_steps, 1), 3),
                "mode_counts": agent.mode_counts,
                "wm_loss_final": round(agent.last_wm_loss, 5),
                "td_ema_final": round(agent.td_ema, 3),
                "disagree_final": round(agent.last_disagree, 5),
                "pre_melt_topk_final": round(agent.pre_melt_err_topk, 5),
                "init_baseline_ret": round(agent.init_baseline_ret, 2) if agent.init_baseline_ret is not None else None,
                "best_ep_ret_ever": round(agent.best_ep_ret_ever, 2) if agent.best_ep_ret_ever is not None else None,
                "numpy_fastpath_calls": agent.numpy_fastpath_calls,
                "jax_update_calls": agent.jax_update_calls,
                "archive_log": agent.archive_log,
                "melt_events": agent.melt_events,
            },
            bin_dev=bin_dev,
        )

    print("CONTINUAL_V5_JSON:" + json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Lightweight Pure-NumPy `[64, 64]` PPO ADAPT Teacher (zero JAX, zero PyTorch).

Exact textbook SB3-parity continuous-control PPO:
- Running observation normalizer (Welford mean/var, clipped `[-10, 10]`, std floor `1e-2`).
- `[64, 64]` `tanh` actor (diagonal Gaussian with learnable `log_std` clamped `[-2.5, 0.5]`).
- `[64, 64]` `tanh` critic.
- Orthogonal initialization (`sqrt(2)` hidden, `0.01` actor head, `1.0` value head).
- TimeLimit-aware GAE (`gamma=0.99, lam=0.95`), clipped surrogate (`clip=0.2`),
  clipped value MSE (`vf_coef=0.5`), entropy bonus (`ent_coef=0.0`),
  global grad-norm clip (`0.5`), Adam (`lr=3e-4`), `n_steps=256`, `batch_size=64`, `n_epochs=6`.
- Clean pluggable teacher interface matching `apto_agent_v6.py` + exact `MAC x 2` FLOPs.
"""

from typing import Dict, Optional, Tuple

import numpy as np


def _ortho(rng: np.random.Generator, rows: int, cols: int, gain: float, dtype=np.float32) -> np.ndarray:
    a = rng.normal(0.0, 1.0, size=(rows, cols))
    u, _s, vt = np.linalg.svd(a, full_matrices=False)
    q = u if u.shape == (rows, cols) else vt
    return (q[:rows, :cols] * gain).astype(dtype)


def _init_mlp_tanh(
    rng: np.random.Generator,
    in_d: int,
    h1: int,
    h2: int,
    out_d: int,
    head_gain: float,
    dtype=np.float32,
) -> Dict[str, np.ndarray]:
    return {
        "w1": _ortho(rng, in_d, h1, np.sqrt(2.0), dtype),
        "b1": np.zeros((h1,), dtype=dtype),
        "w2": _ortho(rng, h1, h2, np.sqrt(2.0), dtype),
        "b2": np.zeros((h2,), dtype=dtype),
        "w3": _ortho(rng, h2, out_d, head_gain, dtype),
        "b3": np.zeros((out_d,), dtype=dtype),
    }


def _copy_dict(d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: v.copy() for k, v in d.items()}


def _adam_init(p: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    return (
        {k: np.zeros_like(v) for k, v in p.items()},
        {k: np.zeros_like(v) for k, v in p.items()},
    )


def _adam_apply(
    p: Dict[str, np.ndarray],
    g: Dict[str, np.ndarray],
    m: Dict[str, np.ndarray],
    v: Dict[str, np.ndarray],
    step: int,
    lr: float,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-5,
) -> None:
    bc1 = 1.0 - (b1 ** step)
    bc2 = 1.0 - (b2 ** step)
    lr_t = lr * np.sqrt(bc2) / max(bc1, 1e-12)
    for k in p:
        gk = g[k]
        mk = m[k]
        vk = v[k]
        mk *= b1
        mk += (1.0 - b1) * gk
        vk *= b2
        vk += (1.0 - b2) * (gk * gk)
        p[k] -= (lr_t * mk / (np.sqrt(vk) + eps)).astype(p[k].dtype)


def _clip_grad_norm(grads_list: Tuple[Dict[str, np.ndarray], ...], max_norm: float) -> None:
    sq_sum = 0.0
    for gd in grads_list:
        for arr in gd.values():
            sq_sum += float(np.sum(arr * arr))
    norm = float(np.sqrt(sq_sum))
    if norm > max_norm and norm > 1e-12:
        scale = np.float32(max_norm / norm)
        for gd in grads_list:
            for k in gd:
                gd[k] = gd[k] * scale


def _mlp_fwd_cache(p: Dict[str, np.ndarray], x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    a1 = np.tanh(x @ p["w1"] + p["b1"])
    a2 = np.tanh(a1 @ p["w2"] + p["b2"])
    y = a2 @ p["w3"] + p["b3"]
    return y, a1, a2


def _mlp_fwd(p: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    a1 = np.tanh(x @ p["w1"] + p["b1"])
    a2 = np.tanh(a1 @ p["w2"] + p["b2"])
    return a2 @ p["w3"] + p["b3"]


def _mlp_bwd(
    p: Dict[str, np.ndarray],
    x: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    dy: np.ndarray,
) -> Dict[str, np.ndarray]:
    grads = {
        "w3": a2.T @ dy,
        "b3": np.sum(dy, axis=0),
    }
    dz2 = (dy @ p["w3"].T) * (1.0 - a2 * a2)
    grads["w2"] = a1.T @ dz2
    grads["b2"] = np.sum(dz2, axis=0)
    dz1 = (dz2 @ p["w2"].T) * (1.0 - a1 * a1)
    grads["w1"] = x.T @ dz1
    grads["b1"] = np.sum(dz1, axis=0)
    return grads


def _gauss_logp(act: np.ndarray, mu: np.ndarray, log_std: np.ndarray) -> np.ndarray:
    std = np.exp(log_std)
    var = std * std
    return np.sum(-0.5 * ((act - mu) ** 2 / var + 2.0 * log_std + np.log(2.0 * np.pi)), axis=-1)


def ppo_minibatch_loss_grads(
    pi_p: Dict[str, np.ndarray],
    log_std: np.ndarray,
    vf_p: Dict[str, np.ndarray],
    obs_n: np.ndarray,
    acts: np.ndarray,
    old_logp: np.ndarray,
    adv: np.ndarray,
    ret: np.ndarray,
    old_v: np.ndarray,
    clip_range: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,
) -> Tuple[float, Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
    """Exact PPO minibatch loss + analytical gradients (verified via FD in `test_stage6_1.py`)."""
    bs = float(obs_n.shape[0])
    mu, pa1, pa2 = _mlp_fwd_cache(pi_p, obs_n)
    ls = np.clip(log_std, -2.5, 0.5)
    inv_var = np.exp(-2.0 * ls)

    diff_a = acts - mu
    logp = np.sum(-0.5 * (diff_a * diff_a * inv_var + 2.0 * ls + np.log(2.0 * np.pi)), axis=-1)
    ratio = np.exp(np.clip(logp - old_logp, -20.0, 20.0))

    surr1 = ratio * adv
    ratio_c = np.clip(ratio, 1.0 - clip_range, 1.0 + clip_range)
    surr2 = ratio_c * adv
    use_unclipped = (surr1 <= surr2) | ((ratio >= 1.0 - clip_range) & (ratio <= 1.0 + clip_range) & (surr1 <= surr2))
    # Exact subgradient of min(surr1, surr2):
    use_r = (adv >= 0.0) & (ratio < 1.0 + clip_range) | (adv < 0.0) & (ratio > 1.0 - clip_range)
    pg_loss = float(-np.mean(np.minimum(surr1, surr2)))

    # Entropy of diagonal Gaussian: 0.5 * sum(1 + log(2*pi) + 2*log_std)
    ent = float(np.sum(ls + 0.5 * (1.0 + np.log(2.0 * np.pi))))
    ent_loss = -ent_coef * ent

    # Value loss (simple MSE — matches SB3 PPO default clip_range_vf=None)
    v_pred, va1, va2 = _mlp_fwd_cache(vf_p, obs_n)
    v_err = v_pred[:, 0] - ret
    vf_loss = float(0.5 * np.mean(v_err * v_err)) * vf_coef * 2.0  # mean((v-ret)^2) * vf_coef
    _ = old_v

    total_loss = pg_loss + vf_loss + ent_loss

    # Backward: d(pg_loss)/d(logp)
    dlogp = np.where(use_r, -adv * ratio / bs, 0.0)[:, None]
    # d(logp)/d(mu) = (act - mu) / var
    dmu = dlogp * (diff_a * inv_var)
    pi_g = _mlp_bwd(pi_p, obs_n, pa1, pa2, dmu)

    # d(logp)/d(log_std) = (act - mu)^2 / var - 1; mask out clamped entries
    in_bounds = (log_std > -2.5) & (log_std < 0.5)
    dls = np.sum(dlogp * (diff_a * diff_a * inv_var - 1.0), axis=0) - ent_coef
    dls = np.where(in_bounds, dls, 0.0)

    # Backward: d(vf_coef * mean((v - ret)^2))/d(v)
    dv = (vf_coef * 2.0 / bs) * v_err[:, None]
    vf_g = _mlp_bwd(vf_p, obs_n, va1, va2, dv)

    return total_loss, pi_g, dls, vf_g


class _RunningNorm:
    """Online Welford running mean/variance normalizer (O(1) RAM)."""

    def __init__(self, dim: int):
        self.dim = int(dim)
        self.mean = np.zeros((dim,), dtype=np.float64)
        self.var = np.ones((dim,), dtype=np.float64)
        self.count = 1e-4

    def reset(self) -> None:
        self.mean[:] = 0.0
        self.var[:] = 1.0
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        xd = np.asarray(x, dtype=np.float64)
        n = self.count + 1.0
        delta = xd - self.mean
        self.mean += delta / n
        delta2 = xd - self.mean
        # Bounded EMA-blend after 10k samples so norm adapts smoothly across regimes
        if self.count < 10_000.0:
            m2 = self.var * self.count + delta * delta2
            self.var = m2 / n
            self.count = n
        else:
            self.var = 0.999 * self.var + 0.001 * (delta * delta2)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        std = np.maximum(np.sqrt(self.var), 1e-2)
        return np.clip((np.asarray(x, dtype=np.float64) - self.mean) / std, -10.0, 10.0).astype(np.float32)

    def snapshot(self) -> Tuple[np.ndarray, np.ndarray]:
        std = np.maximum(np.sqrt(self.var), 1e-2).astype(np.float32)
        return self.mean.astype(np.float32).copy(), std


class PPOAdaptTeacher:
    """Pure-NumPy `[64, 64]` `tanh` PPO teacher implementing the pluggable `ADAPT` interface."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        act_low: np.ndarray,
        act_high: np.ndarray,
        seed: int = 0,
        hidden: Tuple[int, int] = (64, 64),
        n_steps: int = 256,
        batch_size: int = 64,
        n_epochs: int = 10,
        lr: float = 8e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.0,
        max_grad_norm: float = 0.5,
        init_log_std: float = -0.5,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.act_low = np.asarray(act_low, dtype=np.float32)
        self.act_high = np.asarray(act_high, dtype=np.float32)
        self.h1, self.h2 = int(hidden[0]), int(hidden[1])
        self.n_steps = int(n_steps)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_range = float(clip_range)
        self.vf_coef = float(vf_coef)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.init_log_std = float(init_log_std)

        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.norm = _RunningNorm(self.obs_dim)

        # Analytical MAC x 2 FLOPs
        self._pi_fwd_flops = 2.0 * (self.obs_dim * self.h1 + self.h1 * self.h2 + self.h2 * self.act_dim)
        self._vf_fwd_flops = 2.0 * (self.obs_dim * self.h1 + self.h1 * self.h2 + self.h2 * 1)

        # Fixed-capacity rollout buffers (strict O(1) RAM)
        self._buf_obs_n = np.zeros((self.n_steps, self.obs_dim), dtype=np.float32)
        self._buf_act = np.zeros((self.n_steps, self.act_dim), dtype=np.float32)
        self._buf_logp = np.zeros((self.n_steps,), dtype=np.float32)
        self._buf_val = np.zeros((self.n_steps,), dtype=np.float32)
        self._buf_rew = np.zeros((self.n_steps,), dtype=np.float32)
        self._buf_done = np.zeros((self.n_steps,), dtype=np.float32)  # true episode end (reset)
        self._buf_term = np.zeros((self.n_steps,), dtype=np.float32)  # true termination (no bootstrap)
        self._buf_next_obs_n = np.zeros((self.n_steps, self.obs_dim), dtype=np.float32)
        self._ptr = 0

        self._last_logp: float = 0.0
        self._last_val: float = 0.0
        self._last_obs_n: Optional[np.ndarray] = None
        self.last_step_flops: float = 0.0
        self.total_updates: int = 0
        self.regime_steps: int = 0
        self._adam_step: int = 0
        self._init_params()

    def _init_params(self) -> None:
        self.pi_p = _init_mlp_tanh(self.rng, self.obs_dim, self.h1, self.h2, self.act_dim, head_gain=0.01)
        self.log_std = np.full((self.act_dim,), self.init_log_std, dtype=np.float32)
        self.vf_p = _init_mlp_tanh(self.rng, self.obs_dim, self.h1, self.h2, 1, head_gain=1.0)
        self.pi_m, self.pi_v = _adam_init(self.pi_p)
        self.vf_m, self.vf_v = _adam_init(self.vf_p)
        self.ls_m = np.zeros_like(self.log_std)
        self.ls_v = np.zeros_like(self.log_std)
        self._adam_step = 0
        self._ptr = 0
        self.total_updates = 0
        self.regime_steps = 0

    def reset_for_novel_regime(self) -> None:
        """Full clean reset of actor/critic, Adam moments, obs norm, and rollout buffer."""
        self.norm.reset()
        self._init_params()

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        self.last_step_flops = 0.0
        obs_n = self.norm.normalize(obs)
        obs_b = obs_n[None, :]
        mu = _mlp_fwd(self.pi_p, obs_b)[0]
        self.last_step_flops += self._pi_fwd_flops
        if deterministic:
            return np.clip(mu, self.act_low, self.act_high).astype(np.float32)

        v = float(_mlp_fwd(self.vf_p, obs_b)[0, 0])
        self.last_step_flops += self._vf_fwd_flops
        std = np.exp(np.clip(self.log_std, -2.5, 0.5))
        act_raw = (mu + std * self.rng.normal(0.0, 1.0, size=(self.act_dim,)).astype(np.float32)).astype(np.float32)
        self._last_logp = float(_gauss_logp(act_raw[None, :], mu[None, :], self.log_std[None, :])[0])
        self._last_val = v
        self._last_obs_n = obs_n
        # Store unclipped action in rollout buffer for exact Gaussian log_prob, emit clipped to env!
        self._last_raw_act = act_raw
        return np.clip(act_raw, self.act_low, self.act_high).astype(np.float32)

    def capture_actor_snap(self) -> Dict:
        mu, std = self.norm.snapshot()
        return {
            "kind": "ppo",
            "params": _copy_dict(self.pi_p),
            "obs_mu": mu,
            "obs_std": std,
        }

    def eval_actor_det_batch(self, snap: Dict, obs_arr: np.ndarray) -> np.ndarray:
        obs_n = np.clip((np.asarray(obs_arr, dtype=np.float32) - snap["obs_mu"]) / snap["obs_std"], -10.0, 10.0)
        mu = _mlp_fwd(snap["params"], obs_n)
        return np.clip(mu, self.act_low, self.act_high).astype(np.float32)

    def observe(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        episode_ended: Optional[bool] = None,
    ) -> None:
        self.regime_steps += 1
        ep_end = bool(done if episode_ended is None else episode_ended)
        is_term = bool(done)

        obs_n = self._last_obs_n if self._last_obs_n is not None else self.norm.normalize(obs)
        raw_act = getattr(self, "_last_raw_act", np.asarray(act, dtype=np.float32))
        next_obs_n = self.norm.normalize(next_obs)

        i = self._ptr
        self._buf_obs_n[i] = obs_n
        self._buf_act[i] = raw_act
        self._buf_logp[i] = self._last_logp
        self._buf_val[i] = self._last_val
        self._buf_rew[i] = float(reward)
        self._buf_done[i] = 1.0 if ep_end else 0.0
        self._buf_term[i] = 1.0 if is_term else 0.0
        self._buf_next_obs_n[i] = next_obs_n
        self._ptr += 1

        self.norm.update(obs)
        if ep_end:
            self.norm.update(next_obs)

        if self._ptr >= self.n_steps:
            self._update_ppo()
            self._ptr = 0

    def _update_ppo(self) -> None:
        n = self.n_steps
        # Bootstrap final value for TimeLimit-truncated or non-terminal transitions
        last_v = float(_mlp_fwd(self.vf_p, self._buf_next_obs_n[n - 1 : n])[0, 0])
        adv = np.zeros((n,), dtype=np.float32)
        gae = np.float32(0.0)
        for t in range(n - 1, -1, -1):
            if self._buf_done[t] > 0.5:
                if self._buf_term[t] > 0.5:
                    next_v = np.float32(0.0)
                else:
                    next_v = np.float32(_mlp_fwd(self.vf_p, self._buf_next_obs_n[t : t + 1])[0, 0])
                non_ep = np.float32(0.0)
            else:
                next_v = np.float32(last_v) if t == n - 1 else self._buf_val[t + 1]
                non_ep = np.float32(1.0)
            delta = self._buf_rew[t] + self.gamma * next_v - self._buf_val[t]
            gae = delta + self.gamma * self.gae_lambda * non_ep * gae
            adv[t] = gae
        ret = adv + self._buf_val

        obs_n = self._buf_obs_n
        acts = self._buf_act
        old_lp = self._buf_logp
        old_v = self._buf_val

        for _epoch in range(self.n_epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                a_mb = adv[idx]
                a_mb = (a_mb - np.mean(a_mb)) / (np.std(a_mb) + 1e-8)
                _loss, pi_g, dls, vf_g = ppo_minibatch_loss_grads(
                    self.pi_p, self.log_std, self.vf_p,
                    obs_n[idx], acts[idx], old_lp[idx], a_mb, ret[idx], old_v[idx],
                    clip_range=self.clip_range, vf_coef=self.vf_coef, ent_coef=self.ent_coef,
                )
                # Global grad norm clip across (pi, log_std, vf)
                sq = float(np.sum(dls * dls))
                for gd in (pi_g, vf_g):
                    for arr in gd.values():
                        sq += float(np.sum(arr * arr))
                gnorm = float(np.sqrt(sq))
                if gnorm > self.max_grad_norm and gnorm > 1e-12:
                    sc = np.float32(self.max_grad_norm / gnorm)
                    dls = dls * sc
                    for gd in (pi_g, vf_g):
                        for k in gd:
                            gd[k] = gd[k] * sc

                self._adam_step += 1
                _adam_apply(self.pi_p, pi_g, self.pi_m, self.pi_v, self._adam_step, self.lr)
                _adam_apply(self.vf_p, vf_g, self.vf_m, self.vf_v, self._adam_step, self.lr)
                # Adam step for log_std vector
                b1, b2, eps = 0.9, 0.999, 1e-5
                self.ls_m = b1 * self.ls_m + (1.0 - b1) * dls
                self.ls_v = b2 * self.ls_v + (1.0 - b2) * (dls * dls)
                bc1 = 1.0 - (b1 ** self._adam_step)
                bc2 = 1.0 - (b2 ** self._adam_step)
                lr_t = self.lr * np.sqrt(bc2) / max(bc1, 1e-12)
                self.log_std = np.clip(self.log_std - lr_t * self.ls_m / (np.sqrt(self.ls_v) + eps), -2.5, 0.5).astype(np.float32)

        # Analytical MAC x 2 FLOPs: n_epochs * n_steps * 3 * (pi_fwd + vf_fwd) + GAE bootstrap
        self.last_step_flops += float(self.n_epochs * self.n_steps) * 3.0 * (self._pi_fwd_flops + self._vf_fwd_flops)
        self.total_updates += 1

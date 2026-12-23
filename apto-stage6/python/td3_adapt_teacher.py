"""Lightweight Pure-NumPy `[64, 64]` TD3 ADAPT Teacher (zero JAX, zero PyTorch).

Implements the clean pluggable teacher interface consumed by `apto_agent_v6.py`:
- `act(obs, deterministic=False) -> np.ndarray`
- `observe(obs, act, reward, next_obs, done) -> None`
- `reset_for_novel_regime() -> None`
- `capture_actor_snap() -> Dict`
- `eval_actor_det_batch(snap, obs_arr) -> np.ndarray`
- `last_step_flops: float` (exact `MAC x 2` analytical accounting)

Also exposes explicit forward/backward helpers (`_q_fwd_bwd`, `_actor_q1_grad`)
so `test_stage6_1.py` verifies analytical gradients via central finite differences
(`max_grad_err < 1e-4`).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _mlp_init(
    rng: np.random.Generator,
    in_d: int,
    h1: int,
    h2: int,
    out_d: int,
    dtype=np.float32,
    out_scale: float = 0.03,
) -> Dict[str, np.ndarray]:
    # He initialization for ReLU hidden layers, small uniform head for stable initial actions/values
    return {
        "w1": (rng.normal(0.0, np.sqrt(2.0 / in_d), size=(in_d, h1))).astype(dtype),
        "b1": np.zeros((h1,), dtype=dtype),
        "w2": (rng.normal(0.0, np.sqrt(2.0 / h1), size=(h1, h2))).astype(dtype),
        "b2": np.zeros((h2,), dtype=dtype),
        "w3": (rng.uniform(-out_scale, out_scale, size=(h2, out_d))).astype(dtype),
        "b3": np.zeros((out_d,), dtype=dtype),
    }


def _copy_params(p: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: v.copy() for k, v in p.items()}


def _adam_init(p: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    return (
        {k: np.zeros_like(v) for k, v in p.items()},
        {k: np.zeros_like(v) for k, v in p.items()},
    )


def _adam_step(
    p: Dict[str, np.ndarray],
    g: Dict[str, np.ndarray],
    m: Dict[str, np.ndarray],
    v: Dict[str, np.ndarray],
    step: int,
    lr: float,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    grad_clip: float = 10.0,
) -> None:
    bc1 = 1.0 - (b1 ** step)
    bc2 = 1.0 - (b2 ** step)
    lr_t = lr * np.sqrt(bc2) / max(bc1, 1e-12)
    for k in p:
        gk = g[k]
        if grad_clip > 0.0:
            gk = np.clip(gk, -grad_clip, grad_clip)
        mk = m[k]
        vk = v[k]
        mk *= b1
        mk += (1.0 - b1) * gk
        vk *= b2
        vk += (1.0 - b2) * (gk * gk)
        p[k] -= (lr_t * mk / (np.sqrt(vk) + eps)).astype(p[k].dtype)


def _polyak_update(target: Dict[str, np.ndarray], online: Dict[str, np.ndarray], tau: float) -> None:
    one_m = 1.0 - tau
    for k in target:
        target[k] *= one_m
        target[k] += tau * online[k]


def _q_forward_cache(p: Dict[str, np.ndarray], x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z1 = x @ p["w1"] + p["b1"]
    a1 = np.maximum(z1, 0.0)
    z2 = a1 @ p["w2"] + p["b2"]
    a2 = np.maximum(z2, 0.0)
    q = a2 @ p["w3"] + p["b3"]
    return q, z1, a1, z2, a2


def _q_forward(p: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    a1 = np.maximum(x @ p["w1"] + p["b1"], 0.0)
    a2 = np.maximum(a1 @ p["w2"] + p["b2"], 0.0)
    return a2 @ p["w3"] + p["b3"]


def _q_backward(
    p: Dict[str, np.ndarray],
    x: np.ndarray,
    z1: np.ndarray,
    a1: np.ndarray,
    z2: np.ndarray,
    a2: np.ndarray,
    dq: np.ndarray,
    need_dx: bool = False,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
    grads = {
        "w3": a2.T @ dq,
        "b3": np.sum(dq, axis=0),
    }
    da2 = dq @ p["w3"].T
    dz2 = da2 * (z2 > 0.0)
    grads["w2"] = a1.T @ dz2
    grads["b2"] = np.sum(dz2, axis=0)
    da1 = dz2 @ p["w2"].T
    dz1 = da1 * (z1 > 0.0)
    grads["w1"] = x.T @ dz1
    grads["b1"] = np.sum(dz1, axis=0)
    dx = (dz1 @ p["w1"].T) if need_dx else None
    return grads, dx


def _actor_forward_cache(
    p: Dict[str, np.ndarray],
    obs: np.ndarray,
    mid: np.ndarray,
    half: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z1 = obs @ p["w1"] + p["b1"]
    a1 = np.maximum(z1, 0.0)
    z2 = a1 @ p["w2"] + p["b2"]
    a2 = np.maximum(z2, 0.0)
    z3 = a2 @ p["w3"] + p["b3"]
    th = np.tanh(z3)
    act = mid + half * th
    return act, th, z1, a1, z2, a2


def _actor_forward(p: Dict[str, np.ndarray], obs: np.ndarray, mid: np.ndarray, half: np.ndarray) -> np.ndarray:
    a1 = np.maximum(obs @ p["w1"] + p["b1"], 0.0)
    a2 = np.maximum(a1 @ p["w2"] + p["b2"], 0.0)
    return mid + half * np.tanh(a2 @ p["w3"] + p["b3"])


def _actor_backward(
    p: Dict[str, np.ndarray],
    obs: np.ndarray,
    z1: np.ndarray,
    a1: np.ndarray,
    z2: np.ndarray,
    a2: np.ndarray,
    th: np.ndarray,
    dact: np.ndarray,
    half: np.ndarray,
) -> Dict[str, np.ndarray]:
    dz3 = dact * half * (1.0 - th * th)
    grads = {
        "w3": a2.T @ dz3,
        "b3": np.sum(dz3, axis=0),
    }
    da2 = dz3 @ p["w3"].T
    dz2 = da2 * (z2 > 0.0)
    grads["w2"] = a1.T @ dz2
    grads["b2"] = np.sum(dz2, axis=0)
    da1 = dz2 @ p["w2"].T
    dz1 = da1 * (z1 > 0.0)
    grads["w1"] = obs.T @ dz1
    grads["b1"] = np.sum(dz1, axis=0)
    return grads


def q_mse_grads(
    q_p: Dict[str, np.ndarray],
    x: np.ndarray,
    target: np.ndarray,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Compute `L = mean((Q(x) - target)^2)` and exact parameter gradients (for unit-test verification)."""
    q, z1, a1, z2, a2 = _q_forward_cache(q_p, x)
    diff = q - target
    loss = float(np.mean(diff * diff))
    dq = (2.0 / float(x.shape[0] * q.shape[1])) * diff
    grads, _ = _q_backward(q_p, x, z1, a1, z2, a2, dq, need_dx=False)
    return loss, grads


def actor_q1_grads(
    a_p: Dict[str, np.ndarray],
    q1_p: Dict[str, np.ndarray],
    obs: np.ndarray,
    mid: np.ndarray,
    half: np.ndarray,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Compute `L = -mean(Q1(obs, pi(obs)))` and exact actor gradients (for unit-test verification)."""
    act, th, az1, aa1, az2, aa2 = _actor_forward_cache(a_p, obs, mid, half)
    x = np.concatenate([obs, act], axis=1)
    q, qz1, qa1, qz2, qa2 = _q_forward_cache(q1_p, x)
    loss = float(-np.mean(q))
    dq = np.full_like(q, -1.0 / float(obs.shape[0]))
    _qg, dx = _q_backward(q1_p, x, qz1, qa1, qz2, qa2, dq, need_dx=True)
    dact = dx[:, obs.shape[1] :]  # type: ignore[index]
    a_grads = _actor_backward(a_p, obs, az1, aa1, az2, aa2, th, dact, half)
    return loss, a_grads


class _RingReplayBuffer:
    """Fixed-capacity off-policy replay buffer (strict O(1) RAM)."""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 16384):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((self.capacity, 1), dtype=np.float32)
        self.cursor = 0
        self.count = 0

    def push(self, s: np.ndarray, a: np.ndarray, r: float, sn: np.ndarray, done: bool) -> None:
        i = self.cursor
        self.obs[i] = s
        self.act[i] = a
        self.rew[i, 0] = r
        self.next_obs[i] = sn
        self.done[i, 0] = 1.0 if done else 0.0
        self.cursor = (i + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def flush(self) -> None:
        self.cursor = 0
        self.count = 0

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = rng.integers(0, self.count, size=batch_size)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx]


class TD3AdaptTeacher:
    """Pure-NumPy `[64, 64]` TD3 teacher for fast `ADAPT` convergence on `1t` CPU."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        act_low: np.ndarray,
        act_high: np.ndarray,
        seed: int = 0,
        hidden: Tuple[int, int] = (64, 64),
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.02,
        batch_size: int = 64,
        buffer_cap: int = 16384,
        warmup: int = 256,
        policy_delay: int = 2,
        target_noise: float = 0.05,
        noise_clip: float = 0.15,
        exp_noise_start: float = 0.06,
        exp_noise_end: float = 0.01,
        exp_noise_decay_steps: int = 3000,
        update_every: int = 1,
        grad_steps_per_update: int = 1,
        train_on_episode_end: bool = True,
        max_ep_grad_steps: int = 200,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.act_low = np.asarray(act_low, dtype=np.float32)
        self.act_high = np.asarray(act_high, dtype=np.float32)
        self.mid = (0.5 * (self.act_high + self.act_low)).astype(np.float32)
        self.half = (0.5 * (self.act_high - self.act_low)).astype(np.float32)
        self.h1, self.h2 = int(hidden[0]), int(hidden[1])
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.warmup = int(warmup)
        self.policy_delay = int(policy_delay)
        self.target_noise = float(target_noise)
        self.noise_clip = float(noise_clip)
        self.exp_noise_start = float(exp_noise_start)
        self.exp_noise_end = float(exp_noise_end)
        self.exp_noise_decay_steps = int(exp_noise_decay_steps)
        self.update_every = int(update_every)
        self.grad_steps_per_update = int(grad_steps_per_update)
        self.train_on_episode_end = bool(train_on_episode_end)
        self.max_ep_grad_steps = int(max_ep_grad_steps)
        self._cur_ep_len: int = 0

        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.buf = _RingReplayBuffer(self.obs_dim, self.act_dim, capacity=buffer_cap)

        # Analytical MAC x 2 FLOPs per forward pass
        self._actor_fwd_flops = 2.0 * (
            self.obs_dim * self.h1 + self.h1 * self.h2 + self.h2 * self.act_dim
        )
        q_in = self.obs_dim + self.act_dim
        self._q_fwd_flops = 2.0 * (q_in * self.h1 + self.h1 * self.h2 + self.h2 * 1)

        self.last_step_flops: float = 0.0
        self.total_updates: int = 0
        self.regime_steps: int = 0
        self._q_adam_step: int = 0
        self._a_adam_step: int = 0
        self._init_networks()

    def _init_networks(self) -> None:
        self.a_p = _mlp_init(self.rng, self.obs_dim, self.h1, self.h2, self.act_dim, np.float32, out_scale=0.03)
        self.q1_p = _mlp_init(self.rng, self.obs_dim + self.act_dim, self.h1, self.h2, 1, np.float32, out_scale=0.05)
        self.q2_p = _mlp_init(self.rng, self.obs_dim + self.act_dim, self.h1, self.h2, 1, np.float32, out_scale=0.05)
        self.a_t = _copy_params(self.a_p)
        self.q1_t = _copy_params(self.q1_p)
        self.q2_t = _copy_params(self.q2_p)
        self.a_m, self.a_v = _adam_init(self.a_p)
        self.q1_m, self.q1_v = _adam_init(self.q1_p)
        self.q2_m, self.q2_v = _adam_init(self.q2_p)
        self._q_adam_step = 0
        self._a_adam_step = 0
        self.total_updates = 0
        self.regime_steps = 0
        self._cur_ep_len = 0

    def reset_for_novel_regime(self) -> None:
        """Full clean reset of teacher parameters, Adam moments, replay buffer, and noise schedule."""
        self.buf.flush()
        self._init_networks()

    def _cur_exp_noise(self) -> float:
        frac = min(1.0, float(self.regime_steps) / max(float(self.exp_noise_decay_steps), 1.0))
        return self.exp_noise_start + frac * (self.exp_noise_end - self.exp_noise_start)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        self.last_step_flops = 0.0
        if not deterministic and self.regime_steps < self.warmup:
            return self.rng.uniform(self.act_low, self.act_high).astype(np.float32)

        obs_b = np.asarray(obs, dtype=np.float32)[None, :]
        a = _actor_forward(self.a_p, obs_b, self.mid, self.half)[0]
        self.last_step_flops += self._actor_fwd_flops
        if not deterministic:
            sigma = self._cur_exp_noise() * self.half
            noise = self.rng.normal(0.0, 1.0, size=(self.act_dim,)).astype(np.float32) * sigma
            a = np.clip(a + noise, self.act_low, self.act_high)
        return a.astype(np.float32)

    def capture_actor_snap(self) -> Dict:
        return {
            "kind": "td3",
            "params": _copy_params(self.a_p),
            "mid": self.mid.copy(),
            "half": self.half.copy(),
        }

    def eval_actor_det_batch(self, snap: Dict, obs_arr: np.ndarray) -> np.ndarray:
        obs_b = np.asarray(obs_arr, dtype=np.float32)
        return np.clip(
            _actor_forward(snap["params"], obs_b, snap["mid"], snap["half"]),
            self.act_low,
            self.act_high,
        ).astype(np.float32)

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
        self._cur_ep_len += 1
        self.buf.push(
            np.asarray(obs, dtype=np.float32),
            np.asarray(act, dtype=np.float32),
            float(reward),
            np.asarray(next_obs, dtype=np.float32),
            bool(done),
        )
        ep_end = bool(done if episode_ended is None else episode_ended)
        if self.train_on_episode_end:
            if ep_end:
                n_gs = min(self._cur_ep_len, self.max_ep_grad_steps)
                self._cur_ep_len = 0
                if self.buf.count >= self.warmup and self.buf.count >= self.batch_size:
                    for _ in range(n_gs):
                        self._train_one_step()
            return

        if ep_end:
            self._cur_ep_len = 0
        if self.buf.count < self.warmup or self.buf.count < self.batch_size:
            return
        if (self.regime_steps % self.update_every) != 0:
            return
        for _ in range(self.grad_steps_per_update):
            self._train_one_step()

    def _train_one_step(self) -> None:
        bs = self.batch_size
        s, a, r, sn, d = self.buf.sample(bs, self.rng)

        # Target policy smoothing (scaled by action half-range)
        na = _actor_forward(self.a_t, sn, self.mid, self.half)
        eps = np.clip(
            self.rng.normal(0.0, self.target_noise, size=na.shape).astype(np.float32),
            -self.noise_clip,
            self.noise_clip,
        ) * self.half
        na = np.clip(na + eps, self.act_low, self.act_high)

        xn = np.concatenate([sn, na], axis=1)
        q1_tn = _q_forward(self.q1_t, xn)
        q2_tn = _q_forward(self.q2_t, xn)
        y = r + self.gamma * (1.0 - d) * np.minimum(q1_tn, q2_tn)

        # Twin Q-critic updates
        x = np.concatenate([s, a], axis=1)
        inv_bs = np.float32(2.0 / float(bs))

        q1, z1a, a1a, z2a, a2a = _q_forward_cache(self.q1_p, x)
        dq1 = inv_bs * (q1 - y)
        g_q1, _ = _q_backward(self.q1_p, x, z1a, a1a, z2a, a2a, dq1, need_dx=False)

        q2, z1b, a1b, z2b, a2b = _q_forward_cache(self.q2_p, x)
        dq2 = inv_bs * (q2 - y)
        g_q2, _ = _q_backward(self.q2_p, x, z1b, a1b, z2b, a2b, dq2, need_dx=False)

        self._q_adam_step += 1
        _adam_step(self.q1_p, g_q1, self.q1_m, self.q1_v, self._q_adam_step, self.lr)
        _adam_step(self.q2_p, g_q2, self.q2_m, self.q2_v, self._q_adam_step, self.lr)

        # Analytical MAC x 2 FLOPs: target actor fwd + 2 target Q fwd + 2 online Q (fwd+bwd = 3*fwd)
        self.last_step_flops += float(bs) * (self._actor_fwd_flops + 2.0 * self._q_fwd_flops + 6.0 * self._q_fwd_flops)
        self.total_updates += 1

        # Delayed actor + Polyak target updates
        if (self.total_updates % self.policy_delay) == 0:
            act_pi, th, az1, aa1, az2, aa2 = _actor_forward_cache(self.a_p, s, self.mid, self.half)
            x_pi = np.concatenate([s, act_pi], axis=1)
            q_pi, qz1, qa1, qz2, qa2 = _q_forward_cache(self.q1_p, x_pi)
            dq_pi = np.full_like(q_pi, np.float32(-1.0 / float(bs)))
            _qg, dx_pi = _q_backward(self.q1_p, x_pi, qz1, qa1, qz2, qa2, dq_pi, need_dx=True)
            dact = dx_pi[:, self.obs_dim :]  # type: ignore[index]
            g_a = _actor_backward(self.a_p, s, az1, aa1, az2, aa2, th, dact, self.half)

            self._a_adam_step += 1
            _adam_step(self.a_p, g_a, self.a_m, self.a_v, self._a_adam_step, self.lr)
            _polyak_update(self.a_t, self.a_p, self.tau)
            _polyak_update(self.q1_t, self.q1_p, self.tau)
            _polyak_update(self.q2_t, self.q2_p, self.tau)
            self.last_step_flops += float(bs) * (3.0 * self._actor_fwd_flops + 3.0 * self._q_fwd_flops)

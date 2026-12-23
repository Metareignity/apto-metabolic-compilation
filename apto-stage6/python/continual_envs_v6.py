"""Milestone 6.1 Continual 100k-Step Schedule (`A1 -> B -> C -> A2 -> B2 -> A3`).

Track 1 calibration anchor for Paper 1 Figure 1:
- `InvertedPendulum-v5`: 100,000 steps, 5 unannounced flips at 20k, 35k, 50k, 65k, 80k.
  - A1 (0..20k):    act=+1.00, g=1.0
  - B  (20k..35k):  act=-1.00, g=1.0
  - C  (35k..50k):  act=+0.55, g=1.8
  - A2 (50k..65k):  act=+1.00, g=1.0 (recurring A)
  - B2 (65k..80k):  act=-1.00, g=1.0 (recurring B)
  - A3 (80k..100k): act=+1.00, g=1.0 (recurring A)

Zero regime IDs, zero flip timestamps, and zero physics parameters are ever exposed
through `obs` or `info` (`info == {}` always).
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class RegimeConfigV6:
    name: str
    steps: int
    act_scale: float
    grav_scale: float = 1.0
    mass_scale: float = 1.0
    gear_scale: float = 1.0


@dataclass(frozen=True)
class ContinualEnvSpecV6:
    env_id: str
    short_name: str
    max_episode_steps: int
    regimes: Tuple[RegimeConfigV6, ...]
    bin_size: int = 2000

    @property
    def total_steps(self) -> int:
        return sum(r.steps for r in self.regimes)

    @property
    def boundaries(self) -> List[Tuple[str, int, int]]:
        out: List[Tuple[str, int, int]] = []
        cur = 0
        for r in self.regimes:
            out.append((r.name, cur, cur + r.steps))
            cur += r.steps
        return out

    @property
    def flip_steps(self) -> List[int]:
        return [lo for (_n, lo, _hi) in self.boundaries[1:]]


CONTINUAL_SPECS_V6: Dict[str, ContinualEnvSpecV6] = {
    "InvertedPendulum-v5": ContinualEnvSpecV6(
        env_id="InvertedPendulum-v5",
        short_name="MuJoCo-InvPend-100k",
        max_episode_steps=1000,
        bin_size=2000,
        regimes=(
            RegimeConfigV6("A1", steps=20_000, act_scale=1.0, grav_scale=1.0),
            RegimeConfigV6("B", steps=15_000, act_scale=-1.0, grav_scale=1.0),
            RegimeConfigV6("C", steps=15_000, act_scale=0.55, grav_scale=1.8),
            RegimeConfigV6("A2", steps=15_000, act_scale=1.0, grav_scale=1.0),
            RegimeConfigV6("B2", steps=15_000, act_scale=-1.0, grav_scale=1.0),
            RegimeConfigV6("A3", steps=20_000, act_scale=1.0, grav_scale=1.0),
        ),
    ),
}


class ContinualMultiFlipWrapperV6(gym.Wrapper):
    """Applies unannounced `A1 -> B -> C -> A2 -> B2 -> A3` shifts with scrubbed `info == {}`."""

    def __init__(self, env: gym.Env, spec: ContinualEnvSpecV6):
        super().__init__(env)
        self.spec_cfg = spec
        self.global_step: int = 0
        self._cur_idx: int = -1
        self._bounds = spec.boundaries

        u = self.env.unwrapped
        self._orig_g_pend = float(u.g) if hasattr(u, "g") else None
        self._orig_gravity = np.array(u.model.opt.gravity, copy=True) if hasattr(u, "model") else None
        self._orig_mass = np.array(u.model.body_mass, copy=True) if hasattr(u, "model") else None
        self._orig_gear = np.array(u.model.actuator_gear, copy=True) if hasattr(u, "model") else None

        self._apply_regime(0)

    def _regime_idx_for_step(self, step: int) -> int:
        for i, (_name, lo, hi) in enumerate(self._bounds):
            if lo <= step < hi:
                return i
        return len(self.spec_cfg.regimes) - 1

    def _apply_regime(self, idx: int) -> None:
        idx = min(idx, len(self.spec_cfg.regimes) - 1)
        if idx == self._cur_idx:
            return
        self._cur_idx = idx
        rc = self.spec_cfg.regimes[idx]
        u = self.env.unwrapped
        if self._orig_g_pend is not None:
            u.g = self._orig_g_pend * rc.grav_scale
        if self._orig_gravity is not None:
            u.model.opt.gravity[:] = self._orig_gravity * rc.grav_scale
        if self._orig_mass is not None:
            u.model.body_mass[:] = self._orig_mass * rc.mass_scale
        if self._orig_gear is not None:
            u.model.actuator_gear[:] = self._orig_gear * rc.gear_scale

    def reset(self, *, seed=None, options=None):
        self._apply_regime(self._regime_idx_for_step(self.global_step))
        obs, _info = self.env.reset(seed=seed, options=options)
        return np.asarray(obs, dtype=np.float32), {}

    def step(self, action):
        self._apply_regime(self._regime_idx_for_step(self.global_step))
        rc = self.spec_cfg.regimes[self._cur_idx]
        act = np.asarray(action, dtype=np.float32)
        act_clipped = np.clip(act, self.action_space.low, self.action_space.high)
        scaled = np.clip(act_clipped * rc.act_scale, self.action_space.low, self.action_space.high)
        obs, rew, term, trunc, _info = self.env.step(scaled)
        self.global_step += 1
        self._apply_regime(self._regime_idx_for_step(self.global_step))
        return np.asarray(obs, dtype=np.float32), float(rew), bool(term), bool(trunc), {}


def make_continual_env_v6(env_id: str, seed: int = 0) -> Tuple[ContinualMultiFlipWrapperV6, ContinualEnvSpecV6]:
    spec = CONTINUAL_SPECS_V6[env_id]
    base = gym.make(env_id)
    wrapped = ContinualMultiFlipWrapperV6(base, spec)
    wrapped.action_space.seed(seed)
    wrapped.observation_space.seed(seed)
    return wrapped, spec

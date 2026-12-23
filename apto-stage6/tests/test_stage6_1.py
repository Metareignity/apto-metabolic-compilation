r"""Go/No-Go Unit & Integration Tests for Milestone 6.1 (`c:\AGI\apto-stage6\`)."""

import json
from pathlib import Path
import sys

import numpy as np

_STAGE6_PY = Path(__file__).resolve().parent.parent / "python"
_AGI_ROOT = _STAGE6_PY.parent.parent
sys.path.insert(0, str(_STAGE6_PY))

from apto_agent_v6 import APTOAgentV6, WATCHDOG_WIN
from continual_envs_v6 import make_continual_env_v6
from ptge_ctypes import RustPtgeRuntime, VM_OK
from ptge_distiller import distill_teacher_to_bytecode


def test_continual_env_v6_schedule_and_zero_oracle_info():
    env, spec = make_continual_env_v6("InvertedPendulum-v5", seed=0)
    assert spec.total_steps == 100_000
    assert spec.flip_steps == [20_000, 35_000, 50_000, 65_000, 80_000]
    obs, info = env.reset(seed=0)
    assert info == {} and obs.shape == (4,)
    for _ in range(10):
        obs, _r, term, trunc, info = env.step([0.0])
        assert info == {}
        if term or trunc:
            obs, info = env.reset()
            assert info == {}
    env.close()


def test_distiller_nonlinear_and_piecewise_ifgt_with_fuzz_gate():
    rng = np.random.default_rng(7)
    obs = rng.uniform(-1.5, 1.5, size=(1000, 4)).astype(np.float32)
    # Strongly nonlinear + piecewise policy (NOT representable by linear LQR!)
    raw = np.where(
        obs[:, 1] > 0.0,
        1.8 * np.sin(obs[:, 1]) + 0.9 * obs[:, 3] * np.abs(obs[:, 3]) + 0.4 * np.maximum(obs[:, 0], 0.0),
        -1.2 * np.cos(obs[:, 1]) + 1.5 * obs[:, 1] - 0.6 * obs[:, 2],
    )
    act = np.clip(2.5 * np.tanh(raw), -3.0, 3.0).astype(np.float32)[:, None]

    res = distill_teacher_to_bytecode(obs, act, np.array([-3.0]), np.array([3.0]), max_nmse=0.12, seed=42)
    print(f"\n[Distiller] ok={res.ok} fam={res.family} ops={res.n_ops} R2={res.val_r2:.4f} parity={res.parity_max_err:.2e}")
    assert res.ok
    assert res.n_ops <= 128
    assert res.val_r2 >= 0.88
    assert res.parity_max_err < 1e-4
    assert res.fuzz_extreme_faults == 0
    assert res.fuzz_nan_safe is True


def test_zero_wake_recall_and_watchdog_fall_guard():
    # Minimal mock using APTOAgentV6's real Rust runtime + monitor + watchdog logic
    ag = APTOAgentV6(
        obs_dim=4, act_dim=1,
        act_low=np.array([-3.0], dtype=np.float32),
        act_high=np.array([3.0], dtype=np.float32),
        max_episode_steps=1000, seed=42,
        enable_cruise_bytecode=True, enable_archive=True, enable_v5_internal_cruise=True,
    )
    # 1. Verify survival-task fall-count loophole is CLOSED:
    # A 9-step falling episode gives rps=1.0 or 0.889 — must NOT pass _ready_to_distill()!
    ag.steps_in_regime = 2000
    ag.ds.count = 600
    for _ in range(5):
        ag.recent_ep_rets.append(8.0)
        ag.recent_ep_lens.append(9)
        ag.recent_ep_falls.append(1)
    assert ag._ready_to_distill() is False

    # 2. Verify Policy-Health Watchdog demotes on high fall count even when rps=1.0!
    ag.mode = "FULL_CRUISE"
    ag.last_mode = "FULL_CRUISE"
    ag._promoted_rps = 1.0
    ag._promoted_falls_500 = 0.0
    ag._cruise_grace = 0
    s0 = np.zeros(4, dtype=np.float32)
    a0 = np.zeros(1, dtype=np.float32)
    for k in range(WATCHDOG_WIN + 125):
        is_fall = (k % 50 == 49)  # 10 falls in 500 > fall_cap=8, while rps=1.0!
        ag.last_mode = "FULL_CRUISE"
        ag.observe(s0, a0, 1.0, s0, terminated=is_fall, truncated=False)
        if k == WATCHDOG_WIN - 1:
            # Probe-first grace window keeps FULL_CRUISE alive briefly before demoting
            assert ag.mode == "FULL_CRUISE" and ag._wd_pending is True
        if ag.mode == "ADAPT":
            break
    print(f"[Watchdog fall-guard] mode={ag.mode} demotions={ag.watchdog_demotions} jax_wakeups={ag.jax_wakeups}")
    assert ag.mode == "ADAPT"
    assert ag.watchdog_demotions == 1
    assert ag.jax_wakeups == 1

    # 3. Verify zero-wake Rust archive recall keeps jax_wakeups unchanged!
    rt = ag.rt
    # Load valid constant-ish bytecode A (+0.75) and train monitor on Regime A
    from ptge_ctypes import CInstruction, OP_HALT, OP_LOAD_CONST
    assert rt.load_bytecode([CInstruction(OP_LOAD_CONST, 28, 0, 0, 0, 0), CInstruction(OP_HALT, 0, 0, 0, 0, 0)], [0.75]) == VM_OK
    rng = np.random.default_rng(7)
    g_vec = np.array([0.05, 0.15, 0.25, 0.35], dtype=np.float32)
    s = np.zeros(4, dtype=np.float32)
    for t in range(1400):
        a = rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
        sn = np.clip(s * 0.9 + g_vec * a[0], -2.0, 2.0)
        rt.monitor_step_direct(s, a, sn)
        s = sn if (t % 200 != 0) else np.zeros(4, dtype=np.float32)
    assert rt.archive_save(950.0) == 0

    # Mutate bytecode to dynamic non-constant policy B & converge monitor on inverted dynamics
    from ptge_ctypes import OP_ADD, OP_MUL, OP_TANH
    prog_b = [
        CInstruction(OP_LOAD_CONST, 4, 0, 0, 0, 0),  # r4 = -2.0
        CInstruction(OP_LOAD_CONST, 5, 1, 0, 0, 0),  # r5 = 1.5
        CInstruction(OP_MUL, 6, 0, 4, 0, 0),         # r6 = -2 * obs[0]
        CInstruction(OP_MUL, 7, 3, 5, 0, 0),         # r7 = 1.5 * obs[3]
        CInstruction(OP_ADD, 6, 6, 7, 0, 0),
        CInstruction(OP_TANH, 28, 6, 0, 0, 0),
        CInstruction(OP_HALT, 0, 0, 0, 0, 0),
    ]
    assert rt.load_bytecode(prog_b, [-2.0, 1.5]) == VM_OK
    for t in range(800):
        a = rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
        sn = np.clip(s * 0.9 - g_vec * a[0], -2.0, 2.0)
        rt.monitor_step_direct(s, a, sn)
        s = sn if (t % 200 != 0) else np.zeros(4, dtype=np.float32)

    # Return to Regime A while in FULL_CRUISE -> must recall zero-wake with jax_wakeups unchanged!
    ag.mode = "FULL_CRUISE"
    ag._need_cruise_reset = True
    ag.prev_done = False
    wakes_before = ag.jax_wakeups
    recalled = False
    s = rng.uniform(-0.8, 0.8, size=4).astype(np.float32)
    did_reset = True
    for k in range(180):
        act_out, tel = rt.cruise_tick(s, is_reset=did_reset)
        did_reset = False
        if ag._is_probe_resolve(tel):
            print(
                f"  [probe resolve k={k}] confirm={tel.confirm_ratio:.2f} "
                f"recalled={tel.recalled} trans={tel.cancelled_transient} "
                f"best={tel.best_topk:.4f} cur={tel.cur_topk:.4f}"
            )
            ag._handle_probe_resolve(tel, from_mode="FULL_CRUISE")
            if tel.recalled == 1:
                recalled = True
                break
        # Apply the ACTUAL action emitted by the Rust VM
        s = np.clip(s * 0.9 + g_vec * act_out, -2.0, 2.0)
        if k % 12 == 11:
            s = rng.uniform(-0.8, 0.8, size=4).astype(np.float32)
            did_reset = True
    st, val_after, _ = rt.eval_vm_only([0.0, 0.0, 0.0, 0.0])
    ag.close()
    print(f"[Zero-wake recall] recalled={recalled} zwr={ag.zero_wake_recalls} val={val_after:.2f} wakes_delta={ag.jax_wakeups - wakes_before}")
    assert recalled and ag.zero_wake_recalls == 1
    assert ag.jax_wakeups == wakes_before
    assert st == VM_OK and abs(val_after - 0.75) < 1e-5


def test_td3_finite_difference_gradients():
    from td3_adapt_teacher import TD3AdaptTeacher, _mlp_init, actor_q1_grads, q_mse_grads

    rng = np.random.default_rng(123)
    obs_dim, act_dim, h1, h2 = 4, 1, 8, 8
    bs = 12
    # Use float64 + tiny eps=1e-6 for rock-solid central finite-difference precision
    obs = rng.normal(0.0, 0.7, size=(bs, obs_dim)).astype(np.float64)
    act = rng.uniform(-1.0, 1.0, size=(bs, act_dim)).astype(np.float64)
    x = np.concatenate([obs, act], axis=1)
    tgt = rng.normal(0.0, 1.0, size=(bs, 1)).astype(np.float64)
    mid = np.array([0.0], dtype=np.float64)
    half = np.array([3.0], dtype=np.float64)

    q_p = _mlp_init(rng, obs_dim + act_dim, h1, h2, 1, dtype=np.float64, out_scale=0.3)
    a_p = _mlp_init(rng, obs_dim, h1, h2, act_dim, dtype=np.float64, out_scale=0.2)
    # Bias away from zero so ReLU units sit strictly off the kink during finite-diff check
    q_p["b1"] += 0.2
    q_p["b2"] += 0.2
    a_p["b1"] += 0.2
    a_p["b2"] += 0.2

    _lq, q_grads = q_mse_grads(q_p, x, tgt)
    eps = 1e-6
    max_q_err = 0.0
    for k in q_p:
        arr = q_p[k]
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        for _ in it:
            idx = it.multi_index
            orig = arr[idx]
            arr[idx] = orig + eps
            lp, _ = q_mse_grads(q_p, x, tgt)
            arr[idx] = orig - eps
            lm, _ = q_mse_grads(q_p, x, tgt)
            arr[idx] = orig
            fd = (lp - lm) / (2.0 * eps)
            max_q_err = max(max_q_err, abs(fd - q_grads[k][idx]))

    _la, a_grads = actor_q1_grads(a_p, q_p, obs, mid, half)
    max_a_err = 0.0
    for k in a_p:
        arr = a_p[k]
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        for _ in it:
            idx = it.multi_index
            orig = arr[idx]
            arr[idx] = orig + eps
            lp, _ = actor_q1_grads(a_p, q_p, obs, mid, half)
            arr[idx] = orig - eps
            lm, _ = actor_q1_grads(a_p, q_p, obs, mid, half)
            arr[idx] = orig
            fd = (lp - lm) / (2.0 * eps)
            max_a_err = max(max_a_err, abs(fd - a_grads[k][idx]))

    print(f"\n[TD3 FD grad check] max_q_err={max_q_err:.2e} max_a_err={max_a_err:.2e}")
    assert max_q_err < 1e-4
    assert max_a_err < 1e-4


def test_td3_synthetic_convergence_and_reset():
    from td3_adapt_teacher import TD3AdaptTeacher

    rng = np.random.default_rng(0)
    td3 = TD3AdaptTeacher(
        obs_dim=2, act_dim=1,
        act_low=np.array([-2.0], dtype=np.float32),
        act_high=np.array([2.0], dtype=np.float32),
        seed=0, hidden=(32, 32), lr=3e-3, warmup=128, batch_size=32,
        exp_noise_decay_steps=600, train_on_episode_end=False,
    )
    # 1-step contextual bandit: optimal action is a* = clamp(obs[0], -2, 2)
    for t in range(1000):
        s = rng.uniform(-1.5, 1.5, size=(2,)).astype(np.float32)
        a = td3.act(s, deterministic=False)
        r = -float((s[0] - a[0]) ** 2)
        sn = rng.uniform(-1.5, 1.5, size=(2,)).astype(np.float32)
        td3.observe(s, a, r, sn, done=True)

    # Evaluate deterministic error against optimal policy
    test_s = rng.uniform(-1.5, 1.5, size=(64, 2)).astype(np.float32)
    snap = td3.capture_actor_snap()
    pred_a = td3.eval_actor_det_batch(snap, test_s)[:, 0]
    mse = float(np.mean((pred_a - test_s[:, 0]) ** 2))
    print(f"[TD3 synth bandit] mse={mse:.4f} updates={td3.total_updates}")
    assert np.isfinite(mse) and mse < 0.08

    # Clean reset check
    td3.reset_for_novel_regime()
    assert td3.buf.count == 0 and td3.total_updates == 0 and td3.regime_steps == 0


def test_ppo_finite_difference_gradients():
    from ppo_adapt_teacher import _init_mlp_tanh, ppo_minibatch_loss_grads

    rng = np.random.default_rng(77)
    obs_dim, act_dim, h1, h2 = 4, 1, 8, 8
    bs = 16
    obs_n = rng.normal(0.0, 0.8, size=(bs, obs_dim)).astype(np.float64)
    acts = rng.normal(0.0, 0.6, size=(bs, act_dim)).astype(np.float64)
    pi_p = _init_mlp_tanh(rng, obs_dim, h1, h2, act_dim, head_gain=0.3, dtype=np.float64)
    vf_p = _init_mlp_tanh(rng, obs_dim, h1, h2, 1, head_gain=0.5, dtype=np.float64)
    log_std = np.array([-0.2], dtype=np.float64)
    old_lp = rng.normal(-1.0, 0.2, size=(bs,)).astype(np.float64)
    adv = rng.normal(0.0, 1.0, size=(bs,)).astype(np.float64)
    ret = rng.normal(0.0, 2.0, size=(bs,)).astype(np.float64)
    old_v = rng.normal(0.0, 1.0, size=(bs,)).astype(np.float64)

    _l0, pi_g, dls, vf_g = ppo_minibatch_loss_grads(
        pi_p, log_std, vf_p, obs_n, acts, old_lp, adv, ret, old_v,
        clip_range=0.2, vf_coef=0.5, ent_coef=0.01,
    )
    eps = 1e-6
    max_pi_err = 0.0
    for k in pi_p:
        arr = pi_p[k]
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        for _ in it:
            idx = it.multi_index
            orig = arr[idx]
            arr[idx] = orig + eps
            lp, _, _, _ = ppo_minibatch_loss_grads(pi_p, log_std, vf_p, obs_n, acts, old_lp, adv, ret, old_v, 0.2, 0.5, 0.01)
            arr[idx] = orig - eps
            lm, _, _, _ = ppo_minibatch_loss_grads(pi_p, log_std, vf_p, obs_n, acts, old_lp, adv, ret, old_v, 0.2, 0.5, 0.01)
            arr[idx] = orig
            max_pi_err = max(max_pi_err, abs((lp - lm) / (2.0 * eps) - pi_g[k][idx]))

    max_vf_err = 0.0
    for k in vf_p:
        arr = vf_p[k]
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        for _ in it:
            idx = it.multi_index
            orig = arr[idx]
            arr[idx] = orig + eps
            lp, _, _, _ = ppo_minibatch_loss_grads(pi_p, log_std, vf_p, obs_n, acts, old_lp, adv, ret, old_v, 0.2, 0.5, 0.01)
            arr[idx] = orig - eps
            lm, _, _, _ = ppo_minibatch_loss_grads(pi_p, log_std, vf_p, obs_n, acts, old_lp, adv, ret, old_v, 0.2, 0.5, 0.01)
            arr[idx] = orig
            max_vf_err = max(max_vf_err, abs((lp - lm) / (2.0 * eps) - vf_g[k][idx]))

    orig_ls = float(log_std[0])
    log_std[0] = orig_ls + eps
    lp, _, _, _ = ppo_minibatch_loss_grads(pi_p, log_std, vf_p, obs_n, acts, old_lp, adv, ret, old_v, 0.2, 0.5, 0.01)
    log_std[0] = orig_ls - eps
    lm, _, _, _ = ppo_minibatch_loss_grads(pi_p, log_std, vf_p, obs_n, acts, old_lp, adv, ret, old_v, 0.2, 0.5, 0.01)
    log_std[0] = orig_ls
    ls_err = abs((lp - lm) / (2.0 * eps) - float(dls[0]))

    print(f"\n[PPO FD grad check] max_pi_err={max_pi_err:.2e} max_vf_err={max_vf_err:.2e} ls_err={ls_err:.2e}")
    assert max_pi_err < 1e-4
    assert max_vf_err < 1e-4
    assert ls_err < 1e-4



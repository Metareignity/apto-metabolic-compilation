"""Generate Paper 1 figures, LaTeX tables, and summary statistics from benchmark data.

Inputs (under telemetry/):
- stage6_0_audit.jsonl
- stage6_2_fault_soak.jsonl
- stage6_2_track2_bounds.json
- stage6_3_track1_5seed.jsonl
- stage6_3_track2_5seed.jsonl
"""

from __future__ import annotations

from itertools import product
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

# Paths (relative to repo root so script is portable inside GitHub release pack)
PAPER_ROOT = Path(__file__).resolve().parent.parent
AGI_ROOT = PAPER_ROOT.parent
TEL_DIR = (PAPER_ROOT / "telemetry") if (PAPER_ROOT / "telemetry").exists() else (AGI_ROOT / "telemetry")
FIG_DIR = PAPER_ROOT / "figures"
TAB_DIR = PAPER_ROOT / "tables"

# Exact two-sided 95% Student-t critical value for df = 4 (N = 5 paired seeds)
T_CRIT_DF4_95 = 2.7764451051977987

# Colorblind-safe Okabe-Ito palette
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#111111",
    "gray": "#666666",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paired_stats(a: List[float], b: List[float], n_boot: int = 10_000, seed: int = 0) -> Dict:
    """Return mean diff, 10k paired bootstrap 95% CI, exact Student-t 95% CI (df=4),
    and exact two-sided paired sign-flip permutation p-value (2^N enumerations).
    """
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = int(diff.size)
    mean_d = float(np.mean(diff))

    # 1. Paired bootstrap 95% CI
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    boot_lo = float(np.percentile(boot_means, 2.5))
    boot_hi = float(np.percentile(boot_means, 97.5))

    # 2. Exact Student-t 95% CI (df = n - 1 = 4)
    assert n == 5, f"Expected N=5 paired samples, got {n}"
    sd = float(np.std(diff, ddof=1))
    se = sd / math.sqrt(n)
    t_lo = mean_d - T_CRIT_DF4_95 * se
    t_hi = mean_d + T_CRIT_DF4_95 * se

    # 3. Exact two-sided paired sign-flip permutation p-value (2^5 = 32 flips)
    abs_obs = abs(mean_d)
    ge_count = 0
    total_flips = 1 << n
    for signs in product((-1.0, 1.0), repeat=n):
        perm_mean = abs(float(np.mean(diff * np.asarray(signs, dtype=np.float64))))
        if perm_mean >= abs_obs - 1e-12:
            ge_count += 1
    p_exact = float(ge_count) / float(total_flips)

    return {
        "mean": mean_d,
        "boot_ci": [boot_lo, boot_hi],
        "t_ci": [t_lo, t_hi],
        "p_exact": p_exact,
        "diffs": [float(x) for x in diff],
    }


def verify_integrity(aud: List[Dict], fs: List[Dict], bnd: Dict, t1: List[Dict], t2: List[Dict]) -> Dict:
    """Validate expected row counts, thread factors, and containment summaries."""
    assert len(aud) == 5, f"Expected 5 M6.0 audit rows, got {len(aud)}"
    assert max(r["active_procs_after_exit"] for r in aud) == 0

    assert len(t1) == 25, f"Expected 25 Track 1 rows, got {len(t1)}"
    assert len(t2) == 30, f"Expected 30 Track 2 rows, got {len(t2)}"
    assert all(r["thread_factor"] >= 0.90 for r in t1), "Track 1 row with TF < 0.90"
    assert all(r["thread_factor"] >= 0.90 for r in t2), "Track 2 row with TF < 0.90"
    assert max(r["active_procs_after_exit"] for r in t1) == 0, "Track 1 leaked PID"
    assert max(r["active_procs_after_exit"] for r in t2) == 0, "Track 2 leaked PID"
    assert len({(r["agent"], int(r["seed"])) for r in t1}) == 25
    assert len({(r["agent"], int(r["seed"])) for r in t2}) == 30

    faults = [r for r in fs if r["record"] == "fault"]
    summary = [r for r in fs if r["record"] == "summary"][0]
    assert len(faults) == 20, f"Expected 20 fault rows, got {len(faults)}"
    assert summary["total_contained"] == 20 and summary["containment_rate"] == 1.0
    assert summary["host_crashes"] == 0
    assert summary["max_host_rss_delta_kb"] < 1024
    assert summary["active_pids_after_exit"] == 0
    assert all(f["contained"] and f["rolled_back_ok"] and f["active_pids_after_exit"] == 0 for f in faults)

    assert bnd["lqr_impossible_pass"] is True and bnd["ppo_learnable_pass"] is True
    assert bnd["raw_lqr_ratio"] < 0.45 and bnd["norm_lqr_ratio"] < 0.45

    return {
        "track1_rows": len(t1),
        "track1_tf_min": round(min(r["thread_factor"] for r in t1), 3),
        "track1_tf_max": round(max(r["thread_factor"] for r in t1), 3),
        "track1_sstf_min": round(min(r["steady_state_tf"] for r in t1), 3),
        "track1_sstf_max": round(max(r["steady_state_tf"] for r in t1), 3),
        "track2_rows": len(t2),
        "track2_tf_min": round(min(r["thread_factor"] for r in t2), 3),
        "track2_tf_max": round(max(r["thread_factor"] for r in t2), 3),
        "track2_sstf_min": round(min(r["steady_state_tf"] for r in t2), 3),
        "track2_sstf_max": round(max(r["steady_state_tf"] for r in t2), 3),
        "faults_contained": f"{summary['total_contained']}/{summary['total_faults_injected']}",
        "host_crashes": int(summary["host_crashes"]),
        "max_host_rss_delta_kb": int(summary["max_host_rss_delta_kb"]),
        "max_active_pids": 0,
        "bounds_raw_lqr_ratio": float(bnd["raw_lqr_ratio"]),
        "bounds_norm_lqr_ratio": float(bnd["norm_lqr_ratio"]),
    }


def compute_stats(aud: List[Dict], fs: List[Dict], bnd: Dict, t1: List[Dict], t2: List[Dict]) -> Dict:
    aud_by = {r["mode"]: r for r in aud}
    t_env = float(aud_by["EnvFloor_Dummy_100k"]["cpu_seconds"])
    t_ppo_aud = float(aud_by["PPO_1t_100k"]["cpu_seconds"])
    t_rust = float(aud_by["Pure_Rust_100k"]["cpu_seconds"])
    t_ct_only = float(aud_by["Py_ctypes_Standalone_100k"]["cpu_seconds"])
    t_ct_env = float(aud_by["Py_ctypes_Plus_Env_100k"]["cpu_seconds"])
    marginal = float(aud_by["Py_ctypes_Plus_Env_100k"]["marginal_cpu_s"])
    budget = float(aud_by["Py_ctypes_Plus_Env_100k"]["ppo_minus_env_budget_s"])

    # Track 1
    t1_agents = ["APTO-v6", "APTO-v6-NoArchive", "APTO-v6-NoCruise", "PPO", "PPO-Archive"]
    by_t1 = {ag: sorted([r for r in t1 if r["agent"] == ag], key=lambda r: int(r["seed"])) for ag in t1_agents}
    t1_agg: Dict[str, Dict] = {}
    for ag in t1_agents:
        rs = by_t1[ag]
        t1_agg[ag] = {
            "falls": (float(np.mean([r["total_falls"] for r in rs])), float(np.std([r["total_falls"] for r in rs]))),
            "cum": (float(np.mean([r["cum_reward"] for r in rs])), float(np.std([r["cum_reward"] for r in rs]))),
            "cpu": (float(np.mean([r["cpu_seconds"] for r in rs])), float(np.std([r["cpu_seconds"] for r in rs]))),
            "wall": (float(np.mean([r["wall_seconds"] for r in rs])), float(np.std([r["wall_seconds"] for r in rs]))),
            "rpc": (float(np.mean([r["rew_per_cpu_s"] for r in rs])), float(np.std([r["rew_per_cpu_s"] for r in rs]))),
            "flops": (float(np.mean([r["active_flops_per_step"] for r in rs])), float(np.std([r["active_flops_per_step"] for r in rs]))),
            "adapt": float(np.mean([100.0 * r["adapt_steps"] / r["total_steps"] for r in rs])),
            "shadow": float(np.mean([100.0 * r["shadow_steps"] / r["total_steps"] for r in rs])),
            "cruise": (float(np.mean([100.0 * r["cruise_fraction"] for r in rs])), float(np.std([100.0 * r["cruise_fraction"] for r in rs]))),
            "melts": (float(np.mean([r["melts_total"] for r in rs])), float(np.std([r["melts_total"] for r in rs]))),
            "rec": float(np.mean([r["recalls_total"] for r in rs])),
            "zwr": float(np.mean([r["zero_wake_recalls"] for r in rs])),
            "wd": float(np.mean([r.get("watchdog_demotions", 0) for r in rs])),
            "tf": float(np.mean([r["thread_factor"] for r in rs])),
            "sstf": float(np.mean([r["steady_state_tf"] for r in rs])),
            "dist_att": float(np.mean([r.get("distill_attempts", 0) for r in rs])),
            "dist_pass": float(np.mean([r.get("distill_passes", 0) for r in rs])),
            "shad_pass": float(np.mean([r.get("shadow_passes", 0) for r in rs])),
            "shad_fail": float(np.mean([r.get("shadow_fails", 0) for r in rs])),
        }

    # Exact external (vs PPO) and same-teacher (vs APTO-v6-NoCruise) t_cross from bins[]
    steps_grid = np.array([int(b["step_end"]) for b in by_t1["APTO-v6"][0]["bins"]], dtype=np.int64)
    bin_curves = {}
    for ag in t1_agents:
        mat = np.array([[float(b["cum_cpu_s"]) for b in r["bins"]] for r in by_t1[ag]], dtype=np.float64)
        bin_curves[ag] = {"mean": np.mean(mat, axis=0), "std": np.std(mat, axis=0), "raw": mat}

    def find_tcross_per_seed(ag_a: str, ag_b: str) -> List[int]:
        out = []
        for s in range(5):
            a_c = bin_curves[ag_a]["raw"][s]
            b_c = bin_curves[ag_b]["raw"][s]
            hit = next((int(steps_grid[i]) for i in range(len(steps_grid)) if a_c[i] < b_c[i]), -1)
            out.append(hit)
        return out

    def find_tcross_mean(ag_a: str, ag_b: str) -> int:
        a_m = bin_curves[ag_a]["mean"]
        b_m = bin_curves[ag_b]["mean"]
        return next((int(steps_grid[i]) for i in range(len(steps_grid)) if a_m[i] < b_m[i]), -1)

    tcross_ppo_seeds = find_tcross_per_seed("APTO-v6", "PPO")
    tcross_nc_seeds = find_tcross_per_seed("APTO-v6", "APTO-v6-NoCruise")
    tcross_ppo_mean = find_tcross_mean("APTO-v6", "PPO")
    tcross_nc_mean = find_tcross_mean("APTO-v6", "APTO-v6-NoCruise")

    # Paired bootstrap + exact Student-t + exact sign-flip permutation p-values (Track 1)
    t1_ci = {}
    for bl in ["PPO", "PPO-Archive", "APTO-v6-NoCruise", "APTO-v6-NoArchive"]:
        t1_ci[bl] = {
            "dFalls": paired_stats([r["total_falls"] for r in by_t1["APTO-v6"]], [r["total_falls"] for r in by_t1[bl]]),
            "dCPU": paired_stats([r["cpu_seconds"] for r in by_t1["APTO-v6"]], [r["cpu_seconds"] for r in by_t1[bl]]),
            "dRPC": paired_stats([r["rew_per_cpu_s"] for r in by_t1["APTO-v6"]], [r["rew_per_cpu_s"] for r in by_t1[bl]]),
            "cpu_fold": float(np.mean([r["cpu_seconds"] for r in by_t1[bl]]) / np.mean([r["cpu_seconds"] for r in by_t1["APTO-v6"]])),
            "falls_fold": float(np.mean([r["total_falls"] for r in by_t1[bl]]) / np.mean([r["total_falls"] for r in by_t1["APTO-v6"]])),
        }

    # Track 1 pure-mode bin decomposition across all 5 seeds
    adapt_bin_cpus, cruise_bin_cpus = [], []
    adapt_bin_fl, cruise_bin_fl = [], []
    for r in by_t1["APTO-v6"]:
        bs = r["bins"]
        for i, b in enumerate(bs):
            dcpu = float(b["cum_cpu_s"]) - (float(bs[i - 1]["cum_cpu_s"]) if i > 0 else 0.0)
            dfl = (float(b["cum_flops"]) - (float(bs[i - 1]["cum_flops"]) if i > 0 else 0.0)) / 2000.0
            if b["mode_frac_adapt"] == 1.0:
                adapt_bin_cpus.append(dcpu)
                adapt_bin_fl.append(dfl)
            elif b["mode_frac_cruise"] == 1.0:
                cruise_bin_cpus.append(dcpu)
                cruise_bin_fl.append(dfl)

    # Track 1 mode timeline & zero-wake recall counts per 2k bin (across 5 seeds)
    n_bins = len(steps_grid)
    tl_adapt = np.zeros((5, n_bins), dtype=np.float64)
    tl_shadow = np.zeros((5, n_bins), dtype=np.float64)
    tl_cruise = np.zeros((5, n_bins), dtype=np.float64)
    tl_zwr = np.zeros(n_bins, dtype=np.int64)
    for s_i, r in enumerate(by_t1["APTO-v6"]):
        for b in r["bins"]:
            bi = int(b["bin_idx"])
            tl_adapt[s_i, bi] = 100.0 * float(b["mode_frac_adapt"])
            tl_shadow[s_i, bi] = 100.0 * float(b["mode_frac_shadow"])
            tl_cruise[s_i, bi] = 100.0 * float(b["mode_frac_cruise"])
            tl_zwr[bi] += int(b.get("zero_wake_recalls", 0))

    # Track 2
    t2_agents = ["APTO-v6", "APTO-v6-NoArchive", "APTO-v6-NoCruise", "PPO", "PPO-Archive", "Linear-LQR-Best"]
    by_t2 = {ag: sorted([r for r in t2 if r["agent"] == ag], key=lambda r: int(r["seed"])) for ag in t2_agents}
    regimes = ["A1", "B", "C", "A2", "B2", "A3"]
    t2_agg: Dict[str, Dict] = {}
    for ag in t2_agents:
        rs = by_t2[ag]
        t2_agg[ag] = {
            "cum": (float(np.mean([r["cum_reward"] for r in rs])), float(np.std([r["cum_reward"] for r in rs]))),
            "cpu": (float(np.mean([r["cpu_seconds"] for r in rs])), float(np.std([r["cpu_seconds"] for r in rs]))),
            "wall": (float(np.mean([r["wall_seconds"] for r in rs])), float(np.std([r["wall_seconds"] for r in rs]))),
            "rpc": (float(np.mean([r["rew_per_cpu_s"] for r in rs])), float(np.std([r["rew_per_cpu_s"] for r in rs]))),
            "flops": (float(np.mean([r["active_flops_per_step"] for r in rs])), float(np.std([r["active_flops_per_step"] for r in rs]))),
            "adapt": float(np.mean([100.0 * r["adapt_steps"] / r["total_steps"] for r in rs])),
            "shadow": float(np.mean([100.0 * r["shadow_steps"] / r["total_steps"] for r in rs])),
            "cruise": (float(np.mean([100.0 * r["cruise_fraction"] for r in rs])), float(np.std([100.0 * r["cruise_fraction"] for r in rs]))),
            "melts": (float(np.mean([r["melts_total"] for r in rs])), float(np.std([r["melts_total"] for r in rs]))),
            "rec": float(np.mean([r["recalls_total"] for r in rs])),
            "zwr": float(np.mean([r["zero_wake_recalls"] for r in rs])),
            "wd": float(np.mean([r.get("watchdog_demotions", 0) for r in rs])),
            "tf": float(np.mean([r["thread_factor"] for r in rs])),
            "sstf": float(np.mean([r["steady_state_tf"] for r in rs])),
            "regimes": {
                rg: (
                    float(np.mean([r[f"ret_full_{rg}"] for r in rs])),
                    float(np.std([r[f"ret_full_{rg}"] for r in rs])),
                )
                for rg in regimes
            },
        }

    t2_ci = {}
    for bl in ["PPO", "PPO-Archive", "APTO-v6-NoCruise", "APTO-v6-NoArchive", "Linear-LQR-Best"]:
        t2_ci[bl] = {
            "dRew": paired_stats([r["cum_reward"] for r in by_t2["APTO-v6"]], [r["cum_reward"] for r in by_t2[bl]]),
            "dCPU": paired_stats([r["cpu_seconds"] for r in by_t2["APTO-v6"]], [r["cpu_seconds"] for r in by_t2[bl]]),
            "dRPC": paired_stats([r["rew_per_cpu_s"] for r in by_t2["APTO-v6"]], [r["rew_per_cpu_s"] for r in by_t2[bl]]),
            "cpu_fold": float(np.mean([r["cpu_seconds"] for r in by_t2[bl]]) / np.mean([r["cpu_seconds"] for r in by_t2["APTO-v6"]])),
        }

    # Exact 3-mode Amdahl calculations (f_adapt + f_shadow + f_cruise = 1; ceiling = 1 / f_adapt)
    fa1 = t1_agg["APTO-v6"]["adapt"] / 100.0
    fs1 = t1_agg["APTO-v6"]["shadow"] / 100.0
    fc1 = t1_agg["APTO-v6"]["cruise"][0] / 100.0
    fa2 = t2_agg["APTO-v6"]["adapt"] / 100.0
    fs2 = t2_agg["APTO-v6"]["shadow"] / 100.0
    fc2 = t2_agg["APTO-v6"]["cruise"][0] / 100.0

    t1_cpu_alg_speedup = (t1_agg["APTO-v6-NoCruise"]["cpu"][0] - t_env) / (t1_agg["APTO-v6"]["cpu"][0] - t_env)
    t1_flops_speedup = t1_agg["APTO-v6-NoCruise"]["flops"][0] / t1_agg["APTO-v6"]["flops"][0]
    t2_cpu_speedup = t2_agg["APTO-v6-NoCruise"]["cpu"][0] / t2_agg["APTO-v6"]["cpu"][0]
    t2_flops_speedup = t2_agg["APTO-v6-NoCruise"]["flops"][0] / t2_agg["APTO-v6"]["flops"][0]

    # Fault soak breakdown
    faults = [r for r in fs if r["record"] == "fault"]
    fs_summary = [r for r in fs if r["record"] == "summary"][0]
    fc_stats = {}
    for fc in ["access_violation", "infinite_loop", "ram_bomb", "nan_inject"]:
        fl = [r for r in faults if r["fault_class"] == fc]
        recs = [float(r["recovery_ms"]) for r in fl]
        fc_stats[fc] = {
            "tier": fl[0]["tier"],
            "code": fl[0]["exit_code_hex"],
            "n": len(fl),
            "contained": sum(1 for r in fl if r["contained"]),
            "min_ms": min(recs),
            "max_ms": max(recs),
            "mean_ms": float(np.mean(recs)),
        }

    return {
        "m60": {
            "t_env": t_env,
            "t_ppo": t_ppo_aud,
            "t_rust": t_rust,
            "t_ct_env": t_ct_env,
            "t_ct_only": t_ct_only,
            "marginal": marginal,
            "budget": budget,
            "marginal_speedup": budget / marginal,
            "standalone_speedup": budget / t_ct_only,
            "p50_rust_us": float(aud_by["Pure_Rust_100k"]["rust_us_per_tick"]),
            "p50_ct_env_ms": float(aud_by["Py_ctypes_Plus_Env_100k"]["p50_ms"]),
            "p99_ct_env_ms": float(aud_by["Py_ctypes_Plus_Env_100k"]["p99_ms"]),
        },
        "steps_grid": steps_grid,
        "bin_curves": bin_curves,
        "by_t1": by_t1,
        "by_t2": by_t2,
        "t1_timeline": {
            "adapt_mean": np.mean(tl_adapt, axis=0),
            "shadow_mean": np.mean(tl_shadow, axis=0),
            "cruise_mean": np.mean(tl_cruise, axis=0),
            "zwr_counts": tl_zwr,
        },
        "t1_agg": t1_agg,
        "t1_ci": t1_ci,
        "t1_tcross": {
            "vs_ppo_seeds": tcross_ppo_seeds,
            "vs_ppo_mean": tcross_ppo_mean,
            "vs_nocruise_seeds": tcross_nc_seeds,
            "vs_nocruise_mean": tcross_nc_mean,
        },
        "t1_bin_decomp": {
            "adapt_bins_n": len(adapt_bin_cpus),
            "adapt_s_per_2k": float(np.mean(adapt_bin_cpus)),
            "adapt_flops_per_step": float(np.mean(adapt_bin_fl)),
            "cruise_bins_n": len(cruise_bin_cpus),
            "cruise_s_per_2k": float(np.mean(cruise_bin_cpus)),
            "cruise_flops_per_step": float(np.mean(cruise_bin_fl)),
        },
        "t2_agg": t2_agg,
        "t2_ci": t2_ci,
        "t2_b_lead": t2_agg["APTO-v6"]["regimes"]["B"][0] / max(t2_agg["PPO"]["regimes"]["B"][0], 1e-6),
        "t2_b2_lead": t2_agg["APTO-v6"]["regimes"]["B2"][0] / max(t2_agg["PPO"]["regimes"]["B2"][0], 1e-6),
        "amdahl": {
            "f_adapt_1": fa1,
            "f_shadow_1": fs1,
            "f_cruise_1": fc1,
            "f_nonadapt_1": fs1 + fc1,
            "ceil1": 1.0 / fa1,
            "t1_cpu_total_speedup": t1_agg["APTO-v6-NoCruise"]["cpu"][0] / t1_agg["APTO-v6"]["cpu"][0],
            "t1_cpu_alg_speedup": t1_cpu_alg_speedup,
            "t1_flops_speedup": t1_flops_speedup,
            "f_adapt_2": fa2,
            "f_shadow_2": fs2,
            "f_cruise_2": fc2,
            "f_nonadapt_2": fs2 + fc2,
            "ceil2": 1.0 / fa2,
            "t2_cpu_total_speedup": t2_cpu_speedup,
            "t2_flops_speedup": t2_flops_speedup,
            "t1_ppo_over_nocruise": t1_agg["PPO"]["cpu"][0] / t1_agg["APTO-v6-NoCruise"]["cpu"][0],
            "t2_ppo_over_nocruise": t2_agg["PPO"]["cpu"][0] / t2_agg["APTO-v6-NoCruise"]["cpu"][0],
        },
        "faults": {"summary": fs_summary, "by_class": fc_stats},
        "bounds": bnd,
    }


def make_fig1_architecture() -> None:
    """Figure 1: Focused APTO-v6 lifecycle (Python learning -> In-VM Verify -> Rust-VM cruise + archive).
    Standalone Tier-2 OS sandbox prototype is documented separately in Appendix D.
    """
    fig, ax = plt.subplots(figsize=(11.2, 4.95))
    ax.set_xlim(0, 12.1)
    ax.set_ylim(0, 5.55)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111", title_y_off=0.15, body_y_off=-0.28):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.55, zorder=2,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - title_y_off, title, ha="center", va="top",
                fontsize=8.65, fontweight="bold", color=title_color, linespacing=1.18, zorder=3)
        ax.text(x + w / 2, y + h / 2 + body_y_off, body, ha="center", va="center",
                fontsize=7.3, color="#222222", linespacing=1.35, zorder=3)

    def arrow(x1, y1, x2, y2, label="", col="#333333", ls="-", rad=0.0, lpos=None, lcol=None, lbg="white"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=col, linestyle=ls, linewidth=1.45, zorder=4,
        )
        ax.add_patch(arr)
        if label:
            lx, ly = lpos if lpos is not None else ((x1 + x2) / 2, (y1 + y2) / 2 + 0.20)
            ax.text(lx, ly, label, ha="center", va="center", fontsize=6.9, fontweight="bold",
                    color=lcol if lcol else col,
                    bbox=dict(boxstyle="round,pad=0.14", fc=lbg, ec="none", alpha=0.96), zorder=5)

    ax.text(6.05, 5.33, "APTO-v6 Metabolic Compilation Lifecycle",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color=OI["black"])

    # L-shaped dashed boundary around Rust-VM execution, verification, monitor, and archive
    l_pts = [
        (5.16, 4.38), (11.88, 4.38), (11.88, 0.14),
        (2.86, 0.14), (2.86, 1.66), (5.16, 1.66),
    ]
    os_l = Polygon(
        l_pts, closed=True, facecolor="#F4F8FB", edgecolor=OI["blue"],
        linewidth=1.5, linestyle="--", joinstyle="round", zorder=1,
    )
    ax.add_patch(os_l)
    ax.text(8.52, 4.24, "Native Rust Reflex & Monitor Boundary (Zero Learner Wakeups)",
            ha="center", va="top", fontsize=7.65, fontweight="bold", color=OI["blue"], zorder=2)

    # Row 1: Main lifecycle pipeline
    box(0.22, 2.38, 2.04, 1.62,
        "ADAPT\n(Plastic Learner)",
        "Pure-NumPy PPO [64, 64]\nOnline learning on novel\nregimes (noise-free μ(s)\nfor distillation targets)",
        "#FFF4E5", OI["orange"], "#8A5200")

    box(2.68, 2.38, 2.08, 1.62,
        "PTGE Compiler\n(Pareto Select)",
        "Linear · Algebraic · Split\nCompact tanh MLP\n≤ 128 ops · ≤ 32 consts\nHeld-out NMSE ≤ 0.08",
        "#F5EEF8", OI["purple"], "#6C3483")

    box(5.38, 2.38, 1.94, 1.62,
        "In-VM Verify\n(Pre-Promote)",
        "Disposable Rust-VM handle\nParity check (< 1e-4)\nExtreme ±1e6 & clip gate\nNaN / Inf trap",
        "#EBF5FB", OI["blue"], "#004E7C")

    box(7.68, 2.38, 1.84, 1.62,
        "SHADOW_VERIFY\n(Live Trial)",
        "500–600 steps (aligned)\n≥ 88% teacher return/step\nFall cap + 0 VM faults\nNo archive save yet",
        "#E8F8F5", OI["green"], "#00694C")

    box(9.88, 2.38, 1.78, 1.62,
        "FULL_CRUISE\n(Rust-VM Bytecode)",
        "Interpreted bounded VM\n0.125s / 100k ticks (pure)\n87.7× standalone / 137.2×\nmarginal; learner parked",
        "#E8F6F3", OI["green"], "#005940")

    # Row 2 inside Rust boundary: Always-on sensor + Archive
    box(3.10, 0.30, 3.38, 1.18,
        "Decoupled Rust DynMonitor (Always-On)",
        "Peak-var floor · jump skipping · 14/16 trimmed linear\nZero-change persistence check (blocks blurry/±act)\nActive in ADAPT, SHADOW_VERIFY & FULL_CRUISE",
        "#FDEDEC", OI["vermilion"], "#963E00", title_y_off=0.15, body_y_off=-0.18)

    box(7.32, 0.30, 3.48, 1.18,
        "8-Slot Skill Archive (Zero-Wake Recall)",
        "Pre-allocated (mon_w, obs_mu/std, prog, consts)\nPer-slot saved baseline · recall blacklist\nHot-swaps inside Rust with 0 learner wakeups",
        "#EAF2F8", OI["blue"], "#004E7C", title_y_off=0.15, body_y_off=-0.18)

    # Forward arrows along Row 1
    arrow(2.28, 3.19, 2.66, 3.19)
    arrow(4.78, 3.19, 5.36, 3.19)
    arrow(7.34, 3.19, 7.66, 3.19)
    arrow(9.54, 3.19, 9.86, 3.19, label="pass", col=OI["green"], lpos=(9.70, 3.44))

    # Reject arrow cleanly ABOVE dashed boundary
    ax.plot([8.60, 8.60, 1.24, 1.24], [4.02, 4.76, 4.76, 4.08], color=OI["gray"], ls="--", lw=1.45, zorder=4)
    arrow(1.24, 4.14, 1.24, 4.02, col=OI["gray"], ls="-")
    ax.text(4.92, 4.76, "shadow reject / cooldown", ha="center", va="center", fontsize=7.1, fontweight="bold",
            color=OI["gray"], bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.96), zorder=5)

    # FULL_CRUISE -> DynMonitor
    ax.plot([10.34, 10.34, 5.62], [2.36, 1.88, 1.88], color=OI["vermilion"], lw=1.45, zorder=4)
    arrow(5.62, 1.88, 5.62, 1.50, col=OI["vermilion"], ls="-")
    ax.text(6.92, 1.88, "every tick: (obs, act, obs')", ha="center", va="center", fontsize=6.85,
            fontweight="bold", color=OI["vermilion"],
            bbox=dict(boxstyle="round,pad=0.13", fc="#F4F8FB", ec="none", alpha=0.98), zorder=5)

    # Save slot arrow crossing cleanly under orange bus
    arrow(8.60, 2.36, 8.60, 1.50, label="save slot", col=OI["green"], ls=":", lpos=(9.14, 2.10), lbg="#F4F8FB")
    ax.plot([8.60, 8.60], [1.82, 1.94], color="#F4F8FB", lw=4.0, zorder=4.2)
    ax.plot([8.46, 8.74], [1.88, 1.88], color=OI["vermilion"], lw=1.45, zorder=4.5)

    # DynMonitor -> Archive probe arrow
    arrow(6.50, 0.89, 7.30, 0.89, label="probe", col=OI["vermilion"], lpos=(6.90, 1.13), lbg="#F4F8FB")

    # Archive -> FULL_CRUISE zero-wake hot-swap arrow
    arrow(10.82, 1.08, 11.12, 2.36, label="zero-wake\nhot-swap", col=OI["blue"], rad=0.18, lpos=(11.42, 1.72), lbg="#F4F8FB")

    # Novel shift / Watchdog demote back to ADAPT
    arrow(3.08, 1.05, 1.24, 2.36, label="regime-shift trigger /\nWatchdog demote + reset",
          col=OI["vermilion"], ls="-", rad=-0.16, lpos=(1.62, 1.38), lbg="white")

    fig.tight_layout(pad=0.22)
    for stem in ("fig1_architecture_lifecycle", "fig3_architecture_lifecycle"):
        fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_crossover_amdahl(st: Dict) -> None:
    """Figure 2: (A) Silicon Crossover, (B) Exact 3-mode Amdahl's Law (ceiling = 1 / f_adapt)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.1, 4.4), gridspec_kw={"width_ratios": [1.26, 1.0]})

    # Panel A: Track 1 Silicon Crossover Curve
    x_k = st["steps_grid"] / 1000.0
    series = [
        ("PPO-Archive", "PPO-Archive (SB3+Mon+Arch)", OI["purple"], "--", 1.8),
        ("PPO", "PPO (untouched SB3)", OI["vermilion"], "-", 2.0),
        ("APTO-v6-NoCruise", "APTO-v6-NoCruise (same teacher)", OI["orange"], "-.", 1.9),
        ("APTO-v6-NoArchive", "APTO-v6-NoArchive", OI["sky"], ":", 2.0),
        ("APTO-v6", "APTO-v6 (ours, 85.4% cruise)", OI["blue"], "-", 2.4),
    ]
    for flip_k in (20, 35, 50, 65, 80):
        ax1.axvline(flip_k, color="#bbbbbb", linestyle="--", linewidth=0.9, zorder=0)
    for lbl, x_pos in [("A1", 10), ("B", 27.5), ("C", 42.5), ("A2", 57.5), ("B2", 72.5), ("A3", 90)]:
        ax1.text(x_pos, 105.0, lbl, ha="center", va="center", fontsize=7.6, color="#444444", fontweight="bold")

    for ag, label, col, ls, lw in series:
        m = st["bin_curves"][ag]["mean"]
        s = st["bin_curves"][ag]["std"]
        ax1.plot(x_k, m, color=col, linestyle=ls, linewidth=lw, label=label, zorder=3)
        ax1.fill_between(x_k, np.maximum(0.0, m - s), m + s, color=col, alpha=0.14, linewidth=0, zorder=2)

    tc_ppo = st["t1_tcross"]["vs_ppo_mean"]
    tc_nc = st["t1_tcross"]["vs_nocruise_mean"]
    if tc_ppo > 0:
        idx_p = int(tc_ppo // 2000 - 1)
        yp = st["bin_curves"]["APTO-v6"]["mean"][idx_p]
        ax1.scatter([tc_ppo / 1000.0], [yp], color=OI["vermilion"], s=40, zorder=6, edgecolor="white", linewidth=0.9)
        ax1.annotate(
            f"$t_{{\\mathrm{{cross}}}}$ vs. PPO: {tc_ppo // 1000}k steps",
            xy=(tc_ppo / 1000.0, yp),
            xytext=(3.2, 34.0),
            fontsize=7.5,
            color=OI["vermilion"],
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.05, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=OI["vermilion"], alpha=0.97, lw=0.8),
            zorder=7,
        )
    if tc_nc > 0:
        idx_n = int(tc_nc // 2000 - 1)
        yn = st["bin_curves"]["APTO-v6"]["mean"][idx_n]
        ax1.scatter([tc_nc / 1000.0], [yn], color=OI["orange"], s=40, zorder=6, edgecolor="white", linewidth=0.9)
        ax1.annotate(
            f"$t_{{\\mathrm{{cross}}}}$ vs. NoCruise: {tc_nc // 1000}k steps",
            xy=(tc_nc / 1000.0, yn),
            xytext=(24.0, -7.8),
            fontsize=7.5,
            color="#9A6700",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=OI["orange"], lw=1.05, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=OI["orange"], alpha=0.97, lw=0.8),
            zorder=7,
        )

    ax1.axhline(0.0, color="#dddddd", linewidth=0.7, zorder=0)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-13, 110)
    ax1.set_xlabel("Environment Steps (thousands)")
    ax1.set_ylabel("Cumulative OS CPU-Seconds (1t Job Object)")
    ax1.set_title("(A) Track 1 Silicon Crossover (5-seed Mean ± 1 SD)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), frameon=True, framealpha=0.96, edgecolor="#dddddd")
    ax1.grid(axis="y", color="#eeeeee", linewidth=0.7)

    # Panel B: Exact 3-mode Amdahl's Law: ceiling = 1 / f_adapt = 1 / (1 - (f_cruise + f_shadow))
    g_grid = np.linspace(0.0, 0.90, 200)
    ax2.plot(g_grid * 100.0, 1.0 / (1.0 - g_grid), color=OI["black"], linewidth=2.0, linestyle="-",
             label=r"Exact ceiling $1/f_{\mathrm{adapt}}$")
    ax2.fill_between(g_grid * 100.0, 1.0, 1.0 / (1.0 - g_grid), color="#eeeeee", alpha=0.55)

    am = st["amdahl"]
    g1p = am["f_nonadapt_1"] * 100.0
    g2p = am["f_nonadapt_2"] * 100.0
    ax2.scatter([g1p], [am["t1_flops_speedup"]], color=OI["green"], s=78, marker="^", edgecolor="white", linewidth=0.8,
                zorder=5, label=f"Track 1 FLOPs speedup ({am['t1_flops_speedup']:.2f}×)")
    ax2.scatter([g1p], [am["t1_cpu_alg_speedup"]], color=OI["blue"], s=78, marker="o", edgecolor="white", linewidth=0.8,
                zorder=5, label=f"Track 1 alg. OS CPU ({am['t1_cpu_alg_speedup']:.2f}×, env-sub.)")
    ax2.scatter([g1p], [am["t1_cpu_total_speedup"]], color=OI["sky"], s=66, marker="s", edgecolor="white", linewidth=0.8,
                zorder=5, label=f"Track 1 total OS CPU ({am['t1_cpu_total_speedup']:.2f}×)")

    ax2.scatter([g2p], [am["t2_flops_speedup"]], color=OI["green"], s=68, marker="^", edgecolor="white", linewidth=0.8, zorder=5)
    ax2.scatter([g2p], [am["t2_cpu_total_speedup"]], color=OI["vermilion"], s=68, marker="o", edgecolor="white", linewidth=0.8,
                zorder=5, label=f"Track 2 total OS CPU ({am['t2_cpu_total_speedup']:.2f}×)")

    ax2.annotate(
        f"Track 1 ($f_{{\\mathrm{{adapt}}}}$={100*am['f_adapt_1']:.1f}%)\nceiling {am['ceil1']:.2f}×",
        xy=(g1p, am["t1_flops_speedup"]),
        xytext=(48.0, 6.85),
        fontsize=7.6,
        color=OI["black"],
        arrowprops=dict(arrowstyle="->", color=OI["gray"], lw=0.9),
    )
    ax2.annotate(
        f"Track 2 ($f_{{\\mathrm{{adapt}}}}$={100*am['f_adapt_2']:.1f}%)\nFLOPs {am['t2_flops_speedup']:.2f}× (ceil {am['ceil2']:.2f}×)",
        xy=(g2p, am["t2_flops_speedup"]),
        xytext=(27.5, 2.35),
        fontsize=7.4,
        color=OI["black"],
        arrowprops=dict(arrowstyle="->", color=OI["gray"], lw=0.9),
    )

    ax2.set_xlim(0, 92)
    ax2.set_ylim(0.5, 10.2)
    ax2.set_xlabel(r"Non-Adapt Reflex Fraction $f_{\mathrm{cruise}} + f_{\mathrm{shadow}}$ (%)")
    ax2.set_ylabel("Same-Teacher Speedup vs. APTO-v6-NoCruise (×)")
    ax2.set_title("(B) Three-Mode Amdahl's Law Validation")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=7.4)
    ax2.grid(axis="both", color="#eeeeee", linewidth=0.7)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_metabolic_crossover.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_metabolic_crossover.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_track2_faults(st: Dict) -> None:
    """Figure 3: (A) Track 2 Non-LQR returns, (B) Live Win32 OS & VM fault containment."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={"width_ratios": [1.22, 1.0]})

    regimes = ["A1", "B", "C", "A2", "B2", "A3"]
    x = np.arange(len(regimes))
    w = 0.20
    plot_ags = [
        ("APTO-v6", "APTO-v6 (ours)", OI["blue"]),
        ("PPO", "PPO (untouched SB3)", OI["vermilion"]),
        ("PPO-Archive", "PPO-Archive", OI["purple"]),
        ("Linear-LQR-Best", "Linear-LQR-Best", OI["gray"]),
    ]
    for i, (ag, lbl, col) in enumerate(plot_ags):
        means = [st["t2_agg"][ag]["regimes"][rg][0] for rg in regimes]
        stds = [st["t2_agg"][ag]["regimes"][rg][1] for rg in regimes]
        ax1.bar(
            x + (i - 1.5) * w, means, width=w, color=col, edgecolor="white", linewidth=0.5,
            yerr=stds, capsize=2.2, error_kw={"elinewidth": 0.9, "ecolor": "#333333"}, label=lbl, zorder=3,
        )

    for bi, tag in [(1, f"{st['t2_b_lead']:.2f}× vs PPO"), (4, f"{st['t2_b2_lead']:.2f}× vs PPO")]:
        ax1.axvspan(bi - 0.45, bi + 0.45, color=OI["orange"], alpha=0.10, zorder=1)
        ax1.text(bi, 355, f"inv.\n{tag}", ha="center", va="top", fontsize=7.0, color="#8A5200", fontweight="bold")

    ax1.axhline(0.0, color="#333333", linewidth=0.8, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontweight="bold")
    ax1.set_ylabel("Mean Episode Return (5-seed ± 1 SD)")
    ax1.set_title("(A) Track 2 Non-LQR Continual Adaptation")
    ax1.set_ylim(-60, 368)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4,
        frameon=True, framealpha=0.96, edgecolor="#dddddd", fontsize=7.5, columnspacing=1.0, handletextpad=0.45,
    )
    ax1.grid(axis="y", color="#eeeeee", linewidth=0.7, zorder=0)

    fc_order = [
        ("nan_inject", "NaN / Inf\n(Tier-1 VM, 0x00000002)", OI["green"]),
        ("access_violation", "MMU Access Viol.\n(Tier-2 OS, 0xC0000005)", OI["blue"]),
        ("ram_bomb", "64 MB Commit Cap\n(Tier-2 OS, 0xC0000017)", OI["orange"]),
        ("infinite_loop", "50 ms Job Watchdog\n(Tier-2 OS, 0xDEADC0DE)", OI["vermilion"]),
    ]
    y = np.arange(len(fc_order))
    means_ms, cols, lbls = [], [], []
    for fc, lbl, col in fc_order:
        d = st["faults"]["by_class"][fc]
        m_val = d["mean_ms"] if d["max_ms"] > 0 else 0.75
        means_ms.append(m_val)
        cols.append(col)
        lbls.append(lbl)

    ax2.barh(y, means_ms, height=0.56, color=cols, edgecolor="white", linewidth=0.6, zorder=3)
    for yi, (fc, _, _) in zip(y, fc_order):
        d = st["faults"]["by_class"][fc]
        if d["max_ms"] > 0:
            ax2.errorbar(
                d["mean_ms"], yi,
                xerr=[[d["mean_ms"] - d["min_ms"]], [d["max_ms"] - d["mean_ms"]]],
                fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3.5, zorder=4,
            )
    for yi, (fc, _, _) in zip(y, fc_order):
        d = st["faults"]["by_class"][fc]
        txt = (
            f"{d['contained']}/{d['n']}  ({d['min_ms']:.2f}–{d['max_ms']:.2f} ms)"
            if d["max_ms"] > 0
            else f"{d['contained']}/{d['n']}  (0.000 ms, in-VM)"
        )
        ax2.text(max(d["max_ms"], 0.5) + 1.4, yi, txt, va="center", ha="left", fontsize=7.8, fontweight="bold", color="#222222")

    fsum = st["faults"]["summary"]
    ax2.text(
        0.97, 0.08,
        f"100k ticks in {fsum['soak_wall_s']:.3f}s\n"
        f"Contained: {fsum['total_contained']}/{fsum['total_faults_injected']} (100%)\n"
        f"Host crashes: {fsum['host_crashes']}\n"
        f"Max RSS Δ: +{fsum['max_host_rss_delta_kb']} KB\n"
        f"Active PIDs: {fsum['active_pids_after_exit']}",
        transform=ax2.transAxes,
        ha="right", va="bottom",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FB", ec=OI["blue"], lw=0.9),
    )

    ax2.set_yticks(y)
    ax2.set_yticklabels(lbls, fontsize=8.0)
    ax2.set_xlim(0, 84)
    ax2.set_xlabel("Fault Containment & Recovery Latency (ms, mean + min–max)")
    ax2.set_title("(B) Live Win32 OS & VM Fault Containment")
    ax2.grid(axis="x", color="#eeeeee", linewidth=0.7, zorder=0)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig2_nonlqr_and_faults.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_nonlqr_and_faults.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Clean standalone Track 2 non-LQR figure (no fault soak panel mixed in)
    fig2, ax = plt.subplots(figsize=(6.8, 3.6))
    for i, (ag, lbl, col) in enumerate(plot_ags):
        means = [st["t2_agg"][ag]["regimes"][rg][0] for rg in regimes]
        stds = [st["t2_agg"][ag]["regimes"][rg][1] for rg in regimes]
        ax.bar(
            x + (i - 1.5) * w, means, width=w, color=col, edgecolor="white", linewidth=0.5,
            yerr=stds, capsize=2.2, error_kw={"elinewidth": 0.9, "ecolor": "#333333"}, label=lbl, zorder=3,
        )
    for bi, tag in [(1, f"{st['t2_b_lead']:.2f}× vs PPO"), (4, f"{st['t2_b2_lead']:.2f}× vs PPO")]:
        ax.axvspan(bi - 0.45, bi + 0.45, color=OI["orange"], alpha=0.10, zorder=1)
        ax.text(bi, 355, f"inv.\n{tag}", ha="center", va="top", fontsize=7.3, color="#8A5200", fontweight="bold")
    ax.axhline(0.0, color="#333333", linewidth=0.8, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontweight="bold")
    ax.set_ylabel("Mean Episode Return (5-seed ± 1 SD)")
    ax.set_title("Track 2: Underactuated Nonlinear Pendulum (Per-Regime Return)")
    ax.set_ylim(-60, 368)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4,
        frameon=True, framealpha=0.96, edgecolor="#dddddd", fontsize=7.6, columnspacing=1.0, handletextpad=0.45,
    )
    ax.grid(axis="y", color="#eeeeee", linewidth=0.7, zorder=0)
    fig2.tight_layout()
    fig2.savefig(FIG_DIR / "fig2_track2_returns.pdf", bbox_inches="tight")
    fig2.savefig(FIG_DIR / "fig2_track2_returns.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)


def make_fig4_timeline_and_breakdown(st: Dict) -> None:
    """Figure 4: (A) Track 1 Sleep/Wake metabolic timeline (0->100k, 5-seed mean) + ZWR markers,
    (B) Track 1 vs. Track 2 OS CPU speedup decomposition (Framework vs. Compilation).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15), gridspec_kw={"width_ratios": [1.30, 1.0]})

    # Panel A: Stepped 100% stacked bar / area timeline across 50 x 2k-step bins
    x_left = (st["steps_grid"] - 2000.0) / 1000.0
    tl = st["t1_timeline"]
    c_m = tl["cruise_mean"]
    s_m = tl["shadow_mean"]
    a_m = tl["adapt_mean"]
    zwr = tl["zwr_counts"]

    # Crisp 2k-wide stacked bars with zero gaps read cleanly as a continuous timeline
    bw = 2.0
    ax1.bar(x_left, c_m, width=bw, align="edge", color=OI["green"], alpha=0.86, edgecolor="none",
            label=f"FULL_CRUISE ({st['t1_agg']['APTO-v6']['cruise'][0]:.1f}%)", zorder=2)
    ax1.bar(x_left, s_m, bottom=c_m, width=bw, align="edge", color=OI["blue"], alpha=0.92, edgecolor="none",
            label=f"SHADOW_VERIFY ({st['t1_agg']['APTO-v6']['shadow']:.1f}%)", zorder=2)
    ax1.bar(x_left, a_m, bottom=c_m + s_m, width=bw, align="edge", color=OI["orange"], alpha=0.90, edgecolor="none",
            label=f"ADAPT ({st['t1_agg']['APTO-v6']['adapt']:.1f}%)", zorder=2)

    for flip_k in (20, 35, 50, 65, 80):
        ax1.axvline(flip_k, color="#222222", linestyle="--", linewidth=0.95, alpha=0.72, zorder=4)
    for lbl, x_pos in [("A1", 10), ("B", 27.5), ("C", 42.5), ("A2", 57.5), ("B2", 72.5), ("A3", 90)]:
        ax1.text(x_pos, 105.0, lbl, ha="center", va="center", fontsize=7.8, color="#333333", fontweight="bold")

    # Mark exact bins with zero-wake archive recalls (total across 5 seeds)
    zwr_xs, zwr_ys, zwr_txts = [], [], []
    for bi, cnt in enumerate(zwr):
        if cnt > 0:
            xc = (st["steps_grid"][bi] - 1000.0) / 1000.0
            zwr_xs.append(xc)
            zwr_ys.append(93.0)
            zwr_txts.append(f"{cnt}/5")
    if zwr_xs:
        ax1.scatter(zwr_xs, zwr_ys, marker="D", s=54, color=OI["blue"], edgecolor="white", linewidth=1.0,
                    label="Zero-wake recalls (ZWR)", zorder=6)
        for xc, yc, txt in zip(zwr_xs, zwr_ys, zwr_txts):
            ax1.text(xc + 0.0, yc - 9.5, txt, ha="center", va="top", fontsize=6.9, fontweight="bold",
                     color="#003E63", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=OI["blue"], lw=0.7, alpha=0.95), zorder=7)

    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 111)
    ax1.set_xlabel("Environment Steps (thousands)")
    ax1.set_ylabel("Mean Time in Mode (%)")
    ax1.set_title("(A) Track 1 Sleep/Wake Timeline (5-seed Mean)")
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4,
        frameon=True, framealpha=0.96, edgecolor="#dddddd", fontsize=7.2, columnspacing=0.85, handletextpad=0.4,
    )
    ax1.grid(axis="y", color="#ffffff", alpha=0.25, linewidth=0.6, zorder=3)

    # Panel B: OS CPU Speedup Decomposition (Track 1 vs. Track 2)
    t1_ppo = st["t1_agg"]["PPO"]["cpu"][0]
    t1_nc = st["t1_agg"]["APTO-v6-NoCruise"]["cpu"][0]
    t1_ap = st["t1_agg"]["APTO-v6"]["cpu"][0]
    t2_ppo = st["t2_agg"]["PPO"]["cpu"][0]
    t2_nc = st["t2_agg"]["APTO-v6-NoCruise"]["cpu"][0]
    t2_ap = st["t2_agg"]["APTO-v6"]["cpu"][0]
    t_env1 = st["m60"]["t_env"]

    # Y positions with clean visual gap separating Track 1 and Track 2
    ys = np.array([5.0, 4.15, 3.30, 1.90, 1.05, 0.20])
    vals = [t1_ppo, t1_nc, t1_ap, t2_ppo, t2_nc, t2_ap]
    cols = [OI["vermilion"], OI["orange"], OI["blue"], OI["vermilion"], OI["orange"], OI["blue"]]
    ylbls = [
        "T1: PPO (SB3)",
        "T1: NoCruise",
        "T1: APTO-v6",
        "T2: PPO (SB3)",
        "T2: NoCruise",
        "T2: APTO-v6",
    ]
    bars = ax2.barh(ys, vals, height=0.62, color=cols, edgecolor="white", linewidth=0.6, zorder=3)
    # Mark measured Track 1 MuJoCo EnvFloor (3.22s) only on Track 1 bars
    for yi in ys[:3]:
        ax2.barh([yi], [t_env1], height=0.62, color="#222222", alpha=0.22, edgecolor="none", zorder=4)
    ax2.plot([], [], color="#222222", alpha=0.28, lw=6, label=f"Track 1 EnvFloor ({t_env1:.1f} s)")

    for bar, v in zip(bars, vals):
        ax2.text(v + 1.4, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f} s",
                 va="center", ha="left", fontsize=7.6, fontweight="bold", color="#222222")

    # Crisp fold-reduction callouts placed directly in whitespace
    ax2.text(101.0, 4.58, f"2.54×\nframework", ha="right", va="center", fontsize=6.9, color="#8A3B00", fontweight="bold")
    ax2.text(101.0, 3.40, f"2.35× compile\n(5.97× total)", ha="right", va="center", fontsize=6.9, color="#004E7C", fontweight="bold")
    ax2.text(101.0, 1.48, f"3.77×\nframework", ha="right", va="center", fontsize=6.9, color="#8A3B00", fontweight="bold")
    ax2.text(101.0, 0.30, f"1.07× compile\n(4.03× total, n.s.)", ha="right", va="center", fontsize=6.9, color="#004E7C", fontweight="bold")

    ax2.axhline(2.60, color="#dddddd", linestyle="-", linewidth=0.9, zorder=1)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(ylbls, fontsize=7.9, fontweight="bold")
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Mean OS CPU-Seconds (100k steps, 1t Job Object)")
    ax2.set_title("(B) Where the Speedup Comes From")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1,
               frameon=True, framealpha=0.96, edgecolor="#dddddd", fontsize=7.3)
    ax2.grid(axis="x", color="#eeeeee", linewidth=0.7, zorder=0)

    fig.tight_layout(w_pad=2.3)
    fig.savefig(FIG_DIR / "fig4_timeline_and_breakdown.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_timeline_and_breakdown.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_tables_and_manifest(st: Dict, integ: Dict) -> None:
    t1 = st["t1_agg"]
    t1c = st["t1_ci"]
    t2 = st["t2_agg"]
    t2c = st["t2_ci"]
    m = st["m60"]
    fs = st["faults"]

    def pm(tup, dec=1, comma=False):
        fmt = f"{{:,.{dec}f}}" if comma else f"{{:.{dec}f}}"
        return f"{fmt.format(tup[0])} $\\pm$ {fmt.format(tup[1])}"

    t1_rows = []
    for ag in ["APTO-v6", "APTO-v6-NoArchive", "APTO-v6-NoCruise", "PPO", "PPO-Archive"]:
        a = t1[ag]
        t1_rows.append(
            f"\\mbox{{\\texttt{{{ag}}}}} & {pm(a['falls'], 1, True)} & {pm(a['cum'], 1, True)} & "
            f"{pm(a['cpu'], 2)} & {pm(a['rpc'], 1, True)} & {a['flops'][0]:,.0f} & "
            f"{a['cruise'][0]:.1f}\\% & {a['rec']:.1f}/{a['zwr']:.1f} & {a['wd']:.1f} & {a['tf']:.3f} \\\\"
        )

    t1_ci_rows = []
    for bl in ["PPO", "PPO-Archive", "APTO-v6-NoCruise", "APTO-v6-NoArchive"]:
        c = t1c[bl]
        df = c["dFalls"]
        dc = c["dCPU"]
        dr = c["dRPC"]
        t1_ci_rows.append(
            f"vs.\\ \\mbox{{\\texttt{{{bl}}}}} & "
            f"{df['mean']:+,.1f} [{df['boot_ci'][0]:+,.1f}, {df['boot_ci'][1]:+,.1f}] & "
            f"[{df['t_ci'][0]:+,.1f}, {df['t_ci'][1]:+,.1f}] & {df['p_exact']:.4f} & "
            f"{dc['mean']:+.2f} [{dc['boot_ci'][0]:+.2f}, {dc['boot_ci'][1]:+.2f}] & "
            f"[{dc['t_ci'][0]:+.2f}, {dc['t_ci'][1]:+.2f}] & {dc['p_exact']:.4f} & "
            f"{c['cpu_fold']:.2f}$\\times$ \\\\"
        )

    t2_rows = []
    for ag in ["APTO-v6", "APTO-v6-NoArchive", "APTO-v6-NoCruise", "PPO", "PPO-Archive", "Linear-LQR-Best"]:
        a = t2[ag]
        b_ret = a["regimes"]["B"][0]
        b2_ret = a["regimes"]["B2"][0]
        t2_rows.append(
            f"\\mbox{{\\texttt{{{ag}}}}} & {pm(a['cum'], 1, True)} & {b_ret:.1f} / {b2_ret:.1f} & "
            f"{pm(a['cpu'], 2)} & {pm(a['rpc'], 1, True)} & {a['flops'][0]:,.0f} & "
            f"{a['cruise'][0]:.1f}\\% & {a['rec']:.1f}/{a['zwr']:.1f} & {a['tf']:.3f} \\\\"
        )

    t2_ci_rows = []
    for bl in ["PPO", "PPO-Archive", "APTO-v6-NoCruise", "APTO-v6-NoArchive", "Linear-LQR-Best"]:
        c = t2c[bl]
        dr = c["dRew"]
        dc = c["dCPU"]
        t2_ci_rows.append(
            f"vs.\\ \\mbox{{\\texttt{{{bl}}}}} & "
            f"{dr['mean']:+,.1f} [{dr['boot_ci'][0]:+,.1f}, {dr['boot_ci'][1]:+,.1f}] & "
            f"[{dr['t_ci'][0]:+,.1f}, {dr['t_ci'][1]:+,.1f}] & {dr['p_exact']:.4f} & "
            f"{dc['mean']:+.2f} [{dc['boot_ci'][0]:+.2f}, {dc['boot_ci'][1]:+.2f}] & "
            f"[{dc['t_ci'][0]:+.2f}, {dc['t_ci'][1]:+.2f}] & {dc['p_exact']:.4f} & "
            f"{c['cpu_fold']:.2f}$\\times$ \\\\"
        )

    # Appendix C: Per-seed breakdown tables (exact verbatim rows from locked JSONLs)
    pseed_t1_rows = []
    for ag in ["APTO-v6", "APTO-v6-NoArchive", "APTO-v6-NoCruise", "PPO", "PPO-Archive"]:
        for r in st["by_t1"][ag]:
            sd = int(r["seed"])
            stag = f"{sd}*" if sd == 0 else str(sd)
            pseed_t1_rows.append(
                f"\\mbox{{\\texttt{{{ag}}}}} & {stag} & {int(r['total_falls']):,} & {r['cum_reward']:,.1f} & "
                f"{r['cpu_seconds']:.2f} & {100.0 * r['cruise_fraction']:.1f}\\% & "
                f"{int(r.get('recalls_total', 0))}/{int(r.get('zero_wake_recalls', 0))} & "
                f"{int(r.get('watchdog_demotions', 0))} & {r['thread_factor']:.3f} \\\\"
            )

    pseed_t2_rows = []
    for ag in ["APTO-v6", "APTO-v6-NoArchive", "APTO-v6-NoCruise", "PPO", "PPO-Archive", "Linear-LQR-Best"]:
        for r in st["by_t2"][ag]:
            sd = int(r["seed"])
            stag = f"{sd}*" if sd == 0 else str(sd)
            pseed_t2_rows.append(
                f"\\mbox{{\\texttt{{{ag}}}}} & {stag} & {r['cum_reward']:,.1f} & "
                f"{r['ret_full_B']:.1f} / {r['ret_full_B2']:.1f} & {r['cpu_seconds']:.2f} & "
                f"{100.0 * r['cruise_fraction']:.1f}\\% & "
                f"{int(r.get('recalls_total', 0))}/{int(r.get('zero_wake_recalls', 0))} & "
                f"{int(r.get('watchdog_demotions', 0))} & {r['thread_factor']:.3f} \\\\"
            )

    fc = fs["by_class"]
    fsum = fs["summary"]
    tex_main = "\n".join([
        "% Generated by scripts/make_paper1_artifacts.py.",
        "",
        "% Table 1: Single-threaded cruising cost breakdown",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Single-threaded cruising cost breakdown (100k steps, \\texttt{InvertedPendulum-v5}).}",
        "\\label{tab:silicon_faults}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Benchmark Mode (100k ticks) & OS CPU (s) & Wall (s) & p50 Latency \\\\",
        "\\midrule",
        f"\\mbox{{\\texttt{{EnvFloor\\_Dummy\\_100k}}}} & {m['t_env']:.3f} & 3.378 & 0.0239\\,ms \\\\",
        f"\\mbox{{\\texttt{{PPO\\_1t\\_100k}}}} (budget: {m['budget']:.3f}\\,s) & {m['t_ppo']:.3f} & 68.408 & 0.4026\\,ms \\\\",
        f"\\mbox{{\\texttt{{Pure\\_Rust\\_100k}}}} (49 ops) & {m['t_rust']:.3f} & 0.153 & {m['p50_rust_us']:.3f}\\,$\\mu$s \\\\",
        f"\\mbox{{\\texttt{{Py\\_ctypes\\_Standalone\\_100k}}}} & {m['t_ct_only']:.3f} & 0.832 & 0.0035\\,ms \\\\",
        f"\\mbox{{\\texttt{{Py\\_ctypes\\_Plus\\_Env\\_100k}}}} & {m['t_ct_env']:.3f} & 3.881 & {m['p50_ct_env_ms']:.4f}\\,ms \\\\",
        f"Marginal cruise vs.\\ PPO budget & {m['marginal']:.3f} & --- & {m['marginal_speedup']:.1f}$\\times$ \\\\",
        f"Standalone cruise vs.\\ PPO budget & {m['t_ct_only']:.3f} & --- & {m['standalone_speedup']:.1f}$\\times$ \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
        "% Table 2: Track 1 (InvertedPendulum-v5, 100k, 1t, seeds 0..4)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 1 (\\texttt{InvertedPendulum-v5}, 100k steps, 5 abrupt flips, single-threaded Win32 Job Object metering, seeds 0--4, Mean $\\pm$ SD). All 25 runs satisfy $\\mathrm{TF}\\in[0.919, 0.990]$ and $\\mathrm{ActivePIDs}=0$. Rec/ZWR: archive recalls / zero-wake recalls; WD: Watchdog demotions; TF: CPU/Wall thread factor.}",
        "\\label{tab:track1}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        "Agent & Falls $\\downarrow$ & CumRew $\\uparrow$ & OS CPU (s) $\\downarrow$ & Rew/CPU-s $\\uparrow$ & FLOPs/step & Cruise\\% & Rec/ZWR & WD & TF \\\\",
        "\\midrule",
        *t1_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
        "% Table 3: Track 1 paired bootstrap, exact Student-t CIs, and exact sign-flip p-values",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 1 paired differences (\\texttt{APTO-v6} minus baseline, $N=5$): 10{,}000-resample paired bootstrap 95\\% CI, exact paired Student-$t$ 95\\% CI ($\\mathrm{df}=4$), and exact two-sided paired sign-flip permutation $p$-value ($2^5=32$ flips; minimum achievable two-sided $p=0.0625$).}",
        "\\label{tab:track1_ci}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Contrast & $\\Delta$Falls [Boot 95\\% CI] & $t$ 95\\% CI & $p_{\\mathrm{perm}}$ & $\\Delta$CPU (s) [Boot 95\\% CI] & $t$ 95\\% CI & $p_{\\mathrm{perm}}$ & CPU Fold \\\\",
        "\\midrule",
        *t1_ci_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
        "% Table 4: Track 2 (UnderactuatedPend-v6, 100k, 1t, seeds 0..4)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 2 (\\texttt{UnderactuatedPend-v6}, best clipped-affine ratio \\texttt{raw\\_r=0.417}, 100k steps, single-threaded, seeds 0--4, Mean $\\pm$ SD). $B/B_2$ denote polarity-inverted regimes ($\\mathrm{act}=-1$). All 30 runs satisfy $\\mathrm{TF}\\in[0.966, 0.998]$ and $\\mathrm{ActivePIDs}=0$. Note: SB3 PPO FLOPs reflect tracker default \\texttt{n\\_epochs=6}; true 10-epoch FLOPs are $\\approx$543{,}668/step (see Section~\\ref{sec:exp}).}",
        "\\label{tab:track2}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Agent & CumRew $\\uparrow$ & $B$ / $B_2$ & OS CPU (s) $\\downarrow$ & Rew/CPU-s $\\uparrow$ & FLOPs/step & Cruise\\% & Rec/ZWR & TF \\\\",
        "\\midrule",
        *t2_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
        "% Table 5: Track 2 paired bootstrap, exact Student-t CIs, and exact sign-flip p-values",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 2 paired differences (\\texttt{APTO-v6} minus baseline, $N=5$): 10{,}000-resample paired bootstrap 95\\% CI, exact paired Student-$t$ 95\\% CI ($\\mathrm{df}=4$), and exact two-sided paired sign-flip permutation $p$-value ($2^5=32$ flips; minimum $p=0.0625$).}",
        "\\label{tab:track2_ci}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Contrast & $\\Delta$CumRew [Boot 95\\% CI] & $t$ 95\\% CI & $p_{\\mathrm{perm}}$ & $\\Delta$CPU (s) [Boot 95\\% CI] & $t$ 95\\% CI & $p_{\\mathrm{perm}}$ & CPU Fold \\\\",
        "\\midrule",
        *t2_ci_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
    ])

    tex_perseed = "\n".join([
        "% Generated by scripts/make_paper1_artifacts.py (Appendix C per-seed tables).",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Per-seed Track 1 results (\\texttt{InvertedPendulum-v5}, 100k steps, 1t). Asterisk (*) marks development seed~0; seeds 1--4 are unseen held-out evaluation seeds.}",
        "\\label{tab:perseed_t1}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\resizebox{0.92\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Agent & Seed & Falls $\\downarrow$ & CumRew $\\uparrow$ & OS CPU (s) $\\downarrow$ & Cruise\\% & Rec/ZWR & WD & TF \\\\",
        "\\midrule",
        *pseed_t1_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Per-seed Track 2 results (\\texttt{UnderactuatedPend-v6}, 100k steps, 1t). Asterisk (*) marks development seed~0; seeds 1--4 are unseen held-out evaluation seeds.}",
        "\\label{tab:perseed_t2}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\resizebox{0.92\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Agent & Seed & CumRew $\\uparrow$ & $B$ / $B_2$ & OS CPU (s) $\\downarrow$ & Cruise\\% & Rec/ZWR & WD & TF \\\\",
        "\\midrule",
        *pseed_t2_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
    ])

    tex_sandbox = "\n".join([
        "% Generated by scripts/make_paper1_artifacts.py (Appendix D sandbox table).",
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Standalone out-of-process OS sandbox soak (100k ticks in 0.457\\,s, max RSS $\\Delta=+536$\\,KB, 0 host crashes, \\texttt{ActivePIDs=0}).}",
        "\\label{tab:sandbox_soak}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Fault Class (Exit Code) & Contained & Recovery (ms) & Host Crash \\\\",
        "\\midrule",
        f"\\mbox{{\\texttt{{access\\_violation}}}} (\\texttt{{{fc['access_violation']['code']}}}) & {fc['access_violation']['contained']}/{fc['access_violation']['n']} & {fc['access_violation']['min_ms']:.2f}--{fc['access_violation']['max_ms']:.2f} & 0 \\\\",
        f"\\mbox{{\\texttt{{infinite\\_loop}}}} (\\texttt{{{fc['infinite_loop']['code']}}}) & {fc['infinite_loop']['contained']}/{fc['infinite_loop']['n']} & {fc['infinite_loop']['min_ms']:.2f}--{fc['infinite_loop']['max_ms']:.2f} & 0 \\\\",
        f"\\mbox{{\\texttt{{ram\\_bomb}}}} (\\texttt{{{fc['ram_bomb']['code']}}}) & {fc['ram_bomb']['contained']}/{fc['ram_bomb']['n']} & {fc['ram_bomb']['min_ms']:.2f}--{fc['ram_bomb']['max_ms']:.2f} & 0 \\\\",
        f"\\mbox{{\\texttt{{nan\\_inject}}}} (in-VM / \\texttt{{{fc['nan_inject']['code']}}}) & {fc['nan_inject']['contained']}/{fc['nan_inject']['n']} & {fc['nan_inject']['min_ms']:.3f} & 0 \\\\",
        "\\midrule",
        f"Total (100k ticks, {fsum['soak_wall_s']:.3f}\\,s) & {fsum['total_contained']}/{fsum['total_faults_injected']} & max {fsum['max_recovery_ms']:.2f} & {fsum['host_crashes']} \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
    ])

    (TAB_DIR / "paper1_tables.tex").write_text(tex_main, encoding="utf-8")
    (TAB_DIR / "paper1_perseed_tables.tex").write_text(tex_perseed, encoding="utf-8")
    (TAB_DIR / "paper1_sandbox_table.tex").write_text(tex_sandbox, encoding="utf-8")

    # Cross-check key headline tokens across main tables + Appendix D sandbox table
    expected_tokens = [
        "307.2", "99,692.8", "6,067.1", "1,177.6", "98,822.4",
        "2,631.7", "9,650.6", "64.359", "87.7", "137.2",
        "Linear-LQR-Best",
    ]
    expected_sb = ["0xC0000005", "0xDEADC0DE", "0xC0000017", "0x00000002", "20/20", "+536"]
    missing = [tok for tok in expected_tokens if tok not in tex_main] + [tok for tok in expected_sb if tok not in tex_sandbox]
    assert not missing, f"Missing expected tokens in tables: {missing}"
    assert "PP0" not in tex_main and "64.3598" not in tex_main and "0xDEADCODE" not in tex_main

    manifest = {
        "integrity": integ,
        "m60": st["m60"],
        "track1_tcross": st["t1_tcross"],
        "track1_bin_decomp": st["t1_bin_decomp"],
        "track1_summary": {
            ag: {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}
            for ag, d in st["t1_agg"].items()
        },
        "track1_ci": {
            bl: {
                k: (v if isinstance(v, dict) else v)
                for k, v in d.items()
            }
            for bl, d in st["t1_ci"].items()
        },
        "track2_summary": {
            ag: {
                k: (
                    {rk: list(rv) for rk, rv in v.items()} if k == "regimes"
                    else (list(v) if isinstance(v, tuple) else v)
                )
                for k, v in d.items()
            }
            for ag, d in st["t2_agg"].items()
        },
        "track2_ci": st["t2_ci"],
        "track2_b_lead_vs_ppo": st["t2_b_lead"],
        "track2_b2_lead_vs_ppo": st["t2_b2_lead"],
        "amdahl": st["amdahl"],
        "faults": st["faults"],
        "tex_crosscheck_missing": missing,
    }
    (TAB_DIR / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    aud = load_jsonl(TEL_DIR / "stage6_0_audit.jsonl")
    fs = load_jsonl(TEL_DIR / "stage6_2_fault_soak.jsonl")
    bnd = json.loads((TEL_DIR / "stage6_2_track2_bounds.json").read_text(encoding="utf-8"))
    t1 = load_jsonl(TEL_DIR / "stage6_3_track1_5seed.jsonl")
    t2 = load_jsonl(TEL_DIR / "stage6_3_track2_5seed.jsonl")

    integ = verify_integrity(aud, fs, bnd, t1, t2)
    st = compute_stats(aud, fs, bnd, t1, t2)

    make_fig1_architecture()
    make_fig2_crossover_amdahl(st)
    make_fig3_track2_faults(st)
    make_fig4_timeline_and_breakdown(st)
    make_tables_and_manifest(st, integ)

    print("[OK] All integrity checks passed (0 mismatches)")
    print(f"M6.0: standalone={st['m60']['standalone_speedup']:.1f}x marginal={st['m60']['marginal_speedup']:.1f}x")
    print(f"T1 t_cross vs PPO: mean={st['t1_tcross']['vs_ppo_mean']} per_seed={st['t1_tcross']['vs_ppo_seeds']}")
    print(f"T1 t_cross vs NoCruise: mean={st['t1_tcross']['vs_nocruise_mean']} per_seed={st['t1_tcross']['vs_nocruise_seeds']}")
    am = st["amdahl"]
    print(f"Amdahl T1: f_adapt={100*am['f_adapt_1']:.2f}% f_shadow={100*am['f_shadow_1']:.2f}% f_cruise={100*am['f_cruise_1']:.2f}% ceil={am['ceil1']:.2f}x total_cpu={am['t1_cpu_total_speedup']:.2f}x alg_cpu={am['t1_cpu_alg_speedup']:.2f}x flops={am['t1_flops_speedup']:.2f}x")
    print(f"Amdahl T2: f_adapt={100*am['f_adapt_2']:.2f}% f_shadow={100*am['f_shadow_2']:.2f}% f_cruise={100*am['f_cruise_2']:.2f}% ceil={am['ceil2']:.2f}x total_cpu={am['t2_cpu_total_speedup']:.2f}x flops={am['t2_flops_speedup']:.2f}x")
    print(f"T1/T2 Framework overhead PPO/NoCruise: T1={am['t1_ppo_over_nocruise']:.2f}x T2={am['t2_ppo_over_nocruise']:.2f}x")
    print(f"T1 p_perm: vs PPO falls={st['t1_ci']['PPO']['dFalls']['p_exact']:.4f} cpu={st['t1_ci']['PPO']['dCPU']['p_exact']:.4f} | vs NoCruise falls={st['t1_ci']['APTO-v6-NoCruise']['dFalls']['p_exact']:.4f} cpu={st['t1_ci']['APTO-v6-NoCruise']['dCPU']['p_exact']:.4f}")
    print(f"T2 p_perm: vs PPO rew={st['t2_ci']['PPO']['dRew']['p_exact']:.4f} cpu={st['t2_ci']['PPO']['dCPU']['p_exact']:.4f} | vs NoCruise cpu={st['t2_ci']['APTO-v6-NoCruise']['dCPU']['p_exact']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

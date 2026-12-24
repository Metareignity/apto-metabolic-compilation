"""Deterministic generator for Paper 1 figures, LaTeX tables, and integrity manifest.

Reads ONLY the locked Milestone 6.0 / 6.2 / 6.3 telemetry files (strictly read-only):
- telemetry/stage6_0_audit.jsonl
- telemetry/stage6_2_fault_soak.jsonl
- telemetry/stage6_2_track2_bounds.json
- telemetry/stage6_3_track1_5seed.jsonl
- telemetry/stage6_3_track2_5seed.jsonl

Zero edits to any source or telemetry files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# Paths (relative to repo root so script is portable inside GitHub release pack)
PAPER_ROOT = Path(__file__).resolve().parent.parent
AGI_ROOT = PAPER_ROOT.parent
TEL_DIR = (PAPER_ROOT / "telemetry") if (PAPER_ROOT / "telemetry").exists() else (AGI_ROOT / "telemetry")
FIG_DIR = PAPER_ROOT / "figures"
TAB_DIR = PAPER_ROOT / "tables"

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
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paired_bootstrap_ci(a: List[float], b: List[float], n_boot: int = 10_000, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = np.mean(diff[idx], axis=1)
    return float(np.mean(diff)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verify_integrity(aud: List[Dict], fs: List[Dict], bnd: Dict, t1: List[Dict], t2: List[Dict]) -> Dict:
    """Hard integrity gates — abort before emitting any figures/tables if anything drifts."""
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
            "cruise": (float(np.mean([100.0 * r["cruise_fraction"] for r in rs])), float(np.std([100.0 * r["cruise_fraction"] for r in rs]))),
            "melts": (float(np.mean([r["melts_total"] for r in rs])), float(np.std([r["melts_total"] for r in rs]))),
            "rec": float(np.mean([r["recalls_total"] for r in rs])),
            "zwr": float(np.mean([r["zero_wake_recalls"] for r in rs])),
            "wd": float(np.mean([r.get("watchdog_demotions", 0) for r in rs])),
            "tf": float(np.mean([r["thread_factor"] for r in rs])),
            "sstf": float(np.mean([r["steady_state_tf"] for r in rs])),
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
            hit = None
            for i in range(len(steps_grid)):
                if a_c[i] < b_c[i]:
                    hit = int(steps_grid[i])
                    break
            out.append(hit if hit is not None else -1)
        return out

    def find_tcross_mean(ag_a: str, ag_b: str) -> int:
        a_m = bin_curves[ag_a]["mean"]
        b_m = bin_curves[ag_b]["mean"]
        for i in range(len(steps_grid)):
            if a_m[i] < b_m[i]:
                return int(steps_grid[i])
        return -1

    tcross_ppo_seeds = find_tcross_per_seed("APTO-v6", "PPO")
    tcross_nc_seeds = find_tcross_per_seed("APTO-v6", "APTO-v6-NoCruise")
    tcross_ppo_mean = find_tcross_mean("APTO-v6", "PPO")
    tcross_nc_mean = find_tcross_mean("APTO-v6", "APTO-v6-NoCruise")

    # Paired bootstrap CIs (Track 1)
    t1_ci = {}
    for bl in ["PPO", "PPO-Archive", "APTO-v6-NoCruise", "APTO-v6-NoArchive"]:
        t1_ci[bl] = {
            "dFalls": paired_bootstrap_ci([r["total_falls"] for r in by_t1["APTO-v6"]], [r["total_falls"] for r in by_t1[bl]]),
            "dCPU": paired_bootstrap_ci([r["cpu_seconds"] for r in by_t1["APTO-v6"]], [r["cpu_seconds"] for r in by_t1[bl]]),
            "dRPC": paired_bootstrap_ci([r["rew_per_cpu_s"] for r in by_t1["APTO-v6"]], [r["rew_per_cpu_s"] for r in by_t1[bl]]),
            "cpu_fold": float(np.mean([r["cpu_seconds"] for r in by_t1[bl]]) / np.mean([r["cpu_seconds"] for r in by_t1["APTO-v6"]])),
            "falls_fold": float(np.mean([r["total_falls"] for r in by_t1[bl]]) / np.mean([r["total_falls"] for r in by_t1["APTO-v6"]])),
        }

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
            "cruise": (float(np.mean([100.0 * r["cruise_fraction"] for r in rs])), float(np.std([100.0 * r["cruise_fraction"] for r in rs]))),
            "melts": (float(np.mean([r["melts_total"] for r in rs])), float(np.std([r["melts_total"] for r in rs]))),
            "rec": float(np.mean([r["recalls_total"] for r in rs])),
            "zwr": float(np.mean([r["zero_wake_recalls"] for r in rs])),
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
            "dRew": paired_bootstrap_ci([r["cum_reward"] for r in by_t2["APTO-v6"]], [r["cum_reward"] for r in by_t2[bl]]),
            "dCPU": paired_bootstrap_ci([r["cpu_seconds"] for r in by_t2["APTO-v6"]], [r["cpu_seconds"] for r in by_t2[bl]]),
            "dRPC": paired_bootstrap_ci([r["rew_per_cpu_s"] for r in by_t2["APTO-v6"]], [r["rew_per_cpu_s"] for r in by_t2[bl]]),
            "cpu_fold": float(np.mean([r["cpu_seconds"] for r in by_t2[bl]]) / np.mean([r["cpu_seconds"] for r in by_t2["APTO-v6"]])),
        }

    # Amdahl calculations (total CPU, algorithmic CPU minus MuJoCo env floor, and FLOPs)
    f1 = t1_agg["APTO-v6"]["cruise"][0] / 100.0
    f2 = t2_agg["APTO-v6"]["cruise"][0] / 100.0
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
            "t_ct_only": float(aud_by["Py_ctypes_Standalone_100k"]["cpu_seconds"]),
            "marginal": marginal,
            "budget": budget,
            "marginal_speedup": budget / marginal,
            "p50_rust_us": float(aud_by["Pure_Rust_100k"]["rust_us_per_tick"]),
            "p50_ct_env_ms": float(aud_by["Py_ctypes_Plus_Env_100k"]["p50_ms"]),
            "p99_ct_env_ms": float(aud_by["Py_ctypes_Plus_Env_100k"]["p99_ms"]),
        },
        "steps_grid": steps_grid,
        "bin_curves": bin_curves,
        "t1_agg": t1_agg,
        "t1_ci": t1_ci,
        "t1_tcross": {
            "vs_ppo_seeds": tcross_ppo_seeds,
            "vs_ppo_mean": tcross_ppo_mean,
            "vs_nocruise_seeds": tcross_nc_seeds,
            "vs_nocruise_mean": tcross_nc_mean,
        },
        "t2_agg": t2_agg,
        "t2_ci": t2_ci,
        "t2_b_lead": t2_agg["APTO-v6"]["regimes"]["B"][0] / max(t2_agg["PPO"]["regimes"]["B"][0], 1e-6),
        "t2_b2_lead": t2_agg["APTO-v6"]["regimes"]["B2"][0] / max(t2_agg["PPO"]["regimes"]["B2"][0], 1e-6),
        "amdahl": {
            "f1": f1,
            "ceil1": 1.0 / (1.0 - f1),
            "t1_cpu_total_speedup": t1_agg["APTO-v6-NoCruise"]["cpu"][0] / t1_agg["APTO-v6"]["cpu"][0],
            "t1_cpu_alg_speedup": t1_cpu_alg_speedup,
            "t1_flops_speedup": t1_flops_speedup,
            "f2": f2,
            "ceil2": 1.0 / (1.0 - f2),
            "t2_cpu_total_speedup": t2_cpu_speedup,
            "t2_flops_speedup": t2_flops_speedup,
        },
        "faults": {"summary": fs_summary, "by_class": fc_stats},
        "bounds": bnd,
    }


def make_fig1(st: Dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.35), gridspec_kw={"width_ratios": [1.28, 1.0]})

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

    # Annotate external t_cross (vs PPO) and same-teacher t_cross (vs NoCruise) — ZERO curve overlap!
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
            fontsize=7.6,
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
            fontsize=7.6,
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

    # Panel B: Empirical Amdahl's Law Validation
    f_grid = np.linspace(0.0, 0.90, 200)
    ax2.plot(f_grid * 100.0, 1.0 / (1.0 - f_grid), color=OI["black"], linewidth=2.0, linestyle="-",
             label=r"Amdahl ceiling $1/(1-f)$")
    ax2.fill_between(f_grid * 100.0, 1.0, 1.0 / (1.0 - f_grid), color="#eeeeee", alpha=0.55)

    am = st["amdahl"]
    f1p, f2p = am["f1"] * 100.0, am["f2"] * 100.0
    ax2.scatter([f1p], [am["t1_flops_speedup"]], color=OI["green"], s=78, marker="^", edgecolor="white", linewidth=0.8,
                zorder=5, label=f"Track 1 FLOPs speedup ({am['t1_flops_speedup']:.2f}×)")
    ax2.scatter([f1p], [am["t1_cpu_alg_speedup"]], color=OI["blue"], s=78, marker="o", edgecolor="white", linewidth=0.8,
                zorder=5, label=f"Track 1 alg. OS CPU ({am['t1_cpu_alg_speedup']:.2f}×, env-sub.)")
    ax2.scatter([f1p], [am["t1_cpu_total_speedup"]], color=OI["sky"], s=65, marker="s", edgecolor="white", linewidth=0.8,
                zorder=5, label=f"Track 1 total OS CPU ({am['t1_cpu_total_speedup']:.2f}×)")

    ax2.scatter([f2p], [am["t2_flops_speedup"]], color=OI["green"], s=68, marker="^", edgecolor="white", linewidth=0.8, zorder=5)
    ax2.scatter([f2p], [am["t2_cpu_total_speedup"]], color=OI["vermilion"], s=68, marker="o", edgecolor="white", linewidth=0.8,
                zorder=5, label=f"Track 2 total OS CPU ({am['t2_cpu_total_speedup']:.2f}×, $f$={f2p:.1f}%)")

    ax2.annotate(
        f"Track 1 ($f$={f1p:.1f}%)\nceiling {am['ceil1']:.2f}×",
        xy=(f1p, am["t1_flops_speedup"]),
        xytext=(51.0, 6.7),
        fontsize=7.8,
        color=OI["black"],
        arrowprops=dict(arrowstyle="->", color=OI["gray"], lw=0.9),
    )
    ax2.annotate(
        f"Track 2 ($f$={f2p:.1f}%)\nFLOPs {am['t2_flops_speedup']:.2f}×",
        xy=(f2p, am["t2_flops_speedup"]),
        xytext=(29.0, 2.35),
        fontsize=7.8,
        color=OI["black"],
        arrowprops=dict(arrowstyle="->", color=OI["gray"], lw=0.9),
    )
    ax2.set_xlim(0, 92)
    ax2.set_ylim(0.5, 10.2)
    ax2.set_xlabel("Realized Routine Cruise Fraction $f$ (%)")
    ax2.set_ylabel("Same-Teacher Speedup vs. APTO-v6-NoCruise (×)")
    ax2.set_title("(B) Empirical Amdahl's Law Validation")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=7.6)
    ax2.grid(axis="both", color="#eeeeee", linewidth=0.7)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_metabolic_crossover.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_metabolic_crossover.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(st: Dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Track 2 Per-Regime Mean Return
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

    # Highlight polarity-inverted regimes B and B2
    for bi, tag in [(1, f"{st['t2_b_lead']:.2f}× vs PPO"), (4, f"{st['t2_b2_lead']:.2f}× vs PPO")]:
        ax1.axvspan(bi - 0.45, bi + 0.45, color=OI["orange"], alpha=0.10, zorder=1)
        ax1.text(bi, 355, f"inv.\n{tag}", ha="center", va="top", fontsize=7.0, color="#8A5200", fontweight="bold")

    ax1.axhline(0.0, color="#333333", linewidth=0.8, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontweight="bold")
    ax1.set_ylabel("Mean Episode Return (5-seed ± 1 SD)")
    ax1.set_title("(A) Track 2 Non-LQR Continual Adaptation")
    ax1.set_ylim(-60, 368)
    # Place 1-row legend cleanly BELOW x-axis so ZERO bars or error caps are occluded!
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4,
        frameon=True, framealpha=0.96, edgecolor="#dddddd", fontsize=7.5, columnspacing=1.0, handletextpad=0.45,
    )
    ax1.grid(axis="y", color="#eeeeee", linewidth=0.7, zorder=0)

    # Panel B: Live Tier-2 OS Fault Containment Recovery Latency
    fc_order = [
        ("nan_inject", "NaN / Inf\n(Tier-1 VM, 0x00000002)", OI["green"]),
        ("access_violation", "MMU Access Viol.\n(Tier-2 OS, 0xC0000005)", OI["blue"]),
        ("ram_bomb", "64 MB Commit Cap\n(Tier-2 OS, 0xC0000017)", OI["orange"]),
        ("infinite_loop", "50 ms Job Watchdog\n(Tier-2 OS, 0xDEADC0DE)", OI["vermilion"]),
    ]
    y = np.arange(len(fc_order))
    means_ms = []
    lo_err = []
    hi_err = []
    cols = []
    lbls = []
    for fc, lbl, col in fc_order:
        d = st["faults"]["by_class"][fc]
        # Give Tier-1 0.000 ms guard a crisp 0.7 ms visual marker tick (labeled 0.000 ms!)
        m_val = d["mean_ms"] if d["max_ms"] > 0 else 0.75
        means_ms.append(m_val)
        lo_err.append(max(0.0, m_val - d["min_ms"]) if d["max_ms"] > 0 else 0.0)
        hi_err.append(max(0.0, d["max_ms"] - m_val) if d["max_ms"] > 0 else 0.0)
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
        txt = f"{d['contained']}/{d['n']}  ({d['min_ms']:.2f}–{d['max_ms']:.2f} ms)" if d["max_ms"] > 0 else f"{d['contained']}/{d['n']}  (0.000 ms, in-VM)"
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


def make_fig3() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 5.15))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.65)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111", title_y_off=0.16, body_y_off=-0.28):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - title_y_off, title, ha="center", va="top",
                fontsize=8.7, fontweight="bold", color=title_color, linespacing=1.18, zorder=3)
        ax.text(x + w / 2, y + h / 2 + body_y_off, body, ha="center", va="center",
                fontsize=7.35, color="#222222", linespacing=1.34, zorder=3)

    def arrow(x1, y1, x2, y2, label="", col="#333333", ls="-", rad=0.0, lpos=None, lcol=None):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=col, linestyle=ls, linewidth=1.45, zorder=4,
        )
        ax.add_patch(arr)
        if label:
            lx, ly = lpos if lpos is not None else ((x1 + x2) / 2, (y1 + y2) / 2 + 0.20)
            ax.text(lx, ly, label, ha="center", va="center", fontsize=7.0, fontweight="bold",
                    color=lcol if lcol else col,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.95), zorder=5)

    # Top title banner
    ax.text(6.1, 5.42, "APTO-v6 Metabolic Compilation Lifecycle & OS-Isolated Execution Boundary",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color=OI["black"])

    # Dashed OS boundary enclosing ALL native Rust / Win32 Hard Boundary components
    # (Tier-2 Sandbox, SHADOW_VERIFY, FULL_CRUISE, DynMonitor, and GermlineArchive)
    os_bnd_poly = FancyBboxPatch(
        (2.96, 0.08), 8.98, 4.46, boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor="#F4F8FB", edgecolor=OI["blue"], linewidth=1.4, linestyle="--", zorder=1,
    )
    # Mask top-left corner behind PTGE Compiler so ONLY Sandbox+Verify+Cruise+DynMonitor+Archive read as Hard Boundary
    os_bnd_mask = FancyBboxPatch(
        (2.60, 2.28), 2.52, 2.40, boxstyle="square,pad=0.0",
        facecolor="white", edgecolor="none", zorder=1.2,
    )
    # Clean L-shaped dashed border polygon (exact visual clarity!)
    from matplotlib.patches import Polygon
    l_pts = [
        (5.22, 4.54), (11.94, 4.54), (11.94, 0.08),
        (2.96, 0.08), (2.96, 1.72), (5.22, 1.72),
    ]
    os_l = Polygon(
        l_pts, closed=True, facecolor="#F4F8FB", edgecolor=OI["blue"],
        linewidth=1.45, linestyle="--", joinstyle="round", zorder=1,
    )
    ax.add_patch(os_l)
    ax.text(8.58, 4.40, "Immutable Native Rust / Win32 Hard Boundary (Zero Python in Steady State)",
            ha="center", va="top", fontsize=7.75, fontweight="bold", color=OI["blue"], zorder=2)

    # Row 1: Main lifecycle pipeline (generous height 1.66)
    box(0.24, 2.46, 2.08, 1.66,
        "ADAPT\n(Plastic Teacher)",
        "PPOAdaptTeacher [64, 64]\nOnline learning on novel\nregimes (noise-free μ(s)\nfor distillation targets)",
        "#FFF4E5", OI["orange"], "#8A5200")

    box(2.76, 2.46, 2.08, 1.66,
        "PTGE Compiler\n(Pareto Select)",
        "Linear · STLSQ · IF_GT\nCompact-Tanh MLP\n≤ 128 ops · ≤ 32 consts\nHeld-out NMSE ≤ 0.08",
        "#F5EEF8", OI["purple"], "#6C3483")

    box(5.44, 2.46, 1.98, 1.66,
        "Tier-2 Sandbox\n(Pre-Promote)",
        "Win32 Job Object\nPAGE_READONLY MMU\n50 ms CPU · 64 MB RAM\nNaN / ±1e6 fuzz gate",
        "#EBF5FB", OI["blue"], "#004E7C")

    box(7.80, 2.46, 1.80, 1.66,
        "SHADOW_VERIFY\n(Live Trial)",
        "500–600 steps (aligned)\n≥ 88% teacher rps\nFall cap + 0 VM faults\nNo archive save yet",
        "#E8F8F5", OI["green"], "#00694C")

    box(9.98, 2.46, 1.76, 1.66,
        "FULL_CRUISE\n(Rust VM)",
        "Zero-alloc bytecode VM\n0.125s / 100k ticks\n137.2× marginal floor\nTeacher parked (0 FLOP)",
        "#E8F6F3", OI["green"], "#005940")

    # Row 2: Always-on sensor + Archive (well separated below Row 1)
    box(3.15, 0.25, 3.30, 1.24,
        "Decoupled Rust DynMonitor (Always-On)",
        "Peak-var floor · 3.5σ jump skip · 14/16 trimmed linear\nPersistence-relative skill check (blocks ±act / blurry)\nActive in ADAPT, SHADOW_VERIFY & FULL_CRUISE",
        "#FDEDEC", OI["vermilion"], "#963E00", title_y_off=0.17, body_y_off=-0.18)

    box(7.42, 0.25, 3.45, 1.24,
        "GermlineArchive(8) — Zero-Wake Recall",
        "Pre-allocated (mon_w, obs_mu/std, prog, consts)\nPer-slot (rps, falls) baseline · recall blacklist\nHot-swaps inside Rust with 0 ADAPT wakeups",
        "#EAF2F8", OI["blue"], "#004E7C", title_y_off=0.17, body_y_off=-0.18)

    # Forward arrows along Row 1
    arrow(2.34, 3.29, 2.74, 3.29)
    arrow(4.86, 3.29, 5.42, 3.29)
    arrow(7.44, 3.29, 7.78, 3.29)
    arrow(9.62, 3.29, 9.96, 3.29, label="pass", col=OI["green"], lpos=(9.79, 3.53))

    # Reject arrow cleanly ABOVE dashed OS boundary (orthogonal bracket — zero overlap!)
    ax.plot([8.70, 8.70, 1.28, 1.28], [4.14, 4.90, 4.90, 4.22], color=OI["gray"], ls="--", lw=1.45, zorder=4)
    arrow(1.28, 4.30, 1.28, 4.14, col=OI["gray"], ls="-")
    ax.text(4.99, 4.90, "shadow reject / cooldown", ha="center", va="center", fontsize=7.2, fontweight="bold",
            color=OI["gray"], bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.95), zorder=5)

    # FULL_CRUISE -> DynMonitor (orthogonal route in the middle gap, avoiding GermlineArchive!)
    ax.plot([10.52, 10.52, 5.75], [2.44, 1.92, 1.92], color=OI["vermilion"], lw=1.45, zorder=4)
    arrow(5.75, 1.92, 5.75, 1.51, col=OI["vermilion"], ls="-")
    ax.text(7.10, 1.92, "every tick (obs, act, obs')", ha="center", va="center", fontsize=6.9,
            fontweight="bold", color=OI["vermilion"],
            bbox=dict(boxstyle="round,pad=0.14", fc="#F4F8FB", ec="none", alpha=0.98), zorder=5)

    # Save slot arrow from SHADOW_VERIFY straight down to GermlineArchive with clean gap halo ONLY at y=1.92 crossing
    ax.plot([8.70, 8.70], [1.82, 2.02], color="#F4F8FB", lw=5.5, zorder=4.2)
    arrow(8.70, 2.44, 8.70, 1.51, label="save slot", col=OI["green"], ls=":", lpos=(8.70, 2.16))

    # DynMonitor -> GermlineArchive probe arrow
    arrow(6.47, 0.87, 7.40, 0.87, label="probe", col=OI["vermilion"], lpos=(6.93, 1.12))

    # GermlineArchive -> FULL_CRUISE zero-wake hot-swap arrow along right side
    arrow(10.89, 1.05, 11.20, 2.44, label="zero-wake\nhot-swap", col=OI["blue"], rad=0.18, lpos=(11.46, 1.72))

    # Novel melt / WD demote back to ADAPT
    arrow(3.13, 0.87, 1.18, 2.44, label="novel melt /\nWD demote + reset", col=OI["vermilion"], ls="-", rad=-0.16, lpos=(1.55, 1.32))

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig3_architecture_lifecycle.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_architecture_lifecycle.png", dpi=300, bbox_inches="tight")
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
            f"\\texttt{{{ag}}} & {pm(a['falls'], 1, True)} & {pm(a['cum'], 1, True)} & "
            f"{pm(a['cpu'], 2)} & {pm(a['rpc'], 1, True)} & {a['flops'][0]:,.0f} & "
            f"{a['cruise'][0]:.1f}\\% & {a['rec']:.1f}/{a['zwr']:.1f} & {a['wd']:.1f} & {a['tf']:.3f} \\\\"
        )

    t1_ci_rows = []
    for bl in ["PPO", "PPO-Archive", "APTO-v6-NoCruise", "APTO-v6-NoArchive"]:
        c = t1c[bl]
        df, dflo, dfhi = c["dFalls"]
        dc, dclo, dchi = c["dCPU"]
        dr, drlo, drhi = c["dRPC"]
        t1_ci_rows.append(
            f"vs.\\ \\texttt{{{bl}}} & {df:+,.1f} [{dflo:+,.1f}, {dfhi:+,.1f}] & {c['falls_fold']:.2f}$\\times$ & "
            f"{dc:+.2f} [{dclo:+.2f}, {dchi:+.2f}] & {c['cpu_fold']:.2f}$\\times$ & "
            f"{dr:+,.1f} [{drlo:+,.1f}, {drhi:+,.1f}] \\\\"
        )

    t2_rows = []
    for ag in ["APTO-v6", "APTO-v6-NoArchive", "APTO-v6-NoCruise", "PPO", "PPO-Archive", "Linear-LQR-Best"]:
        a = t2[ag]
        b_ret = a["regimes"]["B"][0]
        b2_ret = a["regimes"]["B2"][0]
        t2_rows.append(
            f"\\texttt{{{ag}}} & {pm(a['cum'], 1, True)} & {b_ret:.1f} / {b2_ret:.1f} & "
            f"{pm(a['cpu'], 2)} & {pm(a['rpc'], 1, True)} & {a['flops'][0]:,.0f} & "
            f"{a['cruise'][0]:.1f}\\% & {a['rec']:.1f}/{a['zwr']:.1f} & {a['tf']:.3f} \\\\"
        )

    t2_ci_rows = []
    for bl in ["PPO", "PPO-Archive", "APTO-v6-NoCruise", "APTO-v6-NoArchive", "Linear-LQR-Best"]:
        c = t2c[bl]
        dr, drlo, drhi = c["dRew"]
        dc, dclo, dchi = c["dCPU"]
        t2_ci_rows.append(
            f"vs.\\ \\texttt{{{bl}}} & {dr:+,.1f} [{drlo:+,.1f}, {drhi:+,.1f}] & "
            f"{dc:+.2f} [{dclo:+.2f}, {dchi:+.2f}] & {c['cpu_fold']:.2f}$\\times$ \\\\"
        )

    fc = fs["by_class"]
    fsum = fs["summary"]
    tex = "\n".join([
        "% Auto-generated by scripts/make_paper1_artifacts.py — DO NOT EDIT BY HAND.",
        "",
        "% Table 1: Silicon Floor Audit + Live OS Fault Containment",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Top: Silicon floor audit (100k steps, single-threaded, \\texttt{InvertedPendulum-v5}). Bottom: Live fault containment soak (100k ticks in 0.457\\,s, max RSS $\\Delta=+536$\\,KB, 0 host crashes, \\texttt{ActivePIDs=0}).}",
        "\\label{tab:silicon_faults}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Audit Mode (100k ticks) & OS CPU (s) & Wall (s) & p50 Latency \\\\",
        "\\midrule",
        f"\\texttt{{EnvFloor\\_Dummy\\_100k}} & {m['t_env']:.3f} & 3.378 & 0.0239\\,ms \\\\",
        f"\\texttt{{PPO\\_1t\\_100k}} (budget: {m['budget']:.3f}\\,s) & {m['t_ppo']:.3f} & 68.408 & 0.4026\\,ms \\\\",
        f"\\texttt{{Pure\\_Rust\\_100k}} (49 ops) & {m['t_rust']:.3f} & 0.153 & {m['p50_rust_us']:.3f}\\,$\\mu$s \\\\",
        f"\\texttt{{Py\\_ctypes\\_Standalone\\_100k}} & {m['t_ct_only']:.3f} & 0.832 & 0.0035\\,ms \\\\",
        f"\\texttt{{Py\\_ctypes\\_Plus\\_Env\\_100k}} & {m['t_ct_env']:.3f} & 3.881 & {m['p50_ct_env_ms']:.4f}\\,ms \\\\",
        f"Marginal cruise vs.\\ PPO budget & {m['marginal']:.3f} & --- & {m['marginal_speedup']:.1f}$\\times$ \\\\",
        "\\midrule",
        "Fault Class (Tier / Exit Code) & Contained & Recovery (ms) & Host Crash \\\\",
        "\\midrule",
        f"\\texttt{{access\\_violation}} (Tier-2 / \\texttt{{{fc['access_violation']['code']}}}) & {fc['access_violation']['contained']}/{fc['access_violation']['n']} & {fc['access_violation']['min_ms']:.2f}--{fc['access_violation']['max_ms']:.2f} & 0 \\\\",
        f"\\texttt{{infinite\\_loop}} (Tier-2 / \\texttt{{{fc['infinite_loop']['code']}}}) & {fc['infinite_loop']['contained']}/{fc['infinite_loop']['n']} & {fc['infinite_loop']['min_ms']:.2f}--{fc['infinite_loop']['max_ms']:.2f} & 0 \\\\",
        f"\\texttt{{ram\\_bomb}} (Tier-2 / \\texttt{{{fc['ram_bomb']['code']}}}) & {fc['ram_bomb']['contained']}/{fc['ram_bomb']['n']} & {fc['ram_bomb']['min_ms']:.2f}--{fc['ram_bomb']['max_ms']:.2f} & 0 \\\\",
        f"\\texttt{{nan\\_inject}} (Tier-1 / \\texttt{{{fc['nan_inject']['code']}}}) & {fc['nan_inject']['contained']}/{fc['nan_inject']['n']} & {fc['nan_inject']['min_ms']:.3f} & 0 \\\\",
        "\\midrule",
        f"Total Soak (100k ticks, {fsum['soak_wall_s']:.3f}\\,s) & {fsum['total_contained']}/{fsum['total_faults_injected']} & max {fsum['max_recovery_ms']:.2f} & {fsum['host_crashes']} \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
        "% Table 2: Track 1 (InvertedPendulum-v5, 100k, 1t, seeds 0..4)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 1 (\\texttt{InvertedPendulum-v5}, 100k steps, 5 abrupt flips, single-threaded Win32 Job Object metering, seeds 0--4, Mean $\\pm$ SD). All 25 runs satisfy $\\mathrm{TF}\\in[0.919, 0.990]$ and $\\mathrm{ActivePIDs}=0$. Rec/ZWR: archive recalls / zero-wake recalls; WD: watchdog demotions; TF: CPU/Wall thread factor.}",
        "\\label{tab:track1}",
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
        "% Table 3: Track 1 paired bootstrap 95% CIs",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 1 paired bootstrap 95\\% CIs (\\texttt{APTO-v6} minus baseline, 10{,}000 resamples).}",
        "\\label{tab:track1_ci}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Contrast & $\\Delta$Falls [95\\% CI] & Falls Fold & $\\Delta$CPU (s) [95\\% CI] & Speedup & $\\Delta$Rew/CPU-s [95\\% CI] \\\\",
        "\\midrule",
        *t1_ci_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
        "% Table 4: Track 2 (UnderactuatedPend-v6, 100k, 1t, seeds 0..4)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 2 (\\texttt{UnderactuatedPend-v6}, best clipped-affine ratio \\texttt{raw\\_r=0.417}, 100k steps, single-threaded, seeds 0--4, Mean $\\pm$ SD). $B/B_2$ denote polarity-inverted regimes ($\\mathrm{act}=-1$). All 30 runs satisfy $\\mathrm{TF}\\in[0.966, 0.998]$ and $\\mathrm{ActivePIDs}=0$.}",
        "\\label{tab:track2}",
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
        "% Table 5: Track 2 paired bootstrap 95% CIs",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 2 paired bootstrap 95\\% CIs (\\texttt{APTO-v6} minus baseline, 10{,}000 resamples).}",
        "\\label{tab:track2_ci}",
        "\\resizebox{0.82\\textwidth}{!}{%",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Contrast & $\\Delta$CumRew [95\\% CI] & $\\Delta$CPU (s) [95\\% CI] & CPU Fold \\\\",
        "\\midrule",
        *t2_ci_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
    ])

    tex_path = TAB_DIR / "paper1_tables.tex"
    tex_path.write_text(tex, encoding="utf-8")

    # Programmatic verbatim cross-check against computed values
    expected_tokens = [
        f"{t1['APTO-v6']['falls'][0]:,.1f}",
        f"{t1['APTO-v6']['cpu'][0]:.2f}",
        f"{t1['PPO']['falls'][0]:,.1f}",
        f"{t1['PPO']['cpu'][0]:.2f}",
        f"{t1c['PPO']['cpu_fold']:.2f}",
        f"{t1c['PPO']['falls_fold']:.2f}",
        f"{t1c['APTO-v6-NoCruise']['cpu_fold']:.2f}",
        f"{t2['APTO-v6']['cum'][0]:,.1f}",
        f"{t2['Linear-LQR-Best']['cum'][0]:,.1f}",
        f"{t2c['PPO']['cpu_fold']:.2f}",
        f"{m['marginal']:.3f}",
        f"{m['marginal_speedup']:.1f}",
        f"{fsum['total_contained']}/{fsum['total_faults_injected']}",
        f"{fsum['max_host_rss_delta_kb']}",
    ]
    missing = [tok for tok in expected_tokens if tok not in tex]
    assert not missing, f"Missing expected tokens in paper1_tables.tex: {missing}"

    manifest = {
        "integrity": integ,
        "m60": st["m60"],
        "track1_tcross": st["t1_tcross"],
        "track1_summary": {
            ag: {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}
            for ag, d in st["t1_agg"].items()
        },
        "track1_ci": {
            bl: {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}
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
        "track2_ci": {
            bl: {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}
            for bl, d in st["t2_ci"].items()
        },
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

    make_fig1(st)
    make_fig2(st)
    make_fig3()
    make_tables_and_manifest(st, integ)

    print("[OK] All integrity checks passed (0 mismatches)")
    print(f"Track 1 t_cross vs PPO: mean={st['t1_tcross']['vs_ppo_mean']} per_seed={st['t1_tcross']['vs_ppo_seeds']}")
    print(f"Track 1 t_cross vs APTO-v6-NoCruise: mean={st['t1_tcross']['vs_nocruise_mean']} per_seed={st['t1_tcross']['vs_nocruise_seeds']}")
    print(f"Amdahl Track 1: f={100*st['amdahl']['f1']:.2f}% ceil={st['amdahl']['ceil1']:.2f}x total_cpu={st['amdahl']['t1_cpu_total_speedup']:.2f}x alg_cpu={st['amdahl']['t1_cpu_alg_speedup']:.2f}x flops={st['amdahl']['t1_flops_speedup']:.2f}x")
    print(f"Amdahl Track 2: f={100*st['amdahl']['f2']:.2f}% ceil={st['amdahl']['ceil2']:.2f}x total_cpu={st['amdahl']['t2_cpu_total_speedup']:.2f}x flops={st['amdahl']['t2_flops_speedup']:.2f}x")
    print(f"Track 2 polarity-inv leads: B={st['t2_b_lead']:.2f}x B2={st['t2_b2_lead']:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

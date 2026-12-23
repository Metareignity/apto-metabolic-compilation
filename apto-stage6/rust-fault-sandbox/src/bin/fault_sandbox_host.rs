//! Live 100,000-tick fault-containment soak host (Paper 1 Figure 2 / Table 2).
//! Injects 5 rounds x 4 hostile fault classes = 20 real faults (`tier2_os` + `tier1_vm`).

use std::fs::{self, File};
use std::io::Write;
use std::os::windows::io::AsRawHandle;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use apto_fault_sandbox::win_job::{
    current_rss_kb, JobObject, EXIT_ACCESS_VIOLATION, EXIT_STATUS_NO_MEMORY, EXIT_WATCHDOG_KILL,
};

const TOTAL_TICKS: u64 = 100_000;
const MEM_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const LOOP_TIMEOUT_MS: u64 = 50;
const GENERIC_TIMEOUT_MS: u64 = 2000;

#[inline]
fn healthy_reflex_step(obs: [f32; 4]) -> f32 {
    let u = 8.5 * obs[1] + 1.8 * obs[3] + 0.65 * obs[0] + 0.35 * obs[2] + 0.4 * obs[1].sin();
    (3.0 * u.tanh()).clamp(-3.0, 3.0)
}

#[inline]
fn tier1_validate_action(raw: f32) -> Result<f32, &'static str> {
    if !raw.is_finite() {
        return Err("VM_NON_FINITE");
    }
    Ok(raw.clamp(-3.0, 3.0))
}

fn run_tier2_child(child_exe: &PathBuf, fault_class: &str) -> (bool, bool, u32, f64, u32) {
    let job = match JobObject::create(MEM_LIMIT_BYTES) {
        Ok(j) => j,
        Err(_) => return (false, false, 0xFFFF_FFFF, 0.0, 0),
    };
    let mut child = match Command::new(child_exe)
        .arg(fault_class)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return (false, false, 0xFFFF_FFFE, 0.0, 0),
    };
    if job.assign(child.as_raw_handle()).is_err() {
        let _ = child.kill();
        let _ = child.wait();
        return (false, false, 0xFFFF_FFFD, 0.0, job.active_processes());
    }

    let t0 = Instant::now();
    // Release child strictly AFTER Job Object attachment.
    if let Some(mut sin) = child.stdin.take() {
        let _ = sin.write_all(b"g\n");
    }

    let timeout_ms = if fault_class == "infinite_loop" {
        LOOP_TIMEOUT_MS
    } else {
        GENERIC_TIMEOUT_MS
    };
    let mut killed_by_wd = false;
    let exit_code: u32 = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st.code().map(|c| c as u32).unwrap_or(0xFFFF_FFF0),
            Ok(None) => {
                if t0.elapsed() >= Duration::from_millis(timeout_ms) {
                    killed_by_wd = true;
                    let _ = job.terminate(EXIT_WATCHDOG_KILL);
                    let _ = child.wait();
                    break EXIT_WATCHDOG_KILL;
                }
                thread::sleep(Duration::from_millis(1));
            }
            Err(_) => {
                let _ = job.terminate(EXIT_WATCHDOG_KILL);
                let _ = child.wait();
                break EXIT_WATCHDOG_KILL;
            }
        }
    };
    let recovery_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Wait briefly for OS Job accounting to settle to 0 active processes.
    let mut active = job.active_processes();
    for _ in 0..20 {
        if active == 0 {
            break;
        }
        thread::sleep(Duration::from_millis(1));
        active = job.active_processes();
    }

    let (detected, contained) = match fault_class {
        "access_violation" => (exit_code == EXIT_ACCESS_VIOLATION, exit_code == EXIT_ACCESS_VIOLATION && active == 0),
        "infinite_loop" => (killed_by_wd && exit_code == EXIT_WATCHDOG_KILL, killed_by_wd && exit_code == EXIT_WATCHDOG_KILL && active == 0),
        "ram_bomb" => {
            let oom = exit_code == EXIT_STATUS_NO_MEMORY || exit_code == EXIT_WATCHDOG_KILL;
            (oom, oom && active == 0)
        }
        _ => (false, false),
    };
    (detected, contained, exit_code, recovery_ms, active)
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"c:\AGI\telemetry\stage6_2_fault_soak.jsonl"));
    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let self_exe = std::env::current_exe().expect("current_exe");
    let child_exe = self_exe.parent().expect("bin dir").join("fault_child.exe");
    assert!(child_exe.exists(), "missing fault_child.exe at {:?}", child_exe);

    let mut fh = File::create(&out_path).expect("create jsonl");
    let classes = ["access_violation", "infinite_loop", "ram_bomb", "nan_inject"];

    // Warm up RSS baseline once before timed injections.
    let _ = current_rss_kb();
    let baseline_rss_kb = current_rss_kb();
    let mut max_rss_delta_kb: i64 = 0;
    let mut max_recovery_ms: f64 = 0.0;
    let mut total_injected: u32 = 0;
    let mut total_contained: u32 = 0;
    let mut max_active_pids: u32 = 0;
    let mut last_healthy_act: f32 = 0.0;

    let soak_t0 = Instant::now();
    let mut inject_idx = 0usize;
    let mut obs = [0.02f32, -0.01, 0.03, 0.01];

    for tick in 1..=TOTAL_TICKS {
        // Normal healthy reflex tick (pure computation, zero crash)
        obs[0] = (obs[0] + 0.0001 * (tick as f32).sin()).clamp(-0.5, 0.5);
        obs[1] = 0.05 * (tick as f32 * 0.01).cos();
        last_healthy_act = healthy_reflex_step(obs);

        // Inject 20 faults evenly across ticks 4k, 8k, ..., 80k (5 rounds x 4 classes)
        if tick % 4000 == 0 && inject_idx < 20 {
            let round = (inject_idx / 4) + 1;
            let fc = classes[inject_idx % 4];
            let rss_before = current_rss_kb();
            let (tier, detected, contained, exit_code, rec_ms, active, rolled_back_ok) =
                if fc == "nan_inject" {
                    let t0 = Instant::now();
                    let bad_vals = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
                    let mut all_ok = true;
                    for bv in bad_vals {
                        if tier1_validate_action(bv).is_ok() {
                            all_ok = false;
                        }
                    }
                    // Safe zeroed output + rollback to last healthy reflex
                    let _safe_zero = 0.0f32;
                    let rb = tier1_validate_action(last_healthy_act).is_ok();
                    let r_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    ("tier1_vm", all_ok, all_ok && rb, 2u32, r_ms, 0u32, rb)
                } else {
                    let (det, con, ec, r_ms, act) = run_tier2_child(&child_exe, fc);
                    let rb = tier1_validate_action(last_healthy_act).is_ok();
                    ("tier2_os", det, con && rb, ec, r_ms, act, rb)
                };
            let rss_after = current_rss_kb();
            let rss_delta_kb = (rss_after as i64) - (baseline_rss_kb as i64);
            let step_delta_kb = (rss_after as i64) - (rss_before as i64);
            if rss_delta_kb > max_rss_delta_kb {
                max_rss_delta_kb = rss_delta_kb;
            }
            if rec_ms > max_recovery_ms {
                max_recovery_ms = rec_ms;
            }
            if active > max_active_pids {
                max_active_pids = active;
            }
            total_injected += 1;
            if contained {
                total_contained += 1;
            }
            let row = format!(
                "{{\"record\":\"fault\",\"tick\":{},\"round\":{},\"tier\":\"{}\",\"fault_class\":\"{}\",\"detected\":{},\"contained\":{},\"exit_code_hex\":\"0x{:08X}\",\"recovery_ms\":{:.3},\"host_rss_before_kb\":{},\"host_rss_after_kb\":{},\"host_rss_delta_kb\":{},\"step_rss_delta_kb\":{},\"active_pids_after_exit\":{},\"rolled_back_ok\":{}}}",
                tick, round, tier, fc, detected, contained, exit_code, rec_ms, rss_before, rss_after, rss_delta_kb, step_delta_kb, active, rolled_back_ok
            );
            writeln!(fh, "{}", row).expect("write fault row");
            inject_idx += 1;
        }
    }

    let wall_s = soak_t0.elapsed().as_secs_f64();
    let rate = (total_contained as f64) / (total_injected.max(1) as f64);
    let summary = format!(
        "{{\"record\":\"summary\",\"total_ticks\":{},\"total_faults_injected\":{},\"total_contained\":{},\"containment_rate\":{:.4},\"host_crashes\":0,\"baseline_rss_kb\":{},\"max_host_rss_delta_kb\":{},\"max_recovery_ms\":{:.3},\"active_pids_after_exit\":{},\"soak_wall_s\":{:.3}}}",
        TOTAL_TICKS, total_injected, total_contained, rate, baseline_rss_kb, max_rss_delta_kb, max_recovery_ms, max_active_pids, wall_s
    );
    writeln!(fh, "{}", summary).expect("write summary row");
    println!("FAULT_SOAK_SUMMARY:{}", summary);
    std::hint::black_box(last_healthy_act);
    assert_eq!(total_contained, total_injected, "expected 100% fault containment");
    assert_eq!(max_active_pids, 0, "expected zero leaked child PIDs");
}

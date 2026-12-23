//! Pure-Rust 100,000-tick FULL_CRUISE benchmark (49-op non-LQR PTGE program + every-tick monitor SGD).

use std::time::Instant;

use apto_ptge_vm::{build_non_lqr_benchmark_program, Stage6Runtime, VmStatus};

fn main() {
    const N: usize = 100_000;
    let mut rt = Stage6Runtime::new(4, 1, 42);
    let (prog, consts) = build_non_lqr_benchmark_program();
    assert_eq!(rt.vm.load_program(&prog, &consts), VmStatus::Ok);
    let prog_ops = prog.len();

    let mut obs = [0.02f32, 0.05, 0.01, -0.02];
    let mut act = [0.0f32; 1];
    let mut sink = 0.0f64;

    let t0 = Instant::now();
    for i in 0..N {
        let phase = (i as f32) * 0.02;
        obs[0] = (phase * 0.7).sin() * 0.4;
        obs[1] = phase.sin() * 0.18;
        obs[2] = (phase * 0.7).cos() * 0.3;
        obs[3] = phase.cos() * 0.5;
        let is_reset = i % 1000 == 0;
        let tel = rt.cruise_tick(&obs, &mut act, is_reset);
        sink += (act[0] as f64) + (tel.ops_used as f64) * 1e-6;
    }
    let wall_s = t0.elapsed().as_secs_f64();
    println!(
        "PURE_RUST_JSON:{{\"ticks\":{},\"prog_ops\":{},\"wall_s\":{:.6},\"us_per_tick\":{:.3},\"melts\":{},\"recalls\":{},\"faults\":{},\"sink\":{:.4}}}",
        N,
        prog_ops,
        wall_s,
        (wall_s * 1e6) / (N as f64),
        rt.monitor.melt_count,
        rt.monitor.recall_hits,
        rt.vm.fault_count,
        sink,
    );
}

//! APTO Stage 6.0: Zero-allocation Rust PTGE Bytecode VM + decoupled pure-kinematics monitor.
//! Strictly zero external dependencies and zero locked Stage 0-5 mutations.

pub mod vm;
pub mod monitor;
pub mod ffi;

pub use monitor::{ArchiveSlot, CruiseTelemetry, DynMonitor, GermlineArchive, Stage6Runtime};
pub use vm::{
    build_non_lqr_benchmark_program, Instruction, OpCode, PtgeVm, VmStatus, MAX_CONSTS, MAX_OPS,
    MAX_REGS, OUT_REG_BASE,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_lqr_ops_and_div_safe_and_if_gt() {
        let mut vm = PtgeVm::new();
        let consts = [0.0f32, 2.0, -1.5, 1.5, 10.0];
        let prog = [
            Instruction::new(OpCode::LoadConst, 4, 0, 0, 0, 0), // r4 = 0.0
            Instruction::new(OpCode::LoadConst, 5, 1, 0, 0, 0), // r5 = 2.0
            Instruction::new(OpCode::LoadConst, 6, 2, 0, 0, 0), // r6 = -1.5
            Instruction::new(OpCode::LoadConst, 7, 3, 0, 0, 0), // r7 = 1.5
            Instruction::new(OpCode::LoadConst, 8, 4, 0, 0, 0), // r8 = 10.0
            Instruction::new(OpCode::DivSafe, 9, 8, 4, 0, 0),   // 10 / 0 -> 0.0
            Instruction::new(OpCode::Sin, 10, 0, 0, 0, 0),      // sin(obs[0])
            Instruction::new(OpCode::AbsMul, 11, 1, 0, 0, 0),   // obs[1]*|obs[1]|
            Instruction::new(OpCode::Add, 12, 10, 11, 0, 0),
            Instruction::new(OpCode::Add, 12, 12, 9, 0, 0),
            Instruction::new(OpCode::IfGt, 12, 12, 4, 12, 6),   // if r12 > r4 (0) keep r12 else -1.5
            Instruction::new(OpCode::Clip, 28, 12, 6, 7, 0),
            Instruction::new(OpCode::Halt, 0, 0, 0, 0, 0),
        ];
        assert_eq!(vm.load_program(&prog, &consts), VmStatus::Ok);
        let mut act = [0.0f32; 1];
        let (st, ops) = vm.eval(&[0.5, -2.0], &mut act);
        assert_eq!(st, VmStatus::Ok);
        assert_eq!(ops, 13);
        assert!((act[0] - (-1.5)).abs() < 1e-6);
        let (st_pos, _) = vm.eval(&[0.5, 2.0], &mut act);
        assert_eq!(st_pos, VmStatus::Ok);
        assert!((act[0] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn rejects_oversized_and_guards_nan_inf() {
        let mut vm = PtgeVm::new();
        let big = vec![Instruction::new(OpCode::Nop, 0, 0, 0, 0, 0); MAX_OPS + 1];
        assert_eq!(vm.load_program(&big, &[]), VmStatus::InvalidProgram);

        let consts = [1e30f32];
        let prog = [
            Instruction::new(OpCode::LoadConst, 4, 0, 0, 0, 0),
            Instruction::new(OpCode::Mul, 28, 4, 4, 0, 0), // 1e60 -> f32::INFINITY
            Instruction::new(OpCode::Halt, 0, 0, 0, 0, 0),
        ];
        assert_eq!(vm.load_program(&prog, &consts), VmStatus::Ok);
        let mut act = [99.0f32; 1];
        let (st, _) = vm.eval(&[0.0], &mut act);
        assert_eq!(st, VmStatus::NonFinite);
        assert_eq!(act[0], 0.0);
        assert_eq!(vm.fault_count, 1);

        let (st2, _) = vm.eval(&[f32::NAN], &mut act);
        assert_eq!(st2, VmStatus::NonFinite);
        assert_eq!(act[0], 0.0);
        assert_eq!(vm.fault_count, 2);
    }

    #[test]
    fn archive_slot_holds_full_bytecode_and_monitor() {
        let mut rt = Stage6Runtime::new(4, 1, 7);
        let (prog, consts) = build_non_lqr_benchmark_program();
        assert_eq!(rt.vm.load_program(&prog, &consts), VmStatus::Ok);
        let idx = rt.save_current_to_archive(250.0);
        assert_eq!(idx, 0);
        assert_eq!(rt.archive.slots[0].prog_len as usize, prog.len());
        assert_eq!(rt.archive.slots[0].consts[6], 8.5);
    }

    #[test]
    fn peak_obs_var_prevents_steady_cruise_collapse_and_recalls() {
        let mut rt = Stage6Runtime::new(4, 1, 42);
        // Simple dynamic program A (+0.8 * obs[0] + 0.5)
        let prog_a = [
            Instruction::new(OpCode::LoadConst, 4, 0, 0, 0, 0),
            Instruction::new(OpCode::LoadConst, 5, 1, 0, 0, 0),
            Instruction::new(OpCode::Mul, 6, 0, 4, 0, 0),
            Instruction::new(OpCode::Add, 28, 6, 5, 0, 0),
            Instruction::new(OpCode::Halt, 0, 0, 0, 0, 0),
        ];
        assert_eq!(rt.vm.load_program(&prog_a, &[0.8, 0.5]), VmStatus::Ok);

        // Simple deterministic LCG for zero-dependency test
        let mut st: u64 = 123456789;
        let mut next_f = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((st >> 32) as u32 as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        };
        let g = [0.05f32, 0.15, 0.25, 0.35];

        // 1. Warm up monitor on excited Regime A dynamics (so obs_std settles past warmup=900)
        let mut s = [0.0f32; 4];
        let mut act = [0.0f32; 1];
        let mut tel = CruiseTelemetry::default();
        for t in 0..1400 {
            let a = [next_f()];
            let mut sn = [0.0f32; 4];
            for i in 0..4 {
                sn[i] = (s[i] * 0.9 + g[i] * a[0]).clamp(-2.0, 2.0);
            }
            let _ = rt.monitor.step_transition(&s, &a, &sn, &mut rt.archive, &mut tel);
            s = if t % 200 == 0 { [0.0; 4] } else { sn };
        }
        let std_before = rt.monitor.obs_std();
        assert!(std_before[3] > 0.10, "expected real excitation std, got {:?}", std_before);
        assert_eq!(rt.save_current_to_archive(1000.0), 0);

        // 2. Run 5,000 motionless steady-state cruise ticks at near-zero obs (simulates upright balance!)
        for _ in 0..5000 {
            let obs_calm = [0.001 * next_f(), 0.001 * next_f(), 0.001 * next_f(), 0.001 * next_f()];
            let _ = rt.cruise_tick(&obs_calm, &mut act, false);
        }
        let std_after = rt.monitor.obs_std();
        for i in 0..4 {
            assert!(
                std_after[i] >= 0.45 * std_before[i] && std_after[i] > 0.05,
                "effective_std[{}] collapsed: before={:.4}, after={:.4}",
                i, std_before[i], std_after[i]
            );
        }

        // 3. Shift monitor to inverted Regime B while running distinct clipped program B
        let prog_b = [
            Instruction::new(OpCode::LoadConst, 4, 0, 0, 0, 0),  // -2.0
            Instruction::new(OpCode::LoadConst, 5, 1, 0, 0, 0),  // -1.0
            Instruction::new(OpCode::LoadConst, 6, 2, 0, 0, 0),  // +1.0
            Instruction::new(OpCode::Mul, 7, 3, 4, 0, 0),
            Instruction::new(OpCode::Clip, 28, 7, 5, 6, 0),      // act = clip(-2 * s[3], -1, 1)
            Instruction::new(OpCode::Halt, 0, 0, 0, 0, 0),
        ];
        assert_eq!(rt.vm.load_program(&prog_b, &[-2.0, -1.0, 1.0]), VmStatus::Ok);
        for t in 0..800 {
            let a = [next_f()];
            let mut sn = [0.0f32; 4];
            for i in 0..4 {
                sn[i] = (s[i] * 0.9 - g[i] * a[0]).clamp(-2.0, 2.0);
            }
            let _ = rt.monitor.step_transition(&s, &a, &sn, &mut rt.archive, &mut tel);
            s = if t % 200 == 0 { [0.0; 4] } else { sn };
        }

        // 4. Return abruptly to Regime A -> must recall cleanly with best_topk < 0.25 & restore prog_a!
        let mut recalled = false;
        let mut best_tk = f32::INFINITY;
        let mut last_probe = CruiseTelemetry::default();
        s = [0.0; 4];
        for k in 0..200 {
            let a = [next_f()];
            let mut sn = [0.0f32; 4];
            for i in 0..4 {
                sn[i] = (s[i] * 0.9 + g[i] * a[0]).clamp(-2.0, 2.0);
            }
            let mut t_out = CruiseTelemetry::default();
            if let Some(idx) = rt.monitor.step_transition(&s, &a, &sn, &mut rt.archive, &mut t_out) {
                let slot = &rt.archive.slots[idx];
                rt.vm.prog = slot.prog;
                rt.vm.prog_len = slot.prog_len;
                rt.vm.consts = slot.consts;
            }
            if t_out.melt_triggered == 1 && t_out.confirm_ratio > 0.0 {
                last_probe = t_out;
                if t_out.recalled == 1 {
                    recalled = true;
                    best_tk = t_out.best_topk;
                    break;
                }
            }
            s = if k % 50 == 49 { [0.0; 4] } else { sn };
        }
        assert!(
            recalled,
            "expected clean recall after 5000 motionless cruise ticks; last_probe={:?} cd={} melts={} pre={:.3} std_before={:.3} std_after={:.3} end_std={:.3}",
            last_probe, rt.monitor.cooldown, rt.monitor.melt_count, rt.monitor.pre_melt_topk, std_before[3], std_after[3], rt.monitor.obs_std()[3]
        );
        assert!(best_tk < 0.25, "expected best_topk < 0.25, got {}", best_tk);
        assert_eq!(rt.vm.prog_len as usize, prog_a.len());
    }

    #[test]
    fn test_opposite_polarity_and_blurry_slot_rejected_by_skill_check() {
        use crate::monitor::{MAX_OBS, MON_H, MonitorWeights};
        let mut rt = Stage6Runtime::new(2, 1, 17);
        let mut tel = CruiseTelemetry::default();
        // Store a blurry zero-delta slot (slot 0: predicts s_{t+1} == s_t, mimicking underfit +act)
        let mut blurry = MonitorWeights::init_seeded(99);
        blurry.w2 = [0.0; MON_H * MAX_OBS];
        blurry.b2 = [0.0; MAX_OBS];
        rt.monitor.w = blurry;
        rt.monitor.obs_mu = [0.0; MAX_OBS];
        rt.monitor.obs_var = [1.0; MAX_OBS];
        let _ = rt.save_current_to_archive(150.0);

        // Train current monitor on Regime A (+act), then abruptly probe Regime B (-act)
        let mut rng: u64 = 0x1234_5678;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 32) as u32 as f32 / u32::MAX as f32) * 4.0 - 2.0
        };
        let mut s = [0.0f32; 2];
        rt.monitor.w = MonitorWeights::init_seeded(23);
        for _ in 0..1200 {
            let a = [next_u()];
            let sn = [
                (s[0] + 0.05 * s[1]).clamp(-3.14, 3.14),
                (s[1] + 0.05 * (4.0 * a[0] - 0.2 * s[1])).clamp(-6.0, 6.0),
            ];
            let _ = rt.monitor.step_transition(&s, &a, &sn, &mut rt.archive, &mut tel);
            s = sn;
        }
        // Save matching Regime A (+act) into slot 1
        let _ = rt.save_current_to_archive(250.0);
        // Flip abruptly to Regime B (-act): blurry slot 0 MUST NOT false-recall!
        let mut b_recalled_slot0 = false;
        for _ in 0..40 {
            let a = [next_u()];
            let sn = [
                (s[0] + 0.05 * s[1]).clamp(-3.14, 3.14),
                (s[1] + 0.05 * (-4.0 * a[0] - 0.2 * s[1])).clamp(-6.0, 6.0),
            ];
            let mut t_out = CruiseTelemetry::default();
            let _ = rt.monitor.step_transition(&s, &a, &sn, &mut rt.archive, &mut t_out);
            if t_out.melt_triggered == 1 && t_out.confirm_ratio > 0.0 && t_out.recalled == 1 && t_out.arch_idx == 0 {
                b_recalled_slot0 = true;
            }
            s = sn;
        }
        assert!(!b_recalled_slot0, "blurry/wrong-polarity slot 0 must never false-recall on Regime B!");

        // Train current monitor on Regime B (-act) for 500 steps, then flip back to A (+act) -> MUST recall slot 1!
        for _ in 0..600 {
            let a = [next_u()];
            let sn = [
                (s[0] + 0.05 * s[1]).clamp(-3.14, 3.14),
                (s[1] + 0.05 * (-4.0 * a[0] - 0.2 * s[1])).clamp(-6.0, 6.0),
            ];
            let _ = rt.monitor.step_transition(&s, &a, &sn, &mut rt.archive, &mut tel);
            s = sn;
        }
        let mut a_recalled_slot1 = false;
        for _ in 0..120 {
            let a = [next_u()];
            let sn = [
                (s[0] + 0.05 * s[1]).clamp(-3.14, 3.14),
                (s[1] + 0.05 * (4.0 * a[0] - 0.2 * s[1])).clamp(-6.0, 6.0),
            ];
            let mut t_out = CruiseTelemetry::default();
            let _ = rt.monitor.step_transition(&s, &a, &sn, &mut rt.archive, &mut t_out);
            if t_out.melt_triggered == 1 && t_out.recalled == 1 && t_out.arch_idx == 1 {
                a_recalled_slot1 = true;
                break;
            }
            s = sn;
        }
        assert!(a_recalled_slot1, "matching Regime A slot 1 must recall cleanly on return to Regime A!");
    }
}

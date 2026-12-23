//! Minimal C-ABI (`cdylib`) bridge for single-crossing ctypes invocation from Python.

use std::slice;

use crate::monitor::{CruiseTelemetry, Stage6Runtime};
use crate::vm::{Instruction, VmStatus};

#[no_mangle]
pub extern "C" fn apto_s6_create(obs_dim: u32, act_dim: u32, seed: u64) -> *mut Stage6Runtime {
    Box::into_raw(Box::new(Stage6Runtime::new(obs_dim as usize, act_dim as usize, seed)))
}

#[no_mangle]
pub unsafe extern "C" fn apto_s6_destroy(ptr: *mut Stage6Runtime) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn apto_s6_load_bytecode(
    ptr: *mut Stage6Runtime,
    prog_ptr: *const Instruction,
    prog_len: u32,
    consts_ptr: *const f32,
    consts_len: u32,
) -> u8 {
    if ptr.is_null() || (prog_len > 0 && prog_ptr.is_null()) || (consts_len > 0 && consts_ptr.is_null()) {
        return VmStatus::InvalidProgram as u8;
    }
    let rt = &mut *ptr;
    let prog = if prog_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(prog_ptr, prog_len as usize)
    };
    let consts = if consts_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(consts_ptr, consts_len as usize)
    };
    rt.vm.load_program(prog, consts) as u8
}

#[no_mangle]
pub unsafe extern "C" fn apto_s6_eval_vm_only(
    ptr: *mut Stage6Runtime,
    obs_ptr: *const f32,
    obs_len: u32,
    act_out_ptr: *mut f32,
    act_len: u32,
    ops_out: *mut u32,
) -> u8 {
    if ptr.is_null() || obs_ptr.is_null() || act_out_ptr.is_null() {
        return VmStatus::InvalidProgram as u8;
    }
    let rt = &mut *ptr;
    let obs = slice::from_raw_parts(obs_ptr, obs_len as usize);
    let act_out = slice::from_raw_parts_mut(act_out_ptr, act_len as usize);
    let (st, ops) = rt.vm.eval(obs, act_out);
    if !ops_out.is_null() {
        *ops_out = ops;
    }
    st as u8
}

#[no_mangle]
pub unsafe extern "C" fn apto_s6_cruise_tick(
    ptr: *mut Stage6Runtime,
    obs_ptr: *const f32,
    obs_len: u32,
    act_out_ptr: *mut f32,
    act_len: u32,
    is_reset: u8,
    tel_out: *mut CruiseTelemetry,
) -> u8 {
    if ptr.is_null() || obs_ptr.is_null() || act_out_ptr.is_null() {
        return VmStatus::InvalidProgram as u8;
    }
    let rt = &mut *ptr;
    let obs = slice::from_raw_parts(obs_ptr, obs_len as usize);
    let act_out = slice::from_raw_parts_mut(act_out_ptr, act_len as usize);
    let tel = rt.cruise_tick(obs, act_out, is_reset != 0);
    if !tel_out.is_null() {
        *tel_out = tel;
    }
    tel.status
}

#[no_mangle]
pub unsafe extern "C" fn apto_s6_archive_save(ptr: *mut Stage6Runtime, recent_ep_ret: f32) -> i32 {
    if ptr.is_null() {
        return -1;
    }
    let rt = &mut *ptr;
    rt.save_current_to_archive(recent_ep_ret)
}

#[no_mangle]
pub unsafe extern "C" fn apto_s6_get_archive_len(ptr: *mut Stage6Runtime) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    (*ptr).archive.len as u32
}

#[no_mangle]
pub unsafe extern "C" fn apto_s6_monitor_step_direct(
    ptr: *mut Stage6Runtime,
    s_ptr: *const f32,
    a_ptr: *const f32,
    sn_ptr: *const f32,
    tel_out: *mut CruiseTelemetry,
) -> u8 {
    if ptr.is_null() || s_ptr.is_null() || a_ptr.is_null() || sn_ptr.is_null() {
        return 1;
    }
    let rt = &mut *ptr;
    let od = rt.monitor.obs_dim;
    let ad = rt.monitor.act_dim;
    let s = slice::from_raw_parts(s_ptr, od);
    let a = slice::from_raw_parts(a_ptr, ad);
    let sn = slice::from_raw_parts(sn_ptr, od);
    let mut tel = CruiseTelemetry { arch_idx: -1, ..Default::default() };
    if let Some(idx) = rt.monitor.step_transition(s, a, sn, &mut rt.archive, &mut tel) {
        let slot = &rt.archive.slots[idx];
        rt.vm.prog = slot.prog;
        rt.vm.prog_len = slot.prog_len;
        rt.vm.consts = slot.consts;
    }
    if !tel_out.is_null() {
        *tel_out = tel;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn apto_s6_get_fault_count(ptr: *mut Stage6Runtime) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    (*ptr).vm.fault_count as u32
}

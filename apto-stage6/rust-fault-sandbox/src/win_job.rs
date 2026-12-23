//! Win32 Job Object (`KILL_ON_JOB_CLOSE` + 64 MB commit limit), `TerminateJobObject`,
//! `ActiveProcesses` accounting, `K32GetProcessMemoryInfo` host RSS, and `VirtualAlloc`.

use std::ffi::c_void;
use std::ptr;

pub const JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION: i32 = 1;
pub const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
pub const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0100;
pub const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;

pub const SEM_FAILCRITICALERRORS: u32 = 0x0001;
pub const SEM_NOGPFAULTERRORBOX: u32 = 0x0002;
pub const SEM_NOOPENFILEERRORBOX: u32 = 0x8000;

pub const EXIT_ACCESS_VIOLATION: u32 = 0xC000_0005;
pub const EXIT_STATUS_NO_MEMORY: u32 = 0xC000_0017;
pub const EXIT_WATCHDOG_KILL: u32 = 0xDEAD_C0DE;

#[repr(C)]
#[derive(Default)]
struct JobObjectBasicLimitInformation {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: u32,
    _pad0: u32,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: u32,
    _pad1: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
}

#[repr(C)]
#[derive(Default)]
struct IoCounters {
    read_op_count: u64,
    write_op_count: u64,
    other_op_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

#[repr(C)]
#[derive(Default)]
struct JobObjectExtendedLimitInformation {
    basic_limit_information: JobObjectBasicLimitInformation,
    io_info: IoCounters,
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

#[repr(C)]
#[derive(Default)]
struct JobObjectBasicAccountingInformation {
    total_user_time: i64,
    total_kernel_time: i64,
    this_period_total_user_time: i64,
    this_period_total_kernel_time: i64,
    total_page_fault_count: u32,
    total_processes: u32,
    active_processes: u32,
    total_terminated_processes: u32,
}

#[repr(C)]
#[derive(Default)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[link(name = "kernel32")]
extern "system" {
    fn CreateJobObjectW(lpJobAttributes: *const c_void, lpName: *const u16) -> *mut c_void;
    fn SetInformationJobObject(
        hJob: *mut c_void,
        jobObjectInformationClass: i32,
        lpJobObjectInformation: *const c_void,
        cbJobObjectInformationLength: u32,
    ) -> i32;
    fn QueryInformationJobObject(
        hJob: *mut c_void,
        jobObjectInformationClass: i32,
        lpJobObjectInformation: *mut c_void,
        cbJobObjectInformationLength: u32,
        lpReturnLength: *mut u32,
    ) -> i32;
    fn AssignProcessToJobObject(hJob: *mut c_void, hProcess: *mut c_void) -> i32;
    fn TerminateJobObject(hJob: *mut c_void, uExitCode: u32) -> i32;
    fn CloseHandle(hObject: *mut c_void) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn K32GetProcessMemoryInfo(
        process: *mut c_void,
        ppsmem_counters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
    pub fn VirtualAlloc(
        lpAddress: *mut c_void,
        dwSize: usize,
        flAllocationType: u32,
        flProtect: u32,
    ) -> *mut c_void;
    pub fn VirtualFree(lpAddress: *mut c_void, dwSize: usize, dwFreeType: u32) -> i32;
    pub fn SetErrorMode(uMode: u32) -> u32;
}

pub struct JobObject {
    handle: *mut c_void,
}

impl JobObject {
    pub fn create(per_process_memory_limit_bytes: usize) -> Result<Self, String> {
        assert_eq!(std::mem::size_of::<JobObjectBasicLimitInformation>(), 64);
        assert_eq!(std::mem::size_of::<JobObjectExtendedLimitInformation>(), 144);
        assert_eq!(std::mem::size_of::<JobObjectBasicAccountingInformation>(), 48);

        let h = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
        if h.is_null() {
            return Err("CreateJobObjectW failed".to_string());
        }
        let job = Self { handle: h };
        let mut info = JobObjectExtendedLimitInformation::default();
        info.basic_limit_information.limit_flags =
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        info.process_memory_limit = per_process_memory_limit_bytes;
        let ok = unsafe {
            SetInformationJobObject(
                job.handle,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                &info as *const _ as *const c_void,
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        };
        if ok == 0 {
            return Err("SetInformationJobObject failed".to_string());
        }
        Ok(job)
    }

    pub fn assign(&self, raw_process_handle: *mut c_void) -> Result<(), String> {
        let ok = unsafe { AssignProcessToJobObject(self.handle, raw_process_handle) };
        if ok == 0 {
            return Err("AssignProcessToJobObject failed".to_string());
        }
        Ok(())
    }

    pub fn terminate(&self, exit_code: u32) -> bool {
        unsafe { TerminateJobObject(self.handle, exit_code) != 0 }
    }

    pub fn active_processes(&self) -> u32 {
        let mut acct = JobObjectBasicAccountingInformation::default();
        let mut ret_len: u32 = 0;
        let ok = unsafe {
            QueryInformationJobObject(
                self.handle,
                JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION,
                &mut acct as *mut _ as *mut c_void,
                std::mem::size_of::<JobObjectBasicAccountingInformation>() as u32,
                &mut ret_len,
            )
        };
        if ok == 0 {
            return 0;
        }
        acct.active_processes
    }
}

impl Drop for JobObject {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { CloseHandle(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

/// Current host process working-set RSS in KiB.
pub fn current_rss_kb() -> u64 {
    let mut pmc = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        ..Default::default()
    };
    let ok = unsafe {
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb)
    };
    if ok == 0 {
        return 0;
    }
    (pmc.working_set_size as u64) / 1024
}

pub fn suppress_crash_dialogs() {
    unsafe {
        let _ = SetErrorMode(
            SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX,
        );
    }
}

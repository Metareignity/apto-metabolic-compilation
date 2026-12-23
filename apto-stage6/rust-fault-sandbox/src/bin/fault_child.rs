//! Isolated OS child binary simulating compiled candidate reflexes under Win32 Job + MMU.
//! Waits for a single line on stdin so the parent always finishes `AssignProcessToJobObject` first.

use std::io::{self, Read};
use std::ptr;

use apto_fault_sandbox::win_job::{
    suppress_crash_dialogs, VirtualAlloc, EXIT_STATUS_NO_MEMORY, MEM_COMMIT, MEM_RESERVE,
    PAGE_READONLY, PAGE_READWRITE,
};

fn main() {
    suppress_crash_dialogs();
    let mode = std::env::args().nth(1).unwrap_or_else(|| "healthy".to_string());

    // Synchronize strictly after parent attaches us to the Job Object.
    let mut sync = [0u8; 1];
    let _ = io::stdin().read(&mut sync);

    match mode.as_str() {
        "healthy" => {
            std::process::exit(0);
        }
        "access_violation" => unsafe {
            let p = VirtualAlloc(ptr::null_mut(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READONLY);
            if p.is_null() {
                std::process::exit(2);
            }
            // Hardware MMU violation -> raises EXCEPTION_ACCESS_VIOLATION (0xC0000005).
            ptr::write_volatile(p as *mut u8, 0xAB);
            std::process::exit(3);
        },
        "infinite_loop" => {
            let mut x: u64 = 1;
            loop {
                x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
                std::hint::black_box(x);
            }
        }
        "ram_bomb" => unsafe {
            const CHUNK: usize = 4 * 1024 * 1024;
            for _ in 0..64 {
                // Attempt up to 256 MB commit under a 64 MB Job Object limit.
                let p = VirtualAlloc(ptr::null_mut(), CHUNK, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if p.is_null() {
                    // OS kernel denied commit per JOB_OBJECT_LIMIT_PROCESS_MEMORY = 64 MB.
                    std::process::exit(EXIT_STATUS_NO_MEMORY as i32);
                }
                // Touch every page so physical commit/working set is enforced immediately.
                let mut off = 0usize;
                while off < CHUNK {
                    ptr::write_volatile((p as *mut u8).add(off), 0x5A);
                    off += 4096;
                }
            }
            // Should never reach here under 64 MB limit.
            std::process::exit(4);
        },
        _ => std::process::exit(99),
    }
}

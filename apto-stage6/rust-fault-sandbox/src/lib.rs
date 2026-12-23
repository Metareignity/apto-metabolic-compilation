//! Standalone zero-dependency Win32 Tier-2 OS fault-containment primitives.
//! Mirrors `apto-boundary/crates/apto-watchdog/src/job.rs` ABI without mutating locked crates.

pub mod win_job;

#[cfg(test)]
mod tests {
    use super::win_job::{current_rss_kb, JobObject};

    #[test]
    fn job_object_abi_and_rss_work() {
        let job = JobObject::create(64 * 1024 * 1024).expect("create JobObject");
        assert_eq!(job.active_processes(), 0);
        assert!(current_rss_kb() > 0);
    }
}

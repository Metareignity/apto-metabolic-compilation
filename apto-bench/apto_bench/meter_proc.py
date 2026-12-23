"""Out-of-band Windows Job Object CPU meter (tree-wide kernel+user CPU time)."""

from dataclasses import dataclass
import ctypes
from ctypes import wintypes
import subprocess
import time
from typing import Dict, List, Optional

JOBOBJECT_BASIC_ACCOUNTING_INFORMATION = 1
JOBOBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x0100
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
PROCESS_ALL_ACCESS = 0x1F0FFF


class JobBasicAccounting(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64),
        ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


class JobBasicLimit(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JobExtendedLimit(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JobBasicLimit),
        ("IoInfo", IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


k32 = ctypes.windll.kernel32
k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
k32.CreateJobObjectW.restype = wintypes.HANDLE
k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
k32.SetInformationJobObject.restype = wintypes.BOOL
k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
k32.QueryInformationJobObject.restype = wintypes.BOOL
k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
k32.AssignProcessToJobObject.restype = wintypes.BOOL
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.OpenProcess.restype = wintypes.HANDLE
k32.CloseHandle.argtypes = [wintypes.HANDLE]
k32.CloseHandle.restype = wintypes.BOOL


@dataclass
class MeteredRunResult:
    exit_code: int
    stdout: str
    stderr: str
    cpu_seconds: float
    wall_seconds: float
    total_job_processes: int
    active_job_processes: int


def run_metered_subprocess(
    cmd: List[str],
    mem_limit_bytes: int = 2 * 1024 * 1024 * 1024,
    timeout_sec: float = 180.0,
    env: Optional[Dict[str, str]] = None,
) -> MeteredRunResult:
    """Spawn child inside a Windows Job Object and measure exact tree-wide OS CPU time."""
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError("CreateJobObjectW failed")
    try:
        ext = JobExtendedLimit()
        ext.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY
        ext.ProcessMemoryLimit = mem_limit_bytes
        ok = k32.SetInformationJobObject(
            job, JOBOBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(ext), ctypes.sizeof(ext)
        )
        if not ok:
            raise OSError("SetInformationJobObject failed")

        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        p_handle = k32.OpenProcess(PROCESS_ALL_ACCESS, False, proc.pid)
        if p_handle:
            try:
                k32.AssignProcessToJobObject(job, p_handle)
            finally:
                k32.CloseHandle(p_handle)

        stdout, stderr = proc.communicate(timeout=timeout_sec)
        wall_sec = time.perf_counter() - t0

        acc = JobBasicAccounting()
        ret_len = wintypes.DWORD(0)
        k32.QueryInformationJobObject(
            job, JOBOBJECT_BASIC_ACCOUNTING_INFORMATION, ctypes.byref(acc), ctypes.sizeof(acc), ctypes.byref(ret_len)
        )
        # Brief bounded settle ONLY when child exited cleanly so Windows venvlauncher.exe shim finishes teardown
        if int(proc.returncode or 0) == 0 and int(acc.ActiveProcesses) > 0:
            for _ in range(10):
                time.sleep(0.025)
                k32.QueryInformationJobObject(
                    job, JOBOBJECT_BASIC_ACCOUNTING_INFORMATION, ctypes.byref(acc), ctypes.sizeof(acc), ctypes.byref(ret_len)
                )
                if int(acc.ActiveProcesses) == 0:
                    break
        cpu_100ns = max(0, acc.TotalUserTime) + max(0, acc.TotalKernelTime)
        cpu_sec = float(cpu_100ns) * 1e-7
        return MeteredRunResult(
            exit_code=int(proc.returncode or 0),
            stdout=stdout,
            stderr=stderr,
            cpu_seconds=cpu_sec,
            wall_seconds=wall_sec,
            total_job_processes=int(acc.TotalProcesses),
            active_job_processes=int(acc.ActiveProcesses),
        )
    finally:
        k32.CloseHandle(job)

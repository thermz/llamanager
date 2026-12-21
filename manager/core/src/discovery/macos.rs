//! macOS process enumeration using libproc (`proc_listallpids`, `proc_pidinfo`,
//! `proc_pidpath`) and `sysctl` `KERN_PROCARGS2` for exact argv. Only processes of the
//! current effective user are returned; zombies are skipped.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

use super::ProcessInfo;

/// `pbi_status` / `p_stat` value of a zombie process (`SZOMB` in sys/proc.h).
const SZOMB: u32 = 5;

pub fn list_processes() -> Vec<ProcessInfo> {
    let my_uid = unsafe { libc::geteuid() };
    let mut out = Vec::new();
    for pid in list_all_pids() {
        if let Some(info) = read_process(pid, my_uid) {
            out.push(info);
        }
    }
    out
}

fn list_all_pids() -> Vec<u32> {
    // 1 MiB = 262144 pid slots, far above the process table of a desktop Mac.
    const MAX_BYTES: usize = 1 << 20;
    let mut buf: Vec<libc::pid_t> = vec![0; MAX_BYTES / std::mem::size_of::<libc::pid_t>()];
    // SAFETY: buffer is valid for MAX_BYTES bytes; proc_listallpids returns the number of
    // pids written (not bytes).
    let count = unsafe { libc::proc_listallpids(buf.as_mut_ptr() as *mut c_void, MAX_BYTES as c_int) };
    if count <= 0 {
        return Vec::new();
    }
    let n = (count as usize).min(buf.len());
    buf.truncate(n);
    buf.into_iter().filter(|pid| *pid > 0).map(|pid| pid as u32).collect()
}

fn read_bsdinfo(pid: c_int) -> Option<libc::proc_bsdinfo> {
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as c_int;
    // SAFETY: `info` is a valid writable proc_bsdinfo of `size` bytes.
    let rc = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTBSDINFO,
            0,
            &mut info as *mut libc::proc_bsdinfo as *mut c_void,
            size,
        )
    };
    if rc != size { None } else { Some(info) }
}

fn read_process(pid: u32, my_uid: libc::uid_t) -> Option<ProcessInfo> {
    let pid_i = c_int::try_from(pid).ok()?;
    let info = read_bsdinfo(pid_i)?;
    if info.pbi_uid != my_uid {
        return None;
    }
    if info.pbi_status == SZOMB || info.pbi_pid == 0 {
        return None;
    }
    let exe = proc_executable(pid_i);
    let mut argv = proc_argv(pid_i).unwrap_or_default();
    if argv.is_empty() {
        argv = vec![exe.as_ref()?.to_string_lossy().into_owned()];
    }
    let started_at_unix = if info.pbi_start_tvsec > 0 { Some(info.pbi_start_tvsec) } else { None };
    Some(ProcessInfo {
        pid,
        ppid: info.pbi_ppid,
        uid: info.pbi_uid,
        exe,
        argv,
        cwd: proc_cwd(pid_i),
        started_at_unix,
    })
}

fn proc_executable(pid: c_int) -> Option<PathBuf> {
    let mut buf = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: buffer is valid for buf.len() bytes and proc_pidpath writes at most that many.
    let rc = unsafe { libc::proc_pidpath(pid, buf.as_mut_ptr() as *mut c_void, buf.len() as u32) };
    if rc <= 0 {
        return None;
    }
    let len = (rc as usize).min(buf.len());
    let text = String::from_utf8_lossy(&buf[..len]);
    let path = text.trim_end_matches('\0');
    if path.is_empty() { None } else { Some(PathBuf::from(path)) }
}

/// Parses `sysctl KERN_PROCARGS2`: `[argc: i32][exec_path\0][\0 padding][argv[0]\0 ...]`.
fn proc_argv(pid: c_int) -> Option<Vec<String>> {
    let buf = fetch_procargs2(pid, 256 * 1024)?;
    let data = buf.as_slice();
    if data.len() < 4 {
        return None;
    }
    let argc = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
    if !(0..=65_536).contains(&argc) {
        return None;
    }
    let mut off = 4usize;
    // Executable path (NUL terminated).
    let end = data[off..].iter().position(|b| *b == 0)? + off;
    off = end + 1;
    // NUL padding between the exec path and argv[0].
    while off < data.len() && data[off] == 0 {
        off += 1;
    }
    let mut argv = Vec::with_capacity(argc as usize);
    for _ in 0..argc {
        if off >= data.len() {
            break;
        }
        let end = data[off..].iter().position(|b| *b == 0).map(|p| p + off).unwrap_or(data.len());
        argv.push(String::from_utf8_lossy(&data[off..end]).into_owned());
        off = end + 1;
    }
    if argv.is_empty() { None } else { Some(argv) }
}

fn fetch_procargs2(pid: c_int, initial: usize) -> Option<Vec<u8>> {
    for capacity in [initial, 1 << 20] {
        let mut buf = vec![0u8; capacity];
        let mut size = capacity;
        let mut mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid];
        // SAFETY: mib has 3 valid entries; buf is writable for `size` bytes.
        let rc = unsafe {
            libc::sysctl(
                mib.as_mut_ptr(),
                3,
                buf.as_mut_ptr() as *mut c_void,
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && size >= 4 && size <= capacity {
            buf.truncate(size);
            return Some(buf);
        }
    }
    None
}

fn proc_cwd(pid: c_int) -> Option<PathBuf> {
    let mut info: libc::proc_vnodepathinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_vnodepathinfo>() as c_int;
    // SAFETY: `info` is a valid writable proc_vnodepathinfo of `size` bytes.
    let rc = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDVNODEPATHINFO,
            0,
            &mut info as *mut libc::proc_vnodepathinfo as *mut c_void,
            size,
        )
    };
    if rc <= 0 {
        return None;
    }
    // `vip_path` is `[[c_char; 32]; 32]` (1024 contiguous bytes) in libc.
    let raw = info.pvi_cdir.vip_path.as_ptr() as *const c_char;
    // SAFETY: the kernel guarantees NUL termination inside the 1024-byte path field; we
    // bound the scan to that field to be defensive.
    let bytes = unsafe { std::slice::from_raw_parts(raw as *const u8, 1024) };
    let len = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    if len == 0 {
        return None;
    }
    let cstr = CStr::from_bytes_with_nul(&bytes[..=len]).ok()?;
    let text = cstr.to_string_lossy();
    if text.is_empty() { None } else { Some(PathBuf::from(text.as_ref())) }
}

pub(crate) fn process_is_zombie(pid: u32) -> bool {
    let Ok(pid_i) = c_int::try_from(pid) else { return false };
    match read_bsdinfo(pid_i) {
        Some(info) => info.pbi_status == SZOMB,
        // libproc returns 0 (no bsdinfo) for a zombie that is still in the process table
        // (`kill(pid, 0)` succeeds) but has already exited and waits to be reaped.
        None => true,
    }
}

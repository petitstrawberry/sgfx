//! Bound logical device allocations using the machine's memory capacity.
use std::sync::OnceLock;

const MIB: u64 = 1024 * 1024;
/// Used only when the amount of physical memory is unknown.
const FALLBACK: usize = 512 * MIB as usize;

fn from_capacity(bytes: u64) -> usize {
    // A buffer can have a host mirror next to its GPU resource. Leave the other
    // half of physical RAM for those, the application and the kernel.
    usize::try_from(bytes / 2 / MIB * MIB).unwrap_or(usize::MAX)
}

#[cfg(target_os = "scarlet")]
fn physical_memory() -> Option<u64> {
    scarlet_os::system::memory_info()
        .ok()
        .map(|info| info.total_bytes)
}

#[cfg(target_os = "linux")]
fn physical_memory() -> Option<u64> {
    use std::ffi::{c_int, c_long};
    unsafe extern "C" {
        fn sysconf(name: c_int) -> c_long;
    }
    // The values are the same in glibc and musl on every architecture.
    const SC_PAGESIZE: c_int = 30;
    const SC_PHYS_PAGES: c_int = 85;
    // SAFETY: sysconf takes no pointers and returns -1 for an unknown value.
    let (page, pages) = unsafe { (sysconf(SC_PAGESIZE), sysconf(SC_PHYS_PAGES)) };
    u64::try_from(page)
        .ok()?
        .checked_mul(u64::try_from(pages).ok()?)
}

#[cfg(not(any(target_os = "scarlet", target_os = "linux")))]
fn physical_memory() -> Option<u64> {
    None
}

pub(crate) fn heap_size() -> usize {
    static SIZE: OnceLock<usize> = OnceLock::new();
    *SIZE.get_or_init(|| {
        let total = physical_memory().unwrap_or(0);
        let size = match from_capacity(total) {
            0 => FALLBACK,
            size => size,
        };
        #[cfg(target_os = "scarlet")]
        eprintln!("[SGFX Vulkan] shared memory heap: bytes={size} physical_total={total}");
        size
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn heap_is_half_of_physical_memory() {
        assert_eq!(from_capacity(0), 0);
        assert_eq!(from_capacity(2 * MIB - 1), 0);
        assert_eq!(from_capacity(2048 * MIB), 1024 * MIB as usize);
        assert_eq!(from_capacity(4095 * MIB), 2047 * MIB as usize);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(from_capacity(16384 * MIB), 8192 * MIB as usize);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_heap_follows_the_installed_memory() {
        let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap();
        let total_kib: u64 = meminfo
            .lines()
            .find_map(|line| line.strip_prefix("MemTotal:"))
            .and_then(|value| value.trim().strip_suffix(" kB"))
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(physical_memory(), Some(total_kib * 1024));
        assert_eq!(heap_size(), from_capacity(total_kib * 1024));
    }
}

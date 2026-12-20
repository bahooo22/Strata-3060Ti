// pack: nemochonk_hw_policy.cpp
#include "nemochonk_hw_policy_part01.cuh"
}

AmdgpuSysfsVramInfo read_linux_amdgpu_sysfs_vram(const std::string& pci_bdf) {
    return read_linux_amdgpu_sysfs_vram_at("/sys/bus/pci/devices", pci_bdf);
}

AmdgpuSysfsVramInfo read_linux_amdgpu_sysfs_vram_at(
    const std::string& sysfs_pci_root, const std::string& pci_bdf) {
    AmdgpuSysfsVramInfo info{};
    info.pci_bdf = pci_bdf;

    if (!is_safe_pci_bdf(pci_bdf)) {
        info.error = "invalid PCI BDF string";
        return info;
    }

    std::string norm_bdf = pci_bdf;
    for (char& c : norm_bdf) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    info.pci_bdf = norm_bdf;

    const std::filesystem::path dev_dir = std::filesystem::path(sysfs_pci_root) / norm_bdf;
    const std::filesystem::path total_path = dev_dir / "mem_info_vram_total";
    const std::filesystem::path used_path = dev_dir / "mem_info_vram_used";

    uint64_t total_b = 0;
    uint64_t used_b = 0;
    if (!read_u64_sysfs_file(total_path, total_b)) {
        info.error = "failed to read " + total_path.string();
        return info;
    }
    if (!read_u64_sysfs_file(used_path, used_b)) {
        info.error = "failed to read " + used_path.string();
        return info;
    }

    info.vram_total_bytes = total_b;
    info.vram_used_bytes = used_b;
    info.vram_free_bytes = (total_b > used_b) ? (total_b - used_b) : 0u;

    // GTT counters are optional supplemental telemetry.
    (void) read_u64_sysfs_file(dev_dir / "mem_info_gtt_total", info.gtt_total_bytes);
    (void) read_u64_sysfs_file(dev_dir / "mem_info_gtt_used", info.gtt_used_bytes);

    info.valid = true;
    return info;
}

uint64_t compute_vram_reserve_bytes(TargetArchFamily arch, bool is_windows_wddm) noexcept {
    if (is_uma_target(arch) || arch == TargetArchFamily::HostSimGpu) {
        return 0ull;
    }
    const HardwareCapabilityProfile p = get_hw_policy(arch);
    uint64_t reserve_mib = p.vram_reserve_mib;
    if (reserve_mib == 0u) {
        reserve_mib = kDiscreteBaseVramReserveMib;
    }
    if (is_windows_wddm) {
        reserve_mib += kWddmRuntimeReserveOverheadMib;
    }
    return reserve_mib << 20;
}

uint64_t compute_unified_memory_budget_bytes(
    TargetArchFamily arch,
    uint64_t         total_physical_bytes,
    uint64_t         avail_physical_bytes,
    uint64_t         os_ram_reserve_bytes,
    bool             is_windows_wddm) noexcept {
    const uint64_t base_avail = (avail_physical_bytes > 0u) ? avail_physical_bytes : total_physical_bytes;
    if (is_uma_target(arch) || arch == TargetArchFamily::HostSimGpu) {
        // Unified memory architecture: never stack a discrete VRAM floor on top of the OS RAM reserve.
        return (base_avail > os_ram_reserve_bytes) ? (base_avail - os_ram_reserve_bytes) : 0ull;
    }
    const uint64_t vram_floor = compute_vram_reserve_bytes(arch, is_windows_wddm);
    const uint64_t total_floor = vram_floor + os_ram_reserve_bytes;
    return (base_avail > total_floor) ? (base_avail - total_floor) : 0ull;
}

TrimWorkingSetResult trim_process_working_set() noexcept {
    TrimWorkingSetResult res{};

#if defined(_WIN32)
    struct WinProcessMemCounters {
        DWORD  cb;
        DWORD  PageFaultCount;
        SIZE_T PeakWorkingSetSize;
        SIZE_T WorkingSetSize;
        SIZE_T QuotaPeakPagedPoolUsage;
        SIZE_T QuotaPagedPoolUsage;
        SIZE_T QuotaPeakNonPagedPoolUsage;
        SIZE_T QuotaNonPagedPoolUsage;
        SIZE_T PagefileUsage;
        SIZE_T PeakPagefileUsage;
    };
    using GetMemFn = BOOL(WINAPI*)(HANDLE, WinProcessMemCounters*, DWORD);
    using EmptyWsFn = BOOL(WINAPI*)(HANDLE);

    HMODULE k32 = ::GetModuleHandleA("kernel32.dll");
    HMODULE psapi = nullptr;
    auto query_ws = [&](uint64_t& out_rss) {
        GetMemFn fn = nullptr;
        if (k32) fn = reinterpret_cast<GetMemFn>(reinterpret_cast<void*>(::GetProcAddress(k32, "K32GetProcessMemoryInfo")));
        if (!fn && !psapi) psapi = ::LoadLibraryA("psapi.dll");
        if (!fn && psapi) fn = reinterpret_cast<GetMemFn>(reinterpret_cast<void*>(::GetProcAddress(psapi, "GetProcessMemoryInfo")));
        if (!fn) return false;
        WinProcessMemCounters pmc{};
        pmc.cb = sizeof(pmc);
        if (!fn(::GetCurrentProcess(), &pmc, sizeof(pmc))) return false;
        out_rss = static_cast<uint64_t>(pmc.WorkingSetSize);
        return true;
    };

    (void) query_ws(res.rss_before_bytes);
    HANDLE self = ::GetCurrentProcess();
    const BOOL ws_ok = ::SetProcessWorkingSetSizeEx(
        self, static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1), 0);

    EmptyWsFn empty_fn = nullptr;
    if (k32) empty_fn = reinterpret_cast<EmptyWsFn>(reinterpret_cast<void*>(::GetProcAddress(k32, "K32EmptyWorkingSet")));
    if (!empty_fn && !psapi) psapi = ::LoadLibraryA("psapi.dll");
    if (!empty_fn && psapi) empty_fn = reinterpret_cast<EmptyWsFn>(reinterpret_cast<void*>(::GetProcAddress(psapi, "EmptyWorkingSet")));
    const BOOL emp_ok = empty_fn ? empty_fn(self) : FALSE;
    (void) query_ws(res.rss_after_bytes);
    if (psapi) ::FreeLibrary(psapi);

    res.supported = true;
    res.ok = (ws_ok != FALSE) || (emp_ok != FALSE);
    res.trimmed_bytes = (res.rss_before_bytes > res.rss_after_bytes)
        ? (res.rss_before_bytes - res.rss_after_bytes) : 0ull;
    res.platform_note = res.ok ? "windows: SetProcessWorkingSetSizeEx + EmptyWorkingSet"
                               : "windows: working set trim failed";

#elif defined(__linux__)
    res.rss_before_bytes = read_linux_rss_bytes();
    res.supported = true;
#if defined(__GLIBC__)
    (void) ::malloc_trim(0);
    res.ok = true;
    res.platform_note = "linux: glibc malloc_trim(0)";
#else
    res.ok = true;
    res.platform_note = "linux: non-glibc allocator (no malloc_trim)";
#endif
    res.rss_after_bytes = read_linux_rss_bytes();
    res.trimmed_bytes = (res.rss_before_bytes > res.rss_after_bytes)
        ? (res.rss_before_bytes - res.rss_after_bytes) : 0ull;

#elif defined(__APPLE__)
    auto query_mach_rss = []() -> uint64_t {
        mach_task_basic_info_data_t info{};
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                        reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
            return static_cast<uint64_t>(info.resident_size);
        }
        return 0ull;
    };
    res.rss_before_bytes = query_mach_rss();
    ::malloc_zone_pressure_relief(nullptr, 0);
    res.rss_after_bytes = query_mach_rss();
    res.supported = true;
    res.ok = true;
    res.trimmed_bytes = (res.rss_before_bytes > res.rss_after_bytes)
        ? (res.rss_before_bytes - res.rss_after_bytes) : 0ull;
    res.platform_note = "macos: malloc_zone_pressure_relief";

#else
    res.supported = false;
    res.ok = false;
    res.platform_note = "unsupported platform";
#endif

    return res;
}

bool release_file_mapped_working_set(const void* addr, size_t bytes) noexcept {
    if (addr == nullptr || bytes == 0u) return false;
#if defined(__linux__) || defined(__APPLE__)
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) return false;
    const uintptr_t p_sz = static_cast<uintptr_t>(page_sz);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t aligned = raw & ~(p_sz - 1u);
    const size_t adj_len = bytes + static_cast<size_t>(raw - aligned);
    return ::madvise(reinterpret_cast<void*>(aligned), adj_len, MADV_DONTNEED) == 0;
#else
    (void) addr;
    (void) bytes;
    return false;
#endif
}

} // namespace strata::nemochonk

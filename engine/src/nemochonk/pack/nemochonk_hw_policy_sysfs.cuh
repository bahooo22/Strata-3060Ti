// pack: nemochonk_hw_policy_sysfs.cuh - part 01 of the nemochonk_hw_policy split. hw policy host helpers: sysfs reads, PCI BDF/arch suffix checks, env set
// =============================================================================
// engine/src/nemochonk/nemochonk_hw_policy.cpp
//
// Full hardware capability matrix, quirk guards, WDDM/UMA VRAM reservation
// calculations, RDNA4 pre-init environment enforcement, Linux amdgpu sysfs
// telemetry, and cross-platform working-set trimming.
// =============================================================================

#include "strata/nemochonk/nemochonk_hw_policy.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <sys/mman.h>
#include <unistd.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

namespace strata::nemochonk {

namespace {

bool starts_with_icase(std::string_view hay, std::string_view prefix) noexcept {
    if (hay.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        const auto c1 = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(hay[i])));
        const auto c2 = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(prefix[i])));
        if (c1 != c2) return false;
    }
    return true;
}

bool contains_icase(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (hay.size() < needle.size()) return false;
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        if (starts_with_icase(hay.substr(i), needle)) return true;
    }
    return false;
}

std::string_view strip_hip_arch_suffix(std::string_view gcn_arch) noexcept {
    const size_t colon = gcn_arch.find(':');
    return colon == std::string_view::npos ? gcn_arch : gcn_arch.substr(0, colon);
}

bool is_safe_pci_bdf(std::string_view bdf) noexcept {
    if (bdf.empty() || bdf.size() > 64) return false;
    if (bdf.find("..") != std::string_view::npos) return false;
    for (char ch : bdf) {
        const auto uc = static_cast<unsigned char>(ch);
        if (!(std::isalnum(uc) || ch == ':' || ch == '.')) {
            return false;
        }
    }
    return true;
}

bool read_u64_sysfs_file(const std::filesystem::path& path, uint64_t& out_val) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::string token;
    ifs >> token;
    if (token.empty()) return false;
    char* end_ptr = nullptr;
    const unsigned long long parsed = std::strtoull(token.c_str(), &end_ptr, 0);
    if (end_ptr == token.c_str() || *end_ptr != '\0') return false;
    out_val = static_cast<uint64_t>(parsed);
    return true;
}

bool set_env_var(const char* name, const char* value, bool overwrite) noexcept {
    if (!name || !value) return false;
#if defined(_WIN32)
    if (!overwrite && std::getenv(name) != nullptr) return true;
    return _putenv_s(name, value) == 0;
#else
    return ::setenv(name, value, overwrite ? 1 : 0) == 0;
#endif
}

#if defined(__linux__)
uint64_t read_linux_rss_bytes() noexcept {
    std::ifstream ifs("/proc/self/statm");
    if (!ifs.is_open()) return 0u;
    unsigned long long size_pages = 0;
    unsigned long long rss_pages = 0;
    if (!(ifs >> size_pages >> rss_pages)) return 0u;
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) return 0u;
    return static_cast<uint64_t>(rss_pages) * static_cast<uint64_t>(page_sz);
}
#endif

} // namespace

const std::vector<TargetArchFamily>& all_target_arch_families() noexcept {
    static const std::vector<TargetArchFamily> kAll = {
        TargetArchFamily::CudaPascalSm60_61,
        TargetArchFamily::CudaVoltaSm70,
        TargetArchFamily::CudaTuringSm75,
        TargetArchFamily::CudaAmpereSm80_86,
        TargetArchFamily::CudaAdaSm89,
        TargetArchFamily::CudaHopperSm90a,
        TargetArchFamily::CudaBlackwellSm100_120,
        TargetArchFamily::CudaDgxSparkSm121,
        TargetArchFamily::HipCdnaGfx906,
        TargetArchFamily::HipCdnaGfx90a_942,
        TargetArchFamily::HipCdna4Gfx950,
        TargetArchFamily::HipRdna2Gfx1030,
        TargetArchFamily::HipRdna3Gfx1100,
        TargetArchFamily::HipStrixHaloGfx1151,
        TargetArchFamily::HipRdna4Gfx1201,
        TargetArchFamily::MetalAppleSiliconUma,
        TargetArchFamily::SyclXeHpg,
        TargetArchFamily::SyclXe2Battlemage,
        TargetArchFamily::SyclXe3Uma,
        TargetArchFamily::HostSimGpu,
    };
    return kAll;
}

HardwareCapabilityProfile get_hw_policy(TargetArchFamily arch) noexcept {
    return query_hw_policy(arch, -1, -1);
}

HardwareCapabilityProfile query_hw_policy(TargetArchFamily arch, int cc_major, int cc_minor) noexcept {
    HardwareCapabilityProfile p{};
    p.arch = arch;
    p.arch_name = target_arch_name(arch);
    p.warp_size = kNvidiaWarpSize;
    p.sub_group_size = kNvidiaWarpSize;
    p.uma_zero_copy = is_uma_target(arch);
    p.zero_pcie_staging = p.uma_zero_copy;
    p.stack_vram_and_ram_floors = !p.uma_zero_copy;

    switch (arch) {
        case TargetArchFamily::CudaPascalSm60_61: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_60_61";
            p.matrix_isa = MatrixIsaKind::CudaDp4aOrArith;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = 32u;
            p.sub_group_size = 32u;
            // sm_61 (GTX 10-series / P40) has native dp4a; sm_60 (P100) uses arithmetic dp4a fallback.
            const bool is_sm60 = (cc_major == 6 && cc_minor == 0);
            p.has_dp4a = !is_sm60;
            p.sm60_arith_dp4a_fallback = (cc_major < 0) || is_sm60;
            p.non_cluster_gdp = true;
            p.vram_reserve_mib = kPascalVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaVoltaSm70: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_70";
            p.matrix_isa = MatrixIsaKind::CudaWmmaFp16;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.volta_latency_pipelined_attn = true;
            p.non_cluster_gdp = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaTuringSm75: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_75";
            p.matrix_isa = MatrixIsaKind::CudaMmaM16N8K8Fp16_M8N8K16Int8;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k8_fp16 = true;
            p.m8n8k16_int8 = true;
            p.turing_active_block_topk = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaAmpereSm80_86: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_80_86";
            p.matrix_isa = MatrixIsaKind::CudaMmaM16N8K16Fp16_M16N8K32Int8;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.e2m1_sw_unpack_fp16_clamp = true;
            p.cp_async = true;
            p.peer_ampere_eligible = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaAdaSm89: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_89";
            p.matrix_isa = MatrixIsaKind::CudaAdaFp8Int8M16N8K32;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.cp_async = true;
            p.ada_3x_prmt_e2m1_unpack = true;
            p.ue8m0_fp8_int8_m16n8k32 = true;
            p.l2_cache_pin_mib = kAdaL2CachePinMib;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaHopperSm90a: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_90a";
            p.matrix_isa = MatrixIsaKind::CudaHopperFp8Wgmma;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.cp_async = true;
            p.hopper_fp8_wgmma = true;
            p.tma = true;
            p.pdl = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaBlackwellSm100_120: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_100_120";
            p.matrix_isa = MatrixIsaKind::CudaBlackwellMxf8f6f4;
            p.graph_mode = GraphExecutionMode::CudaGraphConditionalIf;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.cp_async = true;
            p.tma = true;
            p.pdl = true;
            p.pdl_prewait_loads = true;
            p.native_mxf8f6f4_m16n8k64_w4a8 = true;
            p.hardware_ue8m0 = true;
            p.s32_to_f32_bias_trick = true;
            p.cuda_graph_cond_if = true;
            p.l2_cache_pin_mib = kBlackwellL2CachePinMib;
            p.requires_sm120_vs_sm121_guard = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaDgxSparkSm121: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_121";
            p.matrix_isa = MatrixIsaKind::CudaBlackwellMxf8f6f4;
            p.graph_mode = GraphExecutionMode::CudaGraphConditionalIf;
            p.host_co_compute = HostCoComputeIsa::Arm64Neon;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.cp_async = true;
            p.tma = true;
            p.pdl = true;
            p.pdl_prewait_loads = true;
            p.native_mxf8f6f4_m16n8k64_w4a8 = true;
            p.hardware_ue8m0 = true;
            p.s32_to_f32_bias_trick = true;
            p.cuda_graph_cond_if = true;
            p.compact_64sm_bulk_copy_tiles = true;
            p.requires_sm120_vs_sm121_guard = true;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
        case TargetArchFamily::HipCdnaGfx906: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx906";
            p.matrix_isa = MatrixIsaKind::HipCdnaMfma;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kCdnaWaveSize;
            p.sub_group_size = kCdnaWaveSize;
            p.hip_wave64 = true;
            p.cdna_wave64_mfma = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipCdnaGfx90a_942: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx90a_942";
            p.matrix_isa = MatrixIsaKind::HipCdnaMfma;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kCdnaWaveSize;
            p.sub_group_size = kCdnaWaveSize;
            p.hip_wave64 = true;
            p.cdna_wave64_mfma = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipCdna4Gfx950: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx950";
            p.matrix_isa = MatrixIsaKind::HipCdna4Fp4Mfma;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kCdnaWaveSize;
            p.sub_group_size = kCdnaWaveSize;
            p.hip_wave64 = true;
            p.cdna_wave64_mfma = true;
            p.cdna4_f8f6f4_mfma = true;
            p.hardware_ue8m0 = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipRdna2Gfx1030: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx1030";
            p.matrix_isa = MatrixIsaKind::HipRdna2Dot4Dpp;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kRdnaWaveSize;
            p.sub_group_size = kRdnaWaveSize;
            p.hip_wave32 = true;
            p.rdna2_v_dot4_dpp = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipRdna3Gfx1100: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx1100";
            p.matrix_isa = MatrixIsaKind::HipRdna3WmmaIu8W32;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kRdnaWaveSize;
            p.sub_group_size = kRdnaWaveSize;
            p.hip_wave32 = true;
            p.rdna3_wmma_iu8_w32 = true;
            p.rdna3_v_perm_e2m1_2cycle = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipStrixHaloGfx1151: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx1151";
            p.matrix_isa = MatrixIsaKind::HipRdna3WmmaIu8W32;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx512Zen5;
            p.warp_size = kRdnaWaveSize;
            p.sub_group_size = kRdnaWaveSize;
            p.hip_wave32 = true;
            p.rdna3_wmma_iu8_w32 = true;
            p.rdna3_v_perm_e2m1_2cycle = true;
            p.mall_bypass_mib = kStrixHaloMallBypassMib;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
        case TargetArchFamily::HipRdna4Gfx1201: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx1201";
            p.matrix_isa = MatrixIsaKind::HipRdna4WmmaFp8Iu8W32;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kRdnaWaveSize;
            p.sub_group_size = kRdnaWaveSize;
            p.hip_wave32 = true;
            p.rdna3_v_perm_e2m1_2cycle = true;
            p.rdna4_wmma_fp8_iu8_w32 = true;
            p.hip_single_hw_queue_required = true;
            p.amdgpu_sysfs_vram_required = true;
            p.hip_graph_warmup_pad_zero = true;
            p.mall_bypass_mib = kRdna4MallBypassMib;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::MetalAppleSiliconUma: {
            p.vendor = BackendVendor::AppleMetal;
            p.isa_tag = "metal_uma";
            p.matrix_isa = MatrixIsaKind::MetalSimdgroup8x8;
            p.graph_mode = GraphExecutionMode::MetalCommandBuffer;
            p.host_co_compute = HostCoComputeIsa::Arm64Neon;
            p.warp_size = 32u;
            p.sub_group_size = 32u;
            p.metal_shared_zero_copy_16k = true;
            p.metal_simdgroup_8x8 = true;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
        case TargetArchFamily::SyclXeHpg: {
            p.vendor = BackendVendor::IntelSycl;
            p.isa_tag = "xe_hpg";
            p.matrix_isa = MatrixIsaKind::SyclXeXmx8x16x32;
            p.graph_mode = GraphExecutionMode::LevelZeroCommandGraph;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kSyclMandatorySubGroupSize;
            p.sub_group_size = kSyclMandatorySubGroupSize;
            p.sycl_sg16_mandatory = true;
            p.sycl_select_from_group_e2m1_lut = true;
            p.sycl_xmx_8x16x32_int8_joint_matrix = true;
            p.level_zero_command_graph = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::SyclXe2Battlemage: {
            p.vendor = BackendVendor::IntelSycl;
            p.isa_tag = "xe2_battlemage";
            p.matrix_isa = MatrixIsaKind::SyclXeXmx8x16x32;
            p.graph_mode = GraphExecutionMode::LevelZeroCommandGraph;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kSyclMandatorySubGroupSize;
            p.sub_group_size = kSyclMandatorySubGroupSize;
            p.sycl_sg16_mandatory = true;
            p.sycl_select_from_group_e2m1_lut = true;
            p.sycl_xmx_8x16x32_int8_joint_matrix = true;
            p.level_zero_command_graph = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::SyclXe3Uma: {
            p.vendor = BackendVendor::IntelSycl;
            p.isa_tag = "xe3_uma";
            p.matrix_isa = MatrixIsaKind::SyclXeXmx8x16x32;
            p.graph_mode = GraphExecutionMode::LevelZeroCommandGraph;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kSyclMandatorySubGroupSize;
            p.sub_group_size = kSyclMandatorySubGroupSize;
            p.sycl_sg16_mandatory = true;
            p.sycl_select_from_group_e2m1_lut = true;
            p.sycl_xmx_8x16x32_int8_joint_matrix = true;
            p.level_zero_command_graph = true;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
        case TargetArchFamily::HostSimGpu: {
            p.vendor = BackendVendor::HostSim;
            p.isa_tag = "host_sim";
            p.matrix_isa = MatrixIsaKind::HostSimFallback;
            p.graph_mode = GraphExecutionMode::HostSimReplay;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = 32u;
            p.sub_group_size = 32u;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
    }

    return p;
}

TargetArchFamily classify_cuda_arch(int cc_major, int cc_minor) noexcept {
    const int sm = cc_major * 10 + cc_minor;
    if (sm == 121) return TargetArchFamily::CudaDgxSparkSm121;
    if (sm >= 100) return TargetArchFamily::CudaBlackwellSm100_120;
    if (sm >= 90)  return TargetArchFamily::CudaHopperSm90a;
    if (sm == 89)  return TargetArchFamily::CudaAdaSm89;
    if (sm >= 80)  return TargetArchFamily::CudaAmpereSm80_86;
    if (sm >= 75)  return TargetArchFamily::CudaTuringSm75;
    if (sm >= 70)  return TargetArchFamily::CudaVoltaSm70;
    return TargetArchFamily::CudaPascalSm60_61;
}

TargetArchFamily classify_hip_arch(std::string_view gcn_arch) noexcept {
    const std::string_view base = strip_hip_arch_suffix(gcn_arch);
    if (starts_with_icase(base, "gfx120")) return TargetArchFamily::HipRdna4Gfx1201;
    if (starts_with_icase(base, "gfx115")) return TargetArchFamily::HipStrixHaloGfx1151;
    if (starts_with_icase(base, "gfx110")) return TargetArchFamily::HipRdna3Gfx1100;
    if (starts_with_icase(base, "gfx103")) return TargetArchFamily::HipRdna2Gfx1030;
    if (starts_with_icase(base, "gfx95"))  return TargetArchFamily::HipCdna4Gfx950;
    if (starts_with_icase(base, "gfx94") || starts_with_icase(base, "gfx90a")) {
        return TargetArchFamily::HipCdnaGfx90a_942;
    }
    if (starts_with_icase(base, "gfx906") || starts_with_icase(base, "gfx908") || starts_with_icase(base, "gfx90")) {
        return TargetArchFamily::HipCdnaGfx906;
    }
    return TargetArchFamily::HostSimGpu;
}

TargetArchFamily classify_sycl_arch(std::string_view device_name, bool is_uma) noexcept {
    if (is_uma || contains_icase(device_name, "panther") || contains_icase(device_name, "xe3")) {
        return TargetArchFamily::SyclXe3Uma;
    }
    if (contains_icase(device_name, "b580") || contains_icase(device_name, "b70") ||
        contains_icase(device_name, "battlemage") || contains_icase(device_name, "xe2")) {
        return TargetArchFamily::SyclXe2Battlemage;
    }
    return TargetArchFamily::SyclXeHpg;
}

SmBinaryCompatResult check_sm_binary_compatibility(
    int compiled_sm, int runtime_cc_major, int runtime_cc_minor) noexcept {
    SmBinaryCompatResult res{};
    const int runtime_sm = runtime_cc_major * 10 + runtime_cc_minor;
    if (compiled_sm <= 0 || runtime_sm <= 0) {
        res.compatible = false;
        res.reason = "invalid compute capability specifier";
        return res;
    }

    // Explicit sm_120 != sm_121 binary mismatch guard:
    // Discrete Blackwell (sm_120) and DGX Spark GB10 (sm_121) differ in MMA/TMA cluster tiles
    // and UMA capability flags and must never cross-load compiled SASS images.
    if ((compiled_sm == 120 && runtime_sm == 121) ||
        (compiled_sm == 121 && runtime_sm == 120)) {
        res.compatible = false;
        res.reason = "binary mismatch guard: sm_" + std::to_string(compiled_sm) +
                     " image cannot run on sm_" + std::to_string(runtime_sm) +
                     " (explicit sm_120 != sm_121 guard)";
        return res;
    }

    if (compiled_sm > runtime_sm) {
        res.compatible = false;
        res.reason = "binary compiled for sm_" + std::to_string(compiled_sm) +
                     " exceeds runtime sm_" + std::to_string(runtime_sm);
        return res;
    }

    // Major architecture family check for Hopper/Blackwell family-specific instructions (e.g. sm_90a / sm_100a)
    const int compiled_major = compiled_sm / 10;
    if (compiled_major != runtime_cc_major && compiled_major >= 9) {
        res.compatible = false;
        res.reason = "architecture-specific binary sm_" + std::to_string(compiled_sm) +
                     " is incompatible with runtime major cc " + std::to_string(runtime_cc_major);
        return res;
    }

    res.compatible = true;
    res.reason = "ok";
    return res;
}

bool is_peer_pair_compatible(TargetArchFamily primary, TargetArchFamily peer) noexcept {
    if (is_uma_target(primary) || is_uma_target(peer)) return false;
    const HardwareCapabilityProfile p_primary = get_hw_policy(primary);
    const HardwareCapabilityProfile p_peer = get_hw_policy(peer);
    if (p_primary.vendor != p_peer.vendor) return false;
    if (p_primary.vendor == BackendVendor::NvidiaCuda) {
        // Explicit --peer-ampere support: Ampere (sm_80/86) as secondary expert accelerator
        // alongside Ada (sm_89), Hopper (sm_90a), or Blackwell (sm_100/120), or peer of equal/newer tier.
        if (peer == TargetArchFamily::CudaAmpereSm80_86) {
            return p_peer.peer_ampere_eligible &&
                   (primary == TargetArchFamily::CudaAdaSm89 ||
                    primary == TargetArchFamily::CudaHopperSm90a ||
                    primary == TargetArchFamily::CudaBlackwellSm100_120 ||
                    primary == TargetArchFamily::CudaAmpereSm80_86);
        }
        return primary == peer;
    }
    return primary == peer;
}

bool enforce_rdna4_single_hw_queue(bool overwrite) noexcept {
    return set_env_var("GPU_MAX_HW_QUEUES", "1", overwrite);
}

bool apply_pre_init_platform_quirks(TargetArchFamily arch) noexcept {
    if (arch == TargetArchFamily::HipRdna4Gfx1201) {
        return enforce_rdna4_single_hw_queue(true);
    }
    return true;

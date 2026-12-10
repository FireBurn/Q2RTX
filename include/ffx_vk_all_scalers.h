/*
 * Copyright (c) 2026 Q2RTX FSR Vulkan contributors
 * SPDX-License-Identifier: MIT
 *
 * Universal Single-Header Entrypoint for All Scalers and Frame Generation
 * Designed for cross-vendor integration into any Vulkan engine or project:
 * - AMD FidelityFX Super Resolution (FSR 1.0, FSR 2.2, FSR 3.1, FSR 4 Neural)
 * - Intel Xe Super Sampling (spatial prototype / recovered 2.0.2 quality graph)
 * - NVIDIA Deep Learning Super Sampling (DLSS / d4r Swin Attention)
 * - Universal Multi-Frame Generation Presenter (2x, 3x, 4x)
 * - Unified Super Resolution (Unified SR) with Dynamic Resolution Scaling (DRS)
 */

#ifndef FFX_VK_ALL_SCALERS_H
#define FFX_VK_ALL_SCALERS_H

#include <stdbool.h>

#include "ffx_vk_portable.h"
#include "ffx_vk_scaler_catalog.h"
#include "ffx_vk_unified_sr.h"
#include "ffx_vk_xess_contract.h"
#include "ffx_vk_xess_recovered.h"
#include "ffx_vk_dlss_contract.h"
#include "ffx_vk_fsr4_v07.h"
#include "ffx_vk_sgsr2.h"
#include "ffx_vk_nis.h"
#include "ffx_vk_rayregeneration_contract.h"
#include "ffx_vk_framegeneration_presenter.h"

#if defined(__cplusplus)
extern "C" {
#endif

#define FFX_VK_ALL_SCALERS_VERSION_MAJOR 1
#define FFX_VK_ALL_SCALERS_VERSION_MINOR 0
#define FFX_VK_ALL_SCALERS_VERSION_PATCH 0

/* Universal upscaler descriptor for external engines (e.g. OptiScaler/game engines) */
typedef struct FfxVkMasterScalerInfo {
    FfxVkMasterScalerId id;
    const char *name;
    const char *vendor;
    const char *algorithm;
    bool works_on_amd;
    bool works_on_nvidia;
    bool works_on_intel;
    bool supports_drs;
    bool supports_framegen;
} FfxVkMasterScalerInfo;

static inline FfxVkMasterScalerInfo ffxVkGetScalerInfo(FfxVkMasterScalerId id)
{
    FfxVkMasterScalerInfo info = { id, "Off", "None", "None", true, true, true, false, false };
    switch (id) {
    case FFX_VK_SCALER_FSR3_1_4:
        info.name = "AMD FidelityFX Super Resolution 3.1.4 (FSR 3.1.4)";
        info.vendor = "AMD";
        info.algorithm = "Analytical Temporal Filter";
        info.works_on_amd = true;
        info.works_on_nvidia = true;
        info.works_on_intel = true;
        info.supports_drs = false;
        info.supports_framegen = true;
        break;
    case FFX_VK_SCALER_FSR4_NEURAL:
        info.name = "AMD FidelityFX Super Resolution 4 (FSR 4 Neural ML)";
        info.vendor = "AMD";
        info.algorithm = "INT8 / DOT4 Convolutional Neural Model";
        info.works_on_amd = true;
        info.works_on_nvidia = true;
        info.works_on_intel = true;
        info.supports_drs = true;
        info.supports_framegen = true;
        break;
    case FFX_VK_SCALER_FSR3_1_5:
        info.name = "AMD FidelityFX Super Resolution 3.1.6 (FSR 3.1.6)";
        info.vendor = "AMD";
        info.algorithm = "SDK 2.4.0 Temporal Pipeline";
        info.works_on_amd = true;
        info.works_on_nvidia = true;
        info.works_on_intel = true;
        info.supports_drs = false;
        info.supports_framegen = true;
        break;
    case FFX_VK_SCALER_INTEL_XESS:
        info.name = "Intel XeSS 2.0.2 / 3.0 (Quality INT8/DP4a U-Net / spatial fallback)";
        info.vendor = "Intel";
        info.algorithm = "Recovered XeSS 2.0.2 Quality 14-pass INT8/DP4a U-Net + XeSS 3.0.2 presets; spatial fallback elsewhere";
        info.works_on_amd = true;
        info.works_on_nvidia = true;
        info.works_on_intel = true;
        info.supports_drs = true;
        info.supports_framegen = true;
        break;
    case FFX_VK_SCALER_NVIDIA_DLSS:
        info.name = "NVIDIA DLSS 4.5 / d4r (Models E / J / K / M / L)";
        info.vendor = "NVIDIA / d4r";
        info.algorithm = "Native Vulkan DLSS 4.5 Swin Transformer (Models E/J/K/M/L + RR Preset F + 5x/6x MFG)";
        info.works_on_amd = true;
        info.works_on_nvidia = true;
        info.works_on_intel = true;
        info.supports_drs = true;
        info.supports_framegen = true;
        break;
    case FFX_VK_SCALER_UNIFIED_AUTO:
        info.name = "Unified Super Resolution (Auto-Selector)";
        info.vendor = "Universal";
        info.algorithm = "Automatic Hardware-Optimal Governor";
        info.works_on_amd = true;
        info.works_on_nvidia = true;
        info.works_on_intel = true;
        info.supports_drs = true;
        info.supports_framegen = true;
        break;
    case FFX_VK_SCALER_QUALCOMM_SGSR2:
        info.name = "Qualcomm Snapdragon Game Super Resolution 2 (SGSR 2)";
        info.vendor = "Qualcomm";
        info.algorithm = "2-Pass Temporal Compute (YCoCg 11-11-10 + Fast Lanczos)";
        info.works_on_amd = true;
        info.works_on_nvidia = true;
        info.works_on_intel = true;
        info.supports_drs = true;
        info.supports_framegen = true;
        break;
    case FFX_VK_SCALER_NVIDIA_NIS:
        info.name = "NVIDIA Image Scaling v1.0.3 (NIS)";
        info.vendor = "NVIDIA";
        info.algorithm = "Single-Pass 6-Tap Directional Polyphase & Adaptive Sharpening";
        info.works_on_amd = true;
        info.works_on_nvidia = true;
        info.works_on_intel = true;
        info.supports_drs = true;
        info.supports_framegen = true;
        break;
    default:
        break;
    }
    return info;
}

static inline unsigned ffxVkScalerAvailableMaskFromCaps(const FfxVkGpuCapabilities *caps)
{
    unsigned mask =
        (1u << FFX_VK_SCALER_OFF) |
        (1u << FFX_VK_SCALER_FSR3_1_4) |
        (1u << FFX_VK_SCALER_FSR3_1_5) |
        (1u << FFX_VK_SCALER_UNIFIED_AUTO) |
        (1u << FFX_VK_SCALER_QUALCOMM_SGSR2) |
        (1u << FFX_VK_SCALER_NVIDIA_NIS);
    if (!caps)
        return mask;
    if (caps->supportedUpscalersBitmask & (1u << FFX_VK_UPSCALER_FSR4))
        mask |= (1u << FFX_VK_SCALER_FSR4_NEURAL);
    if (caps->supportedUpscalersBitmask & (1u << FFX_VK_UPSCALER_XESS))
        mask |= (1u << FFX_VK_SCALER_INTEL_XESS);
    if (caps->supportedUpscalersBitmask & (1u << FFX_VK_UPSCALER_DLSS))
        mask |= (1u << FFX_VK_SCALER_NVIDIA_DLSS);
    return mask;
}

#if defined(__cplusplus)
}
#endif

#endif /* FFX_VK_ALL_SCALERS_H */

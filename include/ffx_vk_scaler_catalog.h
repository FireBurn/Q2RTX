/* SPDX-License-Identifier: MIT
 * Engine-independent scaler settings. No Vulkan device or UI is required.
 * Stable model IDs preserve the existing master-scaler API values.
 */
#ifndef FFX_VK_SCALER_CATALOG_H
#define FFX_VK_SCALER_CATALOG_H

#include <stdbool.h>
#include <stddef.h>
#include <math.h>

typedef enum FfxVkMasterScalerId {
    FFX_VK_SCALER_OFF = 0,
    FFX_VK_SCALER_FSR3_1_4 = 1,
    FFX_VK_SCALER_FSR4_NEURAL = 2,
    FFX_VK_SCALER_FSR3_1_5 = 3,
    FFX_VK_SCALER_INTEL_XESS = 4,
    FFX_VK_SCALER_NVIDIA_DLSS = 5,
    FFX_VK_SCALER_UNIFIED_AUTO = 6,
    FFX_VK_SCALER_QUALCOMM_SGSR2 = 7,
    FFX_VK_SCALER_NVIDIA_NIS = 8,
    FFX_VK_SCALER_COUNT = 9
} FfxVkMasterScalerId;

typedef enum FfxVkScalerOptionId {
    FFX_VK_SCALER_OPTION_QUALITY,
    FFX_VK_SCALER_OPTION_SHARPNESS,
    FFX_VK_SCALER_OPTION_AUTO_EXPOSURE,
    FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION,
    FFX_VK_SCALER_OPTION_VARIANT,
    FFX_VK_SCALER_OPTION_DLSS_PRESET,
    FFX_VK_SCALER_OPTION_COUNT
} FfxVkScalerOptionId;

typedef enum FfxVkScalerOptionType {
    FFX_VK_SCALER_OPTION_ENUM,
    FFX_VK_SCALER_OPTION_RANGE,
    FFX_VK_SCALER_OPTION_BOOL
} FfxVkScalerOptionType;

typedef enum FfxVkScalerImplementation {
    FFX_VK_SCALER_IMPLEMENTATION_NONE,
    FFX_VK_SCALER_IMPLEMENTATION_NATIVE,
    FFX_VK_SCALER_IMPLEMENTATION_SPATIAL_PROTOTYPE,
    FFX_VK_SCALER_IMPLEMENTATION_AUTO
} FfxVkScalerImplementation;

typedef struct FfxVkScalerChoice {
    const char *label;
    int value;
} FfxVkScalerChoice;

typedef struct FfxVkScalerOption {
    FfxVkScalerOptionId id;
    const char *key; /* Stable persistence key, not an engine cvar. */
    const char *label;
    const char *description;
    FfxVkScalerOptionType type;
    float defaultValue, minimum, maximum, step;
    const FfxVkScalerChoice *choices;
    size_t choiceCount;
} FfxVkScalerOption;

typedef struct FfxVkScalerModel {
    FfxVkMasterScalerId id;
    const char *key;
    const char *label;
    const char *description;
    FfxVkScalerImplementation implementation;
    unsigned optionMask;
} FfxVkScalerModel;

/* Describes implemented paths, not a claim of device support. Consumers must
 * query pipeline creation/capabilities and report the active fallback/reason.
 * Prototype entries deliberately do not claim recovered vendor inference.
 */
static inline const FfxVkScalerModel *ffxVkScalerModel(int id)
{
    static const FfxVkScalerModel models[] = {
        { FFX_VK_SCALER_OFF, "off", "Off / Native", "Use the engine's native rendering and anti-aliasing.", FFX_VK_SCALER_IMPLEMENTATION_NONE, 0 },
        { FFX_VK_SCALER_FSR3_1_4, "fsr314", "AMD FSR 3.1.4", "FSR 3.1.4 temporal reconstruction.", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 3 },
        { FFX_VK_SCALER_FSR4_NEURAL, "fsr4", "AMD FSR 4", "FSR 4.1.2 native Vulkan model pipeline. Device and asset availability are checked at runtime.", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 31 },
        { FFX_VK_SCALER_FSR3_1_5, "fsr315", "AMD FSR 3.1.6", "FSR 3.1.6 temporal reconstruction (AMD FSR SDK v2.4.0).", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 3 },
        { FFX_VK_SCALER_INTEL_XESS, "xess", "Intel XeSS 2.0.2 / 3.0", "Recovered XeSS 2.0.2 INT8/DP4a 14-pass U-Net with XeSS 3.0.2 presets (Native AA, Ultra Quality, Quality, Balanced, Performance).", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 3 },
        { FFX_VK_SCALER_NVIDIA_DLSS, "dlss", "NVIDIA DLSS 4.5 / d4r", "Native Vulkan DLSS 4.5 / d4r Swin Transformer Models K, M, and L with DFN reconstruction.", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 1u | (1u << FFX_VK_SCALER_OPTION_DLSS_PRESET) },
        { FFX_VK_SCALER_UNIFIED_AUTO, "auto", "Automatic", "Select a backend at runtime. See active-provider diagnostics for the result and fallback reason.", FFX_VK_SCALER_IMPLEMENTATION_AUTO, 3 },
        { FFX_VK_SCALER_QUALCOMM_SGSR2, "sgsr2", "Qualcomm SGSR 2", "Qualcomm Snapdragon Game Super Resolution 2 (2-pass temporal compute, card-agnostic).", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 1 },
        { FFX_VK_SCALER_NVIDIA_NIS, "nis", "NVIDIA Image Scaling (NIS)", "NVIDIA Image Scaling v1.0.3 (single-pass directional spatial upscaler & sharpener, card-agnostic).", FFX_VK_SCALER_IMPLEMENTATION_NATIVE, 3 }
    };
    return id >= 0 && id < FFX_VK_SCALER_COUNT ? &models[id] : NULL;
}

/* Display ordering groups backends by vendor & generation while keeping
 * FfxVkMasterScalerId enum values stable for configs/cvars. */
static inline const FfxVkScalerModel *ffxVkScalerModelByDisplayOrder(int index)
{
    static const FfxVkMasterScalerId order[FFX_VK_SCALER_COUNT] = {
        FFX_VK_SCALER_OFF,
        FFX_VK_SCALER_UNIFIED_AUTO,
        FFX_VK_SCALER_FSR3_1_4,
        FFX_VK_SCALER_FSR3_1_5,
        FFX_VK_SCALER_FSR4_NEURAL,
        FFX_VK_SCALER_NVIDIA_NIS,
        FFX_VK_SCALER_NVIDIA_DLSS,
        FFX_VK_SCALER_INTEL_XESS,
        FFX_VK_SCALER_QUALCOMM_SGSR2
    };
    return (index >= 0 && index < FFX_VK_SCALER_COUNT)
        ? ffxVkScalerModel((int)order[index]) : NULL;
}

static inline const FfxVkScalerOption *ffxVkScalerOption(int id)
{
    static const FfxVkScalerChoice quality[] = {
        { "Native AA", 0 }, { "Quality", 1 }, { "Balanced", 2 },
        { "Performance", 3 }, { "Ultra Performance", 4 }
    };
    static const FfxVkScalerChoice boolean[] = { { "Off", 0 }, { "On", 1 } };
    static const FfxVkScalerChoice variants[] = {
        { "Auto (Hardware Detect)", 0 },
        { "4.1.2 i8_2 (Navi2 / RDNA2)", 1 },
        { "4.1.2 lite_i8 (Lite 12-Pass)", 2 },
        { "4.1.2 i8 (RDNA3 29-Pass)", 3 },
        { "v07 i8 (Legacy)", 4 }
    };
    static const FfxVkScalerChoice dlssPresets[] = {
        { "Auto (By Quality)", 0 },
        { "Model E (DLSS 3 CNN)", 5 },
        { "Model J (DLSS 4 Legacy Transf.)", 4 },
        { "Model K (DLSS 4 Quality)", 1 },
        { "Model M (DLSS 4.5 Perf)", 2 },
        { "Model L (DLSS 4.5 Ultra Perf)", 3 }
    };
    static const FfxVkScalerOption options[] = {
        { FFX_VK_SCALER_OPTION_QUALITY, "quality", "quality", "Input resolution: Native AA 100%, Quality 67%, Balanced 59%, Performance 50%, Ultra Performance 33%.", FFX_VK_SCALER_OPTION_ENUM, 3, 0, 4, 1, quality, 5 },
        { FFX_VK_SCALER_OPTION_SHARPNESS, "sharpness", "sharpening", "Reconstruction sharpening amount; zero disables sharpening.", FFX_VK_SCALER_OPTION_RANGE, 0, 0, 1, 0.05f, NULL, 0 },
        { FFX_VK_SCALER_OPTION_AUTO_EXPOSURE, "auto_exposure", "auto exposure", "Use the model's automatic exposure. Changing this resets temporal history.", FFX_VK_SCALER_OPTION_BOOL, 0, 0, 1, 1, boolean, 2 },
        { FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION, "dynamic_resolution", "dynamic-resolution model", "Use the dynamic-resolution model instead of a fixed quality preset. Configure the engine's resolution controller separately.", FFX_VK_SCALER_OPTION_BOOL, 0, 0, 1, 1, boolean, 2 },
        { FFX_VK_SCALER_OPTION_VARIANT, "variant", "neural model variant", "FSR 4.1.2 pipeline variant: Auto hardware-detects Navi2/RDNA2 DP4a vs RDNA3 vs Lite.", FFX_VK_SCALER_OPTION_ENUM, 0, 0, 4, 1, variants, 5 },
        { FFX_VK_SCALER_OPTION_DLSS_PRESET, "dlss_preset", "dlss preset", "DLSS / d4r model preset: Auto selects K/M/L; includes legacy Models J and E.", FFX_VK_SCALER_OPTION_ENUM, 0, 0, 5, 1, dlssPresets, 6 }
    };
    return id >= 0 && id < FFX_VK_SCALER_OPTION_COUNT ? &options[id] : NULL;
}

static inline bool ffxVkScalerHasOption(int model, int option)
{
    const FfxVkScalerModel *m = ffxVkScalerModel(model);
    return m && option >= 0 && option < FFX_VK_SCALER_OPTION_COUNT &&
        (m->optionMask & (1u << option)) != 0;
}

/* values is indexed by FfxVkScalerOptionId; NULL uses descriptor defaults. */
static inline bool ffxVkScalerOptionVisible(int model, int option, const float *values)
{
    if (!ffxVkScalerHasOption(model, option))
        return false;
    if (option == FFX_VK_SCALER_OPTION_QUALITY &&
        ffxVkScalerHasOption(model, FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION)) {
        float dynamic = values ? values[FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION] :
            ffxVkScalerOption(FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION)->defaultValue;
        return dynamic == 0;
    }
    return true;
}

static inline bool ffxVkScalerOptionValueValid(int model, int option, float value)
{
    const FfxVkScalerOption *o = ffxVkScalerOption(option);
    if (!ffxVkScalerHasOption(model, option) || !isfinite(value) ||
        value < o->minimum || value > o->maximum)
        return false;
    if (o->type == FFX_VK_SCALER_OPTION_RANGE)
        return true; /* step is a UI increment, not quantization of inference. */
    for (size_t i = 0; i < o->choiceCount; ++i)
        if (value == (float)o->choices[i].value)
            return true;
    return false;
}

/* readyModels comes from successfully created runtime contexts, not PCI
 * vendor IDs or theoretical hardware support. Unavailable choices can remain
 * listed with a reason, but must not expose ineffective tuning controls. */
static inline bool ffxVkScalerOptionConfigurable(int model, int option,
    const float *values, unsigned readyModels)
{
    return ffxVkScalerModel(model) && (readyModels & (1u << model)) != 0 &&
        ffxVkScalerOptionVisible(model, option, values);
}

#endif

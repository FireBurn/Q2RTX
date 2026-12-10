/*
Copyright (C) 2018 Christoph Schied
Copyright (C) 2019, NVIDIA CORPORATION. All rights reserved.
Copyright (C) 2021, Frank Richter. All rights reserved.
Copyright (C) 2025, FSR4 ML upscaler port.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*/

#include "vkpt.h"
#include "system/system.h"
#include "ffx_vk_all_scalers.h"
#include "ffx_vk_fsr4_v07_schedule.h"
#include "ffx_vk_fsr4_v07_assets.h"
#ifdef VKPT_FSR3
#include "ffx_vk_fsr3_3_1_5_bridge.h"
#include "ffx_vk_sgsr2.h"
#include "ffx_vk_nis.h"
#endif
#include <math.h>

/*
    FidelityFX temporal upscaler integration
    =========================================

    Replaces the old FSR1 EASU+RCAS spatial path with selectable native Vulkan
    FSR3 or experimental INT8 FSR4 temporal reconstruction.

    Signal path:
        Rendered frame (render resolution)
          → provider (FSR3 or FSR4; Q2RTX TAA is bypassed)
          → VKPT_IMG_FSR_EASU_OUTPUT   (upscaled, display resolution)
          → copy to VKPT_IMG_TAA_OUTPUT for the existing post chain
          → vkpt_final_blit()
          → swapchain

    VKPT_IMG_FSR_RCAS_OUTPUT is reserved for source-v07 FSR4 recurrent state.
    Analytical FI/OF writes its generated presentation image to the separate
    VKPT_IMG_FSR_FRAMEGEN_OUTPUT target.

    Cvars
    -----
    flt_upscaler      0 = Q2RTX, 1 = FSR3 3.1.4, 2 = FSR4 v07 model family,
                      3 = FSR3 3.1.5 public-SDK Vulkan experiment
    flt_fsr_enable    deprecated alias that migrates to flt_upscaler 2
    flt_fsr_sharpness deprecated compatibility cvar; it has no effect

    Shader files expected in baseq2/fsr4_shaders/
    ---------------------------------------------
    fsr4_model_v07_i8_<preset>_<tier>_{pre,pass1..pass12,post}.spv
    fsr4_model_v07_i8_<preset>_{initializers,pre_weights}.bin
    rcas.spv
    spd_auto_exposure.spv

    Generate with:
        src/refresh/vkpt/fsr4/compile_shaders_fsr4.sh \
            <fsr4_sdk_root> all baseq2/fsr4_shaders
*/

/* ── backend state ───────────────────────────────────────────────────────── */

static FfxInterface     fsr4_backend;
static void *           fsr4_scratch     = NULL;
static ffxContext        fsr4_context;
static bool             fsr4_context_ok  = false;
static bool             fsr4_backend_ok  = false;
static bool             fsr4_reset_next  = true;
static uint32_t         fsr4_last_rw     = 0;
static uint32_t         fsr4_last_rh     = 0;
static uint32_t         fsr4_ctx_dw      = 0;  /* display res context was created at */
static uint32_t         fsr4_ctx_dh      = 0;
static char             fsr4_shader_tier[5] = {0};
static char             fsr4_shader_model[16] = {0};
static FfxFsr4ModelVariant fsr4_active_variant = FFX_FSR4_VARIANT_V07_INT8;
static FfxFsr4ModelVariant fsr4_backend_variant = FFX_FSR4_VARIANT_V07_INT8;
static uint32_t         fsr4_active_pass_count = FFX_FSR4_VK_PASS_COUNT;
/* Preserve a precise initialization failure for the requested-versus-active
 * menu status. Distribution packages intentionally omit incomplete v07 model
 * blobs, so a generic "context unavailable" is not actionable. */
static char             fsr4_unavailable_reason[128] =
    "fallback: FSR4 v07 context unavailable";
/* The portable FSR4 backend allocates descriptor/constant-buffer storage per
 * submitted dispatch.  These IDs bind that storage to Q2RTX's existing
 * per-slot fences instead of relying on an implicit pool rotation. */
static uint64_t         fsr4_frame_ids[MAX_FRAMES_IN_FLIGHT];

enum {
    VKPT_UPSCALER_Q2RTX = 0,
    VKPT_UPSCALER_FSR3 = 1,
    VKPT_UPSCALER_FSR4 = 2,
    VKPT_UPSCALER_FSR3_315 = 3,
    VKPT_UPSCALER_XESS = 4,
    VKPT_UPSCALER_DLSS = 5,
    VKPT_UPSCALER_UNIFIED = 6,
    VKPT_UPSCALER_SGSR2 = 7,
    VKPT_UPSCALER_NIS = 8,
};

static int requested_fsr_quality(void);
static const char *fsr4_requested_model(void);
static int fsr4_requested_render_scale(void);
static const char *fsr_quality_label(int quality);

static bool fsr4_dynamic_resolution_requested(void)
{
    return cvar_flt_fsr4_dynamic_resolution &&
           cvar_flt_fsr4_dynamic_resolution->integer != 0;
}

enum {
    VKPT_FSR_QUALITY_NATIVE_AA = 0,
    VKPT_FSR_QUALITY_QUALITY = 1,
    VKPT_FSR_QUALITY_BALANCED = 2,
    VKPT_FSR_QUALITY_PERFORMANCE = 3,
    VKPT_FSR_QUALITY_ULTRA_PERFORMANCE = 4,
};

#ifdef VKPT_FSR3
static FfxVkPortableUpscaleContext *fsr3_context = NULL;
static bool fsr3_context_ok = false;
static bool fsr3_reset_next = true;
static uint32_t fsr3_ctx_dw = 0;
static uint32_t fsr3_ctx_dh = 0;
static FfxVkPortableFrameGenerationContext *fsr3_frame_generation_context = NULL;
static bool fsr3_frame_generation_context_ok = false;
static FfxVkFsr3_3_1_6FrameGenerationContext *fsr3_316_frame_generation_context = NULL;
static bool fsr3_316_frame_generation_context_ok = false;
static uint64_t fsr3_316_frame_generation_frame_ids[MAX_FRAMES_IN_FLIGHT];
static bool fsr3_frame_generation_reset_next = true;
static uint32_t fsr3_frame_generation_dw = 0;
static uint32_t fsr3_frame_generation_dh = 0;
static FfxVkFsr3_3_1_5UpscalerContext *fsr3_315_context = NULL;
static bool fsr3_315_context_ok = false;
static bool fsr3_315_reset_next = true;
static uint32_t fsr3_315_ctx_dw = 0;
static uint32_t fsr3_315_ctx_dh = 0;
static uint64_t fsr3_315_frame_ids[MAX_FRAMES_IN_FLIGHT];
static FfxVkFsr3_3_1_5Resource fsr3_315_color;
static FfxVkFsr3_3_1_5Resource fsr3_315_depth;
static FfxVkFsr3_3_1_5Resource fsr3_315_motion;
static FfxVkFsr3_3_1_5Resource fsr3_315_reactive;
static FfxVkFsr3_3_1_5Resource fsr3_315_composition;
static FfxVkFsr3_3_1_5Resource fsr3_315_dilated_depth;
static FfxVkFsr3_3_1_5Resource fsr3_315_dilated_motion;
static FfxVkFsr3_3_1_5Resource fsr3_315_previous_depth;
static FfxVkFsr3_3_1_5Resource fsr3_315_output;
static FfxVkPortableResult fsr3_validate_rayregeneration_bindings(
    const VkptTemporalFrame *frame, uint64_t *issues);
static FfxVkXessCreateInfo xess_create_info;
static FfxVkXessPipeline xess_pipeline;
static FfxVkXeSSRecoveredContext *xess_recovered_context = NULL;
static bool xess_recovered_ok = false;
static FfxVkXeSSReplayExtent xess_recovered_extent = {0};
static void *xess_model_blob = NULL;
static size_t xess_model_blob_size = 0;
static bool xess_model_blob_attempted = false;
static float xess_prev_jitter_x = 0.0f;
static float xess_prev_jitter_y = 0.0f;
static int xess_ctx_quality = -1;
static bool xess_context_ok = false;
static bool xess_reset_next = true;
static uint32_t xess_ctx_dw = 0;
static uint32_t xess_ctx_dh = 0;

static FfxVkDlssCreateInfo dlss_create_info;
static FfxVkDlssPipeline dlss_pipeline;
static bool dlss_context_ok = false;
static bool dlss_reset_next = true;
static uint32_t dlss_ctx_dw = 0;
static uint32_t dlss_ctx_dh = 0;

static FfxVkUnifiedSrContext unified_sr_context;
static bool unified_sr_context_ok = false;
static bool unified_sr_reset_next = true;
static uint32_t unified_sr_ctx_dw = 0;
static uint32_t unified_sr_ctx_dh = 0;

static FfxVkSgsr2Context *sgsr2_context = NULL;
static bool sgsr2_context_ok = false;
static bool sgsr2_reset_next = true;
static uint32_t sgsr2_ctx_dw = 0;
static uint32_t sgsr2_ctx_dh = 0;

static FfxVkNisContext *nis_context = NULL;
static bool nis_context_ok = false;
static uint32_t nis_ctx_dw = 0;
static uint32_t nis_ctx_dh = 0;

static FfxVkRayRegenerationPipeline rr_pipeline;
static bool rr_context_ok = false;
#endif

static uint32_t align_up_8(uint32_t value)
{
    return (value + 7u) & ~7u;
}

static bool fsr4_output_extent_supported(VkExtent2D extent)
{
    /* The largest v07 tensor specialization is the 4320/8K graph.  AMD's
     * provider rejects anything larger rather than reusing its fixed scratch
     * layout, and the Vulkan path must do the same. */
    return extent.width > 0u && extent.height > 0u &&
           extent.width <= FFX_FSR4_DOT4_MAX_OUTPUT_WIDTH &&
           extent.height <= FFX_FSR4_DOT4_MAX_OUTPUT_HEIGHT;
}

static bool fsr4_format_supports(VkFormat format, VkFormatFeatureFlags required)
{
    VkFormatProperties properties;

    memset(&properties, 0, sizeof(properties));
    vkGetPhysicalDeviceFormatProperties(qvk.physical_device, format,
                                        &properties);
    return (properties.optimalTilingFeatures & required) == required;
}

static bool fsr4_device_is_capable(void)
{
    const VkFormatFeatureFlags sampled_storage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;

    if (!qvk.supports_fp16 || !qvk.supports_int16 ||
        !qvk.supports_dot4 ||
        !qvk.supports_storage_image_extended_formats ||
        !qvk.supports_storage_image_write_without_format) {
        Com_WPrintf("FSR4: required FP16/INT16/DOT4/storage "
                    "features are unavailable; using fallback.\n");
        return false;
    }

    /* The v07 INT8 graph samples and stores all of these formats.  Validate
     * the actual optimal-tiling format feature table instead of assuming that
     * the corresponding arithmetic feature bits make images usable. */
    if (!fsr4_format_supports(VK_FORMAT_R8G8B8A8_UNORM,
                              sampled_storage) ||
        !fsr4_format_supports(VK_FORMAT_R16G16_SFLOAT,
                              sampled_storage) ||
        !fsr4_format_supports(VK_FORMAT_R16G16B16A16_SFLOAT,
                              sampled_storage) ||
        !fsr4_format_supports(VK_FORMAT_R32_SFLOAT,
                              sampled_storage)) {
        Com_WPrintf("FSR4: a required sampled/storage image format is "
                    "unsupported; using fallback.\n");
        return false;
    }

    return true;
}

cvar_t *cvar_flt_fsr_enable    = NULL;
cvar_t *cvar_flt_upscaler     = NULL;
cvar_t *cvar_flt_fsr_quality  = NULL;
cvar_t *cvar_flt_fsr3_sharpening = NULL;
cvar_t *cvar_flt_fsr4_sharpening = NULL;
cvar_t *cvar_flt_fsr4_auto_exposure = NULL;
cvar_t *cvar_flt_fsr4_dynamic_resolution = NULL;
cvar_t *cvar_flt_fsr4_variant = NULL;
cvar_t *cvar_flt_dlss_preset = NULL;
cvar_t *cvar_flt_frame_generation = NULL;
cvar_t *cvar_flt_frame_generation_multiplier = NULL;
cvar_t *cvar_flt_frame_generation_backend = NULL;
cvar_t *cvar_flt_frame_generation_min_rendered_fps = NULL;
cvar_t *cvar_flt_frame_generation_active = NULL;
cvar_t *cvar_flt_frame_generation_reason = NULL;
cvar_t *cvar_flt_frame_generation_rendered_fps = NULL;
cvar_t *cvar_flt_frame_generation_generated_fps = NULL;
cvar_t *cvar_flt_frame_generation_debug_capture = NULL;
static cvar_t *fsr3_frame_generation_backend_revision = NULL;
cvar_t *cvar_flt_temporal_debug_view = NULL;
#ifdef VKPT_FSR3
static unsigned fsr3_fg_low_rate_frames;
static unsigned fsr3_fg_recovery_frames;
static bool fsr3_fg_rate_blocked;
/* The presenter can ask more than once while handling one temporal frame.
 * Hysteresis is defined in completed logical frames, never WSI operations. */
static uint64_t fsr3_fg_last_rate_frame_id;
static bool fsr3_fg_rate_frame_seen;
/* The rate gate runs before WSI. This records whether the previous logical
 * frame was admitted for FG, independent of delayed presentation status. */
static bool fsr3_fg_rate_admitted_previous_frame;
/* A threshold can feed back on itself: disabling FI makes an otherwise
 * borderline scene render more quickly. Keep a small per-enable cost model so
 * the gate only retries when the ungenerated logical rate has enough headroom
 * to remain above the requested floor after interpolation is enabled. */
static float fsr3_fg_enable_baseline_fps;
static float fsr3_fg_active_input_fps;
static float fsr3_fg_recovery_required_fps;
static float fsr3_fg_recovery_input_fps;
#endif
cvar_t *cvar_flt_upscaler_active = NULL;
cvar_t *cvar_flt_upscaler_reason = NULL;
cvar_t *cvar_flt_fsr4_official_provider_reason = NULL;
cvar_t *cvar_flt_ray_regeneration_provider_reason = NULL;
cvar_t *cvar_flt_ml_frame_generation_provider_reason = NULL;
cvar_t *cvar_flt_radiance_caching_provider_reason = NULL;
cvar_t *cvar_flt_fsr_sharpness = NULL;
/* Compatibility stubs - profiler.c externs these */
cvar_t *cvar_flt_fsr_easu = NULL;
cvar_t *cvar_flt_fsr_rcas = NULL;

/* ── shader loading ──────────────────────────────────────────────────────── */

static bool load_spv(const char *rel_path, const char *entry_point, FfxFsr4VkShaderBlob *out)
{
    char full[MAX_OSPATH];
    Q_snprintf(full, sizeof(full), "fsr4_shaders/%s", rel_path);

    byte *buf = NULL;
    int   len = FS_LoadFile(full, (void **)&buf);
    bool  from_disk = false;

    if (len <= 0 || !buf) {
        char disk_path[MAX_OSPATH];
        Q_snprintf(disk_path, sizeof(disk_path), "baseq2/fsr4_shaders/%s", rel_path);
        FILE *fp = fopen(disk_path, "rb");
        if (fp) {
            if (fseek(fp, 0, SEEK_END) == 0) {
                long sz = ftell(fp);
                if (sz > 0 && fseek(fp, 0, SEEK_SET) == 0) {
                    buf = Z_Malloc((size_t)sz);
                    if (fread(buf, 1, (size_t)sz, fp) == (size_t)sz) {
                        len = (int)sz;
                        from_disk = true;
                    } else {
                        Z_Free(buf);
                        buf = NULL;
                    }
                }
            }
            fclose(fp);
        }
    }

    if (len <= 0 || !buf) {
        Com_WPrintf("FSR4: shader not found: %s\n", full);
        Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                   "fallback: FSR4 shader asset missing (%s)", rel_path);
        return false;
    }
    if (len & 3) {
        Com_WPrintf("FSR4: shader %s size %d not DWORD-aligned\n", full, len);
        Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                   "fallback: FSR4 shader asset is invalid (%s)", rel_path);
        if (from_disk)
            Z_Free(buf);
        else
            FS_FreeFile(buf);
        return false;
    }

    uint32_t *words = Z_Malloc((size_t)len);
    memcpy(words, buf, (size_t)len);
    if (from_disk)
        Z_Free(buf);
    else
        FS_FreeFile(buf);

    out->spirv      = words;
    out->sizeBytes  = (size_t)len;
    out->entryPoint = entry_point;
    return true;
}

static bool load_model_asset(const char *rel_path, void **out_data, size_t *out_size)
{
    char full[MAX_OSPATH];
    byte *file_data = NULL;
    int file_size;
    bool from_disk = false;

    if (!out_data || !out_size)
        return false;
    *out_data = NULL;
    *out_size = 0;
    Q_snprintf(full, sizeof(full), "fsr4_shaders/%s", rel_path);
    file_size = FS_LoadFile(full, (void **)&file_data);
    if (file_size <= 0 || !file_data) {
        char disk_path[MAX_OSPATH];
        Q_snprintf(disk_path, sizeof(disk_path), "baseq2/fsr4_shaders/%s", rel_path);
        FILE *fp = fopen(disk_path, "rb");
        if (fp) {
            if (fseek(fp, 0, SEEK_END) == 0) {
                long sz = ftell(fp);
                if (sz > 0 && fseek(fp, 0, SEEK_SET) == 0) {
                    file_data = Z_Malloc((size_t)sz);
                    if (fread(file_data, 1, (size_t)sz, fp) == (size_t)sz) {
                        file_size = (int)sz;
                        from_disk = true;
                    } else {
                        Z_Free(file_data);
                        file_data = NULL;
                    }
                }
            }
            fclose(fp);
        }
    }
    if (file_size <= 0 || !file_data) {
        Com_WPrintf("FSR4: model asset not found: %s\n", full);
        Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                   "fallback: FSR4 model asset missing (%s)", rel_path);
        return false;
    }

    *out_data = Z_Malloc((size_t)file_size);
    memcpy(*out_data, file_data, (size_t)file_size);
    *out_size = (size_t)file_size;
    if (from_disk)
        Z_Free(file_data);
    else
        FS_FreeFile(file_data);
    return true;
}

static bool load_dlss_model_asset(const char *rel_path, void **out_data, size_t *out_size)
{
    char full[MAX_OSPATH];
    byte *file_data = NULL;
    int file_size;
    bool from_disk = false;

    if (!out_data || !out_size)
        return false;
    *out_data = NULL;
    *out_size = 0;
    Q_snprintf(full, sizeof(full), "dlss_models/%s", rel_path);
    file_size = FS_LoadFile(full, (void **)&file_data);
    if (file_size <= 0 || !file_data) {
        char disk_path[MAX_OSPATH];
        Q_snprintf(disk_path, sizeof(disk_path), "baseq2/dlss_models/%s", rel_path);
        FILE *fp = fopen(disk_path, "rb");
        if (fp) {
            if (fseek(fp, 0, SEEK_END) == 0) {
                long sz = ftell(fp);
                if (sz > 0 && fseek(fp, 0, SEEK_SET) == 0) {
                    file_data = Z_Malloc((size_t)sz);
                    if (fread(file_data, 1, (size_t)sz, fp) == (size_t)sz) {
                        file_size = (int)sz;
                        from_disk = true;
                    } else {
                        Z_Free(file_data);
                        file_data = NULL;
                    }
                }
            }
            fclose(fp);
        }
    }
    if (file_size <= 0 || !file_data)
        return false;

    *out_data = Z_Malloc((size_t)file_size);
    memcpy(*out_data, file_data, (size_t)file_size);
    *out_size = (size_t)file_size;
    if (from_disk)
        Z_Free(file_data);
    else
        FS_FreeFile(file_data);
    return true;
}

static bool fsr4_asset_exists(const char *rel_path)
{
    char full[MAX_OSPATH];
    byte *buf = NULL;
    int len;

    if (!rel_path || !rel_path[0])
        return false;
    Q_snprintf(full, sizeof(full), "fsr4_shaders/%s", rel_path);
    len = FS_LoadFile(full, (void **)&buf);
    if (buf) {
        FS_FreeFile(buf);
        return len > 0;
    }
    if (len > 0)
        return true;
    char disk_path[MAX_OSPATH];
    Q_snprintf(disk_path, sizeof(disk_path), "baseq2/fsr4_shaders/%s", rel_path);
    FILE *fp = fopen(disk_path, "rb");
    if (fp) {
        fclose(fp);
        return true;
    }
    return false;
}

static bool fsr4_parse_preset(const char *model, FfxFsr4ModelPreset *out_preset)
{
    if (!model || !out_preset)
        return false;
    if (!strcmp(model, "native"))
        *out_preset = FFX_FSR4_MODEL_PRESET_NATIVE_AA;
    else if (!strcmp(model, "quality"))
        *out_preset = FFX_FSR4_MODEL_PRESET_QUALITY;
    else if (!strcmp(model, "balanced"))
        *out_preset = FFX_FSR4_MODEL_PRESET_BALANCED;
    else if (!strcmp(model, "performance"))
        *out_preset = FFX_FSR4_MODEL_PRESET_PERFORMANCE;
    else if (!strcmp(model, "ultraperf"))
        *out_preset = FFX_FSR4_MODEL_PRESET_ULTRA_PERFORMANCE;
    else if (!strcmp(model, "drs"))
        *out_preset = FFX_FSR4_MODEL_PRESET_DRS;
    else
        return false;
    return true;
}

static bool fsr4_412_variant_assets_exist(FfxFsr4ModelVariant variant,
                                          FfxFsr4ModelPreset preset)
{
    FfxFsr4412AssetSet assets;
    if (!ffxFsr4412BuildAssetSet(variant, preset,
                                 qvk.extent_unscaled.width ? qvk.extent_unscaled.width : 1920u,
                                 qvk.extent_unscaled.height ? qvk.extent_unscaled.height : 1080u,
                                 &assets))
        return false;
    return fsr4_asset_exists(assets.pre) &&
           fsr4_asset_exists(assets.post) &&
           fsr4_asset_exists(assets.rcas) &&
           fsr4_asset_exists(assets.spdAutoExposure) &&
           fsr4_asset_exists(assets.initializer);
}

static FfxFsr4ModelVariant fsr4_requested_variant(const char *model)
{
    const char *req = (cvar_flt_fsr4_variant && cvar_flt_fsr4_variant->string[0])
        ? cvar_flt_fsr4_variant->string
        : "auto";
    FfxFsr4ModelPreset preset = FFX_FSR4_MODEL_PRESET_PERFORMANCE;
    (void)fsr4_parse_preset(model, &preset);

    if (!Q_stricmp(req, "412_i8_2") || !Q_stricmp(req, "i8_2") ||
        !Q_stricmp(req, "navi2") || !Q_stricmp(req, "rdna2") || !strcmp(req, "1"))
        return FFX_FSR4_VARIANT_412_NAVI2_INT8;
    if (!Q_stricmp(req, "412_lite_i8") || !Q_stricmp(req, "lite_i8") ||
        !Q_stricmp(req, "lite") || !strcmp(req, "2"))
        return FFX_FSR4_VARIANT_412_LITE_INT8;
    if (!Q_stricmp(req, "412_i8") || !Q_stricmp(req, "rdna3") || !strcmp(req, "3"))
        return FFX_FSR4_VARIANT_412_RDNA3_INT8;
    if (!Q_stricmp(req, "v07_i8") || !Q_stricmp(req, "v07") || !strcmp(req, "4"))
        return FFX_FSR4_VARIANT_V07_INT8;

    /* "auto": prefer official FSR 4.1.2 RDNA2 INT8/DP4a (runs on RDNA2, RDNA3,
     * and any Vulkan 1.3 DP4a+FP16 GPU without needing shaderInt8 or
     * computeDerivativeGroupLinear), then Lite, then RDNA3, then v07. */
    if (fsr4_412_variant_assets_exist(FFX_FSR4_VARIANT_412_NAVI2_INT8, preset))
        return FFX_FSR4_VARIANT_412_NAVI2_INT8;
    if (qvk.supports_compute_derivatives &&
        fsr4_412_variant_assets_exist(FFX_FSR4_VARIANT_412_LITE_INT8, preset))
        return FFX_FSR4_VARIANT_412_LITE_INT8;
    if (qvk.supports_int8 && qvk.supports_compute_derivatives &&
        fsr4_412_variant_assets_exist(FFX_FSR4_VARIANT_412_RDNA3_INT8, preset))
        return FFX_FSR4_VARIANT_412_RDNA3_INT8;
    return FFX_FSR4_VARIANT_V07_INT8;
}

static void free_blobs(FfxFsr4VkShaderBlob *blobs, uint32_t count)
{
    for (uint32_t i = 0; i < count; i++) {
        if (blobs[i].spirv) {
            Z_Free((void *)blobs[i].spirv);
            blobs[i].spirv = NULL;
        }
    }
}

static const char *display_res_tag(void)
{
    uint32_t w = qvk.extent_unscaled.width;
    uint32_t h = qvk.extent_unscaled.height;
    /* Match AMD's provider: either dimension crossing a tier boundary selects
     * the next generated scratch/tensor layout (important for ultrawide). */
    if (w > 3840 || h > 2160) return "4320";
    if (w > 1920 || h > 1080) return "2160";
    return "1080";
}

static void fsr4_destroy_provider_context(void)
{
    if (!fsr4_context_ok)
        return;
    ffxFsr4V07DestroyContext(&fsr4_context, NULL);
    fsr4_context_ok = false;
    fsr4_ctx_dw = fsr4_ctx_dh = 0;
}

static void fsr4_destroy_backend(void)
{
    fsr4_destroy_provider_context();
    if (fsr4_backend_ok) {
        ffxFsr4VkDestroyContext((FfxFsr4VkContext *)fsr4_scratch);
        fsr4_backend_ok = false;
    }
    memset(&fsr4_backend, 0, sizeof(fsr4_backend));
    memset(fsr4_frame_ids, 0, sizeof(fsr4_frame_ids));
    fsr4_shader_tier[0] = '\0';
    fsr4_shader_model[0] = '\0';
}

static VkResult fsr4_create_backend_for_tier(const char *tier,
                                              const char *model)
{
    FfxFsr4VkShaderBlob blobs[FFX_FSR4_VK_MAX_PASS_COUNT];
    FfxFsr4V07AssetSet assets;
    FfxFsr4412AssetSet assets412;
    FfxFsr4VkCreateInfo ci;
    void *model_initializer = NULL;
    void *pre_pass_weights = NULL;
    size_t model_initializer_size = 0;
    size_t pre_pass_weights_size = 0;
    size_t shader_bytes = 0;
    bool ok = true;
    VkResult result;
    FfxFsr4ModelPreset preset;
    FfxFsr4ModelVariant variant;
    uint32_t total_passes = FFX_FSR4_VK_PASS_COUNT;

    if (!tier || !model || !fsr4_scratch) {
        Q_strlcpy(fsr4_unavailable_reason,
                  "fallback: FSR4 backend initialization failed",
                  sizeof(fsr4_unavailable_reason));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!fsr4_parse_preset(model, &preset)) {
        Q_strlcpy(fsr4_unavailable_reason,
                  "fallback: FSR4 requested model is unsupported",
                  sizeof(fsr4_unavailable_reason));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    variant = fsr4_requested_variant(model);
    memset(blobs, 0, sizeof(blobs));

    if (variant != FFX_FSR4_VARIANT_V07_INT8) {
        if (!ffxFsr4412BuildAssetSet(variant, preset, qvk.extent_unscaled.width,
                                     qvk.extent_unscaled.height, &assets412) ||
            strcmp(assets412.tier, tier) != 0) {
            Com_WPrintf("FSR4: 4.1.2 asset selector rejected %s/%s.\n",
                        model, tier);
            Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                       "fallback: FSR 4.1.2 asset selector rejected %s/%s", model, tier);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        total_passes = assets412.modelPassCount + 4u;
        Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                   "fallback: FSR 4.1.2 (%s) %s/%s assets unavailable",
                   ffxFsr4ModelVariantName(variant), model, tier);

        ok &= load_spv(assets412.pre, "main", &blobs[0]);
        for (uint32_t i = 0; i < assets412.modelPassCount && ok; ++i)
            ok &= load_spv(assets412.model[i], "main", &blobs[i + 1u]);
        ok &= load_spv(assets412.post, "main", &blobs[assets412.modelPassCount + 1u]);
        ok &= load_spv(assets412.rcas, "main", &blobs[assets412.modelPassCount + 2u]);
        ok &= load_spv(assets412.spdAutoExposure, "main", &blobs[assets412.modelPassCount + 3u]);
        ok &= load_model_asset(assets412.initializer, &model_initializer,
                               &model_initializer_size);
        if (model_initializer_size != assets412.expectedInitializerBytes) {
            Com_WPrintf("FSR4: 4.1.2 initializer has unexpected size %zu (expected %u)\n",
                        model_initializer_size,
                        (unsigned)assets412.expectedInitializerBytes);
            if (model_initializer) {
                Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                           "fallback: FSR 4.1.2 initializer size is invalid (%s)",
                           assets412.initializer);
            }
            ok = false;
        }
        if (!ok) {
            Com_WPrintf("FSR4: coherent 4.1.2 (%s) %s/%s shader/model set is unavailable; FSR4 disabled.\n"
                        "      Run python3 tools/extract_fsr412_vk.py --out-dir baseq2/fsr4_shaders --validate.\n",
                        ffxFsr4ModelVariantName(variant), model, tier);
            result = VK_ERROR_INITIALIZATION_FAILED;
            goto cleanup;
        }
    } else {
        if (!ffxFsr4V07BuildAssetSet(preset, qvk.extent_unscaled.width,
                                     qvk.extent_unscaled.height, &assets) ||
            strcmp(assets.tier, tier) != 0) {
            Com_WPrintf("FSR4: reusable asset selector rejected %s/%s.\n",
                        model, tier);
            Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                       "fallback: FSR4 v07 asset selector rejected %s/%s", model, tier);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                   "fallback: FSR4 v07 %s/%s assets unavailable", model, tier);

        ok &= load_spv(assets.pre, "main", &blobs[0]);
        for (int i = 1; i <= 12 && ok; ++i) {
            static const char *pass_entries[13] = {
                NULL,
                "fsr4_model_v07_i8_pass1",  "fsr4_model_v07_i8_pass2",
                "fsr4_model_v07_i8_pass3",  "fsr4_model_v07_i8_pass4",
                "fsr4_model_v07_i8_pass5",  "fsr4_model_v07_i8_pass6",
                "fsr4_model_v07_i8_pass7",  "fsr4_model_v07_i8_pass8",
                "fsr4_model_v07_i8_pass9",  "fsr4_model_v07_i8_pass10",
                "fsr4_model_v07_i8_pass11", "fsr4_model_v07_i8_pass12",
            };
            ok &= load_spv(assets.model[i - 1], pass_entries[i], &blobs[i]);
        }
        ok &= load_spv(assets.post, "main", &blobs[13]);

        /* RCAS is a real optional dispatch, but its pipeline must be present so a
         * user-visible sharpening request cannot turn into a partial graph. */
        ok &= load_spv(assets.rcas, "main", &blobs[14]);
        ok &= load_spv(assets.spdAutoExposure, "main", &blobs[15]);
        ok &= load_model_asset(assets.initializer, &model_initializer,
                               &model_initializer_size);
        ok &= load_model_asset(assets.prePassWeights, &pre_pass_weights,
                               &pre_pass_weights_size);
        if (model_initializer_size != FFX_FSR4_V07_INITIALIZER_BYTES) {
            Com_WPrintf("FSR4: initializer has unexpected size %zu (expected %u)\n",
                        model_initializer_size,
                        (unsigned)FFX_FSR4_V07_INITIALIZER_BYTES);
            if (model_initializer) {
                Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                           "fallback: FSR4 v07 initializer size is invalid (%s)",
                           assets.initializer);
            }
            ok = false;
        }
        if (pre_pass_weights_size != FFX_FSR4_V07_PRE_PASS_WEIGHTS_BYTES) {
            Com_WPrintf("FSR4: pre-pass weights have unexpected size %zu (expected %u)\n",
                        pre_pass_weights_size,
                        (unsigned)FFX_FSR4_V07_PRE_PASS_WEIGHTS_BYTES);
            if (pre_pass_weights) {
                Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                           "fallback: FSR4 v07 pre-pass weights size is invalid (%s)",
                           assets.prePassWeights);
            }
            ok = false;
        }
        if (!ok) {
            Com_WPrintf("FSR4: coherent %s/%s shader/model set is unavailable; FSR4 disabled.\n"
                        "      Build target fsr4_shaders or run "
                        "src/refresh/vkpt/fsr4/compile_shaders_fsr4.sh.\n",
                        model, tier);
            result = VK_ERROR_INITIALIZATION_FAILED;
            goto cleanup;
        }
    }

    for (uint32_t i = 0; i < total_passes; ++i)
        shader_bytes += blobs[i].sizeBytes;

    memset(&ci, 0, sizeof(ci));
    ci.device = qvk.device;
    ci.physicalDevice = qvk.physical_device;
    ci.scratchBuffer = fsr4_scratch;
    ci.scratchBufferSize = ffxFsr4VkGetScratchMemorySize();
    ci.modelVariant = variant;
    if (variant == FFX_FSR4_VARIANT_V07_INT8) {
        memcpy(ci.shaders, blobs, sizeof(ci.shaders));
    } else {
        ci.extShaders = blobs;
        ci.extShaderCount = total_passes;
    }
    ci.modelInitializer = model_initializer;
    ci.modelInitializerSize = model_initializer_size;
    ci.prePassWeights = pre_pass_weights;
    ci.prePassWeightsSize = pre_pass_weights_size;

    result = ffxFsr4VkCreateContext(&ci, &fsr4_backend);
    if (result == VK_SUCCESS) {
        fsr4_backend_ok = true;
        fsr4_active_variant = variant;
        fsr4_backend_variant = variant;
        fsr4_active_pass_count = total_passes;
        Q_strlcpy(fsr4_shader_tier, tier, sizeof(fsr4_shader_tier));
        Q_strlcpy(fsr4_shader_model, model, sizeof(fsr4_shader_model));
        fsr4_unavailable_reason[0] = '\0';
        if (cvar_flt_fsr4_official_provider_reason) {
            Cvar_SetByVar(cvar_flt_fsr4_official_provider_reason,
                variant != FFX_FSR4_VARIANT_V07_INT8
                    ? "active: FSR 4.1.2 (2.4.0.4370) extracted INT8/DP4a Vulkan model"
                    : "source-v07 active (FSR 4.1.2 extracted assets not selected)",
                FROM_CODE);
        }
        Com_Printf("FSR4: %s Vulkan backend ready (%s, "
                   "%s tier; %u shader passes, %.1f KiB SPIR-V; "
                   "model %.1f + %.1f KiB; backend %.1f KiB).\n",
                   ffxFsr4ModelVariantName(variant),
                   model, tier, (unsigned)total_passes,
                   (double)shader_bytes / 1024.0,
                   (double)model_initializer_size / 1024.0,
                   (double)pre_pass_weights_size / 1024.0,
                   (double)ci.scratchBufferSize / 1024.0);
    } else {
        Com_WPrintf("FSR4: Vulkan backend creation failed (%d); FSR4 disabled.\n",
                    result);
        Q_snprintf(fsr4_unavailable_reason, sizeof(fsr4_unavailable_reason),
                   "fallback: %s Vulkan backend creation failed (%s)",
                   ffxFsr4ModelVariantName(variant),
                   qvk_result_to_string(result));
        ffxFsr4VkDestroyContext((FfxFsr4VkContext *)fsr4_scratch);
        memset(&fsr4_backend, 0, sizeof(fsr4_backend));
    }

cleanup:
    free_blobs(blobs, FFX_FSR4_VK_MAX_PASS_COUNT);
    if (model_initializer) Z_Free(model_initializer);
    if (pre_pass_weights) Z_Free(pre_pass_weights);
    return result;
}

/* ── context management ──────────────────────────────────────────────────── */

static VkResult fsr4_recreate_context(void)
{
    const char *required_tier = display_res_tag();
    const char *required_model = fsr4_requested_model();
    const FfxFsr4ModelVariant required_variant = fsr4_requested_variant(required_model);
    if (!fsr4_output_extent_supported(qvk.extent_unscaled)) {
        Com_WPrintf("FSR4: output extent %ux%u exceeds the v07 7680x4320 "
                    "limit; using fallback.\n",
                    qvk.extent_unscaled.width, qvk.extent_unscaled.height);
        Q_strlcpy(fsr4_unavailable_reason,
                  "fallback: FSR4 output exceeds 8K limit",
                  sizeof(fsr4_unavailable_reason));
        fsr4_destroy_backend();
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (!fsr4_backend_ok || strcmp(fsr4_shader_tier, required_tier) != 0 ||
        strcmp(fsr4_shader_model, required_model) != 0 ||
        fsr4_backend_variant != required_variant) {
        /* A quality model owns persistent images and descriptors.  Settings
         * changes can occur while older frames are still in flight, unlike a
         * normal swapchain recreation, so retire them before replacing that
         * graph. This is deliberately a rare user-triggered hitch. */
        if (fsr4_backend_ok)
            _VK(vkDeviceWaitIdle(qvk.device));
        fsr4_destroy_backend();
        if (!fsr4_scratch ||
            fsr4_create_backend_for_tier(required_tier, required_model) != VK_SUCCESS)
            return VK_ERROR_INITIALIZATION_FAILED;
    }

    fsr4_destroy_provider_context();

    ffxFsr4V07SetBackendInterface(&fsr4_backend);

    ffxCreateContextDescUpscale desc;
    memset(&desc, 0, sizeof(desc));
    desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    desc.header.pNext = NULL;
    /* Use display resolution as maxRenderSize so the context handles any
       dynamic resolution without needing recreation.  The actual render
       resolution is passed per-frame in the dispatch descriptor. */
    desc.maxRenderSize.width   = align_up_8(qvk.extent_unscaled.width);
    desc.maxRenderSize.height  = align_up_8(qvk.extent_unscaled.height);
    desc.maxUpscaleSize.width  = align_up_8(qvk.extent_unscaled.width);
    desc.maxUpscaleSize.height = align_up_8(qvk.extent_unscaled.height);
    /* The provider always owns a complete SPD resource graph. The per-frame
     * cvar selects its optional dispatch; the default remains Q2RTX's explicit
     * exposure identity path. */
    desc.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE |
                 FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    if (fsr4_dynamic_resolution_requested())
        desc.flags |= FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION;

    ffxReturnCode_t ret = ffxFsr4V07CreateContext(&fsr4_context, &desc.header, NULL);
    ffxFsr4V07SetBackendInterface(NULL);

    if (ret != FFX_API_RETURN_OK) {
        Com_WPrintf("FSR4: ffx::CreateContext failed (%d)\n", (int)ret);
        Q_strlcpy(fsr4_unavailable_reason,
                  "fallback: FSR4 v07 provider context creation failed",
                  sizeof(fsr4_unavailable_reason));
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    fsr4_context_ok    = true;
    fsr4_reset_next    = true;
    fsr4_last_rw       = qvk.extent_render.width;
    fsr4_last_rh       = qvk.extent_render.height;
    fsr4_ctx_dw        = qvk.extent_unscaled.width;
    fsr4_ctx_dh        = qvk.extent_unscaled.height;

    Com_Printf("FSR4: context ready %ux%u -> %ux%u\n",
               qvk.extent_render.width,   qvk.extent_render.height,
               qvk.extent_unscaled.width, qvk.extent_unscaled.height);
    {
        FfxApiEffectMemoryUsage memory_usage = {0};
        FfxErrorCode memory_result =
            fsr4_backend.fpGetEffectGpuMemoryUsage(&fsr4_backend, 0,
                                                    &memory_usage);
        size_t activation_bytes = ffxFsr4GetVariantScratchSize(
            fsr4_active_variant,
            qvk.extent_unscaled.width, qvk.extent_unscaled.height);
        if (memory_result == FFX_OK) {
            Com_Printf("FSR4: provider-owned Vulkan allocations %.2f MiB "
                       "(includes %.2f MiB activation scratch; excludes "
                       "driver descriptor-pool overhead).\n",
                       (double)memory_usage.totalUsageInBytes / (1024.0 * 1024.0),
                       (double)activation_bytes / (1024.0 * 1024.0));
        } else {
            Com_WPrintf("FSR4: provider allocation accounting unavailable (%d).\n",
                        (int)memory_result);
        }
    }
    return VK_SUCCESS;
}

/* ── vkpt public API ─────────────────────────────────────────────────────── */

static int requested_upscaler(void)
{
    int requested = cvar_flt_upscaler ? cvar_flt_upscaler->integer : 0;

    if (requested >= VKPT_UPSCALER_FSR3 && requested <= VKPT_UPSCALER_NIS)
        return requested;
    /* flt_fsr_enable is retained as a migration/console alias for the old
     * prototype.  The new provider cvar takes precedence whenever nonzero. */
    if (cvar_flt_fsr_enable && cvar_flt_fsr_enable->integer != 0)
        return VKPT_UPSCALER_FSR4;
    return VKPT_UPSCALER_Q2RTX;
}

static int requested_fsr_quality(void)
{
    int quality = cvar_flt_fsr_quality
        ? cvar_flt_fsr_quality->integer
        : VKPT_FSR_QUALITY_PERFORMANCE;
    return Q_clip(quality, VKPT_FSR_QUALITY_NATIVE_AA,
                  VKPT_FSR_QUALITY_ULTRA_PERFORMANCE);
}

static int fsr3_requested_render_scale(void)
{
    switch (requested_fsr_quality()) {
    case VKPT_FSR_QUALITY_NATIVE_AA: return 100;
    case VKPT_FSR_QUALITY_QUALITY: return 67;
    case VKPT_FSR_QUALITY_BALANCED: return 59;
    case VKPT_FSR_QUALITY_ULTRA_PERFORMANCE: return 33;
    default: return 50;
    }
}

static const char *fsr4_requested_model(void)
{
    if (fsr4_dynamic_resolution_requested())
        return "drs";
    switch (requested_fsr_quality()) {
    case VKPT_FSR_QUALITY_NATIVE_AA: return "native";
    case VKPT_FSR_QUALITY_QUALITY: return "quality";
    case VKPT_FSR_QUALITY_BALANCED: return "balanced";
    case VKPT_FSR_QUALITY_ULTRA_PERFORMANCE: return "ultraperf";
    default: return "performance";
    }
}

static int fsr4_requested_render_scale(void)
{
    /* A DRS-model selection returns control to Q2RTX's bounded, profiler-driven
     * DRS controller. Static model selections remain exact model contracts. */
    if (fsr4_dynamic_resolution_requested())
        return 0;
    return fsr3_requested_render_scale();
}

static const char *fsr_quality_label(int quality)
{
    switch (quality) {
    case VKPT_FSR_QUALITY_NATIVE_AA: return "Native AA";
    case VKPT_FSR_QUALITY_QUALITY: return "Quality";
    case VKPT_FSR_QUALITY_BALANCED: return "Balanced";
    case VKPT_FSR_QUALITY_ULTRA_PERFORMANCE: return "Ultra Performance";
    default: return "Performance";
    }
}

#ifdef VKPT_FSR3
static bool xess_recovered_device_is_capable(void)
{
    return qvk.supports_fp16 && qvk.supports_int16 && qvk.supports_int8 &&
           qvk.supports_dot4 &&
           qvk.supports_storage_image_read_without_format &&
           qvk.supports_storage_image_write_without_format &&
           qvk.supports_uniform_buffer_standard_layout &&
           qvk.supports_ubo_nonuniform_indexing &&
           qvk.supports_storage_image_nonuniform_indexing;
}

static bool xess_ensure_model_blob(FfxVkXeSSRecoveredModel *out_model)
{
    if (!xess_model_blob_attempted) {
        byte *vfs_data = NULL;
        int vfs_len;
        xess_model_blob_attempted = true;
        vfs_len = FS_LoadFile("xess/xess-quality-1.xessvk", (void **)&vfs_data);
        if (vfs_len > 0 && vfs_data) {
            xess_model_blob = Z_Malloc((size_t)vfs_len);
            memcpy(xess_model_blob, vfs_data, (size_t)vfs_len);
            xess_model_blob_size = (size_t)vfs_len;
            FS_FreeFile(vfs_data);
        } else {
            static const char *fallback_paths[] = {
                "baseq2/xess/xess-quality-1.xessvk",
                "build/xess-audit/xess-quality-1.xessvk",
            };
            for (size_t i = 0; i < LENGTH(fallback_paths) && !xess_model_blob; ++i) {
                FILE *fp = fopen(fallback_paths[i], "rb");
                if (!fp)
                    continue;
                if (fseek(fp, 0, SEEK_END) == 0) {
                    long sz = ftell(fp);
                    if (sz > 0 && fseek(fp, 0, SEEK_SET) == 0) {
                        void *buf = Z_Malloc((size_t)sz);
                        if (fread(buf, 1, (size_t)sz, fp) == (size_t)sz) {
                            xess_model_blob = buf;
                            xess_model_blob_size = (size_t)sz;
                        } else {
                            Z_Free(buf);
                        }
                    }
                }
                fclose(fp);
            }
        }
        if (xess_model_blob) {
            FfxVkXeSSRecoveredModel check_model;
            char diag[128] = {0};
            if (ffxVkXeSSRecoveredModelFromBlob(xess_model_blob,
                    xess_model_blob_size, &check_model, diag,
                    sizeof(diag)) != VK_SUCCESS) {
                Com_WPrintf("XeSS: recovered model container invalid (%s).\n",
                            diag[0] ? diag : "corrupt container");
                Z_Free(xess_model_blob);
                xess_model_blob = NULL;
                xess_model_blob_size = 0;
            }
        }
    }
    if (!xess_model_blob)
        return false;
    if (out_model) {
        if (ffxVkXeSSRecoveredModelFromBlob(xess_model_blob,
                xess_model_blob_size, out_model, NULL, 0) != VK_SUCCESS)
            return false;
    }
    return true;
}
#endif

bool vkpt_fsr_get_exact_render_extent(VkExtent2D display_extent, VkExtent2D *out_extent)
{
    if (!out_extent || !display_extent.width || !display_extent.height)
        return false;
#ifdef VKPT_FSR3
    if (requested_upscaler() == VKPT_UPSCALER_XESS &&
        xess_recovered_device_is_capable()) {
        FfxVkXeSSReplayExtent replay_extent;
        int quality = requested_fsr_quality();
        if (ffxVkXeSSRecoveredGetExtentForQuality(display_extent, quality, &replay_extent) &&
            xess_ensure_model_blob(NULL)) {
            out_extent->width = replay_extent.inputWidth;
            out_extent->height = replay_extent.inputHeight;
            return true;
        }
    }
#endif
    return false;
}

int vkpt_fsr_requested_render_scale(void)
{
    switch (requested_upscaler()) {
    case VKPT_UPSCALER_FSR3: return fsr3_requested_render_scale();
    case VKPT_UPSCALER_FSR3_315: return fsr3_requested_render_scale();
    case VKPT_UPSCALER_FSR4: return fsr4_requested_render_scale();
    case VKPT_UPSCALER_XESS: return fsr3_requested_render_scale();
    case VKPT_UPSCALER_DLSS: return fsr3_requested_render_scale();
    case VKPT_UPSCALER_SGSR2: return fsr3_requested_render_scale();
    case VKPT_UPSCALER_NIS: return fsr3_requested_render_scale();
    case VKPT_UPSCALER_UNIFIED:
        if (fsr4_dynamic_resolution_requested() || (cvar_drs_enable && cvar_drs_enable->integer))
            return 0;
        return fsr3_requested_render_scale();
    default: return 0;
    }
}

static bool upscaler_frame_is_eligible(int provider)
{
    float ratio_x;
    float ratio_y;

    if (qvk.device_count != 1 ||
        vkpt_refdef.uniform_buffer.pt_projection != PROJECTION_RECTILINEAR)
        return false;
    if (!qvk.extent_render.width || !qvk.extent_render.height ||
        qvk.extent_render.width > qvk.extent_unscaled.width ||
        qvk.extent_render.height > qvk.extent_unscaled.height)
        return false;

    /* Providers use standard temporal render ratios. FSR4 selects a distinct
     * trained INT8 graph for each; it must never be dispatched at a ratio
     * belonging to another graph. */
    if (provider == VKPT_UPSCALER_FSR3 || provider == VKPT_UPSCALER_FSR3_315 ||
        provider == VKPT_UPSCALER_XESS || provider == VKPT_UPSCALER_DLSS ||
        provider == VKPT_UPSCALER_UNIFIED || provider == VKPT_UPSCALER_SGSR2 ||
        provider == VKPT_UPSCALER_NIS)
        return true;
    if (fsr4_dynamic_resolution_requested())
        return true;

    ratio_x = (float)qvk.extent_unscaled.width /
              (float)max(1u, qvk.extent_render.width);
    ratio_y = (float)qvk.extent_unscaled.height /
              (float)max(1u, qvk.extent_render.height);
    const float expected_ratio = 100.0f /
        (float)fsr4_requested_render_scale();
    return fabsf(ratio_x - expected_ratio) <= 0.02f &&
           fabsf(ratio_y - expected_ratio) <= 0.02f;
}

#ifdef VKPT_FSR3
static void fsr3_fill_device_info(FfxVkPortableDeviceInfo *device_info)
{
    memset(device_info, 0, sizeof(*device_info));
    device_info->structSize = sizeof(*device_info);
    device_info->instance = qvk.instance;
    device_info->physicalDevice = qvk.physical_device;
    device_info->device = qvk.device;
    device_info->getDeviceProcAddr = vkGetDeviceProcAddr;
    device_info->queue = qvk.queue_graphics;
    device_info->queueFamilyIndex = (uint32_t)qvk.queue_idx_graphics;
    /* Report the logical-device feature set, not merely what the physical
     * adapter advertises.  The portable backend uses these bits to avoid
     * selecting optional Vulkan paths that Q2RTX did not enable. */
    device_info->shaderFloat16Enabled = qvk.supports_fp16 ? VK_TRUE : VK_FALSE;
    device_info->debugUtilsEnabled = VK_TRUE;
    device_info->shaderStorageBufferArrayNonUniformIndexingEnabled = VK_TRUE;
    device_info->accelerationStructureEnabled = VK_TRUE;
    device_info->shaderStorageImageWriteWithoutFormatEnabled =
        qvk.supports_storage_image_write_without_format ? VK_TRUE : VK_FALSE;
}

static FfxVkFsr3_3_1_5Resource fsr3_315_import_image(
    VkImage image, VkFormat format, VkExtent2D extent, uint32_t state)
{
    FfxVkFsr3_3_1_5ImportedImageDescription description;
    FfxVkFsr3_3_1_5Bridge *bridge;

    memset(&description, 0, sizeof(description));
    if (!fsr3_315_context || image == VK_NULL_HANDLE ||
        !extent.width || !extent.height)
        return (FfxVkFsr3_3_1_5Resource){0};
    bridge = ffxVkFsr3_3_1_5UpscalerContextGetBridge(fsr3_315_context);
    if (!bridge)
        return (FfxVkFsr3_3_1_5Resource){0};
    description.image = image;
    description.format = format;
    description.width = extent.width;
    description.height = extent.height;
    description.mipCount = 1;
    description.arrayLayers = 1;
    /* Q2RTX's global images are held in GENERAL across compute passes. The
     * renderer inserts the producer->compute dependency immediately before
     * dispatch; the bridge returns every imported image to this same layout. */
    description.layout = VK_IMAGE_LAYOUT_GENERAL;
    description.state = state;
    description.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return ffxVkFsr3_3_1_5BridgeImportImage(bridge, &description);
}

static void fsr3_315_release_images(void)
{
    FfxVkFsr3_3_1_5Bridge *bridge;
    FfxVkFsr3_3_1_5Resource *resources[] = {
        &fsr3_315_color, &fsr3_315_depth, &fsr3_315_motion,
        &fsr3_315_reactive, &fsr3_315_composition,
        &fsr3_315_dilated_depth, &fsr3_315_dilated_motion,
        &fsr3_315_previous_depth, &fsr3_315_output,
    };

    if (!fsr3_315_context)
        return;
    bridge = ffxVkFsr3_3_1_5UpscalerContextGetBridge(fsr3_315_context);
    if (bridge) {
        for (size_t index = 0; index < LENGTH(resources); ++index) {
            ffxVkFsr3_3_1_5BridgeReleaseImportedImage(bridge, *resources[index]);
            memset(resources[index], 0, sizeof(*resources[index]));
        }
    }
}

static void fsr3_315_destroy_context(void)
{
    if (fsr3_315_context) {
        _VK(vkDeviceWaitIdle(qvk.device));
        /* Descriptor sets retain imported image views until the GPU is done.
         * The context teardown fence above makes releasing those views safe. */
        fsr3_315_release_images();
        ffxVkFsr3_3_1_5UpscalerContextDestroy(fsr3_315_context);
    }
    fsr3_315_context = NULL;
    fsr3_315_context_ok = false;
    fsr3_315_ctx_dw = fsr3_315_ctx_dh = 0;
    memset(fsr3_315_frame_ids, 0, sizeof(fsr3_315_frame_ids));
    fsr3_315_reset_next = true;
}

static VkResult fsr3_315_create_context(void)
{
    FfxVkFsr3_3_1_5UpscalerCreateInfo create_info;
    FfxVkFsr3_3_1_5SharedResourceDescriptions shared;
    FfxVkFsr3_3_1_5Result result;
    VkExtent2D extent = qvk.extent_screen_images;

    fsr3_315_destroy_context();
    if (!qvk.extent_unscaled.width || !qvk.extent_unscaled.height ||
        !extent.width || !extent.height)
        return VK_ERROR_INITIALIZATION_FAILED;
    memset(&create_info, 0, sizeof(create_info));
    create_info.physicalDevice = qvk.physical_device;
    create_info.device = qvk.device;
    create_info.maxRenderWidth = extent.width;
    create_info.maxRenderHeight = extent.height;
    create_info.maxUpscaleWidth = extent.width;
    create_info.maxUpscaleHeight = extent.height;
    create_info.hdrColorInput = VK_TRUE;
    create_info.autoExposure = VK_TRUE;
    result = ffxVkFsr3_3_1_5UpscalerContextCreate(&create_info, &fsr3_315_context);
    if (result != FFX_VK_FSR3_3_1_5_OK) {
        Com_WPrintf("FSR3.1.5: public Vulkan context unavailable (%d); using fallback.\n",
                    (int)result);
        fsr3_315_context = NULL;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (ffxVkFsr3_3_1_5UpscalerContextGetSharedResourceDescriptions(
            fsr3_315_context, &shared) != FFX_VK_FSR3_3_1_5_OK ||
        shared.dilatedDepth.format != VK_FORMAT_R32_SFLOAT ||
        shared.dilatedMotionVectors.format != VK_FORMAT_R16G16_SFLOAT ||
        shared.reconstructedPrevNearestDepth.format != VK_FORMAT_R32_UINT ||
        shared.dilatedDepth.width > extent.width || shared.dilatedDepth.height > extent.height ||
        shared.dilatedMotionVectors.width > extent.width ||
        shared.dilatedMotionVectors.height > extent.height ||
        shared.reconstructedPrevNearestDepth.width > extent.width ||
        shared.reconstructedPrevNearestDepth.height > extent.height) {
        Com_WPrintf("FSR3.1.5: SDK shared-resource contract is incompatible with Q2RTX images.\n");
        fsr3_315_destroy_context();
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    fsr3_315_color = fsr3_315_import_image(qvk.images[VKPT_IMG_FLAT_COLOR],
        VK_FORMAT_R16G16B16A16_SFLOAT, extent,
        FFX_VK_FSR3_3_1_5_RESOURCE_STATE_COMPUTE_READ);
    fsr3_315_depth = fsr3_315_import_image(qvk.images[VKPT_IMG_TEMPORAL_DEVICE_DEPTH],
        VK_FORMAT_R32_SFLOAT, extent,
        FFX_VK_FSR3_3_1_5_RESOURCE_STATE_COMPUTE_READ);
    fsr3_315_motion = fsr3_315_import_image(qvk.images[VKPT_IMG_FLAT_MOTION],
        VK_FORMAT_R16G16B16A16_SFLOAT, extent,
        FFX_VK_FSR3_3_1_5_RESOURCE_STATE_COMPUTE_READ);
    fsr3_315_reactive = fsr3_315_import_image(qvk.images[VKPT_IMG_TEMPORAL_REACTIVE_MASK],
        VK_FORMAT_R8_UNORM, extent,
        FFX_VK_FSR3_3_1_5_RESOURCE_STATE_COMPUTE_READ);
    fsr3_315_composition = fsr3_315_import_image(
        qvk.images[VKPT_IMG_TEMPORAL_COMPOSITION_MASK], VK_FORMAT_R8_UNORM,
        extent, FFX_VK_FSR3_3_1_5_RESOURCE_STATE_COMPUTE_READ);
    fsr3_315_dilated_depth = fsr3_315_import_image(
        qvk.images[VKPT_IMG_FSR3_315_DILATED_DEPTH], VK_FORMAT_R32_SFLOAT,
        extent, FFX_VK_FSR3_3_1_5_RESOURCE_STATE_UNORDERED_ACCESS);
    fsr3_315_dilated_motion = fsr3_315_import_image(
        qvk.images[VKPT_IMG_FSR3_315_DILATED_MOTION], VK_FORMAT_R16G16_SFLOAT,
        extent, FFX_VK_FSR3_3_1_5_RESOURCE_STATE_UNORDERED_ACCESS);
    fsr3_315_previous_depth = fsr3_315_import_image(
        qvk.images[VKPT_IMG_FSR3_315_PREVIOUS_DEPTH], VK_FORMAT_R32_UINT,
        extent, FFX_VK_FSR3_3_1_5_RESOURCE_STATE_UNORDERED_ACCESS);
    fsr3_315_output = fsr3_315_import_image(qvk.images[VKPT_IMG_FSR_EASU_OUTPUT],
        VK_FORMAT_R16G16B16A16_SFLOAT, extent,
        FFX_VK_FSR3_3_1_5_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!fsr3_315_color.resource || !fsr3_315_depth.resource ||
        !fsr3_315_motion.resource || !fsr3_315_reactive.resource ||
        !fsr3_315_composition.resource || !fsr3_315_dilated_depth.resource ||
        !fsr3_315_dilated_motion.resource || !fsr3_315_previous_depth.resource ||
        !fsr3_315_output.resource) {
        Com_WPrintf("FSR3.1.5: failed to import Q2RTX temporal images.\n");
        fsr3_315_destroy_context();
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    fsr3_315_context_ok = true;
    fsr3_315_reset_next = true;
    fsr3_315_ctx_dw = qvk.extent_unscaled.width;
    fsr3_315_ctx_dh = qvk.extent_unscaled.height;
    Com_Printf("FSR3.1.5: public Vulkan experiment ready (max %ux%u).\n",
               extent.width, extent.height);
    return VK_SUCCESS;
}

static void fsr3_destroy_context(void)
{
    if (fsr3_context) {
        /* Most callers have already drained the device (swapchain/pipeline
         * rebuild), but a display extent can also change during startup while
         * the previous context's command buffers are still retiring.  The
         * portable context owns image views referenced by those descriptors;
         * make teardown safe at the ownership boundary.  This is only on
         * context destruction, never on a normal FSR3 dispatch. */
        _VK(vkDeviceWaitIdle(qvk.device));
        FfxVkPortableResult result =
            ffxVkPortableUpscaleContextDestroy(fsr3_context);
        if (result != FFX_VK_PORTABLE_OK)
            Com_WPrintf("FSR3: context destruction failed (%d)\n", (int)result);
    }
    fsr3_context = NULL;
    fsr3_context_ok = false;
    fsr3_ctx_dw = fsr3_ctx_dh = 0;
    fsr3_reset_next = true;
}

static VkResult fsr3_create_context(void)
{
    FfxVkPortableDeviceInfo device_info;
    FfxVkPortableUpscaleCreateInfo create_info;
    FfxVkPortableResult result;

    fsr3_destroy_context();
    if (!qvk.extent_unscaled.width || !qvk.extent_unscaled.height)
        return VK_ERROR_INITIALIZATION_FAILED;

    fsr3_fill_device_info(&device_info);

    memset(&create_info, 0, sizeof(create_info));
    create_info.structSize = sizeof(create_info);
    /* The upscaler receives pre-tone-map FLAT_COLOR, not the presentation
     * surface. Its value scale is linear HDR irrespective of SDR/HDR output. */
    /* The current SDK 3.1.5 fallback reports exposure as a required input
     * unless the provider owns its automatic-exposure graph. Q2RTX does not
     * have a separate sampled 1x1 exposure texture for FSR3, so enable the
     * portable implementation's exact internal auto-exposure path instead of
     * passing a null resource and relying on a provider-specific identity
     * fallback. */
    create_info.flags = FFX_VK_PORTABLE_CONTEXT_HDR_COLOR_INPUT |
        FFX_VK_PORTABLE_CONTEXT_AUTO_EXPOSURE;
    if (qvk.enable_validation)
        create_info.flags |= FFX_VK_PORTABLE_CONTEXT_DEBUG_CHECKING;
    create_info.maxRenderSize.width = qvk.extent_unscaled.width;
    create_info.maxRenderSize.height = qvk.extent_unscaled.height;
    create_info.maxOutputSize = create_info.maxRenderSize;

    result = ffxVkPortableUpscaleContextCreate(
        &device_info, &create_info, &fsr3_context);
    if (result != FFX_VK_PORTABLE_OK) {
        Com_WPrintf("FSR3: native Vulkan 3.1.4 context unavailable (%d); "
                    "using fallback.\n", (int)result);
        fsr3_context = NULL;
        return result == FFX_VK_PORTABLE_ERROR_OUT_OF_MEMORY
            ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_ERROR_FEATURE_NOT_PRESENT;
    }

    fsr3_context_ok = true;
    fsr3_reset_next = true;
    fsr3_ctx_dw = qvk.extent_unscaled.width;
    fsr3_ctx_dh = qvk.extent_unscaled.height;
    Com_Printf("FSR3: native Vulkan upscaler 3.1.4 ready (max %ux%u).\n",
               fsr3_ctx_dw, fsr3_ctx_dh);
    return VK_SUCCESS;
}

static void fsr3_destroy_frame_generation_context(void)
{
    if (fsr3_frame_generation_context || fsr3_316_frame_generation_context) {
        /* Generated and real presents use separate submissions.  A resize or
         * startup extent transition must retire both before the FI/OF context
         * frees descriptor-referenced image views. */
        _VK(vkDeviceWaitIdle(qvk.device));
        if (fsr3_frame_generation_context) {
            FfxVkPortableResult result = ffxVkPortableFrameGenerationContextDestroy(
                fsr3_frame_generation_context);
            if (result != FFX_VK_PORTABLE_OK)
                Com_WPrintf("FSR3 FG: legacy context destruction failed (%d)\n", (int)result);
        }
        if (fsr3_316_frame_generation_context)
            ffxVkFsr3_3_1_6FrameGenerationContextDestroy(
                fsr3_316_frame_generation_context);
    }
    fsr3_frame_generation_context = NULL;
    fsr3_frame_generation_context_ok = false;
    fsr3_316_frame_generation_context = NULL;
    fsr3_316_frame_generation_context_ok = false;
    memset(fsr3_316_frame_generation_frame_ids, 0,
        sizeof(fsr3_316_frame_generation_frame_ids));
    fsr3_frame_generation_dw = fsr3_frame_generation_dh = 0;
    fsr3_frame_generation_reset_next = true;
}

static VkResult fsr3_create_frame_generation_context(void)
{
    FfxVkPortableDeviceInfo device_info;
    FfxVkPortableFrameGenerationCreateInfo create_info;
    FfxVkPortableResult result;

    fsr3_destroy_frame_generation_context();
    if (!qvk.extent_unscaled.width || !qvk.extent_unscaled.height)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (cvar_flt_frame_generation_backend &&
        cvar_flt_frame_generation_backend->integer == 1) {
        FfxVkFsr3_3_1_6FrameGenerationCreateInfo create_316;
        FfxVkFsr3_3_1_6FrameGenerationResult result_316;

        /* Q2RTX's HUDless presentation surface remains RGBA16F in either
         * mode. The public FI/OF source selects sRGB or scRGB at dispatch
         * time, so no distinct shader permutation is required for HDR. */
        memset(&create_316, 0, sizeof(create_316));
        create_316.physicalDevice = qvk.physical_device;
        create_316.device = qvk.device;
        create_316.maxRenderWidth = qvk.extent_unscaled.width;
        create_316.maxRenderHeight = qvk.extent_unscaled.height;
        create_316.displayWidth = qvk.extent_unscaled.width;
        create_316.displayHeight = qvk.extent_unscaled.height;
        create_316.colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
        result_316 = ffxVkFsr3_3_1_6FrameGenerationContextCreate(
            &create_316, &fsr3_316_frame_generation_context);
        if (result_316 != FFX_VK_FSR3_3_1_6_FRAMEGEN_OK) {
            Com_WPrintf("FSR3 FG 3.1.6: Vulkan context unavailable (%d)\n", (int)result_316);
            fsr3_316_frame_generation_context = NULL;
            return result_316 == FFX_VK_FSR3_3_1_6_FRAMEGEN_ERROR_OUT_OF_MEMORY
                ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_ERROR_FEATURE_NOT_PRESENT;
        }
        fsr3_316_frame_generation_context_ok = true;
        fsr3_frame_generation_reset_next = true;
        fsr3_frame_generation_dw = qvk.extent_unscaled.width;
        fsr3_frame_generation_dh = qvk.extent_unscaled.height;
        Com_Printf("FSR3 FG: SDK 3.1.6 Vulkan Optical Flow/Frame Interpolation ready "
                   "(max %ux%u).\n", fsr3_frame_generation_dw,
                   fsr3_frame_generation_dh);
        return VK_SUCCESS;
    }

    fsr3_fill_device_info(&device_info);
    memset(&create_info, 0, sizeof(create_info));
    create_info.structSize = sizeof(create_info);
    /* FI sees HUDless TAA_OUTPUT after Q2RTX's tone mapper. Its dynamic range
     * must match that presentation-domain source, unlike the upscaler which
     * consumes pre-tone-map linear HDR scene colour. */
    create_info.flags = qvk.surf_is_hdr
        ? FFX_VK_PORTABLE_CONTEXT_HDR_COLOR_INPUT : 0;
    if (qvk.enable_validation)
        create_info.flags |= FFX_VK_PORTABLE_CONTEXT_DEBUG_CHECKING;
    /* Max render size deliberately uses presentation size so DRS/preset
     * changes do not invalidate the FI allocation. */
    create_info.maxRenderSize.width = qvk.extent_unscaled.width;
    create_info.maxRenderSize.height = qvk.extent_unscaled.height;
    create_info.displaySize.width = qvk.extent_unscaled.width;
    create_info.displaySize.height = qvk.extent_unscaled.height;
    create_info.interpolationSourceFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    create_info.outputFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    result = ffxVkPortableFrameGenerationContextCreate(
        &device_info, &create_info, &fsr3_frame_generation_context);
    if (result != FFX_VK_PORTABLE_OK) {
        Com_WPrintf("FSR3 FG: native Vulkan context unavailable (%d)\n", (int)result);
        fsr3_frame_generation_context = NULL;
        return result == FFX_VK_PORTABLE_ERROR_OUT_OF_MEMORY
            ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_ERROR_FEATURE_NOT_PRESENT;
    }

    fsr3_frame_generation_context_ok = true;
    fsr3_frame_generation_reset_next = true;
    fsr3_frame_generation_dw = qvk.extent_unscaled.width;
    fsr3_frame_generation_dh = qvk.extent_unscaled.height;
    Com_Printf("FSR3 FG: native Vulkan Optical Flow/Frame Interpolation ready "
               "(max %ux%u).\n", fsr3_frame_generation_dw,
               fsr3_frame_generation_dh);
    return VK_SUCCESS;
}

static bool fsr3_is_enabled(void)
{
    return requested_upscaler() == VKPT_UPSCALER_FSR3 &&
           fsr3_context_ok && fsr3_context &&
           fsr3_ctx_dw == qvk.extent_unscaled.width &&
           fsr3_ctx_dh == qvk.extent_unscaled.height &&
           upscaler_frame_is_eligible(VKPT_UPSCALER_FSR3);
}

static bool fsr3_315_is_enabled(void)
{
    return requested_upscaler() == VKPT_UPSCALER_FSR3_315 &&
           fsr3_315_context_ok && fsr3_315_context &&
           fsr3_315_ctx_dw == qvk.extent_unscaled.width &&
           fsr3_315_ctx_dh == qvk.extent_unscaled.height &&
           upscaler_frame_is_eligible(VKPT_UPSCALER_FSR3_315);
}

static void xess_destroy_context(void)
{
    if (xess_recovered_context) {
        _VK(vkDeviceWaitIdle(qvk.device));
        ffxVkXeSSRecoveredDestroy(xess_recovered_context);
        xess_recovered_context = NULL;
    }
    xess_recovered_ok = false;
    memset(&xess_recovered_extent, 0, sizeof(xess_recovered_extent));
    xess_prev_jitter_x = 0.0f;
    xess_prev_jitter_y = 0.0f;
    xess_ctx_quality = -1;
    if (xess_pipeline.pipeline != VK_NULL_HANDLE) {
        ffxVkXessDestroyPipeline(qvk.device, &xess_pipeline);
    }
    memset(&xess_create_info, 0, sizeof(xess_create_info));
    xess_context_ok = false;
    xess_ctx_dw = xess_ctx_dh = 0;
    xess_reset_next = true;
}

static VkResult xess_create_context(void)
{
    const int quality = requested_fsr_quality();

    xess_destroy_context();
    if (!qvk.extent_unscaled.width || !qvk.extent_unscaled.height)
        return VK_ERROR_INITIALIZATION_FAILED;

    memset(&xess_create_info, 0, sizeof(xess_create_info));
    xess_create_info.structSize = sizeof(FfxVkXessCreateInfo);
    xess_create_info.contractVersion = FFX_VK_XESS_CONTRACT_VERSION;
    xess_create_info.device = qvk.device;
    xess_create_info.physicalDevice = qvk.physical_device;
    xess_create_info.path = (qvk.supports_dot4 && qvk.supports_storage_image_write_without_format)
        ? FFX_VK_XESS_PATH_DP4A
        : FFX_VK_XESS_PATH_GENERIC_COMPUTE;

    switch (quality) {
    case VKPT_FSR_QUALITY_QUALITY:
        xess_create_info.quality = FFX_VK_XESS_QUALITY_QUALITY;
        break;
    case VKPT_FSR_QUALITY_BALANCED:
        xess_create_info.quality = FFX_VK_XESS_QUALITY_BALANCED;
        break;
    case VKPT_FSR_QUALITY_PERFORMANCE:
        xess_create_info.quality = FFX_VK_XESS_QUALITY_PERFORMANCE;
        break;
    case VKPT_FSR_QUALITY_ULTRA_PERFORMANCE:
        xess_create_info.quality = FFX_VK_XESS_QUALITY_ULTRA_PERFORMANCE;
        break;
    default:
        xess_create_info.quality = FFX_VK_XESS_QUALITY_QUALITY;
        break;
    }

    xess_create_info.flags = FFX_VK_XESS_FLAG_ENABLE_AUTO_EXPOSURE | FFX_VK_XESS_FLAG_HDR_INPUT;
    xess_create_info.maxInputExtent = qvk.extent_unscaled;
    xess_create_info.maxOutputExtent = qvk.extent_unscaled;

    uint64_t issues = ffxVkXessValidateCreateInfo(&xess_create_info,
        qvk.supports_dot4, qvk.supports_storage_image_write_without_format);
    if (issues != FFX_VK_XESS_VALIDATION_NONE) {
        Com_WPrintf("XeSS: create info validation failed (0x%llx); using fallback.\n",
                    (unsigned long long)issues);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    FfxVkPortableResult pres = ffxVkXessCreatePipeline(qvk.device, &xess_pipeline);
    if (pres != FFX_VK_PORTABLE_OK) {
        Com_WPrintf("XeSS: compute pipeline creation failed (%d); using fallback.\n", (int)pres);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    if (xess_recovered_device_is_capable()) {
        FfxVkXeSSReplayExtent replay_extent;
        FfxVkXeSSRecoveredModel model;
        if (ffxVkXeSSRecoveredGetExtentForQuality(qvk.extent_unscaled, quality, &replay_extent) &&
            xess_ensure_model_blob(&model)) {
            FfxVkXeSSRecoveredCreateInfo rec_ci;
            char diag[128] = {0};
            memset(&rec_ci, 0, sizeof(rec_ci));
            rec_ci.structSize = sizeof(rec_ci);
            rec_ci.abiVersion = FFX_VK_XESS_RECOVERED_ABI_VERSION;
            rec_ci.physicalDevice = qvk.physical_device;
            rec_ci.device = qvk.device;
            rec_ci.extent = replay_extent;
            rec_ci.frameSlots = MAX_FRAMES_IN_FLIGHT;
            rec_ci.model = &model;
            if (ffxVkXeSSRecoveredCreate(&rec_ci, &xess_recovered_context,
                    diag, sizeof(diag)) == VK_SUCCESS && xess_recovered_context) {
                xess_recovered_ok = true;
                xess_recovered_extent = replay_extent;
                Com_Printf("XeSS: recovered 2.0.2 %s INT8/DP4a U-Net ready "
                           "(%ux%u -> %ux%u, 14 passes).\n",
                           fsr_quality_label(quality),
                           replay_extent.inputWidth, replay_extent.inputHeight,
                           replay_extent.outputWidth, replay_extent.outputHeight);
            } else {
                Com_WPrintf("XeSS: recovered 2.0.2 context creation failed (%s); "
                            "using spatial prototype.\n",
                            diag[0] ? diag : "unknown error");
            }
        }
    }

    xess_context_ok = true;
    xess_ctx_quality = quality;
    xess_reset_next = true;
    xess_ctx_dw = qvk.extent_unscaled.width;
    xess_ctx_dh = qvk.extent_unscaled.height;
    Com_Printf("XeSS: native Vulkan upscaler ready (max %ux%u, path %s%s).\n",
               xess_ctx_dw, xess_ctx_dh,
               xess_create_info.path == FFX_VK_XESS_PATH_DP4A ? "DP4a" : "Generic Compute",
               xess_recovered_ok ? ", recovered 2.0.2 U-Net" : ", spatial prototype");
    return VK_SUCCESS;
}

static void dlss_destroy_context(void)
{
    if (dlss_pipeline.pipeline != VK_NULL_HANDLE) {
        ffxVkDlssDestroyPipeline(qvk.device, &dlss_pipeline);
    }
    memset(&dlss_create_info, 0, sizeof(dlss_create_info));
    dlss_context_ok = false;
    dlss_ctx_dw = dlss_ctx_dh = 0;
    dlss_reset_next = true;
}

static VkResult dlss_create_context(void)
{
    dlss_destroy_context();
    if (!qvk.extent_unscaled.width || !qvk.extent_unscaled.height)
        return VK_ERROR_INITIALIZATION_FAILED;

    memset(&dlss_create_info, 0, sizeof(dlss_create_info));
    dlss_create_info.structSize = sizeof(FfxVkDlssCreateInfo);
    dlss_create_info.contractVersion = FFX_VK_DLSS_CONTRACT_VERSION;
    dlss_create_info.model = FFX_VK_DLSS_MODEL_4_SWIN_K;

    switch (requested_fsr_quality()) {
    case VKPT_FSR_QUALITY_NATIVE_AA:
        dlss_create_info.preset = FFX_VK_DLSS_PRESET_DLAA;
        break;
    case VKPT_FSR_QUALITY_QUALITY:
        dlss_create_info.preset = FFX_VK_DLSS_PRESET_QUALITY;
        break;
    case VKPT_FSR_QUALITY_BALANCED:
        dlss_create_info.preset = FFX_VK_DLSS_PRESET_BALANCED;
        break;
    case VKPT_FSR_QUALITY_PERFORMANCE:
        dlss_create_info.preset = FFX_VK_DLSS_PRESET_PERFORMANCE;
        break;
    case VKPT_FSR_QUALITY_ULTRA_PERFORMANCE:
        dlss_create_info.preset = FFX_VK_DLSS_PRESET_ULTRA_PERFORMANCE;
        break;
    default:
        dlss_create_info.preset = FFX_VK_DLSS_PRESET_PERFORMANCE;
        break;
    }

    VkPhysicalDeviceProperties props;
    memset(&props, 0, sizeof(props));
    vkGetPhysicalDeviceProperties(qvk.physical_device, &props);
    if (props.vendorID == FFX_VK_VENDOR_NVIDIA) {
        dlss_create_info.gpuArch = FFX_VK_DLSS_ARCH_NVIDIA_TENSOR;
    } else if (props.vendorID == FFX_VK_VENDOR_AMD) {
        dlss_create_info.gpuArch = FFX_VK_DLSS_ARCH_RDNA3;
        dlss_create_info.flags |= FFX_VK_DLSS_FLAG_NATIVE_SWIN_ENCODERS;
    } else {
        dlss_create_info.gpuArch = FFX_VK_DLSS_ARCH_GENERIC_VULKAN;
    }

    dlss_create_info.flags |= FFX_VK_DLSS_FLAG_AUTO_EXPOSURE | FFX_VK_DLSS_FLAG_HDR_INPUT;
    dlss_create_info.maxRenderSize = (FfxVkPortableExtent2D){ qvk.extent_unscaled.width, qvk.extent_unscaled.height };
    dlss_create_info.displaySize = (FfxVkPortableExtent2D){ qvk.extent_unscaled.width, qvk.extent_unscaled.height };

    void *model_data = NULL;
    size_t model_size = 0;
    if (load_dlss_model_asset("dlss_k.bin", &model_data, &model_size)) {
        dlss_create_info.modelContainerData = model_data;
        dlss_create_info.modelContainerSizeBytes = model_size;
    }

    uint64_t issues = 0;
    FfxVkPortableResult result = ffxVkDlssValidateCreateInfo(&dlss_create_info, &issues);
    if (result != FFX_VK_PORTABLE_OK || issues != 0) {
        if (model_data)
            Z_Free(model_data);
        Com_WPrintf("DLSS: create info validation failed (%d, 0x%llx); using fallback.\n",
                    (int)result, (unsigned long long)issues);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    FfxVkPortableResult pres = ffxVkDlssCreatePipeline(qvk.device, &dlss_pipeline);
    if (pres != FFX_VK_PORTABLE_OK) {
        if (model_data)
            Z_Free(model_data);
        Com_WPrintf("DLSS: compute pipeline creation failed (%d); using fallback.\n", (int)pres);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    if (model_data && model_size > 0) {
        (void)ffxVkDlssPipelineSetModel(&dlss_pipeline, model_data, model_size);
        Com_Printf("DLSS / d4r: bound pre-trained Model K container (%zu bytes).\n", model_size);
        Z_Free(model_data);
    }

    dlss_context_ok = true;
    dlss_reset_next = true;
    dlss_ctx_dw = qvk.extent_unscaled.width;
    dlss_ctx_dh = qvk.extent_unscaled.height;
    Com_Printf("DLSS / d4r: native Vulkan upscaler ready (max %ux%u, arch %u, neural multi-pass %s).\n",
               dlss_ctx_dw, dlss_ctx_dh, (unsigned int)dlss_create_info.gpuArch,
               dlss_pipeline.multiPassAvailable ? "available" : "single-pass");
    return VK_SUCCESS;
}

static void unified_sr_destroy_context(void)
{
    if (unified_sr_context.initialized) {
        ffxVkUnifiedSrDestroy(&unified_sr_context);
    }
    memset(&unified_sr_context, 0, sizeof(unified_sr_context));
    unified_sr_context_ok = false;
    unified_sr_ctx_dw = unified_sr_ctx_dh = 0;
    unified_sr_reset_next = true;
}

static VkResult unified_sr_create_context(void)
{
    unified_sr_destroy_context();
    if (!qvk.extent_unscaled.width || !qvk.extent_unscaled.height)
        return VK_ERROR_INITIALIZATION_FAILED;

    FfxVkUnifiedSrCreateInfo create_info;
    memset(&create_info, 0, sizeof(create_info));
    create_info.structSize = sizeof(create_info);
    create_info.version = FFX_VK_UNIFIED_SR_VERSION;
    create_info.device = qvk.device;
    create_info.physicalDevice = qvk.physical_device;
    create_info.preferredUpscaler = FFX_VK_UPSCALER_AUTO;

    if (fsr4_dynamic_resolution_requested() || (cvar_drs_enable && cvar_drs_enable->integer)) {
        create_info.quality = FFX_VK_QUALITY_PRESET_DRS;
    } else {
        switch (requested_fsr_quality()) {
        case VKPT_FSR_QUALITY_NATIVE_AA:
            create_info.quality = FFX_VK_QUALITY_PRESET_NATIVE;
            break;
        case VKPT_FSR_QUALITY_QUALITY:
            create_info.quality = FFX_VK_QUALITY_PRESET_QUALITY;
            break;
        case VKPT_FSR_QUALITY_BALANCED:
            create_info.quality = FFX_VK_QUALITY_PRESET_BALANCED;
            break;
        case VKPT_FSR_QUALITY_PERFORMANCE:
            create_info.quality = FFX_VK_QUALITY_PRESET_PERFORMANCE;
            break;
        case VKPT_FSR_QUALITY_ULTRA_PERFORMANCE:
            create_info.quality = FFX_VK_QUALITY_PRESET_ULTRA_PERFORMANCE;
            break;
        default:
            create_info.quality = FFX_VK_QUALITY_PRESET_PERFORMANCE;
            break;
        }
    }

    create_info.maxInputExtent = qvk.extent_unscaled;
    create_info.maxOutputExtent = qvk.extent_unscaled;

    VkResult result = ffxVkUnifiedSrCreate(&unified_sr_context, &create_info);
    if (result != VK_SUCCESS) {
        Com_WPrintf("Unified SR: context creation failed (%d); using fallback.\n", (int)result);
        return result;
    }

    const char *readiness_reason = NULL;
    result = ffxVkUnifiedSrGetReadiness(&unified_sr_context, &readiness_reason);
    if (result != VK_SUCCESS) {
        Com_WPrintf("Unified SR: %s; using fallback.\n", readiness_reason);
        return result;
    }

    unified_sr_context_ok = true;
    unified_sr_reset_next = true;
    unified_sr_ctx_dw = qvk.extent_unscaled.width;
    unified_sr_ctx_dh = qvk.extent_unscaled.height;
    Com_Printf("Unified SR: auto-selected %s for GPU %s (%s, max %ux%u).\n",
               ffxVkUnifiedSrGetUpscalerName(unified_sr_context.activeUpscaler),
               unified_sr_context.capabilities.deviceName,
               ffxVkUnifiedSrGetGpuTierName(unified_sr_context.capabilities.tier),
               unified_sr_ctx_dw, unified_sr_ctx_dh);
    return VK_SUCCESS;
}

static void sgsr2_destroy_context(void)
{
    if (sgsr2_context) {
        ffxVkSgsr2Destroy(sgsr2_context);
        sgsr2_context = NULL;
    }
    sgsr2_context_ok = false;
    sgsr2_ctx_dw = sgsr2_ctx_dh = 0;
    sgsr2_reset_next = true;
}

static VkResult sgsr2_create_context(void)
{
    sgsr2_destroy_context();
    if (!qvk.extent_unscaled.width || !qvk.extent_unscaled.height)
        return VK_ERROR_INITIALIZATION_FAILED;

    FfxVkSgsr2CreateInfo create_info;
    memset(&create_info, 0, sizeof(create_info));
    create_info.structSize = sizeof(create_info);
    fsr3_fill_device_info(&create_info.deviceInfo);
    create_info.maxRenderSize = (FfxVkPortableExtent2D){ qvk.extent_unscaled.width, qvk.extent_unscaled.height };
    create_info.maxDisplaySize = (FfxVkPortableExtent2D){ qvk.extent_unscaled.width, qvk.extent_unscaled.height };
    create_info.depthInverted = VK_FALSE;

    FfxVkPortableResult res = ffxVkSgsr2Create(&create_info, &sgsr2_context);
    if (res != FFX_VK_PORTABLE_OK || !sgsr2_context) {
        Com_WPrintf("SGSR 2: context creation failed (%d).\n", (int)res);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    sgsr2_context_ok = true;
    sgsr2_reset_next = true;
    sgsr2_ctx_dw = qvk.extent_unscaled.width;
    sgsr2_ctx_dh = qvk.extent_unscaled.height;
    Com_Printf("SGSR 2: Qualcomm 2-pass temporal compute upscaler ready (max %ux%u).\n",
               sgsr2_ctx_dw, sgsr2_ctx_dh);
    return VK_SUCCESS;
}

static void nis_destroy_context(void)
{
    if (nis_context) {
        ffxVkNisDestroy(nis_context);
        nis_context = NULL;
    }
    nis_context_ok = false;
    nis_ctx_dw = nis_ctx_dh = 0;
}

static VkResult nis_create_context(void)
{
    nis_destroy_context();
    if (!qvk.extent_unscaled.width || !qvk.extent_unscaled.height)
        return VK_ERROR_INITIALIZATION_FAILED;

    FfxVkNisCreateInfo create_info;
    memset(&create_info, 0, sizeof(create_info));
    create_info.structSize = sizeof(create_info);
    fsr3_fill_device_info(&create_info.deviceInfo);
    create_info.maxRenderSize = (FfxVkPortableExtent2D){ qvk.extent_unscaled.width, qvk.extent_unscaled.height };
    create_info.maxDisplaySize = (FfxVkPortableExtent2D){ qvk.extent_unscaled.width, qvk.extent_unscaled.height };
    create_info.hdrLinear = VK_TRUE;

    FfxVkPortableResult res = ffxVkNisCreate(&create_info, &nis_context);
    if (res != FFX_VK_PORTABLE_OK || !nis_context) {
        Com_WPrintf("NIS: context creation failed (%d).\n", (int)res);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    nis_context_ok = true;
    nis_ctx_dw = qvk.extent_unscaled.width;
    nis_ctx_dh = qvk.extent_unscaled.height;
    Com_Printf("NIS: NVIDIA Image Scaling v1.0.3 spatial upscaler ready (max %ux%u).\n",
               nis_ctx_dw, nis_ctx_dh);
    return VK_SUCCESS;
}

static void rayregeneration_destroy_context(void)
{
    if (rr_pipeline.pipeline != VK_NULL_HANDLE) {
        ffxVkRayRegenerationDestroyPipeline(qvk.device, &rr_pipeline);
    }
    memset(&rr_pipeline, 0, sizeof(rr_pipeline));
    rr_context_ok = false;
}

static VkResult rayregeneration_create_context(void)
{
    rayregeneration_destroy_context();
    if (!qvk.device)
        return VK_ERROR_INITIALIZATION_FAILED;

    FfxVkPortableResult pres = ffxVkRayRegenerationCreatePipeline(qvk.device, &rr_pipeline);
    if (pres != FFX_VK_PORTABLE_OK) {
        Com_WPrintf("RayRegeneration: compute pipeline creation failed (%d).\n", (int)pres);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    rr_context_ok = true;
    Com_Printf("RayRegeneration: native Vulkan cross-bilateral reconstruction pipeline ready.\n");
    return VK_SUCCESS;
}

static bool xess_is_enabled(void)
{
    return requested_upscaler() == VKPT_UPSCALER_XESS &&
           xess_context_ok &&
           xess_ctx_dw == qvk.extent_unscaled.width &&
           xess_ctx_dh == qvk.extent_unscaled.height &&
           upscaler_frame_is_eligible(VKPT_UPSCALER_XESS);
}

static bool dlss_is_enabled(void)
{
    return requested_upscaler() == VKPT_UPSCALER_DLSS &&
           dlss_context_ok &&
           dlss_ctx_dw == qvk.extent_unscaled.width &&
           dlss_ctx_dh == qvk.extent_unscaled.height &&
           upscaler_frame_is_eligible(VKPT_UPSCALER_DLSS);
}

static bool unified_sr_is_enabled(void)
{
    return requested_upscaler() == VKPT_UPSCALER_UNIFIED &&
           unified_sr_context_ok &&
           unified_sr_ctx_dw == qvk.extent_unscaled.width &&
           unified_sr_ctx_dh == qvk.extent_unscaled.height &&
           upscaler_frame_is_eligible(VKPT_UPSCALER_UNIFIED);
}

static bool sgsr2_is_enabled(void)
{
    return requested_upscaler() == VKPT_UPSCALER_SGSR2 &&
           sgsr2_context_ok &&
           sgsr2_ctx_dw == qvk.extent_unscaled.width &&
           sgsr2_ctx_dh == qvk.extent_unscaled.height &&
           upscaler_frame_is_eligible(VKPT_UPSCALER_SGSR2);
}

static bool nis_is_enabled(void)
{
    return requested_upscaler() == VKPT_UPSCALER_NIS &&
           nis_context_ok &&
           nis_ctx_dw == qvk.extent_unscaled.width &&
           nis_ctx_dh == qvk.extent_unscaled.height &&
           upscaler_frame_is_eligible(VKPT_UPSCALER_NIS);
}
#endif

static bool fsr4_is_enabled(void)
{
    const int req = requested_upscaler();
    if (req != VKPT_UPSCALER_FSR4
#ifdef VKPT_FSR3
        && !(req == VKPT_UPSCALER_UNIFIED && unified_sr_context_ok &&
             unified_sr_context.activeUpscaler == FFX_VK_UPSCALER_FSR4)
#endif
    )
        return false;
    if (!fsr4_backend_ok || !fsr4_context_ok)
        return false;
    if (!fsr4_output_extent_supported(qvk.extent_unscaled))
        return false;
    if (strcmp(fsr4_shader_tier, display_res_tag()) != 0)
        return false;
    if (strcmp(fsr4_shader_model, fsr4_requested_model()) != 0)
        return false;
    return upscaler_frame_is_eligible(VKPT_UPSCALER_FSR4);
}

static void publish_scaler_availability(void)
{
    unsigned ready = 1u << FFX_VK_SCALER_OFF;
    const char *reasons[FFX_VK_SCALER_COUNT] = { 0 };
#ifdef VKPT_FSR3
    if (fsr3_context_ok && fsr3_context)
        ready |= 1u << FFX_VK_SCALER_FSR3_1_4;
    if (fsr3_315_context_ok && fsr3_315_context)
        ready |= 1u << FFX_VK_SCALER_FSR3_1_5;
    if ((xess_recovered_ok && xess_recovered_context) ||
        (xess_context_ok && xess_pipeline.pipeline))
        ready |= 1u << FFX_VK_SCALER_INTEL_XESS;
    if (dlss_context_ok && dlss_pipeline.pipeline)
        ready |= 1u << FFX_VK_SCALER_NVIDIA_DLSS;
    if (sgsr2_context_ok && sgsr2_context)
        ready |= 1u << FFX_VK_SCALER_QUALCOMM_SGSR2;
    if (nis_context_ok && nis_context)
        ready |= 1u << FFX_VK_SCALER_NVIDIA_NIS;
    if (unified_sr_context_ok &&
        (ffxVkUnifiedSrGetReadiness(&unified_sr_context, NULL) == VK_SUCCESS ||
         (unified_sr_context.activeUpscaler == FFX_VK_UPSCALER_FSR4 &&
          fsr4_backend_ok && fsr4_context_ok &&
          fsr4_output_extent_supported(qvk.extent_unscaled))))
        ready |= 1u << FFX_VK_SCALER_UNIFIED_AUTO;
    else
        (void)ffxVkUnifiedSrGetReadiness(&unified_sr_context,
            &reasons[FFX_VK_SCALER_UNIFIED_AUTO]);
#endif
    if (fsr4_backend_ok && fsr4_context_ok &&
        fsr4_output_extent_supported(qvk.extent_unscaled))
        ready |= 1u << FFX_VK_SCALER_FSR4_NEURAL;
    else if (fsr4_unavailable_reason[0])
        reasons[FFX_VK_SCALER_FSR4_NEURAL] = fsr4_unavailable_reason;
    if (qvk.device_count != 1) {
        ready = 1u << FFX_VK_SCALER_OFF;
        for (int i = 1; i < FFX_VK_SCALER_COUNT; ++i)
            reasons[i] = "Unavailable: temporal inputs require one GPU";
    }
    Cvar_SetInteger(Cvar_Get("flt_scaler_available", "1", CVAR_ROM),
        (int)ready, FROM_CODE);
    for (int i = 0; i < FFX_VK_SCALER_COUNT; ++i) {
        const FfxVkScalerModel *model = ffxVkScalerModel(i);
        const char *reason = (ready & (1u << i)) ? model->description :
            (reasons[i] ? reasons[i] : "Unavailable: renderer context or model assets are not ready");
#ifdef VKPT_FSR3
        if (i == FFX_VK_SCALER_INTEL_XESS && (ready & (1u << i))) {
            reason = (xess_recovered_ok && xess_recovered_context)
                ? "Recovered XeSS 2.0.2 Quality INT8/DP4a U-Net active (14 passes; spatial fallback outside Quality 540p/720p/1080p)."
                : "Spatial prototype fallback active (recovered XeSS 2.0.2 Quality INT8/DP4a U-Net requires Quality @ 540p/720p/1080p).";
        }
#endif
        char name[128];
        Q_snprintf(name, sizeof(name), "flt_scaler_%s_reason", model->key);
        Cvar_SetByVar(Cvar_Get(name, "", CVAR_ROM), reason, FROM_CODE);
    }
}

static void publish_upscaler_status(int active, const char *reason)
{
    static int last_active = -1;
    static char last_reason[128];

    if (!cvar_flt_upscaler_active || !cvar_flt_upscaler_reason)
        return;
    if (active != last_active || strcmp(reason, last_reason) != 0) {
        char active_text[8];
        Q_snprintf(active_text, sizeof(active_text), "%d", active);
        Cvar_SetByVar(cvar_flt_upscaler_active, active_text, FROM_CODE);
        Cvar_SetByVar(cvar_flt_upscaler_reason, reason, FROM_CODE);
        Com_Printf("Upscaler: %s\n", reason);
        last_active = active;
        Q_strlcpy(last_reason, reason, sizeof(last_reason));
    }
}

static bool resolve_upscaler(int *active, const char **reason)
{
    const int requested = requested_upscaler();

    *active = VKPT_UPSCALER_Q2RTX;
    if (requested == VKPT_UPSCALER_Q2RTX) {
        *reason = "Q2RTX fallback selected";
        return false;
    }
    if (qvk.device_count != 1) {
        *reason = "fallback: temporal inputs require one GPU";
        return false;
    }
    if (vkpt_refdef.uniform_buffer.pt_projection != PROJECTION_RECTILINEAR) {
        *reason = "fallback: non-rectilinear projection";
        return false;
    }
    if (!qvk.extent_render.width || !qvk.extent_render.height ||
        qvk.extent_render.width > qvk.extent_unscaled.width ||
        qvk.extent_render.height > qvk.extent_unscaled.height) {
        *reason = "fallback: invalid temporal render extent";
        return false;
    }

#ifdef VKPT_FSR3
    if (requested == VKPT_UPSCALER_FSR3) {
        if (!fsr3_context_ok || !fsr3_context) {
            *reason = "fallback: FSR3 Vulkan context unavailable";
            return false;
        }
        if (fsr3_ctx_dw != qvk.extent_unscaled.width ||
            fsr3_ctx_dh != qvk.extent_unscaled.height) {
            *reason = "fallback: FSR3 context resize pending";
            return false;
        }
        *active = VKPT_UPSCALER_FSR3;
        *reason = "FSR3 3.1.4 native Vulkan active";
        return true;
    }
    if (requested == VKPT_UPSCALER_FSR3_315) {
        if (!fsr3_315_context_ok || !fsr3_315_context) {
            *reason = "fallback: FSR3 3.1.5 Vulkan context unavailable";
            return false;
        }
        if (fsr3_315_ctx_dw != qvk.extent_unscaled.width ||
            fsr3_315_ctx_dh != qvk.extent_unscaled.height) {
            *reason = "fallback: FSR3 3.1.5 context resize pending";
            return false;
        }
        *active = VKPT_UPSCALER_FSR3_315;
        *reason = "FSR3 3.1.5 public-SDK Vulkan experiment active";
        return true;
    }
    if (requested == VKPT_UPSCALER_XESS) {
        if (xess_context_ok && xess_ctx_quality != requested_fsr_quality()) {
            (void)xess_create_context();
        }
        if (!xess_context_ok) {
            *reason = "fallback: Intel XeSS Vulkan context unavailable";
            return false;
        }
        if (xess_ctx_dw != qvk.extent_unscaled.width ||
            xess_ctx_dh != qvk.extent_unscaled.height) {
            *reason = "fallback: XeSS context resize pending";
            return false;
        }
        *active = VKPT_UPSCALER_XESS;
        if (xess_recovered_ok && xess_recovered_context &&
            qvk.extent_unscaled.width == xess_recovered_extent.outputWidth &&
            qvk.extent_unscaled.height == xess_recovered_extent.outputHeight &&
            qvk.extent_render.width >= xess_recovered_extent.inputWidth &&
            qvk.extent_render.height >= xess_recovered_extent.inputHeight) {
            static char xess_reason[128];
            snprintf(xess_reason, sizeof(xess_reason),
                     "XeSS 2.0.2 %s INT8/DP4a recovered neural model active",
                     fsr_quality_label(xess_ctx_quality));
            *reason = xess_reason;
        } else {
            *reason = "XeSS spatial prototype active (recovered 2.0.2 model requires INT8/DP4a device & compatible extent)";
        }
        return true;
    }
    if (requested == VKPT_UPSCALER_DLSS) {
        if (!dlss_context_ok) {
            *reason = "fallback: NVIDIA DLSS / AMD d4r Vulkan context unavailable";
            return false;
        }
        if (dlss_ctx_dw != qvk.extent_unscaled.width ||
            dlss_ctx_dh != qvk.extent_unscaled.height) {
            *reason = "fallback: DLSS context resize pending";
            return false;
        }
        *active = VKPT_UPSCALER_DLSS;
        if (dlss_pipeline.hasPretrainedWeights) {
            *reason = "DLSS 4 / d4r Model K neural Swin transformer active";
        } else {
            *reason = "DLSS 4 / d4r Swin transformer reconstruction active";
        }
        return true;
    }
    if (requested == VKPT_UPSCALER_UNIFIED) {
        if (!unified_sr_context_ok) {
            (void)ffxVkUnifiedSrGetReadiness(&unified_sr_context, reason);
            return false;
        }
        if (unified_sr_ctx_dw != qvk.extent_unscaled.width ||
            unified_sr_ctx_dh != qvk.extent_unscaled.height) {
            *reason = "fallback: Unified SR context resize pending";
            return false;
        }
        if (unified_sr_context.activeUpscaler == FFX_VK_UPSCALER_FSR4 &&
            fsr4_backend_ok && fsr4_context_ok &&
            (strcmp(fsr4_shader_tier, display_res_tag()) != 0 ||
             strcmp(fsr4_shader_model, fsr4_requested_model()) != 0 ||
             fsr4_backend_variant != fsr4_requested_variant(fsr4_requested_model()))) {
            (void)fsr4_recreate_context();
        }
        *active = VKPT_UPSCALER_UNIFIED;
        if (unified_sr_context.activeUpscaler == FFX_VK_UPSCALER_FSR4 &&
            fsr4_is_enabled()) {
            *reason = fsr4_active_variant != FFX_FSR4_VARIANT_V07_INT8
                ? "Unified Super Resolution (Auto -> FSR 4.1.2 INT8/DP4a) active"
                : "Unified Super Resolution (Auto -> FSR4 v07 INT8/DOT4) active";
        } else if (unified_sr_context.activeUpscaler == FFX_VK_UPSCALER_FSR3 ||
                   unified_sr_context.activeUpscaler == FFX_VK_UPSCALER_FSR4) {
            *reason = "Unified Super Resolution (Auto -> FSR3 3.1.4 native Vulkan) active";
        } else {
            *reason = "Unified Super Resolution (Auto) active";
        }
        return true;
    }
    if (requested == VKPT_UPSCALER_SGSR2) {
        if (!sgsr2_context_ok) {
            *reason = "fallback: Qualcomm SGSR 2 Vulkan context unavailable";
            return false;
        }
        if (sgsr2_ctx_dw != qvk.extent_unscaled.width ||
            sgsr2_ctx_dh != qvk.extent_unscaled.height) {
            *reason = "fallback: SGSR 2 context resize pending";
            return false;
        }
        *active = VKPT_UPSCALER_SGSR2;
        *reason = "Qualcomm SGSR 2 (2-pass temporal compute) active";
        return true;
    }
    if (requested == VKPT_UPSCALER_NIS) {
        if (!nis_context_ok) {
            *reason = "fallback: NVIDIA NIS Vulkan context unavailable";
            return false;
        }
        if (nis_ctx_dw != qvk.extent_unscaled.width ||
            nis_ctx_dh != qvk.extent_unscaled.height) {
            *reason = "fallback: NIS context resize pending";
            return false;
        }
        *active = VKPT_UPSCALER_NIS;
        *reason = "NVIDIA Image Scaling v1.0.3 (directional spatial) active";
        return true;
    }
#endif

    /* A build may deliberately omit the public FSR3 closure.  Do not let a
     * request for either FSR3 provider fall through into the independent v07
     * FSR4 resolver merely because that backend happens to be available. */
    if (requested != VKPT_UPSCALER_FSR4) {
#ifdef VKPT_FSR3
        *reason = "fallback: requested temporal provider is unavailable";
#else
        *reason = "fallback: requested FSR3 is not compiled";
#endif
        return false;
    }

    /* A v07 preset owns its whole model graph, persistent images, and
     * descriptors. Resolve it before reporting availability: otherwise a
     * quality cvar change is rejected here and the dispatch path that normally
     * rebuilds the graph is never reached. fsr4_recreate_context waits for the
     * device before replacing a live backend, making this rare user-triggered
     * transition safe even while earlier frames are in flight. */
    if (fsr4_backend_ok && fsr4_context_ok &&
        (strcmp(fsr4_shader_tier, display_res_tag()) != 0 ||
         strcmp(fsr4_shader_model, fsr4_requested_model()) != 0 ||
         fsr4_backend_variant != fsr4_requested_variant(fsr4_requested_model()))) {
        VkResult recreate_result = fsr4_recreate_context();
        if (recreate_result != VK_SUCCESS) {
            *reason = fsr4_unavailable_reason[0]
                ? fsr4_unavailable_reason
                : "fallback: FSR4 model rebuild failed";
            return false;
        }
    }

    if (!fsr4_backend_ok || !fsr4_context_ok) {
        *reason = fsr4_unavailable_reason[0]
            ? fsr4_unavailable_reason
            : "fallback: FSR4 context unavailable";
        return false;
    }
    if (!fsr4_output_extent_supported(qvk.extent_unscaled)) {
        *reason = "fallback: FSR4 output exceeds 8K limit";
        return false;
    }
    if (strcmp(fsr4_shader_tier, display_res_tag()) != 0) {
        *reason = "fallback: FSR4 shader tier resize pending";
        return false;
    }
    if (strcmp(fsr4_shader_model, fsr4_requested_model()) != 0 ||
        fsr4_backend_variant != fsr4_requested_variant(fsr4_requested_model())) {
        *reason = "fallback: FSR4 quality model switch pending";
        return false;
    }
    if (!upscaler_frame_is_eligible(VKPT_UPSCALER_FSR4)) {
        *reason = "fallback: FSR4 render ratio does not match model";
        return false;
    }
    *active = VKPT_UPSCALER_FSR4;
    {
        static char fsr4_reason[128];
        const char *vname = ffxFsr4ModelVariantName(fsr4_active_variant);
        if (fsr4_dynamic_resolution_requested()) {
            Q_snprintf(fsr4_reason, sizeof(fsr4_reason),
                       "%s DRS model active", vname);
        } else {
            Q_snprintf(fsr4_reason, sizeof(fsr4_reason),
                       "%s %s active",
                       vname, fsr_quality_label(requested_fsr_quality()));
        }
        *reason = fsr4_reason;
    }
    return true;
}

static const char *fsr_diagnostic_provider_name(int provider)
{
    if (provider >= 0 && provider < (int)FFX_VK_SCALER_COUNT) {
        FfxVkMasterScalerInfo info = ffxVkGetScalerInfo((FfxVkMasterScalerId)provider);
        return info.name;
    }
    return "Q2RTX fallback";
}

static const char *fsr_diagnostic_motion_space(uint32_t space)
{
    switch (space) {
    case VKPT_TEMPORAL_MOTION_NORMALIZED_UV:
        return "normalized UV";
    case VKPT_TEMPORAL_MOTION_RENDER_PIXELS:
        return "render pixels";
    case VKPT_TEMPORAL_MOTION_DISPLAY_PIXELS:
        return "display pixels";
    default:
        return "unknown";
    }
}

static const char *fsr_diagnostic_motion_direction(uint32_t direction)
{
    return direction == VKPT_TEMPORAL_MOTION_CURRENT_TO_PREVIOUS
        ? "current-to-previous" : "previous-to-current";
}

static void fsr_print_temporal_image_diagnostic(const char *name,
    const VkptTemporalImage *image)
{
    if (!image || !(image->flags & VKPT_TEMPORAL_RESOURCE_VALID)) {
        Com_Printf("  input %-12s unavailable\n", name);
        return;
    }
    Com_Printf("  input %-12s %s %ux%u valid=%ux%u layout=%d scale=%g\n",
        name, qvk_format_to_string(image->format),
        image->allocation_extent.width, image->allocation_extent.height,
        image->valid_extent.width, image->valid_extent.height,
        image->layout, image->value_scale);
}

void vkpt_fsr_print_diagnostics(void)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    uint64_t last_reset_frame = 0;
    uint32_t last_reset_reasons = 0;
    const char *reason = "startup";
    int active = VKPT_UPSCALER_Q2RTX;
    const bool resolved = resolve_upscaler(&active, &reason);
    const int requested = requested_upscaler();

    Com_Printf("FSR diagnostics:\n");
    Com_Printf("  requested: %s (%d), resolved: %s (%d)\n",
        fsr_diagnostic_provider_name(requested), requested,
        fsr_diagnostic_provider_name(active), active);
    Com_Printf("  status: %s\n", reason);
    size_t gpu_frame_samples = 0, gpu_fsr_samples = 0;
    const double gpu_frame_ms = vkpt_get_profiler_average(PROFILER_FRAME_TIME, &gpu_frame_samples);
    const double gpu_fsr_ms = vkpt_get_profiler_average(PROFILER_FSR, &gpu_fsr_samples);
    Com_Printf("  GPU rolling averages: frame=%.3f ms (%zu samples), "
               "FSR scope=%.3f ms (%zu samples); zero samples means unavailable\n",
        gpu_frame_ms, gpu_frame_samples, gpu_fsr_ms, gpu_fsr_samples);
    size_t gpu_fg_samples = 0;
    const double gpu_fg_ms = vkpt_get_profiler_average(PROFILER_FRAME_GENERATION, &gpu_fg_samples);
    Com_Printf("  GPU frame-generation recording: %.3f ms (%zu samples); "
               "excludes final blits, presentation and CPU waits\n", gpu_fg_ms, gpu_fg_samples);
    Com_Printf("  presentation: mode=%u vsync_requested=%u framegen_fifo=%u; "
               "FIFO pairs consume two refresh slots per rendered frame\n",
        (unsigned)qvk.present_mode, qvk.surf_vsync ? 1u : 0u,
        qvk.surf_framegen_fifo ? 1u : 0u);
    if (qvk.extent_unscaled.width && qvk.extent_unscaled.height)
        Com_Printf("  render pixel load: %.1f%% of display (%ux%u -> %ux%u); "
                   "upscaler and frame-generation cost is additional\n",
            100.0 * (double)qvk.extent_render.width * qvk.extent_render.height /
                ((double)qvk.extent_unscaled.width * qvk.extent_unscaled.height),
            qvk.extent_render.width, qvk.extent_render.height,
            qvk.extent_unscaled.width, qvk.extent_unscaled.height);
    Com_Printf("  temporal contract: v%u stage=%u frame=%llu flags=0x%x "
               "history=%u reset=0x%x\n",
        frame ? frame->contract_version : 0u, frame ? frame->stage : 0u,
        (unsigned long long)(frame ? frame->frame_id : 0u),
        frame ? frame->flags : 0u, frame ? frame->history_valid : 0u,
        frame ? frame->reset_reasons : 0u);
    vkpt_temporal_get_last_reset(&last_reset_frame, &last_reset_reasons);
    if (last_reset_reasons)
        Com_Printf("  last temporal reset: frame=%llu reasons=0x%x\n",
            (unsigned long long)last_reset_frame, last_reset_reasons);
    else
        Com_Printf("  last temporal reset: none\n");
    if (frame) {
        Com_Printf("  extents: render=%ux%u display=%ux%u, motion=%s %s %s\n",
            frame->render_size.width, frame->render_size.height,
            frame->display_size.width, frame->display_size.height,
            fsr_diagnostic_motion_space(frame->inputs.motion_description.space),
            fsr_diagnostic_motion_direction(frame->inputs.motion_description.direction),
            frame->inputs.motion_description.jitter_mode ==
                    VKPT_TEMPORAL_MOTION_JITTER_FREE
                ? "jitter-free" : "jittered");
        fsr_print_temporal_image_diagnostic("scene HDR", &frame->inputs.scene_color);
        fsr_print_temporal_image_diagnostic("motion", &frame->inputs.motion_vectors);
		fsr_print_temporal_image_diagnostic("RR motion",
			&frame->inputs.rr_motion_vectors);
        fsr_print_temporal_image_diagnostic("view-Z", &frame->inputs.view_z);
        fsr_print_temporal_image_diagnostic("device depth", &frame->inputs.device_depth);
        fsr_print_temporal_image_diagnostic("reactive", &frame->inputs.reactive_mask);
        fsr_print_temporal_image_diagnostic("composition", &frame->inputs.transparency_and_composition_mask);
        fsr_print_temporal_image_diagnostic("normals", &frame->inputs.normals);
        fsr_print_temporal_image_diagnostic("albedo", &frame->inputs.albedo);
        fsr_print_temporal_image_diagnostic("roughness", &frame->inputs.roughness);
        fsr_print_temporal_image_diagnostic("RR norm/rgh/mat",
            &frame->inputs.denoiser_normal_roughness_material);
        fsr_print_temporal_image_diagnostic("RR diffuse",
            &frame->inputs.denoiser_diffuse_albedo);
        fsr_print_temporal_image_diagnostic("RR specular",
            &frame->inputs.denoiser_specular_albedo);
		fsr_print_temporal_image_diagnostic("RR direct diff",
			&frame->inputs.rr_direct_diffuse);
		fsr_print_temporal_image_diagnostic("RR indirect diff",
			&frame->inputs.rr_indirect_diffuse);
		fsr_print_temporal_image_diagnostic("RR direct spec",
			&frame->inputs.rr_direct_specular);
		fsr_print_temporal_image_diagnostic("RR indirect spec",
			&frame->inputs.rr_indirect_specular);
		fsr_print_temporal_image_diagnostic("RR sun blocker",
			&frame->inputs.rr_dominant_light_visibility);
		Com_Printf("  RR motion contract: XY=PreviousUV-CurrentUV, "
			"Z=previous-current signed linear view-Z; scale=(1 1 1); "
			"camera previous-current=(%.4f %.4f %.4f)\n",
			-frame->camera.position_delta[0], -frame->camera.position_delta[1],
			-frame->camera.position_delta[2]);
		Com_Printf("  RR radiance alpha: direct=non-negative undefined; "
			"indirect=first-lobe hit distance (negative=untraced, sky=%.0f, bounce=%u)\n",
			frame->inputs.radiance_description.no_hit_distance,
			frame->inputs.radiance_description.indirect_distance_bounce_index);
		Com_Printf("  RR dominant sun: primary direct-shadow hit distance "
			"(negative=untraced, FP16_MAX=fully exposed); provider dispatch "
			"remains pending\n");
		if (frame->inputs.available_inputs &
			VKPT_TEMPORAL_INPUT_RR_DOMINANT_LIGHT_VISIBILITY) {
			const VkptTemporalDominantLightDescription *dominant =
				&frame->inputs.dominant_light_description;
			Com_Printf("  RR dominant metadata: surface-to-light=(%.4f %.4f %.4f) "
				"emission=(%.4f %.4f %.4f) radius=%.6f rad\n",
				dominant->surface_to_light_direction[0],
				dominant->surface_to_light_direction[1],
				dominant->surface_to_light_direction[2],
				dominant->emission[0], dominant->emission[1],
				dominant->emission[2], dominant->angular_radius_radians);
			Com_Printf("  RR provider mapping: light-to-target=(%.4f %.4f %.4f)\n",
				-dominant->surface_to_light_direction[0],
				-dominant->surface_to_light_direction[1],
				-dominant->surface_to_light_direction[2]);
		} else {
			Com_Printf("  RR dominant metadata: unavailable until a matching "
				"physical-sky resolve readback is fence-retired\n");
		}
        Com_Printf("  RR material encoding: normal=%s albedo=%s types=%u "
                   "(provider-neutral input foundation)\n",
            frame->inputs.denoiser_material_description.normal_encoding ==
                    VKPT_TEMPORAL_NORMAL_ENCODING_OCTAHEDRAL_UV
                ? "octahedral UV" : "linear XYZ",
            frame->inputs.denoiser_material_description.albedo_encoding ==
                    VKPT_TEMPORAL_ALBEDO_ENCODING_SQRT
                ? "sqrt" : "linear",
            frame->inputs.denoiser_material_description.material_type_count);
#ifdef VKPT_FSR3
		{
			uint64_t rr_issues = 0;
			const FfxVkPortableResult rr_result =
				fsr3_validate_rayregeneration_bindings(frame, &rr_issues);
			Com_Printf("  RR reusable Vulkan binding preflight: %s (issues=0x%llx%s)\n",
				rr_result == FFX_VK_PORTABLE_OK ? "valid" : "rejected",
				(unsigned long long)rr_issues,
				(frame->inputs.available_inputs &
					VKPT_TEMPORAL_INPUT_RR_DOMINANT_LIGHT_VISIBILITY)
					? "; dominant light included" :
					"; dominant light awaits matching sky readback");
		}
#endif
    }

#ifdef VKPT_FSR3
    Com_Printf("  FSR3 3.1.4: context=%s ABI=%u sharpening=%.2f\n",
        fsr3_context_ok ? "ready" : "not ready", FFX_VK_PORTABLE_ABI_VERSION,
        cvar_flt_fsr3_sharpening ? cvar_flt_fsr3_sharpening->value : 0.0f);
    Com_Printf("  FSR3 3.1.5: context=%s SDK=2.3.0, embedded fixed Vulkan profile\n",
        fsr3_315_context_ok ? "ready" : "not ready");
    if (fsr3_context_ok && fsr3_context) {
        FfxVkPortableMemoryUsage usage = { .structSize = sizeof(usage) };
        FfxVkPortableResult result = ffxVkPortableUpscaleContextGetMemoryUsage(
            fsr3_context, &usage);
        if (result == FFX_VK_PORTABLE_OK)
            Com_Printf("  FSR3 3.1.4 memory: %.2f MiB SDK-reported (%.2f MiB aliasable)\n",
                (double)usage.totalUsageInBytes / (1024.0 * 1024.0),
                (double)usage.aliasableUsageInBytes / (1024.0 * 1024.0));
        else
            Com_Printf("  FSR3 3.1.4 memory: unavailable (%d)\n", (int)result);
    }
    if (fsr3_315_context_ok && fsr3_315_context) {
        FfxVkFsr3_3_1_5MemoryUsage usage = {0};
        FfxVkFsr3_3_1_5Result result =
            ffxVkFsr3_3_1_5UpscalerContextGetMemoryUsage(fsr3_315_context, &usage);
        if (result == FFX_VK_FSR3_3_1_5_OK)
            Com_Printf("  FSR3 3.1.5 memory: %.2f MiB SDK-reported (%.2f MiB aliasable)\n",
                (double)usage.totalUsageInBytes / (1024.0 * 1024.0),
                (double)usage.aliasableUsageInBytes / (1024.0 * 1024.0));
        else
            Com_Printf("  FSR3 3.1.5 memory: unavailable (%d)\n", (int)result);
    }
    Com_Printf("  XeSS: context=%s path=%s mode=%s\n",
        (xess_recovered_ok || xess_context_ok) ? "ready" : "not ready",
        xess_create_info.path == FFX_VK_XESS_PATH_DP4A ? "DP4a" : "Generic Compute",
        xess_recovered_ok ? "recovered 2.0.2 Quality INT8/DP4a U-Net (14 passes)" : "spatial prototype fallback");
    Com_Printf("  DLSS / d4r: context=%s arch=%u\n",
        dlss_context_ok ? "ready" : "not ready", (unsigned int)dlss_create_info.gpuArch);
    Com_Printf("  Unified SR: context=%s active=%s\n",
        unified_sr_context_ok ? "ready" : "not ready",
        ffxVkUnifiedSrGetUpscalerName(unified_sr_context.activeUpscaler));
    Com_Printf("  Ray Regeneration: pipeline=%s (cross-bilateral denoiser reconstruction)\n",
        rr_context_ok ? "ready" : "not ready");
    {
        int requested_id = requested_upscaler();
        if (requested_id >= 0 && requested_id < (int)FFX_VK_SCALER_COUNT) {
            FfxVkMasterScalerInfo info = ffxVkGetScalerInfo((FfxVkMasterScalerId)requested_id);
            Com_Printf("  Selected Scaler Descriptor: %s [Vendor: %s, Algorithm: %s, DRS: %s, FG: %s]\n",
                info.name, info.vendor, info.algorithm,
                info.supports_drs ? "Supported" : "Fixed",
                info.supports_framegen ? "Supported" : "No");
        }
    }
    Com_Printf("  FSR3 FI/OF: requested=%s backend=%s context=%s active=%s "
               "rendered=%.1f generated=%.1f\n",
        cvar_flt_frame_generation && cvar_flt_frame_generation->integer ? "on" : "off",
        cvar_flt_frame_generation_backend &&
                cvar_flt_frame_generation_backend->integer == 1
            ? "SDK 3.1.6" : "FSR3 1.1.4",
        (cvar_flt_frame_generation_backend &&
         cvar_flt_frame_generation_backend->integer == 1
            ? fsr3_316_frame_generation_context_ok
            : fsr3_frame_generation_context_ok) ? "ready" : "not ready",
        cvar_flt_frame_generation_active && cvar_flt_frame_generation_active->integer
            ? "yes" : "no",
        cvar_flt_frame_generation_rendered_fps
            ? cvar_flt_frame_generation_rendered_fps->value : 0.0f,
        cvar_flt_frame_generation_generated_fps
            ? cvar_flt_frame_generation_generated_fps->value : 0.0f);
    {
        const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
        const float minimum_fps = cvar_flt_frame_generation_min_rendered_fps
            ? Q_clipf(cvar_flt_frame_generation_min_rendered_fps->value, 0.0f, 240.0f)
            : 0.0f;
        const float input_fps = frame && frame->frame_time_ms > 0.0f
            ? 1000.0f / frame->frame_time_ms : 0.0f;
        Com_Printf("  FSR3 FI/OF gate: logical=%.1f FPS threshold=%.1f "
                   "re-enable=%.1f blocked=%s low=%u recovery=%u\n",
            input_fps, minimum_fps, fsr3_fg_recovery_required_fps,
            fsr3_fg_rate_blocked ? "yes" : "no",
            fsr3_fg_low_rate_frames, fsr3_fg_recovery_frames);
    }
    if (fsr3_316_frame_generation_context_ok && fsr3_316_frame_generation_context) {
        FfxVkFsr3_3_1_6FrameGenerationMemoryUsage usage = {0};
        FfxVkFsr3_3_1_6FrameGenerationResult result =
            ffxVkFsr3_3_1_6FrameGenerationContextGetMemoryUsage(
                fsr3_316_frame_generation_context, &usage);
        if (result == FFX_VK_FSR3_3_1_6_FRAMEGEN_OK)
            Com_Printf("  FSR3 FI/OF memory: %.2f MiB resident effect-owned (%.2f MiB aliasable)\n",
                (double)usage.totalUsageInBytes / (1024.0 * 1024.0),
                (double)usage.aliasableUsageInBytes / (1024.0 * 1024.0));
        else
            Com_Printf("  FSR3 FI/OF memory: unavailable (%d)\n", (int)result);
    }
#else
    Com_Printf("  FSR3: not compiled\n");
#endif

    Com_Printf("  FSR4: backend=%s context=%s provider=%s "
               "model=%s tier=%s passes=%u\n",
        fsr4_backend_ok ? "ready" : "not ready",
        fsr4_context_ok ? "ready" : "not ready",
        ffxFsr4ModelVariantName(fsr4_active_variant),
        fsr4_shader_model[0] ? fsr4_shader_model : "none",
        fsr4_shader_tier[0] ? fsr4_shader_tier : "none",
        (unsigned)fsr4_active_pass_count);
    Com_Printf("  FSR4 permutation: INT8/DOT4, HDR linear, view-Z positive, "
               "motion current-to-previous jitter-free, RCAS=%.2f auto-exposure=%s DRS=%s\n",
        cvar_flt_fsr4_sharpening ? cvar_flt_fsr4_sharpening->value : 0.0f,
        cvar_flt_fsr4_auto_exposure && cvar_flt_fsr4_auto_exposure->integer
            ? "on" : "off",
        fsr4_dynamic_resolution_requested() ? "on" : "off");
    if (fsr4_dynamic_resolution_requested()) {
        VkptDrsDiagnostics drs;
        vkpt_drs_get_diagnostics(&drs);
        Com_Printf("  FSR4 DRS controller: enabled=%s current=%d%% effective=%d%% "
                   "target=%d FPS bounds=%d..%d%%\n",
            drs.enabled ? "on" : "off", drs.current_scale,
            drs.effective_scale, drs.target_fps, drs.min_scale,
            drs.max_scale);
    }
    if (fsr4_backend_ok && fsr4_backend.fpGetEffectGpuMemoryUsage) {
        FfxApiEffectMemoryUsage memory_usage = {0};
        FfxErrorCode memory_result = fsr4_backend.fpGetEffectGpuMemoryUsage(
            &fsr4_backend, 0, &memory_usage);
        if (memory_result == FFX_OK) {
            size_t activation_bytes = ffxFsr4GetVariantScratchSize(
                fsr4_active_variant,
                qvk.extent_unscaled.width, qvk.extent_unscaled.height);
            Com_Printf("  FSR4 memory: %.2f MiB provider-owned, %.2f MiB activation scratch\n",
                (double)memory_usage.totalUsageInBytes / (1024.0 * 1024.0),
                (double)activation_bytes / (1024.0 * 1024.0));
        } else {
            Com_Printf("  FSR4 memory: unavailable (%d)\n", (int)memory_result);
        }
    }
    Com_Printf("  active dispatch: %s\n", resolved ? "eligible" : "fallback");
}

void vkpt_fsr_init_cvars(void)
{
    if (cvar_flt_fsr4_variant)
        return;

    cvar_flt_upscaler     = Cvar_Get("flt_upscaler",     "0",   CVAR_ARCHIVE);
    cvar_flt_fsr_quality  = Cvar_Get("flt_fsr_quality",  "3",   CVAR_ARCHIVE);
    cvar_flt_fsr3_sharpening = Cvar_Get("flt_fsr3_sharpening", "0",
                                        CVAR_ARCHIVE);
    cvar_flt_fsr4_sharpening = Cvar_Get("flt_fsr4_sharpening", "0",
                                        CVAR_ARCHIVE);
    cvar_flt_fsr4_auto_exposure = Cvar_Get("flt_fsr4_auto_exposure", "0",
                                           CVAR_ARCHIVE);
    cvar_flt_fsr4_dynamic_resolution = Cvar_Get(
        "flt_fsr4_dynamic_resolution", "0", CVAR_ARCHIVE);
    cvar_flt_fsr4_variant = Cvar_Get(
        "flt_fsr4_variant", "auto", CVAR_ARCHIVE);
    cvar_flt_dlss_preset = Cvar_Get(
        "flt_dlss_preset", "auto", CVAR_ARCHIVE);
    /* 0 = off, 1 = analytical FSR3 Frame Interpolation.  It remains gated by
     * the explicit presenter prerequisites; selecting it never replaces the
     * normal present path until that presenter has acquired two images. */
    cvar_flt_frame_generation = Cvar_Get("flt_frame_generation", "0",
                                         CVAR_ARCHIVE);
    cvar_flt_frame_generation_multiplier = Cvar_Get("flt_frame_generation_multiplier", "2",
                                                    CVAR_ARCHIVE);
    /* The current public-SDK Vulkan FI/OF bridge is the preferred scheduler;
     * retain the older native implementation as an explicit compatibility
     * choice. Revision 2 promotes archived values written by the temporary
     * black-output quarantine without overwriting a later user choice. */
    cvar_flt_frame_generation_backend = Cvar_Get("flt_frame_generation_backend", "1",
                                                 CVAR_ARCHIVE);
    fsr3_frame_generation_backend_revision = Cvar_Get(
        "flt_frame_generation_backend_revision", "0", CVAR_ARCHIVE);
    if (fsr3_frame_generation_backend_revision->integer < 2) {
        Cvar_SetByVar(cvar_flt_frame_generation_backend, "1", FROM_CODE);
        Cvar_SetByVar(fsr3_frame_generation_backend_revision, "2", FROM_CODE);
    }
    /* Analytical interpolation is most convincing at a sustained high input
     * rate. Thirty is a conservative default safety floor; set zero to
     * explicitly disable the gate, or sixty for AMD's recommended target. */
    cvar_flt_frame_generation_min_rendered_fps = Cvar_Get(
        "flt_frame_generation_min_rendered_fps", "30", CVAR_ARCHIVE);
    cvar_flt_frame_generation_active = Cvar_Get("flt_frame_generation_active", "0",
        CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_frame_generation_reason = Cvar_Get("flt_frame_generation_reason", "startup",
        CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_frame_generation_rendered_fps = Cvar_Get(
        "flt_frame_generation_rendered_fps", "0", CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_frame_generation_generated_fps = Cvar_Get(
        "flt_frame_generation_generated_fps", "0", CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_frame_generation_debug_capture = Cvar_Get(
        "flt_frame_generation_debug_capture", "0", CVAR_NOARCHIVE);
    /* Presentation-only input inspection. A nonzero view temporarily takes
     * ownership of the real-frame final blit, so analytical frame generation
     * is explicitly suspended rather than mixing a generated scene with a
     * debug real frame. */
    cvar_flt_temporal_debug_view = Cvar_Get("flt_temporal_debug_view", "0",
        CVAR_ARCHIVE);
    cvar_flt_upscaler_active = Cvar_Get("flt_upscaler_active", "0",
        CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_upscaler_reason = Cvar_Get("flt_upscaler_reason", "startup",
        CVAR_ROM | CVAR_NOARCHIVE);
    /* The native Vulkan project has runnable analytical FSR3 and source-v07
     * FSR4 paths, but AMD's newer neural providers are signed DX12 binaries.
     * Keep this observable in the UI instead of allowing a v07/analytical
     * selection to be mistaken for official FSR4.1.1, RR, MLFG, or radiance
     * caching. */
    cvar_flt_fsr4_official_provider_reason = Cvar_Get(
        "flt_fsr4_official_provider_reason",
        "unavailable: signed DX12 provider (no native Vulkan)",
        CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_ray_regeneration_provider_reason = Cvar_Get(
        "flt_ray_regeneration_provider_reason",
        "unavailable: signed DX12 provider (RX 9000+)",
        CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_ml_frame_generation_provider_reason = Cvar_Get(
        "flt_ml_frame_generation_provider_reason",
        "unavailable: signed DX12 provider (RX 9000+)",
        CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_radiance_caching_provider_reason = Cvar_Get(
        "flt_radiance_caching_provider_reason",
        "unavailable: signed DX12 provider (RX 9000+)",
        CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_fsr_enable    = Cvar_Get("flt_fsr_enable",    "0",   CVAR_ARCHIVE);
    cvar_flt_fsr_sharpness = Cvar_Get("flt_fsr_sharpness", "0.2", CVAR_ARCHIVE);
    cvar_flt_fsr_easu      = Cvar_Get("flt_fsr_easu",      "1",   CVAR_ARCHIVE);
    cvar_flt_fsr_rcas      = Cvar_Get("flt_fsr_rcas",      "1",   CVAR_ARCHIVE);

    if (cvar_flt_upscaler->integer == VKPT_UPSCALER_Q2RTX &&
        cvar_flt_fsr_enable->integer != 0) {
        Cvar_SetByVar(cvar_flt_upscaler, "2", FROM_CODE);
        Cvar_SetByVar(cvar_flt_fsr_enable, "0", FROM_CODE);
        Com_Printf("Upscaler: migrated flt_fsr_enable to flt_upscaler 2.\n");
    }
}

void vkpt_fsr_request_reset(void)
{
    fsr4_reset_next = true;
#ifdef VKPT_FSR3
    fsr3_reset_next = true;
    fsr3_315_reset_next = true;
    xess_reset_next = true;
    dlss_reset_next = true;
    unified_sr_reset_next = true;
    /* Frame interpolation has independent optical-flow/history state. A
     * camera cut, projection change, provider switch, or temporal input reset
     * must invalidate it even when the upscaler remains usable. */
    fsr3_frame_generation_reset_next = true;
    fsr3_fg_low_rate_frames = 0;
    fsr3_fg_recovery_frames = 0;
    fsr3_fg_rate_blocked = false;
    fsr3_fg_rate_frame_seen = false;
    fsr3_fg_rate_admitted_previous_frame = false;
    fsr3_fg_enable_baseline_fps = 0.0f;
    fsr3_fg_active_input_fps = 0.0f;
    fsr3_fg_recovery_required_fps = 0.0f;
    fsr3_fg_recovery_input_fps = 0.0f;
#endif
}

VkResult vkpt_fsr_initialize(void)
{
    vkpt_fsr_init_cvars();
    size_t scratch_sz = ffxFsr4VkGetScratchMemorySize();

    if (!fsr4_device_is_capable())
        return VK_SUCCESS;

    fsr4_scratch = Z_Malloc(scratch_sz);
    if (fsr4_create_backend_for_tier(display_res_tag(),
                                     fsr4_requested_model()) != VK_SUCCESS) {
        Z_Free(fsr4_scratch);
        fsr4_scratch = NULL;
    }
    /* FSR is optional.  A missing/unsupported model leaves the existing TAA
     * path active instead of failing renderer initialization. */
    return VK_SUCCESS;
}

VkResult vkpt_fsr_destroy(void)
{
#ifdef VKPT_FSR3
    rayregeneration_destroy_context();
    nis_destroy_context();
    sgsr2_destroy_context();
    unified_sr_destroy_context();
    dlss_destroy_context();
    xess_destroy_context();
    if (xess_model_blob) {
        Z_Free(xess_model_blob);
        xess_model_blob = NULL;
    }
    xess_model_blob_size = 0;
    xess_model_blob_attempted = false;
    fsr3_destroy_frame_generation_context();
    fsr3_destroy_context();
    fsr3_315_destroy_context();
#endif
    fsr4_destroy_backend();
    if (fsr4_scratch) {
        Z_Free(fsr4_scratch);
        fsr4_scratch = NULL;
    }
    fsr4_reset_next = true;
    fsr4_last_rw = fsr4_last_rh = 0;
    return VK_SUCCESS;
}

VkResult vkpt_fsr_create_pipelines(void)
{
    /* Recreate if context doesn't exist or display resolution changed.
       Dynamic render resolution changes are handled without recreation
       since maxRenderSize = display resolution.  But if the DISPLAY resolution
       changed (window resize, video mode change), the context must be rebuilt
       because all internal textures are sized to display resolution.
       Q2RTX calls destroy_pipelines + create_pipelines between frames (after
       waiting for device idle), so it's safe to destroy here. */
    bool display_changed = fsr4_context_ok &&
        (fsr4_ctx_dw != qvk.extent_unscaled.width ||
         fsr4_ctx_dh != qvk.extent_unscaled.height);

#ifdef VKPT_FSR3
    if (!fsr3_context_ok ||
        fsr3_ctx_dw != qvk.extent_unscaled.width ||
        fsr3_ctx_dh != qvk.extent_unscaled.height) {
        (void)fsr3_create_context();
    }
    if (!fsr3_315_context_ok ||
        fsr3_315_ctx_dw != qvk.extent_unscaled.width ||
        fsr3_315_ctx_dh != qvk.extent_unscaled.height) {
        (void)fsr3_315_create_context();
    }
    if (!xess_context_ok ||
        xess_ctx_dw != qvk.extent_unscaled.width ||
        xess_ctx_dh != qvk.extent_unscaled.height ||
        xess_ctx_quality != requested_fsr_quality()) {
        (void)xess_create_context();
    }
    if (!dlss_context_ok ||
        dlss_ctx_dw != qvk.extent_unscaled.width ||
        dlss_ctx_dh != qvk.extent_unscaled.height) {
        (void)dlss_create_context();
    }
    if (!unified_sr_context_ok ||
        unified_sr_ctx_dw != qvk.extent_unscaled.width ||
        unified_sr_ctx_dh != qvk.extent_unscaled.height) {
        (void)unified_sr_create_context();
    }
    if (!sgsr2_context_ok ||
        sgsr2_ctx_dw != qvk.extent_unscaled.width ||
        sgsr2_ctx_dh != qvk.extent_unscaled.height) {
        (void)sgsr2_create_context();
    }
    if (!nis_context_ok ||
        nis_ctx_dw != qvk.extent_unscaled.width ||
        nis_ctx_dh != qvk.extent_unscaled.height) {
        (void)nis_create_context();
    }
    if (!rr_context_ok) {
        (void)rayregeneration_create_context();
    }
    if (cvar_flt_frame_generation && cvar_flt_frame_generation->integer != 0 &&
        (!fsr3_frame_generation_context_ok ||
         fsr3_frame_generation_dw != qvk.extent_unscaled.width ||
         fsr3_frame_generation_dh != qvk.extent_unscaled.height)) {
        (void)fsr3_create_frame_generation_context();
    }
#endif

    if (fsr4_scratch) {
        if (!fsr4_context_ok || display_changed ||
            strcmp(fsr4_shader_tier, display_res_tag()) != 0 ||
            strcmp(fsr4_shader_model, fsr4_requested_model()) != 0 ||
            fsr4_backend_variant != fsr4_requested_variant(fsr4_requested_model())) {
            VkResult result = fsr4_recreate_context();
            if (result != VK_SUCCESS)
                Com_WPrintf("FSR4: pipeline/context creation unavailable (%d); using fallback.\n",
                            result);
        }
    }
    publish_scaler_availability();
    return VK_SUCCESS;
}

VkResult vkpt_fsr_destroy_pipelines(void)
{
    /* Shader reload and swapchain recreation happen after a device-idle wait.
     * Tear down the complete tier-specific backend so coherent pre/model/post
     * pipelines and persistent resource extents are rebuilt together. */
#ifdef VKPT_FSR3
    rayregeneration_destroy_context();
    nis_destroy_context();
    sgsr2_destroy_context();
    unified_sr_destroy_context();
    dlss_destroy_context();
    xess_destroy_context();
    fsr3_destroy_frame_generation_context();
    fsr3_destroy_context();
    fsr3_315_destroy_context();
#endif
    fsr4_destroy_backend();
    return VK_SUCCESS;
}

bool vkpt_fsr_is_requested(void)
{
    return requested_upscaler() != VKPT_UPSCALER_Q2RTX;
}

bool vkpt_fsr_is_enabled(void)
{
    int active;
    const char *reason;
    bool enabled = resolve_upscaler(&active, &reason);

    publish_scaler_availability();
    publish_upscaler_status(active, reason);
    return enabled;
}

bool
vkpt_fsr_debug_select(VkImageView *image_view, VkExtent2D *extent,
    VkptTemporalDebugView *view, char *reason, size_t reason_size)
{
    FfxApiResource resource;
    FfxFsr4DebugResource resource_id;

    if (reason && reason_size)
        reason[0] = '\0';
    if (!image_view || !extent || !view || !cvar_flt_temporal_debug_view)
        return false;
    *view = (VkptTemporalDebugView)cvar_flt_temporal_debug_view->integer;
    if (*view == VKPT_TEMPORAL_DEBUG_FRAMEGEN_OUTPUT) {
#ifdef VKPT_FSR3
        /* A debug view deliberately suspends new FI dispatches.  Keep the
         * most recently generated image inspectable while that cvar is set,
         * rather than using vkpt_fsr_frame_generation_is_ready(), which is
         * necessarily false in that mode. */
        if ((!fsr3_frame_generation_context_ok || !fsr3_frame_generation_context) &&
            (!fsr3_316_frame_generation_context_ok ||
                !fsr3_316_frame_generation_context)) {
            if (reason && reason_size)
                Q_snprintf(reason, reason_size,
                    "analytical frame-generation output is unavailable");
            return false;
        }
        *image_view = qvk.images_views[VKPT_IMG_FSR_FRAMEGEN_OUTPUT];
        *extent = qvk.extent_unscaled;
        return *image_view && extent->width && extent->height;
#else
        if (reason && reason_size)
            Q_snprintf(reason, reason_size,
                "analytical frame generation is not compiled");
        return false;
#endif
    }
    if (*view == VKPT_TEMPORAL_DEBUG_FSR_RECONSTRUCTED) {
        if (!vkpt_fsr_is_enabled()) {
            if (reason && reason_size)
                Q_snprintf(reason, reason_size,
                    "no active temporal upscaler output");
            return false;
        }
        *image_view = qvk.images_views[VKPT_IMG_FSR_EASU_OUTPUT];
        *extent = qvk.extent_taa_images;
        return *image_view && extent->width && extent->height;
    }
    if (!fsr4_is_enabled()) {
        if (reason && reason_size)
            Q_snprintf(reason, reason_size,
                "FSR4 v07 private temporal resources are unavailable");
        return false;
    }
    switch (*view) {
    case VKPT_TEMPORAL_DEBUG_FSR4_HISTORY:
        resource_id = FFX_FSR4_DEBUG_RESOURCE_HISTORY;
        break;
    case VKPT_TEMPORAL_DEBUG_FSR4_REPROJECTED:
        resource_id = FFX_FSR4_DEBUG_RESOURCE_REPROJECTED;
        break;
    default:
        return false;
    }
    memset(&resource, 0, sizeof(resource));
    if (!ffxFsr4GetDebugResource(&fsr4_context, resource_id, &resource) ||
        !resource.resource || !resource.description.width ||
        !resource.description.height) {
        if (reason && reason_size)
            Q_snprintf(reason, reason_size,
                "FSR4 v07 private temporal resource is unavailable");
        return false;
    }
    *image_view = (VkImageView)resource.resource;
    extent->width = resource.description.width;
    extent->height = resource.description.height;
    return true;
}

/* FSR4 handles its own upscaling – no separate pre-upscale step needed */
bool vkpt_fsr_needs_upscale(void)
{
    return false;
}

uint32_t vkpt_fsr_jitter_phase_count(void)
{
    int32_t phase_count = 0;
    ffxQueryDescUpscaleGetJitterPhaseCount query;

    if (!vkpt_fsr_is_enabled())
        return 0;
#ifdef VKPT_FSR3
    if (requested_upscaler() == VKPT_UPSCALER_NIS ||
        (requested_upscaler() == VKPT_UPSCALER_UNIFIED && unified_sr_context_ok &&
         unified_sr_context.activeUpscaler == FFX_VK_UPSCALER_NIS))
        return 0;
    if (!fsr4_is_enabled()) {
        float ratio = (float)qvk.extent_unscaled.width /
                      (float)max(1u, qvk.extent_render.width);
        return (uint32_t)max(1, (int)(8.0f * ratio * ratio));
    }
#endif
    memset(&query, 0, sizeof(query));
    query.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_JITTER_PHASE_COUNT;
    query.displayWidth = qvk.extent_unscaled.width;
    query.renderWidth = qvk.extent_render.width;
    query.pOutPhaseCount = &phase_count;
    if (ffxFsr4V07Query(&fsr4_context, &query.header) != FFX_API_RETURN_OK ||
        phase_count <= 0)
        return 0;
    return (uint32_t)phase_count;
}

/* No-op: FSR4 drives its own constants via the FfxInterface */
void vkpt_fsr_update_ubo(QVKUniformBuffer_t *ubo)
{
    (void)ubo;
}

#ifdef VKPT_FSR3
static FfxVkPortableImage fsr3_temporal_image(
    const VkptTemporalImage *image, FfxVkPortableResourceState state)
{
    FfxVkPortableImage result;

    memset(&result, 0, sizeof(result));
    result.structSize = sizeof(result);
    result.image = image->image;
    result.format = image->format;
    result.extent.width = image->allocation_extent.width;
    result.extent.height = image->allocation_extent.height;
    result.mipCount = 1;
    result.arrayLayers = 1;
    result.usage = image->usage;
    result.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    result.state = state;
    result.view = image->view;
    return result;
}

/* A future RR provider writes its denoised dominant-light visibility into a
 * distinct R8 image. It cannot alias Q2RTX's R16 primary-ray blocker distance
 * input, and it must not borrow the reactive/composition masks. */
static FfxVkPortableImage fsr3_rayregeneration_output_image(
    unsigned int image_index, VkFormat format)
{
    FfxVkPortableImage result;

    memset(&result, 0, sizeof(result));
    result.structSize = sizeof(result);
    result.image = qvk.images[image_index];
    result.format = format;
    result.extent.width = qvk.extent_screen_images.width;
    result.extent.height = qvk.extent_screen_images.height;
    result.mipCount = 1;
    result.arrayLayers = 1;
    result.usage = VK_IMAGE_USAGE_STORAGE_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    result.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    result.state = FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS;
    result.view = qvk.images_views[image_index];
    return result;
}

/* Convert the Q2RTX temporal ABI to the standalone provider-neutral RR ABI.
 * This intentionally only validates metadata: no neural provider is selected,
 * and a future provider remains responsible for recording the read barriers
 * that make these GENERAL-layout producer images COMPUTE_READ. */
static FfxVkPortableResult
fsr3_validate_rayregeneration_bindings(const VkptTemporalFrame *frame,
    uint64_t *issues)
{
    const uint32_t required_inputs =
        VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
		VKPT_TEMPORAL_INPUT_RR_MOTION_VECTORS |
        VKPT_TEMPORAL_INPUT_VIEW_Z |
        VKPT_TEMPORAL_INPUT_DENOISER_NORMAL_ROUGHNESS_MATERIAL |
        VKPT_TEMPORAL_INPUT_DENOISER_DIFFUSE_ALBEDO |
        VKPT_TEMPORAL_INPUT_DENOISER_SPECULAR_ALBEDO |
        VKPT_TEMPORAL_INPUT_RR_DIRECT_DIFFUSE |
        VKPT_TEMPORAL_INPUT_RR_DIRECT_SPECULAR |
        VKPT_TEMPORAL_INPUT_RR_INDIRECT_DIFFUSE |
        VKPT_TEMPORAL_INPUT_RR_INDIRECT_SPECULAR;
    FfxVkRayRegenerationInputs inputs;
    FfxVkRayRegenerationOutputs outputs;
    FfxVkPortableResult result;

    if (!issues)
        return FFX_VK_PORTABLE_ERROR_INVALID_POINTER;
    *issues = 0;
    if (!frame || frame->stage < VKPT_TEMPORAL_STAGE_INPUTS_READY ||
        frame->stage > VKPT_TEMPORAL_STAGE_PRESENTED ||
        (frame->inputs.available_inputs & required_inputs) != required_inputs) {
        *issues = FFX_VK_RR_VALIDATION_REQUIRED_SIGNAL;
        return FFX_VK_PORTABLE_ERROR_INVALID_ARGUMENT;
    }

    memset(&inputs, 0, sizeof(inputs));
    inputs.structSize = sizeof(inputs);
    inputs.contractVersion = FFX_VK_RAYREGENERATION_CONTRACT_VERSION;
    inputs.signalFlags = FFX_VK_RR_SIGNAL_DIRECT_DIFFUSE |
        FFX_VK_RR_SIGNAL_DIRECT_SPECULAR |
        FFX_VK_RR_SIGNAL_INDIRECT_DIFFUSE |
        FFX_VK_RR_SIGNAL_INDIRECT_SPECULAR;
    inputs.renderSize.width = frame->render_size.width;
    inputs.renderSize.height = frame->render_size.height;
    inputs.linearDepth = fsr3_temporal_image(&frame->inputs.view_z,
        FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
    inputs.motionVectors = fsr3_temporal_image(&frame->inputs.rr_motion_vectors,
        FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
    inputs.normalsRoughnessMaterial = fsr3_temporal_image(
        &frame->inputs.denoiser_normal_roughness_material,
        FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
    inputs.diffuseAlbedo = fsr3_temporal_image(
        &frame->inputs.denoiser_diffuse_albedo,
        FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
    inputs.specularAlbedo = fsr3_temporal_image(
        &frame->inputs.denoiser_specular_albedo,
        FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
    inputs.motionVectorScale.x = 1.0f;
    inputs.motionVectorScale.y = 1.0f;
    inputs.motionVectorScale.z = 1.0f;
    inputs.jitterOffset.x = frame->camera.jitter_render_pixels[0];
    inputs.jitterOffset.y = frame->camera.jitter_render_pixels[1];
    /* Q2RTX publishes current-minus-previous camera motion. RR's provider
     * ABI instead explicitly requires previous-minus-current. */
    inputs.cameraPositionDelta.x = -frame->camera.position_delta[0];
    inputs.cameraPositionDelta.y = -frame->camera.position_delta[1];
    inputs.cameraPositionDelta.z = -frame->camera.position_delta[2];
    memcpy(inputs.view, frame->camera.view, sizeof(inputs.view));
    memcpy(inputs.projection, frame->camera.projection_matrix,
        sizeof(inputs.projection));
    inputs.linearDepthMin = 0.0f;
    inputs.linearDepthMax = frame->inputs.view_z_description.sky_value;
    inputs.directDiffuse = fsr3_temporal_image(&frame->inputs.rr_direct_diffuse,
        FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
    inputs.directSpecular = fsr3_temporal_image(&frame->inputs.rr_direct_specular,
        FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
    inputs.indirectDiffuse = fsr3_temporal_image(
        &frame->inputs.rr_indirect_diffuse,
        FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
    inputs.indirectSpecular = fsr3_temporal_image(
        &frame->inputs.rr_indirect_specular,
        FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
    inputs.directAlphaSemantic = FFX_VK_RR_ALPHA_NONNEGATIVE_UNDEFINED;
    inputs.indirectAlphaSemantic = FFX_VK_RR_ALPHA_FIRST_LOBE_HIT_DISTANCE;
    inputs.noHitDistance = frame->inputs.radiance_description.no_hit_distance;

    if (frame->inputs.available_inputs &
        VKPT_TEMPORAL_INPUT_RR_DOMINANT_LIGHT_VISIBILITY) {
        const VkptTemporalDominantLightDescription *dominant =
            &frame->inputs.dominant_light_description;
        inputs.signalFlags |= FFX_VK_RR_SIGNAL_DOMINANT_LIGHT_VISIBILITY;
        inputs.dominantLightVisibility = fsr3_temporal_image(
            &frame->inputs.rr_dominant_light_visibility,
            FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ);
        /* Q2RTX's direct shadow ray points from the surface to the sun. AMD
         * RR's provider ABI deliberately uses the opposite, light-to-target
         * direction, so perform the explicit convention conversion here. */
        inputs.dominantLightDirection.x =
            -dominant->surface_to_light_direction[0];
        inputs.dominantLightDirection.y =
            -dominant->surface_to_light_direction[1];
        inputs.dominantLightDirection.z =
            -dominant->surface_to_light_direction[2];
        inputs.dominantLightEmission.x = dominant->emission[0];
        inputs.dominantLightEmission.y = dominant->emission[1];
        inputs.dominantLightEmission.z = dominant->emission[2];
        inputs.dominantLightAngularRadius = dominant->angular_radius_radians;
    }
    result = ffxVkRayRegenerationValidateInputs(&inputs, issues);
    if (result != FFX_VK_PORTABLE_OK)
        return result;

    /* The current Q2RTX radiance partitions are storage images. A future
     * provider may therefore legally denoise them in place, provided it owns
     * the compute-read/write transition during its dispatch. Validate that
     * full input/output hand-off now, rather than validating only inputs and
     * discovering an output-ownership mismatch when such a provider exists.
     * This records no neural work and does not select an AMD RR provider. */
    memset(&outputs, 0, sizeof(outputs));
    outputs.structSize = sizeof(outputs);
    outputs.contractVersion = FFX_VK_RAYREGENERATION_CONTRACT_VERSION;
    outputs.directDiffuse = inputs.directDiffuse;
    outputs.directSpecular = inputs.directSpecular;
    outputs.indirectDiffuse = inputs.indirectDiffuse;
    outputs.indirectSpecular = inputs.indirectSpecular;
    if (inputs.signalFlags & FFX_VK_RR_SIGNAL_AMBIENT_OCCLUSION)
        outputs.ambientOcclusion = inputs.ambientOcclusion;
    if (inputs.signalFlags & FFX_VK_RR_SIGNAL_SPECULAR_OCCLUSION)
        outputs.specularOcclusion = inputs.specularOcclusion;
    if (inputs.signalFlags & FFX_VK_RR_SIGNAL_DOMINANT_LIGHT_VISIBILITY)
        outputs.dominantLightVisibility = fsr3_rayregeneration_output_image(
            VKPT_IMG_TEMPORAL_RR_DOMINANT_LIGHT_DENOISED, VK_FORMAT_R8_UNORM);
    return ffxVkRayRegenerationValidateOutputs(&inputs, &outputs, issues);
}

static FfxVkPortableImage fsr3_output_image(void)
{
    FfxVkPortableImage result;

    memset(&result, 0, sizeof(result));
    result.structSize = sizeof(result);
    result.image = qvk.images[VKPT_IMG_FSR_EASU_OUTPUT];
    result.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    result.extent.width = qvk.extent_screen_images.width;
    result.extent.height = qvk.extent_screen_images.height;
    result.mipCount = 1;
    result.arrayLayers = 1;
    result.usage = VK_IMAGE_USAGE_STORAGE_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    result.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    result.state = FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS;
    result.view = qvk.images_views[VKPT_IMG_FSR_EASU_OUTPUT];
    return result;
}

static FfxVkPortableImage fsr3_screen_image(
    unsigned int image_index, VkExtent2D extent,
    FfxVkPortableResourceState state)
{
    FfxVkPortableImage result;

    memset(&result, 0, sizeof(result));
    result.structSize = sizeof(result);
    result.image = qvk.images[image_index];
    result.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    result.extent.width = extent.width;
    result.extent.height = extent.height;
    result.mipCount = 1;
    result.arrayLayers = 1;
    result.usage = VK_IMAGE_USAGE_STORAGE_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    result.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    result.state = state;
    return result;
}

bool vkpt_fsr_frame_generation_is_ready(void)
{
	const int upscaler = requested_upscaler();

	if (!cvar_flt_frame_generation || cvar_flt_frame_generation->integer == 0)
		return false;
	/* A debug view replaces the final scene blit with a temporal input. Do not
	 * generate a second presentation from a different scene representation. */
	if (cvar_flt_temporal_debug_view &&
		cvar_flt_temporal_debug_view->integer != VKPT_TEMPORAL_DEBUG_OFF)
		return false;
    /* Optical flow and frame interpolation consume the provider-neutral
     * temporal contract and presentation-domain scene color, not private
     * upscaler history. The public 3.1.5 and source-v07 FSR4 providers both
     * copy their reconstructed display image into TAA_OUTPUT and therefore
     * have the same analytical-FG input contract as the proven 1.1.4 path. */
    if (!((upscaler == VKPT_UPSCALER_FSR3 && fsr3_is_enabled()) ||
          (upscaler == VKPT_UPSCALER_FSR3_315 && fsr3_315_is_enabled()) ||
          (upscaler == VKPT_UPSCALER_FSR4 && fsr4_is_enabled()) ||
          (upscaler == VKPT_UPSCALER_XESS && xess_is_enabled()) ||
          (upscaler == VKPT_UPSCALER_DLSS && dlss_is_enabled()) ||
          (upscaler == VKPT_UPSCALER_UNIFIED && unified_sr_is_enabled()) ||
          (upscaler == VKPT_UPSCALER_SGSR2 && sgsr2_is_enabled()) ||
          (upscaler == VKPT_UPSCALER_NIS && nis_is_enabled())))
        return false;
    const bool sdk_316 = cvar_flt_frame_generation_backend &&
        cvar_flt_frame_generation_backend->integer == 1;
    const bool provider_ready = sdk_316
        ? fsr3_316_frame_generation_context_ok && fsr3_316_frame_generation_context
        : fsr3_frame_generation_context_ok && fsr3_frame_generation_context;
    return provider_ready &&
           fsr3_frame_generation_dw == qvk.extent_unscaled.width &&
           fsr3_frame_generation_dh == qvk.extent_unscaled.height &&
           qvk.extent_taa_output.width == qvk.extent_unscaled.width &&
           qvk.extent_taa_output.height == qvk.extent_unscaled.height;
}

static void fsr3_frame_generation_publish_logical_rate(float input_fps,
    bool active)
{
    char rendered_text[32];
    char generated_text[32];

    /* These status cvars describe the cadence of logical rendered frames, not
     * CPU submission of a generated/real WSI pair. vkQueuePresentKHR may only
     * enqueue both images, so timing it can report an impossible rate. */
    Q_snprintf(rendered_text, sizeof(rendered_text), "%.1f", input_fps);
    Q_snprintf(generated_text, sizeof(generated_text), "%.1f",
        active ? input_fps * 2.0f : 0.0f);
    if (cvar_flt_frame_generation_rendered_fps)
        Cvar_SetByVar(cvar_flt_frame_generation_rendered_fps, rendered_text,
            FROM_CODE);
    if (cvar_flt_frame_generation_generated_fps)
        Cvar_SetByVar(cvar_flt_frame_generation_generated_fps, generated_text,
            FROM_CODE);
}

static bool fsr3_frame_generation_rate_is_eligible(void)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    const float minimum_fps = cvar_flt_frame_generation_min_rendered_fps
        ? Q_clipf(cvar_flt_frame_generation_min_rendered_fps->value, 0.0f, 240.0f)
        : 0.0f;
    float input_fps;
    bool was_active;

    if (minimum_fps <= 0.0f) {
        /* Disabling the safety gate must not disable cadence telemetry.
         * Count completed logical frames once, just as the gated path does. */
        if (frame && frame->frame_time_ms > 0.0f && frame->frame_time_ms <= 1000.0f &&
            (!fsr3_fg_rate_frame_seen || fsr3_fg_last_rate_frame_id != frame->frame_id)) {
            fsr3_fg_last_rate_frame_id = frame->frame_id;
            fsr3_fg_rate_frame_seen = true;
            fsr3_frame_generation_publish_logical_rate(1000.0f / frame->frame_time_ms,
                fsr3_fg_rate_admitted_previous_frame);
        }
        fsr3_fg_low_rate_frames = 0;
        fsr3_fg_recovery_frames = 0;
        fsr3_fg_rate_blocked = false;
        fsr3_fg_enable_baseline_fps = 0.0f;
        fsr3_fg_active_input_fps = 0.0f;
        fsr3_fg_recovery_required_fps = 0.0f;
        fsr3_fg_recovery_input_fps = 0.0f;
        return true;
    }
    /* There is no completed frame-rate sample on first use. Let the normal
     * temporal reset warm up, then evaluate completed logical frames. */
    if (!frame || frame->frame_time_ms <= 0.0f || frame->frame_time_ms > 1000.0f)
        return !fsr3_fg_rate_blocked;

    /* Generated/real presentation may re-enter this eligibility test. Count
     * only the first check for a temporal frame so the documented four-low /
     * eight-recovery hysteresis is not shortened by WSI work. */
    if (fsr3_fg_rate_frame_seen && fsr3_fg_last_rate_frame_id == frame->frame_id)
        return !fsr3_fg_rate_blocked;
    fsr3_fg_last_rate_frame_id = frame->frame_id;
    fsr3_fg_rate_frame_seen = true;

    input_fps = 1000.0f / frame->frame_time_ms;
    /* The public status becomes active only after the generated/real pair has
     * reached WSI, whereas this gate is evaluated while preparing the next
     * logical frame. Its own admission state is therefore the stable way to
     * distinguish a no-FI baseline from the first FI-costed sample. */
    was_active = fsr3_fg_rate_admitted_previous_frame;
    fsr3_frame_generation_publish_logical_rate(input_fps, was_active);
    if (!fsr3_fg_rate_blocked) {
        if (was_active) {
            fsr3_fg_active_input_fps = fsr3_fg_active_input_fps > 0.0f
                ? fsr3_fg_active_input_fps * 0.75f + input_fps * 0.25f
                : input_fps;
        } else {
            /* This is the last known no-FI rate immediately before a new
             * activation attempt. It calibrates the cost model below. */
            fsr3_fg_enable_baseline_fps = input_fps;
            fsr3_fg_active_input_fps = 0.0f;
        }
        if (input_fps < minimum_fps) {
            fsr3_fg_recovery_frames = 0;
            if (++fsr3_fg_low_rate_frames >= 4u) {
                fsr3_fg_rate_blocked = true;
                fsr3_fg_recovery_input_fps = 0.0f;
                /* A visible generated/real toggle is worse than a temporary
                 * conservative fallback.  Keep the measured FI-cost estimate
                 * below, but never retry a nonzero safety floor until the
                 * no-FI rate has substantial headroom.  This prevents the
                 * estimate itself from converging through repeated strobing
                 * probes on a borderline scene. */
                fsr3_fg_recovery_required_fps = Q_clipf(minimum_fps * 4.0f,
                    minimum_fps + 2.0f, 240.0f);
                if (fsr3_fg_enable_baseline_fps > 0.0f &&
                    fsr3_fg_active_input_fps > 0.0f) {
                    const float active_fraction = fsr3_fg_active_input_fps /
                        fsr3_fg_enable_baseline_fps;
                    if (active_fraction > 0.1f && active_fraction < 1.0f) {
                        const float measured_recovery_fps = Q_clipf(
                            minimum_fps / active_fraction + 2.0f,
                            minimum_fps + 2.0f, 240.0f);
                        if (measured_recovery_fps > fsr3_fg_recovery_required_fps)
                            fsr3_fg_recovery_required_fps = measured_recovery_fps;
                    }
                }
            }
        } else {
            fsr3_fg_low_rate_frames = 0;
        }
    } else {
        fsr3_fg_recovery_input_fps = fsr3_fg_recovery_input_fps > 0.0f
            ? fsr3_fg_recovery_input_fps * 0.75f + input_fps * 0.25f
            : input_fps;
        if (input_fps >= fsr3_fg_recovery_required_fps) {
            fsr3_fg_low_rate_frames = 0;
            if (++fsr3_fg_recovery_frames >= 8u) {
                fsr3_fg_recovery_frames = 0;
                fsr3_fg_rate_blocked = false;
                fsr3_fg_enable_baseline_fps = fsr3_fg_recovery_input_fps;
                fsr3_fg_active_input_fps = 0.0f;
                fsr3_fg_recovery_required_fps = 0.0f;
            }
        } else {
            fsr3_fg_recovery_frames = 0;
        }
    }
    return !fsr3_fg_rate_blocked;
}

void vkpt_fsr_frame_generation_publish_status(bool active, const char *reason)
{
    static int last_active = -1;
    static char last_reason[128];
    char active_text[8];

    /* A present/acquire/temporal fallback creates a discontinuity in the
     * generated cadence. Do not reuse optical-flow or interpolation history
     * when the two-image presenter becomes available again. Logical-rate
     * diagnostics deliberately remain intact: they explain a rate-gate
     * fallback and are not a completed-WSI timing estimate. */
    if (!active) {
        fsr3_frame_generation_reset_next = true;
        /* Keep the last logical input rate to explain a gated fallback, but
         * never advertise generated cadence while no generated frame is
         * active. This must run before the unchanged-status early return. */
        if (cvar_flt_frame_generation_generated_fps)
            Cvar_SetByVar(cvar_flt_frame_generation_generated_fps, "0", FROM_CODE);
        if ((!cvar_flt_frame_generation || !cvar_flt_frame_generation->integer) &&
            cvar_flt_frame_generation_rendered_fps)
            Cvar_SetByVar(cvar_flt_frame_generation_rendered_fps, "0", FROM_CODE);
    }

    if (!cvar_flt_frame_generation_active || !cvar_flt_frame_generation_reason)
        return;
    if (active == (last_active != 0) && reason && !strcmp(reason, last_reason))
        return;
    Q_snprintf(active_text, sizeof(active_text), "%d", active ? 1 : 0);
    Cvar_SetByVar(cvar_flt_frame_generation_active, active_text, FROM_CODE);
    Cvar_SetByVar(cvar_flt_frame_generation_reason,
        reason ? reason : "unspecified", FROM_CODE);
    Com_Printf("Frame generation: %s\n", reason ? reason : "unspecified");
    last_active = active ? 1 : 0;
    Q_strlcpy(last_reason, reason ? reason : "unspecified", sizeof(last_reason));
}

bool vkpt_fsr_frame_generation_prepare_present(void)
{
	if (!cvar_flt_frame_generation || cvar_flt_frame_generation->integer == 0)
		return false;
	if (cvar_flt_temporal_debug_view &&
		cvar_flt_temporal_debug_view->integer != VKPT_TEMPORAL_DEBUG_OFF)
		return false;
    if (!fsr3_frame_generation_rate_is_eligible()) {
        char reason[128];
        fsr3_fg_rate_admitted_previous_frame = false;
        Q_snprintf(reason, sizeof(reason),
            "fallback: rendered input below %.0f FPS threshold",
            cvar_flt_frame_generation_min_rendered_fps->value);
        vkpt_fsr_frame_generation_publish_status(false, reason);
        return false;
    }
    /* Context creation is CPU-only. This call is made after Q2RTX waited for
     * the frame-slot fence and before it acquires either presentation image.
     * We intentionally keep a disabled context alive until normal pipeline
     * teardown, rather than destroying resources still referenced by another
     * in-flight frame. */
    const bool sdk_316 = cvar_flt_frame_generation_backend &&
        cvar_flt_frame_generation_backend->integer == 1;
    const bool selected_context_ok = sdk_316
        ? fsr3_316_frame_generation_context_ok && fsr3_316_frame_generation_context
        : fsr3_frame_generation_context_ok && fsr3_frame_generation_context;
    if (!selected_context_ok &&
        fsr3_create_frame_generation_context() != VK_SUCCESS) {
        fsr3_fg_rate_admitted_previous_frame = false;
        return false;
    }
    fsr3_fg_rate_admitted_previous_frame = vkpt_fsr_frame_generation_is_ready();
    return fsr3_fg_rate_admitted_previous_frame;
}

bool vkpt_fsr_frame_generation_reset_pending(void)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();

    /* The reset job is intentionally recorded so the next history-valid
     * frame can interpolate, but its paired WSI presentation must start from
     * a drained queue. A missing temporal frame is conservative: this is
     * called before the render work that will populate it. */
    return fsr3_frame_generation_reset_next || !frame || !frame->history_valid;
}

static FfxVkFsr3_3_1_6FrameGenerationImage fsr3_316_image(
    unsigned int image_index, VkExtent2D extent, VkImageLayout layout)
{
    FfxVkFsr3_3_1_6FrameGenerationImage result;

    memset(&result, 0, sizeof(result));
    result.image = qvk.images[image_index];
    result.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    result.width = extent.width;
    result.height = extent.height;
    result.layout = layout;
    result.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    return result;
}

static FfxVkFsr3_3_1_6FrameGenerationImage fsr3_316_temporal_image(
    const VkptTemporalImage *image)
{
    FfxVkFsr3_3_1_6FrameGenerationImage result;

    memset(&result, 0, sizeof(result));
    result.image = image->image;
    result.format = image->format;
    result.width = image->allocation_extent.width;
    result.height = image->allocation_extent.height;
    result.layout = VK_IMAGE_LAYOUT_GENERAL;
    result.usage = image->usage;
    return result;
}

static VkResult fsr3_316_frame_generation_record_after_inputs(
    VkCommandBuffer cmd_buf, const VkptTemporalFrame *frame)
{
    FfxVkFsr3_3_1_6FrameGenerationPrepareInfo prepare;
    FfxVkFsr3_3_1_6FrameGenerationDispatchInfo dispatch;
    FfxVkFsr3_3_1_6FrameGenerationResult result;

    if (!fsr3_316_frame_generation_context)
        return VK_NOT_READY;
    /* If either SDK call rejects after recording partial work, the normal
     * fallback still submits this post command buffer. Retire its imported
     * views at this frame slot's fence rather than leaking/stalling the next
     * logical frame. */
    fsr3_316_frame_generation_frame_ids[qvk.current_frame_index] = frame->frame_id;
    memset(&prepare, 0, sizeof(prepare));
    prepare.commandBuffer = cmd_buf;
    prepare.color = fsr3_316_image(VKPT_IMG_TAA_OUTPUT, qvk.extent_taa_output,
        VK_IMAGE_LAYOUT_GENERAL);
    prepare.depth = fsr3_316_temporal_image(&frame->inputs.device_depth);
    prepare.motionVectors = fsr3_316_temporal_image(&frame->inputs.motion_vectors);
    prepare.renderWidth = frame->render_size.width;
    prepare.renderHeight = frame->render_size.height;
    prepare.jitterOffsetX = -frame->camera.jitter_render_pixels[0];
    prepare.jitterOffsetY = -frame->camera.jitter_render_pixels[1];
    prepare.motionVectorScaleX = frame->inputs.motion_description.to_render_pixels[0];
    prepare.motionVectorScaleY = frame->inputs.motion_description.to_render_pixels[1];
    prepare.frameTimeMilliseconds = frame->frame_time_ms > 0.0f
        ? frame->frame_time_ms : 16.667f;
    prepare.minLuminance = 0.0f;
    prepare.maxLuminance = qvk.surf_is_hdr ? 1000.0f : 1.0f;
    prepare.transferFunction = qvk.surf_is_hdr
        ? FFX_VK_FSR3_3_1_6_FRAMEGEN_TRANSFER_SCRGB
        : FFX_VK_FSR3_3_1_6_FRAMEGEN_TRANSFER_SRGB;
    prepare.cameraNear = frame->camera.near_plane;
    prepare.cameraFar = frame->camera.far_plane;
    prepare.viewSpaceToMeters = frame->camera.view_space_to_meters;
    prepare.cameraVerticalFovRadians = frame->camera.vertical_fov_radians;
    memcpy(prepare.cameraPosition, frame->camera.position, sizeof(prepare.cameraPosition));
    memcpy(prepare.cameraUp, frame->camera.up, sizeof(prepare.cameraUp));
    memcpy(prepare.cameraRight, frame->camera.right, sizeof(prepare.cameraRight));
    memcpy(prepare.cameraForward, frame->camera.forward, sizeof(prepare.cameraForward));
    prepare.frameId = frame->frame_id;
    prepare.reset = (fsr3_frame_generation_reset_next || !frame->history_valid)
        ? VK_TRUE : VK_FALSE;
    result = ffxVkFsr3_3_1_6FrameGenerationContextRecordPrepare(
        fsr3_316_frame_generation_context, &prepare);
    if (result != FFX_VK_FSR3_3_1_6_FRAMEGEN_OK) {
        fsr3_frame_generation_reset_next = true;
        Com_WPrintf("FSR3 FG 3.1.6: prepare failed (%d)\n", (int)result);
        return VK_ERROR_UNKNOWN;
    }
    memset(&dispatch, 0, sizeof(dispatch));
    dispatch.commandBuffer = cmd_buf;
    dispatch.color = prepare.color;
    dispatch.output = fsr3_316_image(VKPT_IMG_FSR_FRAMEGEN_OUTPUT,
        qvk.extent_unscaled, VK_IMAGE_LAYOUT_GENERAL);
    /* Q2RTX's only full-screen displacement (underwater water warp) is
     * intentionally applied by final_blit after FI to both the generated and
     * real presentations.  Do not synthesize an input here: the SDK field
     * means UV_after - UV_before for an actual pre-FI distortion pass.  Leave
     * it null until the renderer owns such a surface. */
    dispatch.displayWidth = frame->display_size.width;
    dispatch.displayHeight = frame->display_size.height;
    dispatch.interpolationWidth = frame->display_size.width;
    dispatch.interpolationHeight = frame->display_size.height;
    dispatch.frameTimeMilliseconds = prepare.frameTimeMilliseconds;
    dispatch.cameraNear = prepare.cameraNear;
    dispatch.cameraFar = prepare.cameraFar;
    dispatch.viewSpaceToMeters = prepare.viewSpaceToMeters;
    dispatch.cameraVerticalFovRadians = prepare.cameraVerticalFovRadians;
    dispatch.minLuminance = prepare.minLuminance;
    dispatch.maxLuminance = prepare.maxLuminance;
    dispatch.transferFunction = prepare.transferFunction;
    dispatch.frameId = prepare.frameId;
    dispatch.reset = prepare.reset;
    result = ffxVkFsr3_3_1_6FrameGenerationContextRecordDispatch(
        fsr3_316_frame_generation_context, &dispatch);
    if (result != FFX_VK_FSR3_3_1_6_FRAMEGEN_OK) {
        fsr3_frame_generation_reset_next = true;
        Com_WPrintf("FSR3 FG 3.1.6: dispatch failed (%d)\n", (int)result);
        return VK_ERROR_UNKNOWN;
    }
    fsr3_frame_generation_reset_next = false;
    return VK_SUCCESS;
}

void vkpt_fsr_frame_generation_retire(uint32_t frame_slot)
{
    const uint64_t frame_id = frame_slot < MAX_FRAMES_IN_FLIGHT
        ? fsr3_316_frame_generation_frame_ids[frame_slot] : 0u;

    if (!frame_id || !fsr3_316_frame_generation_context)
        return;
    (void)ffxVkFsr3_3_1_6FrameGenerationContextRetireFrame(
        fsr3_316_frame_generation_context, frame_id);
    fsr3_316_frame_generation_frame_ids[frame_slot] = 0u;
}

VkResult vkpt_fsr_frame_generation_record(VkCommandBuffer cmd_buf,
    bool *out_generated_frame_safe)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    const uint32_t required_inputs =
        VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
        VKPT_TEMPORAL_INPUT_DEVICE_DEPTH;
    FfxVkPortableFrameGenerationPrepareInfo prepare;
    FfxVkPortableFrameGenerationDispatchInfo dispatch;
    FfxVkPortableImage source;
    FfxVkPortableResult result;
    VkResult framegen_result;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    const bool reset = fsr3_frame_generation_reset_next || !frame->history_valid;

    if (out_generated_frame_safe)
        *out_generated_frame_safe = false;

    if (!vkpt_fsr_frame_generation_is_ready())
        return VK_NOT_READY;
    if (!vkpt_temporal_validate_current_frame(required_inputs,
            temporal_reason, sizeof(temporal_reason)) ||
        !(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION) ||
        frame->inputs.device_depth_description.convention !=
            VKPT_TEMPORAL_DEPTH_DEVICE_ZERO_TO_ONE) {
        fsr3_frame_generation_reset_next = true;
        Com_WPrintf("FSR3 FG: temporal inputs rejected: %s\n",
            temporal_reason[0] ? temporal_reason : "unsupported projection/depth convention");
        return VK_NOT_READY;
    }

    /* TAA_OUTPUT is the display-resolution, tone-mapped-but-HUDless scene.
     * The UI queue is drawn separately by the presenter after interpolation. */
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );
    const VkptTemporalImage *provider_inputs[] = {
        &frame->inputs.device_depth, &frame->inputs.motion_vectors
    };
    for (size_t i = 0; i < sizeof(provider_inputs) / sizeof(provider_inputs[0]); ++i) {
        const VkptTemporalImage *input = provider_inputs[i];
        IMAGE_BARRIER_STAGES(cmd_buf, input->producer_stage,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .image = input->image,
            .subresourceRange = color_range,
            .srcAccessMask = input->producer_access,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = input->layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        );
    }

    if (cvar_flt_frame_generation_backend &&
        cvar_flt_frame_generation_backend->integer == 1) {
        framegen_result = fsr3_316_frame_generation_record_after_inputs(cmd_buf, frame);
        if (framegen_result == VK_SUCCESS) {
            /* The generated scene is sampled by final_blit in the following
             * graphics command buffer. Queue order alone does not make this
             * compute shader write visible to that fragment shader read.
             * Without this dependency some drivers can present a previous or
             * incompletely-visible FI image on every generated slot. */
            IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                .image = qvk.images[VKPT_IMG_FSR_FRAMEGEN_OUTPUT],
                .subresourceRange = color_range,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            );
            if (out_generated_frame_safe)
                *out_generated_frame_safe = !reset;
        }
        return framegen_result;
    }

    source = fsr3_screen_image(VKPT_IMG_TAA_OUTPUT, qvk.extent_taa_output,
        FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    memset(&prepare, 0, sizeof(prepare));
    prepare.structSize = sizeof(prepare);
    prepare.commandBuffer = cmd_buf;
    prepare.depth = fsr3_temporal_image(&frame->inputs.device_depth,
        FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    prepare.motionVectors = fsr3_temporal_image(&frame->inputs.motion_vectors,
        FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    prepare.renderSize.width = frame->render_size.width;
    prepare.renderSize.height = frame->render_size.height;
    prepare.jitterOffset.x = -frame->camera.jitter_render_pixels[0];
    prepare.jitterOffset.y = -frame->camera.jitter_render_pixels[1];
    prepare.motionVectorScale.x = frame->inputs.motion_description.to_render_pixels[0];
    prepare.motionVectorScale.y = frame->inputs.motion_description.to_render_pixels[1];
    prepare.frameTimeMilliseconds = frame->frame_time_ms > 0.0f
        ? frame->frame_time_ms : 16.667f;
    prepare.cameraNear = frame->camera.near_plane;
    prepare.cameraFar = frame->camera.far_plane;
    prepare.cameraVerticalFovRadians = frame->camera.vertical_fov_radians;
    prepare.viewSpaceToMeters = frame->camera.view_space_to_meters;
    prepare.minLuminance = 0.0f;
    prepare.maxLuminance = qvk.surf_is_hdr ? 1000.0f : 1.0f;
    prepare.transferFunction = qvk.surf_is_hdr
        ? FFX_VK_PORTABLE_TRANSFER_FUNCTION_SCRGB
        : FFX_VK_PORTABLE_TRANSFER_FUNCTION_SRGB;
    prepare.cameraPosition.x = frame->camera.position[0];
    prepare.cameraPosition.y = frame->camera.position[1];
    prepare.cameraPosition.z = frame->camera.position[2];
    prepare.cameraUp.x = frame->camera.up[0];
    prepare.cameraUp.y = frame->camera.up[1];
    prepare.cameraUp.z = frame->camera.up[2];
    prepare.cameraRight.x = frame->camera.right[0];
    prepare.cameraRight.y = frame->camera.right[1];
    prepare.cameraRight.z = frame->camera.right[2];
    prepare.cameraForward.x = frame->camera.forward[0];
    prepare.cameraForward.y = frame->camera.forward[1];
    prepare.cameraForward.z = frame->camera.forward[2];
    prepare.reset = reset ? VK_TRUE : VK_FALSE;
    prepare.frameId = frame->frame_id;
    result = ffxVkPortableFrameGenerationContextPrepare(
        fsr3_frame_generation_context, &prepare, &source);
    if (result != FFX_VK_PORTABLE_OK) {
        fsr3_frame_generation_reset_next = true;
        Com_WPrintf("FSR3 FG: prepare failed (%d)\n", (int)result);
        return VK_ERROR_UNKNOWN;
    }

    memset(&dispatch, 0, sizeof(dispatch));
    dispatch.structSize = sizeof(dispatch);
    dispatch.commandBuffer = cmd_buf;
    dispatch.currentColor = source;
    dispatch.hudlessColor.structSize = sizeof(dispatch.hudlessColor);
    dispatch.distortionField.structSize = sizeof(dispatch.distortionField);
    dispatch.output = fsr3_screen_image(VKPT_IMG_FSR_FRAMEGEN_OUTPUT,
        qvk.extent_unscaled, FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS);
    dispatch.displaySize.width = frame->display_size.width;
    dispatch.displaySize.height = frame->display_size.height;
    dispatch.interpolationRect.x = 0;
    dispatch.interpolationRect.y = 0;
    dispatch.interpolationRect.width = frame->display_size.width;
    dispatch.interpolationRect.height = frame->display_size.height;
    dispatch.frameTimeMilliseconds = prepare.frameTimeMilliseconds;
    dispatch.cameraNear = prepare.cameraNear;
    dispatch.cameraFar = prepare.cameraFar;
    dispatch.cameraVerticalFovRadians = prepare.cameraVerticalFovRadians;
    dispatch.viewSpaceToMeters = prepare.viewSpaceToMeters;
    dispatch.minLuminance = prepare.minLuminance;
    dispatch.maxLuminance = prepare.maxLuminance;
    dispatch.transferFunction = prepare.transferFunction;
    dispatch.reset = prepare.reset;
    dispatch.frameId = prepare.frameId;
    result = ffxVkPortableFrameGenerationContextRecordDispatch(
        fsr3_frame_generation_context, &dispatch);
    if (result != FFX_VK_PORTABLE_OK) {
        fsr3_frame_generation_reset_next = true;
        Com_WPrintf("FSR3 FG: dispatch failed (%d)\n", (int)result);
        return VK_ERROR_UNKNOWN;
    }
    fsr3_frame_generation_reset_next = false;
    /* See the corresponding SDK 3.1.6 path above. The portable FSR3 1.1.4
     * bridge has the same compute-output/final-blit boundary. */
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        .image = qvk.images[VKPT_IMG_FSR_FRAMEGEN_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );
    if (out_generated_frame_safe)
        *out_generated_frame_safe = !reset;
    return VK_SUCCESS;
}

static void copy_upscaled_output_to_taa(
    VkCommandBuffer cmd_buf, const VkptTemporalFrame *frame)
{
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    VkImageCopy copy = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .extent = {frame->display_size.width, frame->display_size.height, 1}
    };

    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        .image = qvk.images[VKPT_IMG_FSR_EASU_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    );
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    );
    vkCmdCopyImage(cmd_buf,
        qvk.images[VKPT_IMG_FSR_EASU_OUTPUT],
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        qvk.images[VKPT_IMG_TAA_OUTPUT],
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .image = qvk.images[VKPT_IMG_FSR_EASU_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );
}

static VkResult fsr3_dispatch(VkCommandBuffer cmd_buf)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    FfxVkPortableUpscaleDispatchInfo dispatch;
    FfxVkPortableResult result;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    const uint32_t required_inputs =
        VKPT_TEMPORAL_INPUT_SCENE_COLOR |
        VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
        VKPT_TEMPORAL_INPUT_DEVICE_DEPTH |
        VKPT_TEMPORAL_INPUT_REACTIVE_MASK |
        VKPT_TEMPORAL_INPUT_TRANSPARENCY_AND_COMPOSITION_MASK;

    if (!fsr3_is_enabled())
        return VK_SUCCESS;
    if (!vkpt_temporal_validate_current_frame(required_inputs,
            temporal_reason, sizeof(temporal_reason)) ||
        !(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION) ||
        frame->inputs.device_depth_description.convention !=
            VKPT_TEMPORAL_DEPTH_DEVICE_ZERO_TO_ONE) {
        Com_WPrintf("FSR3: temporal inputs rejected: %s\n",
            temporal_reason[0] ? temporal_reason : "unsupported projection/depth convention");
        fsr3_reset_next = true;
        return VK_NOT_READY;
    }

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);

    const VkptTemporalImage *provider_inputs[] = {
        &frame->inputs.scene_color,
        &frame->inputs.motion_vectors,
        &frame->inputs.device_depth,
        &frame->inputs.reactive_mask,
        &frame->inputs.transparency_and_composition_mask
    };
    for (size_t i = 0; i < sizeof(provider_inputs) / sizeof(provider_inputs[0]); ++i) {
        const VkptTemporalImage *input = provider_inputs[i];
        IMAGE_BARRIER_STAGES(cmd_buf, input->producer_stage,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .image = input->image,
            .subresourceRange = color_range,
            .srcAccessMask = input->producer_access,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = input->layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        );
    }

    memset(&dispatch, 0, sizeof(dispatch));
    dispatch.structSize = sizeof(dispatch);
    dispatch.commandBuffer = cmd_buf;
    dispatch.color = fsr3_temporal_image(
        &frame->inputs.scene_color, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.depth = fsr3_temporal_image(
        &frame->inputs.device_depth, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.motionVectors = fsr3_temporal_image(
        &frame->inputs.motion_vectors, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.exposure.structSize = sizeof(dispatch.exposure);
    dispatch.reactiveMask = fsr3_temporal_image(
        &frame->inputs.reactive_mask,
        FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.transparencyAndCompositionMask = fsr3_temporal_image(
        &frame->inputs.transparency_and_composition_mask,
        FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.output = fsr3_output_image();
    /* Q2 applies +sub_pixel_jitter while tracing.  FSR's lookup offset
     * cancels that displacement, so the provider receives the inverse. */
    dispatch.jitterOffset.x = -frame->camera.jitter_render_pixels[0];
    dispatch.jitterOffset.y = -frame->camera.jitter_render_pixels[1];
    dispatch.motionVectorScale.x =
        frame->inputs.motion_description.to_render_pixels[0];
    dispatch.motionVectorScale.y =
        frame->inputs.motion_description.to_render_pixels[1];
    dispatch.renderSize.width = frame->render_size.width;
    dispatch.renderSize.height = frame->render_size.height;
    dispatch.outputSize.width = frame->display_size.width;
    dispatch.outputSize.height = frame->display_size.height;
    dispatch.frameTimeMilliseconds = frame->frame_time_ms > 0.0f
        ? frame->frame_time_ms : 16.667f;
    dispatch.preExposure = (float)STORAGE_SCALE_HDR;
    dispatch.cameraNear = frame->camera.near_plane;
    dispatch.cameraFar = frame->camera.far_plane;
    dispatch.cameraVerticalFovRadians = frame->camera.vertical_fov_radians;
    dispatch.viewSpaceToMeters = frame->camera.view_space_to_meters;
    dispatch.sharpness = Q_clipf(cvar_flt_fsr3_sharpening->value, 0.0f, 1.0f);
    dispatch.enableSharpening = dispatch.sharpness > 0.0f ? VK_TRUE : VK_FALSE;
    dispatch.reset = (fsr3_reset_next || !frame->history_valid) ? VK_TRUE : VK_FALSE;
    dispatch.frameId = frame->frame_id;

    result = ffxVkPortableUpscaleContextRecordDispatch(fsr3_context, &dispatch);
    if (result != FFX_VK_PORTABLE_OK) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        fsr3_reset_next = true;
        Com_WPrintf("FSR3: dispatch failed (%d)\n", (int)result);
        return VK_ERROR_UNKNOWN;
    }
    fsr3_reset_next = false;
    copy_upscaled_output_to_taa(cmd_buf, frame);

    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
    return VK_SUCCESS;
}

static VkResult fsr3_315_dispatch(VkCommandBuffer cmd_buf)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    FfxVkFsr3_3_1_5UpscalerDispatchInfo dispatch;
    FfxVkFsr3_3_1_5Result result;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    const uint32_t required_inputs =
        VKPT_TEMPORAL_INPUT_SCENE_COLOR |
        VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
        VKPT_TEMPORAL_INPUT_DEVICE_DEPTH |
        VKPT_TEMPORAL_INPUT_REACTIVE_MASK |
        VKPT_TEMPORAL_INPUT_TRANSPARENCY_AND_COMPOSITION_MASK;

    if (!fsr3_315_is_enabled())
        return VK_SUCCESS;
    if (!vkpt_temporal_validate_current_frame(required_inputs,
            temporal_reason, sizeof(temporal_reason)) ||
        !(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION) ||
        frame->inputs.device_depth_description.convention !=
            VKPT_TEMPORAL_DEPTH_DEVICE_ZERO_TO_ONE ||
        frame->inputs.scene_color.image != qvk.images[VKPT_IMG_FLAT_COLOR] ||
        frame->inputs.motion_vectors.image != qvk.images[VKPT_IMG_FLAT_MOTION] ||
        frame->inputs.device_depth.image != qvk.images[VKPT_IMG_TEMPORAL_DEVICE_DEPTH] ||
        frame->inputs.reactive_mask.image != qvk.images[VKPT_IMG_TEMPORAL_REACTIVE_MASK] ||
        frame->inputs.transparency_and_composition_mask.image !=
            qvk.images[VKPT_IMG_TEMPORAL_COMPOSITION_MASK]) {
        Com_WPrintf("FSR3.1.5: temporal inputs rejected: %s\n",
            temporal_reason[0] ? temporal_reason : "unexpected image/depth/projection contract");
        fsr3_315_reset_next = true;
        return VK_NOT_READY;
    }

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);
    const VkptTemporalImage *provider_inputs[] = {
        &frame->inputs.scene_color,
        &frame->inputs.motion_vectors,
        &frame->inputs.device_depth,
        &frame->inputs.reactive_mask,
        &frame->inputs.transparency_and_composition_mask
    };
    for (size_t index = 0; index < LENGTH(provider_inputs); ++index) {
        const VkptTemporalImage *input = provider_inputs[index];
        IMAGE_BARRIER_STAGES(cmd_buf, input->producer_stage,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .image = input->image,
            .subresourceRange = color_range,
            .srcAccessMask = input->producer_access,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            .oldLayout = input->layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        );
    }

    memset(&dispatch, 0, sizeof(dispatch));
    dispatch.commandBuffer = cmd_buf;
    dispatch.color = fsr3_315_color;
    dispatch.depth = fsr3_315_depth;
    dispatch.motionVectors = fsr3_315_motion;
    dispatch.reactive = fsr3_315_reactive;
    dispatch.transparencyAndComposition = fsr3_315_composition;
    dispatch.dilatedDepth = fsr3_315_dilated_depth;
    dispatch.dilatedMotionVectors = fsr3_315_dilated_motion;
    dispatch.reconstructedPrevNearestDepth = fsr3_315_previous_depth;
    dispatch.output = fsr3_315_output;
    dispatch.jitterOffsetX = -frame->camera.jitter_render_pixels[0];
    dispatch.jitterOffsetY = -frame->camera.jitter_render_pixels[1];
    dispatch.motionVectorScaleX = frame->inputs.motion_description.to_render_pixels[0];
    dispatch.motionVectorScaleY = frame->inputs.motion_description.to_render_pixels[1];
    dispatch.renderWidth = frame->render_size.width;
    dispatch.renderHeight = frame->render_size.height;
    dispatch.upscaleWidth = frame->display_size.width;
    dispatch.upscaleHeight = frame->display_size.height;
    dispatch.frameTimeMilliseconds = frame->frame_time_ms > 0.0f
        ? frame->frame_time_ms : 16.667f;
    dispatch.preExposure = (float)STORAGE_SCALE_HDR;
    dispatch.enableSharpening = cvar_flt_fsr3_sharpening->value > 0.0f ? VK_TRUE : VK_FALSE;
    dispatch.sharpness = Q_clipf(cvar_flt_fsr3_sharpening->value, 0.0f, 1.0f);
    dispatch.reset = (fsr3_315_reset_next || !frame->history_valid) ? VK_TRUE : VK_FALSE;
    dispatch.cameraNear = frame->camera.near_plane;
    dispatch.cameraFar = frame->camera.far_plane;
    dispatch.cameraVerticalFovRadians = frame->camera.vertical_fov_radians;
    dispatch.viewSpaceToMeters = frame->camera.view_space_to_meters;
    dispatch.frameId = frame->frame_id;
    fsr3_315_frame_ids[qvk.current_frame_index] = frame->frame_id;
    result = ffxVkFsr3_3_1_5UpscalerContextRecordDispatch(fsr3_315_context, &dispatch);
    if (result != FFX_VK_FSR3_3_1_5_OK) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        fsr3_315_reset_next = true;
        Com_WPrintf("FSR3.1.5: dispatch failed (%d)\n", (int)result);
        return VK_ERROR_UNKNOWN;
    }
    fsr3_315_reset_next = false;
    copy_upscaled_output_to_taa(cmd_buf, frame);
    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
    return VK_SUCCESS;
}

static VkResult fsr4_dispatch(VkCommandBuffer cmd_buf);

static VkResult xess_dispatch(VkCommandBuffer cmd_buf)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    FfxVkXessDispatchInfo dispatch;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    const uint32_t required_inputs =
        VKPT_TEMPORAL_INPUT_SCENE_COLOR |
        VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
        VKPT_TEMPORAL_INPUT_DEVICE_DEPTH;

    if (requested_upscaler() == VKPT_UPSCALER_XESS &&
        (!xess_context_ok || xess_ctx_dw != qvk.extent_unscaled.width ||
         xess_ctx_dh != qvk.extent_unscaled.height ||
         xess_ctx_quality != requested_fsr_quality())) {
        VkResult recreate_result = xess_create_context();
        if (recreate_result != VK_SUCCESS)
            return recreate_result;
    }

    if (!xess_is_enabled())
        return VK_SUCCESS;
    if (!vkpt_temporal_validate_current_frame(required_inputs,
            temporal_reason, sizeof(temporal_reason)) ||
        !(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION) ||
        frame->inputs.device_depth_description.convention !=
            VKPT_TEMPORAL_DEPTH_DEVICE_ZERO_TO_ONE) {
        Com_WPrintf("XeSS: temporal inputs rejected: %s\n",
            temporal_reason[0] ? temporal_reason : "unsupported projection/depth convention");
        xess_reset_next = true;
        return VK_NOT_READY;
    }

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);

    const VkptTemporalImage *provider_inputs[] = {
        &frame->inputs.scene_color,
        &frame->inputs.motion_vectors,
        &frame->inputs.device_depth,
    };
    for (size_t i = 0; i < sizeof(provider_inputs) / sizeof(provider_inputs[0]); ++i) {
        const VkptTemporalImage *input = provider_inputs[i];
        IMAGE_BARRIER_STAGES(cmd_buf, input->producer_stage,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .image = input->image,
            .subresourceRange = color_range,
            .srcAccessMask = input->producer_access,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = input->layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        );
    }

    if (xess_recovered_ok && xess_recovered_context &&
        frame->display_size.width == xess_recovered_extent.outputWidth &&
        frame->display_size.height == xess_recovered_extent.outputHeight &&
        frame->render_size.width >= xess_recovered_extent.inputWidth &&
        frame->render_size.height >= xess_recovered_extent.inputHeight) {
        FfxVkXeSSRecoveredImages rec_images;
        FfxVkXeSSRecoveredConversion rec_conv;
        FfxVkXeSSReplayFrame replay_frame;
        char diag[128] = {0};
        const bool reset = (xess_reset_next || !frame->history_valid);
        const float jx = Q_clipf(-frame->camera.jitter_render_pixels[0], -0.5f, 0.5f);
        const float jy = Q_clipf(-frame->camera.jitter_render_pixels[1], -0.5f, 0.5f);

        memset(&rec_images, 0, sizeof(rec_images));
        rec_images.structSize = sizeof(rec_images);
        rec_images.color.image = frame->inputs.scene_color.image;
        rec_images.color.view = frame->inputs.scene_color.view;
        rec_images.color.extent = (VkExtent2D){
            xess_recovered_extent.inputWidth, xess_recovered_extent.inputHeight
        };
        rec_images.color.format = frame->inputs.scene_color.format;
        rec_images.motion.image = frame->inputs.motion_vectors.image;
        rec_images.motion.view = frame->inputs.motion_vectors.view;
        rec_images.motion.extent = (VkExtent2D){
            xess_recovered_extent.inputWidth, xess_recovered_extent.inputHeight
        };
        rec_images.motion.format = frame->inputs.motion_vectors.format;
        rec_images.depth.image = frame->inputs.device_depth.image;
        rec_images.depth.view = frame->inputs.device_depth.view;
        rec_images.depth.extent = (VkExtent2D){
            xess_recovered_extent.inputWidth, xess_recovered_extent.inputHeight
        };
        rec_images.depth.format = frame->inputs.device_depth.format;
        rec_images.output.image = qvk.images[VKPT_IMG_FSR_EASU_OUTPUT];
        rec_images.output.view = qvk.images_views[VKPT_IMG_FSR_EASU_OUTPUT];
        rec_images.output.extent = (VkExtent2D){
            xess_recovered_extent.outputWidth, xess_recovered_extent.outputHeight
        };
        rec_images.output.format = VK_FORMAT_R16G16B16A16_SFLOAT;

        memset(&rec_conv, 0, sizeof(rec_conv));
        rec_conv.structSize = sizeof(rec_conv);
        rec_conv.colorScale = 1.0f / (float)STORAGE_SCALE_HDR;
        rec_conv.outputScale = (float)STORAGE_SCALE_HDR;
        rec_conv.motionScaleX = frame->inputs.motion_description.to_render_pixels[0] > 0.0f
            ? frame->inputs.motion_description.to_render_pixels[0]
            : (float)frame->render_size.width;
        rec_conv.motionScaleY = frame->inputs.motion_description.to_render_pixels[1] > 0.0f
            ? frame->inputs.motion_description.to_render_pixels[1]
            : (float)frame->render_size.height;

        if (ffxVkXeSSRecoveredBindConverted(xess_recovered_context,
                qvk.current_frame_index, &rec_images, &rec_conv,
                diag, sizeof(diag)) != VK_SUCCESS) {
            END_PERF_MARKER(cmd_buf, PROFILER_FSR);
            xess_reset_next = true;
            Com_WPrintf("XeSS: recovered bind failed (%s)\n",
                        diag[0] ? diag : "unknown error");
            return VK_ERROR_VALIDATION_FAILED_EXT;
        }

        memset(&replay_frame, 0, sizeof(replay_frame));
        replay_frame.jitterX = jx;
        replay_frame.jitterY = jy;
        replay_frame.previousJitterX = reset ? jx : xess_prev_jitter_x;
        replay_frame.previousJitterY = reset ? jy : xess_prev_jitter_y;
        replay_frame.reset = reset ? 1u : 0u;

        if (ffxVkXeSSRecoveredRecord(xess_recovered_context, cmd_buf,
                &replay_frame, qvk.current_frame_index,
                diag, sizeof(diag)) != VK_SUCCESS) {
            END_PERF_MARKER(cmd_buf, PROFILER_FSR);
            xess_reset_next = true;
            Com_WPrintf("XeSS: recovered record failed (%s)\n",
                        diag[0] ? diag : "unknown error");
            return VK_ERROR_UNKNOWN;
        }

        xess_prev_jitter_x = jx;
        xess_prev_jitter_y = jy;
        xess_reset_next = false;
        copy_upscaled_output_to_taa(cmd_buf, frame);
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        return VK_SUCCESS;
    }

    memset(&dispatch, 0, sizeof(dispatch));
    dispatch.structSize = sizeof(dispatch);
    dispatch.contractVersion = FFX_VK_XESS_CONTRACT_VERSION;
    dispatch.commandBuffer = cmd_buf;
    dispatch.colorIn = fsr3_temporal_image(
        &frame->inputs.scene_color, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.depth = fsr3_temporal_image(
        &frame->inputs.device_depth, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.velocity = fsr3_temporal_image(
        &frame->inputs.motion_vectors, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.colorOut = fsr3_output_image();
    dispatch.inputExtent = (VkExtent2D){ frame->render_size.width, frame->render_size.height };
    dispatch.outputExtent = (VkExtent2D){ frame->display_size.width, frame->display_size.height };
    dispatch.jitterOffsetX = -frame->camera.jitter_render_pixels[0];
    dispatch.jitterOffsetY = -frame->camera.jitter_render_pixels[1];
    dispatch.sharpness = cvar_flt_fsr3_sharpening ? Q_clipf(cvar_flt_fsr3_sharpening->value, 0.0f, 1.0f) : 0.0f;
    dispatch.resetHistory = (xess_reset_next || !frame->history_valid);

    uint64_t issues = ffxVkXessValidateDispatchInfo(&xess_create_info, &dispatch);
    if (issues != FFX_VK_XESS_VALIDATION_NONE) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        xess_reset_next = true;
        Com_WPrintf("XeSS: dispatch validation failed (0x%llx)\n", (unsigned long long)issues);
        return VK_ERROR_VALIDATION_FAILED_EXT;
    }

    xess_reset_next = false;
    FfxVkPortableResult pres = ffxVkXessExecuteDispatch(cmd_buf, &xess_pipeline, &dispatch);
    if (pres != FFX_VK_PORTABLE_OK) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        xess_reset_next = true;
        Com_WPrintf("XeSS: compute dispatch failed (%d)\n", (int)pres);
        return VK_ERROR_UNKNOWN;
    }
    copy_upscaled_output_to_taa(cmd_buf, frame);
    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
    return VK_SUCCESS;
}

static VkResult dlss_dispatch(VkCommandBuffer cmd_buf)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    FfxVkDlssDispatchInfo dispatch;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    const uint32_t required_inputs =
        VKPT_TEMPORAL_INPUT_SCENE_COLOR |
        VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
        VKPT_TEMPORAL_INPUT_DEVICE_DEPTH;

    if (!dlss_is_enabled())
        return VK_SUCCESS;
    if (!vkpt_temporal_validate_current_frame(required_inputs,
            temporal_reason, sizeof(temporal_reason)) ||
        !(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION) ||
        frame->inputs.device_depth_description.convention !=
            VKPT_TEMPORAL_DEPTH_DEVICE_ZERO_TO_ONE) {
        Com_WPrintf("DLSS: temporal inputs rejected: %s\n",
            temporal_reason[0] ? temporal_reason : "unsupported projection/depth convention");
        dlss_reset_next = true;
        return VK_NOT_READY;
    }

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);

    const VkptTemporalImage *provider_inputs[] = {
        &frame->inputs.scene_color,
        &frame->inputs.motion_vectors,
        &frame->inputs.device_depth,
    };
    for (size_t i = 0; i < sizeof(provider_inputs) / sizeof(provider_inputs[0]); ++i) {
        const VkptTemporalImage *input = provider_inputs[i];
        IMAGE_BARRIER_STAGES(cmd_buf, input->producer_stage,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .image = input->image,
            .subresourceRange = color_range,
            .srcAccessMask = input->producer_access,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = input->layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        );
    }

    memset(&dispatch, 0, sizeof(dispatch));
    dispatch.structSize = sizeof(dispatch);
    dispatch.contractVersion = FFX_VK_DLSS_CONTRACT_VERSION;
    dispatch.flags = FFX_VK_DLSS_FLAG_AUTO_EXPOSURE | FFX_VK_DLSS_FLAG_HDR_INPUT;
    dispatch.renderSize = (FfxVkPortableExtent2D){ frame->render_size.width, frame->render_size.height };
    dispatch.color = fsr3_temporal_image(
        &frame->inputs.scene_color, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.depth = fsr3_temporal_image(
        &frame->inputs.device_depth, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.motionVectors = fsr3_temporal_image(
        &frame->inputs.motion_vectors, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.output = fsr3_output_image();
    dispatch.jitterOffset = (FfxVkPortableFloat2){
        -frame->camera.jitter_render_pixels[0],
        -frame->camera.jitter_render_pixels[1]
    };
    dispatch.motionVectorScale = (FfxVkPortableFloat2){
        frame->inputs.motion_description.to_render_pixels[0] > 0.0f
            ? frame->inputs.motion_description.to_render_pixels[0] : (float)frame->render_size.width,
        frame->inputs.motion_description.to_render_pixels[1] > 0.0f
            ? frame->inputs.motion_description.to_render_pixels[1] : (float)frame->render_size.height
    };
    dispatch.verticalFov = frame->camera.vertical_fov_radians > 0.0f
        ? frame->camera.vertical_fov_radians : 1.0f;
    dispatch.nearZ = frame->camera.near_plane > 0.0f
        ? frame->camera.near_plane : 0.1f;
    dispatch.farZ = frame->camera.far_plane > dispatch.nearZ
        ? frame->camera.far_plane : 1000.0f;
    dispatch.preExposure = 1.0f;
    dispatch.frameReset = (dlss_reset_next || !frame->history_valid) ? VK_TRUE : VK_FALSE;

    uint64_t issues = 0;
    FfxVkPortableResult result = ffxVkDlssValidateDispatchInfo(&dlss_create_info, &dispatch, &issues);
    if (result != FFX_VK_PORTABLE_OK || issues != 0) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        dlss_reset_next = true;
        Com_WPrintf("DLSS: dispatch validation failed (%d, 0x%llx)\n",
                    (int)result, (unsigned long long)issues);
        return VK_ERROR_VALIDATION_FAILED_EXT;
    }

    dlss_reset_next = false;
    {
        FfxVkDlssPreset cur_preset = dlss_create_info.preset;
        switch (requested_fsr_quality()) {
        case VKPT_FSR_QUALITY_NATIVE_AA: cur_preset = FFX_VK_DLSS_PRESET_DLAA; break;
        case VKPT_FSR_QUALITY_QUALITY: cur_preset = FFX_VK_DLSS_PRESET_QUALITY; break;
        case VKPT_FSR_QUALITY_BALANCED: cur_preset = FFX_VK_DLSS_PRESET_BALANCED; break;
        case VKPT_FSR_QUALITY_PERFORMANCE: cur_preset = FFX_VK_DLSS_PRESET_PERFORMANCE; break;
        case VKPT_FSR_QUALITY_ULTRA_PERFORMANCE: cur_preset = FFX_VK_DLSS_PRESET_ULTRA_PERFORMANCE; break;
        default: break;
        }
        FfxVkDlssModel chosen_model = ffxVkDlssRecommendedModelForPreset(cur_preset);
        if (cvar_flt_dlss_preset && cvar_flt_dlss_preset->string[0]) {
            if (!Q_stricmp(cvar_flt_dlss_preset->string, "k") || !strcmp(cvar_flt_dlss_preset->string, "1"))
                chosen_model = FFX_VK_DLSS_MODEL_4_SWIN_K;
            else if (!Q_stricmp(cvar_flt_dlss_preset->string, "m") || !strcmp(cvar_flt_dlss_preset->string, "2"))
                chosen_model = FFX_VK_DLSS_MODEL_4_5_TRANSFORMER_M;
            else if (!Q_stricmp(cvar_flt_dlss_preset->string, "l") || !strcmp(cvar_flt_dlss_preset->string, "3"))
                chosen_model = FFX_VK_DLSS_MODEL_4_5_TRANSFORMER_L;
            else if (!Q_stricmp(cvar_flt_dlss_preset->string, "j") || !strcmp(cvar_flt_dlss_preset->string, "4"))
                chosen_model = FFX_VK_DLSS_MODEL_4_SWIN_J;
            else if (!Q_stricmp(cvar_flt_dlss_preset->string, "e") || !strcmp(cvar_flt_dlss_preset->string, "5"))
                chosen_model = FFX_VK_DLSS_MODEL_3_CNN_E;
        }
        ffxVkDlssPipelineSetActiveModel(&dlss_pipeline, chosen_model);
    }
    FfxVkPortableResult pres = ffxVkDlssExecuteDispatch(cmd_buf, &dlss_pipeline, &dispatch);
    if (pres != FFX_VK_PORTABLE_OK) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        dlss_reset_next = true;
        Com_WPrintf("DLSS: compute dispatch failed (%d)\n", (int)pres);
        return VK_ERROR_UNKNOWN;
    }
    copy_upscaled_output_to_taa(cmd_buf, frame);
    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
    return VK_SUCCESS;
}

static VkResult sgsr2_dispatch(VkCommandBuffer cmd_buf)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    FfxVkSgsr2DispatchInfo dispatch;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    const uint32_t required_inputs =
        VKPT_TEMPORAL_INPUT_SCENE_COLOR |
        VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
        VKPT_TEMPORAL_INPUT_DEVICE_DEPTH;

    if (!sgsr2_is_enabled())
        return VK_SUCCESS;
    if (!vkpt_temporal_validate_current_frame(required_inputs,
            temporal_reason, sizeof(temporal_reason)) ||
        !(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION) ||
        frame->inputs.device_depth_description.convention !=
            VKPT_TEMPORAL_DEPTH_DEVICE_ZERO_TO_ONE) {
        Com_WPrintf("SGSR 2: temporal inputs rejected: %s\n",
            temporal_reason[0] ? temporal_reason : "unsupported projection/depth convention");
        sgsr2_reset_next = true;
        return VK_NOT_READY;
    }

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);

    const VkptTemporalImage *provider_inputs[] = {
        &frame->inputs.scene_color,
        &frame->inputs.motion_vectors,
        &frame->inputs.device_depth,
    };
    for (size_t i = 0; i < sizeof(provider_inputs) / sizeof(provider_inputs[0]); ++i) {
        const VkptTemporalImage *input = provider_inputs[i];
        IMAGE_BARRIER_STAGES(cmd_buf, input->producer_stage,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .image = input->image,
            .subresourceRange = color_range,
            .srcAccessMask = input->producer_access,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = input->layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        );
    }

    memset(&dispatch, 0, sizeof(dispatch));
    dispatch.structSize = sizeof(dispatch);
    dispatch.commandBuffer = cmd_buf;
    dispatch.color = fsr3_temporal_image(
        &frame->inputs.scene_color, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.depth = fsr3_temporal_image(
        &frame->inputs.device_depth, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.motionVectors = fsr3_temporal_image(
        &frame->inputs.motion_vectors, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.output = fsr3_output_image();
    dispatch.renderSize = (FfxVkPortableExtent2D){ frame->render_size.width, frame->render_size.height };
    dispatch.displaySize = (FfxVkPortableExtent2D){ frame->display_size.width, frame->display_size.height };
    dispatch.jitterOffset = (FfxVkPortableFloat2){
        -frame->camera.jitter_render_pixels[0],
        -frame->camera.jitter_render_pixels[1]
    };
    dispatch.motionVectorScale = (FfxVkPortableFloat2){
        frame->inputs.motion_description.to_render_pixels[0],
        frame->inputs.motion_description.to_render_pixels[1]
    };
    dispatch.preExposure = (float)STORAGE_SCALE_HDR;
    dispatch.cameraNear = frame->camera.near_plane > 0.0f ? frame->camera.near_plane : 0.1f;
    dispatch.cameraFar = frame->camera.far_plane > dispatch.cameraNear ? frame->camera.far_plane : 10000.0f;
    dispatch.cameraFovHorizontalRadians = frame->camera.vertical_fov_radians > 0.0f
        ? frame->camera.vertical_fov_radians : 1.57f;
    dispatch.reset = (sgsr2_reset_next || !frame->history_valid) ? VK_TRUE : VK_FALSE;

    FfxVkPortableResult pres = ffxVkSgsr2Dispatch(sgsr2_context, &dispatch);
    if (pres != FFX_VK_PORTABLE_OK) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        sgsr2_reset_next = true;
        Com_WPrintf("SGSR 2: dispatch failed (%d)\n", (int)pres);
        return VK_ERROR_UNKNOWN;
    }

    sgsr2_reset_next = false;
    copy_upscaled_output_to_taa(cmd_buf, frame);
    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
    return VK_SUCCESS;
}

static VkResult nis_dispatch(VkCommandBuffer cmd_buf)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    FfxVkNisDispatchInfo dispatch;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };

    if (!nis_is_enabled())
        return VK_SUCCESS;
    if (!vkpt_temporal_validate_current_frame(VKPT_TEMPORAL_INPUT_SCENE_COLOR,
            temporal_reason, sizeof(temporal_reason))) {
        Com_WPrintf("NIS: color input rejected: %s\n", temporal_reason);
        return VK_NOT_READY;
    }

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);

    const VkptTemporalImage *input = &frame->inputs.scene_color;
    IMAGE_BARRIER_STAGES(cmd_buf, input->producer_stage,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .image = input->image,
        .subresourceRange = color_range,
        .srcAccessMask = input->producer_access,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = input->layout,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );

    memset(&dispatch, 0, sizeof(dispatch));
    dispatch.structSize = sizeof(dispatch);
    dispatch.commandBuffer = cmd_buf;
    dispatch.color = fsr3_temporal_image(
        &frame->inputs.scene_color, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.output = fsr3_output_image();
    dispatch.renderSize = (FfxVkPortableExtent2D){ frame->render_size.width, frame->render_size.height };
    dispatch.displaySize = (FfxVkPortableExtent2D){ frame->display_size.width, frame->display_size.height };
    dispatch.sharpness = cvar_flt_fsr3_sharpening
        ? Q_clipf(cvar_flt_fsr3_sharpening->value, 0.0f, 1.0f) : 0.0f;
    dispatch.preExposure = (float)STORAGE_SCALE_HDR;

    FfxVkPortableResult pres = ffxVkNisDispatch(nis_context, &dispatch);
    if (pres != FFX_VK_PORTABLE_OK) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        Com_WPrintf("NIS: dispatch failed (%d)\n", (int)pres);
        return VK_ERROR_UNKNOWN;
    }

    copy_upscaled_output_to_taa(cmd_buf, frame);
    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
    return VK_SUCCESS;
}

static VkResult unified_sr_dispatch(VkCommandBuffer cmd_buf)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    FfxVkUnifiedSrDispatchInfo dispatch;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    const uint32_t required_inputs =
        VKPT_TEMPORAL_INPUT_SCENE_COLOR |
        VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
        VKPT_TEMPORAL_INPUT_DEVICE_DEPTH;

    if (!unified_sr_is_enabled())
        return VK_SUCCESS;
    if (unified_sr_context.activeUpscaler == FFX_VK_UPSCALER_FSR4 &&
        fsr4_is_enabled()) {
        return fsr4_dispatch(cmd_buf);
    }
    if (!vkpt_temporal_validate_current_frame(required_inputs,
            temporal_reason, sizeof(temporal_reason)) ||
        !(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION) ||
        frame->inputs.device_depth_description.convention !=
            VKPT_TEMPORAL_DEPTH_DEVICE_ZERO_TO_ONE) {
        Com_WPrintf("Unified SR: temporal inputs rejected: %s\n",
            temporal_reason[0] ? temporal_reason : "unsupported projection/depth convention");
        unified_sr_reset_next = true;
        return VK_NOT_READY;
    }

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);

    const VkptTemporalImage *provider_inputs[] = {
        &frame->inputs.scene_color,
        &frame->inputs.motion_vectors,
        &frame->inputs.device_depth,
    };
    for (size_t i = 0; i < sizeof(provider_inputs) / sizeof(provider_inputs[0]); ++i) {
        const VkptTemporalImage *input = provider_inputs[i];
        IMAGE_BARRIER_STAGES(cmd_buf, input->producer_stage,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .image = input->image,
            .subresourceRange = color_range,
            .srcAccessMask = input->producer_access,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = input->layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        );
    }

    memset(&dispatch, 0, sizeof(dispatch));
    dispatch.structSize = sizeof(dispatch);
    dispatch.version = FFX_VK_UNIFIED_SR_VERSION;
    dispatch.commandBuffer = cmd_buf;
    dispatch.colorIn = fsr3_temporal_image(
        &frame->inputs.scene_color, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.depth = fsr3_temporal_image(
        &frame->inputs.device_depth, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.motionVectors = fsr3_temporal_image(
        &frame->inputs.motion_vectors, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    dispatch.colorOut = fsr3_output_image();
    dispatch.inputExtent = (VkExtent2D){ frame->render_size.width, frame->render_size.height };
    dispatch.outputExtent = (VkExtent2D){ frame->display_size.width, frame->display_size.height };
    dispatch.jitterOffsetX = -frame->camera.jitter_render_pixels[0];
    dispatch.jitterOffsetY = -frame->camera.jitter_render_pixels[1];
    dispatch.sharpness = cvar_flt_fsr3_sharpening ? Q_clipf(cvar_flt_fsr3_sharpening->value, 0.0f, 1.0f) : 0.0f;
    dispatch.frameTimeMs = frame->frame_time_ms > 0.0f ? frame->frame_time_ms : 16.667f;
    dispatch.resetHistory = (unified_sr_reset_next || !frame->history_valid);

    VkResult result = ffxVkUnifiedSrDispatch(&unified_sr_context, &dispatch);
    if (result != VK_SUCCESS) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        unified_sr_reset_next = true;
        Com_WPrintf("Unified SR: dispatch failed (%d)\n", (int)result);
        return result;
    }

    unified_sr_reset_next = false;
    copy_upscaled_output_to_taa(cmd_buf, frame);
    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
    return VK_SUCCESS;
}
#endif

void vkpt_fsr_retire(uint32_t frame_slot)
{
#ifdef VKPT_FSR3
    if (frame_slot < MAX_FRAMES_IN_FLIGHT && fsr3_315_frame_ids[frame_slot] && fsr3_315_context) {
        ffxVkFsr3_3_1_5UpscalerContextRetireFrame(fsr3_315_context,
            fsr3_315_frame_ids[frame_slot]);
        fsr3_315_frame_ids[frame_slot] = 0u;
    }
    vkpt_fsr_frame_generation_retire(frame_slot);
#endif
    if (frame_slot < MAX_FRAMES_IN_FLIGHT && fsr4_frame_ids[frame_slot] &&
        fsr4_backend_ok) {
        (void)ffxFsr4VkRetireFrame(&fsr4_backend, fsr4_frame_ids[frame_slot]);
        fsr4_frame_ids[frame_slot] = 0u;
    }
}

static VkResult fsr4_dispatch(VkCommandBuffer cmd_buf)
{
    const VkptTemporalFrame *frame;
    ffxDispatchDescUpscale d;
    ffxReturnCode_t dispatch_result;
    bool preserve_drs_history;
    VkResult state_result;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };

    /* A preset change replaces the complete model graph (including opaque
     * initializer/weight payloads), so rebuild before testing enabled state.
     * Without this ordering, the old Performance-only early return made a
     * changed quality cvar silently fall back forever. */
    if (requested_upscaler() == VKPT_UPSCALER_FSR4 &&
        (!fsr4_backend_ok ||
         strcmp(fsr4_shader_tier, display_res_tag()) != 0 ||
         strcmp(fsr4_shader_model, fsr4_requested_model()) != 0 ||
         fsr4_backend_variant != fsr4_requested_variant(fsr4_requested_model()))) {
        VkResult recreate_result = fsr4_recreate_context();
        if (recreate_result != VK_SUCCESS)
            return recreate_result;
    }

    if (!fsr4_is_enabled())
        return VK_SUCCESS;

    /* Q2RTX calls create_pipelines only on shader reload, not on swapchain
       recreation.  So if the display resolution has changed since the context
       was created (most commonly: the initial 640x480 menu → actual game res),
       we need to recreate it here.  This path is safe because we're at the
       start of a fresh command buffer recording, and Q2RTX has already
       done a full device wait before the new frame started. */
    if (fsr4_context_ok &&
        (fsr4_ctx_dw != qvk.extent_unscaled.width ||
         fsr4_ctx_dh != qvk.extent_unscaled.height))
    {
        _VK(fsr4_recreate_context());
        if (!fsr4_context_ok) return VK_SUCCESS;
    }

    frame = vkpt_temporal_get_frame();
    if (!vkpt_temporal_validate_current_frame(
            VKPT_TEMPORAL_INPUT_SCENE_COLOR |
            VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
            VKPT_TEMPORAL_INPUT_VIEW_Z,
            temporal_reason, sizeof(temporal_reason)) ||
        !(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION)) {
        Com_WPrintf("FSR4: temporal inputs rejected: %s\n",
            temporal_reason[0] ? temporal_reason : "unsupported projection");
        fsr4_reset_next = true;
        return VK_NOT_READY;
    }

    /* The dedicated DRS graph is expressly trained for a changing render
     * extent while its display-sized recurrent state remains allocated. Q2's
     * generic temporal contract marks every extent change invalid for the
     * benefit of other consumers; preserve FSR4 history only when that is the
     * sole reset reason. Cuts, settings, projection, presentation gaps, and
     * all other invalidation causes still force a full reset. */
    preserve_drs_history = fsr4_dynamic_resolution_requested() &&
        frame->reset_reasons == VKPT_TEMPORAL_RESET_RENDER_SIZE_CHANGED &&
        frame->previous_render_size.width != 0 &&
        frame->previous_render_size.height != 0;

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);

    /* Interleave/primary-ray writes must be visible to the provider. */
    const VkptTemporalImage *provider_inputs[] = {
        &frame->inputs.scene_color,
        &frame->inputs.motion_vectors,
        &frame->inputs.view_z
    };
    for (size_t i = 0; i < sizeof(provider_inputs) / sizeof(provider_inputs[0]); ++i) {
        const VkptTemporalImage *input = provider_inputs[i];
        IMAGE_BARRIER_STAGES(cmd_buf, input->producer_stage,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .image = input->image,
            .subresourceRange = color_range,
            .srcAccessMask = input->producer_access,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = input->layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        );
    }

    /* FfxApiResource carries only a VkImageView, so the reusable backend
     * cannot infer the image/layout that needs transitioning or restoring.
     * Q2RTX has just established GENERAL+compute-read for these three inputs;
     * register that explicit contract, and keep output GENERAL for the
     * following copy-to-TAA path. */
#define REGISTER_FSR4_IMAGE(image_handle, image_view, current_access, final_access) \
    do {                                                                        \
        FfxFsr4VkExternalImageState state = {                                  \
            .structSize = sizeof(state),                                       \
            .image = (image_handle),                                           \
            .view = (image_view),                                              \
            .layout = VK_IMAGE_LAYOUT_GENERAL,                                 \
            .stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,                 \
            .accessMask = (current_access),                                    \
            .restoreLayout = VK_IMAGE_LAYOUT_GENERAL,                          \
            .restoreStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,          \
            .restoreAccessMask = (final_access),                               \
        };                                                                      \
        state_result = ffxFsr4VkSetExternalImageState(&fsr4_backend, &state);  \
        if (state_result != VK_SUCCESS) {                                      \
            END_PERF_MARKER(cmd_buf, PROFILER_FSR);                             \
            fsr4_reset_next = true;                                            \
            Com_WPrintf("FSR4: external image state rejected (%s)\\n",       \
                        qvk_result_to_string(state_result));                   \
            return state_result;                                               \
        }                                                                       \
    } while (0)
    REGISTER_FSR4_IMAGE(frame->inputs.scene_color.image,
                        frame->inputs.scene_color.view,
                        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
    REGISTER_FSR4_IMAGE(frame->inputs.motion_vectors.image,
                        frame->inputs.motion_vectors.view,
                        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
    REGISTER_FSR4_IMAGE(frame->inputs.view_z.image,
                        frame->inputs.view_z.view,
                        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
    REGISTER_FSR4_IMAGE(qvk.images[VKPT_IMG_FSR_EASU_OUTPUT],
                        qvk.images_views[VKPT_IMG_FSR_EASU_OUTPUT],
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
#undef REGISTER_FSR4_IMAGE

    memset(&d, 0, sizeof(d));
    d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    d.commandList = (FfxCommandList)cmd_buf;

#define FILL_TEMPORAL_TEX(field, temporal_image, ffx_format, ffx_state)         \
    do {                                                                         \
        d.field.resource = (void *)(temporal_image).view;                        \
        d.field.description.type = FFX_RESOURCE_TYPE_TEXTURE2D;                  \
        d.field.description.format = (ffx_format);                               \
        d.field.description.width = (temporal_image).allocation_extent.width;    \
        d.field.description.height = (temporal_image).allocation_extent.height;  \
        d.field.state = (ffx_state);                                             \
    } while (0)

    FILL_TEMPORAL_TEX(color, frame->inputs.scene_color,
                      FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT,
                      FFX_API_RESOURCE_STATE_COMPUTE_READ);
    FILL_TEMPORAL_TEX(motionVectors, frame->inputs.motion_vectors,
                      FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT,
                      FFX_API_RESOURCE_STATE_COMPUTE_READ);
    FILL_TEMPORAL_TEX(depth, frame->inputs.view_z,
                      FFX_SURFACE_FORMAT_R32_FLOAT,
                      FFX_API_RESOURCE_STATE_COMPUTE_READ);
#undef FILL_TEMPORAL_TEX

    d.output.resource = (void *)qvk.images_views[VKPT_IMG_FSR_EASU_OUTPUT];
    d.output.description.type = FFX_RESOURCE_TYPE_TEXTURE2D;
    d.output.description.format = FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT;
    d.output.description.width = qvk.extent_taa_images.width;
    d.output.description.height = qvk.extent_taa_images.height;
    d.output.state = FFX_API_RESOURCE_STATE_UNORDERED_ACCESS;

    d.renderSize.width = frame->render_size.width;
    d.renderSize.height = frame->render_size.height;
    d.upscaleSize.width = frame->display_size.width;
    d.upscaleSize.height = frame->display_size.height;
    /* Q2RTX adds this offset directly to the primary-ray pixel center.  FSR's
     * constants are used as an inverse input lookup offset, so its API
     * convention is the opposite sign (the same inversion Q2 TAAU performs). */
    d.jitterOffset.x = -frame->camera.jitter_render_pixels[0];
    d.jitterOffset.y = -frame->camera.jitter_render_pixels[1];
    d.motionVectorScale.x =
        frame->inputs.motion_description.to_render_pixels[0];
    d.motionVectorScale.y =
        frame->inputs.motion_description.to_render_pixels[1];
    d.frameTimeDelta = frame->frame_time_ms > 0.0f
        ? frame->frame_time_ms : 16.667f;
    /* The renderer stores HDR radiance multiplied by STORAGE_SCALE_HDR.
     * Treating that storage scale as pre-exposure lets FSR reconstruct in
     * semantic linear space and restore the same scale on output, so Q2RTX's
     * existing bloom/tone mapper can consume it unchanged. */
    d.preExposure = (float)STORAGE_SCALE_HDR;
    d.reset = fsr4_reset_next ||
        (!frame->history_valid && !preserve_drs_history);
    d.sharpness = Q_clipf(cvar_flt_fsr4_sharpening->value, 0.0f, 1.0f);
    d.enableSharpening = d.sharpness > 0.0f;
    d.enableAutoExposure = cvar_flt_fsr4_auto_exposure->integer != 0;
    d.cameraNear = frame->camera.near_plane;
    d.cameraFar = frame->camera.far_plane;
    d.cameraFovAngleVertical = frame->camera.vertical_fov_radians;
    d.viewSpaceToMetersFactor = frame->camera.view_space_to_meters;

    {
        const uint64_t frame_id = (uint64_t)qvk.frame_counter + 1u;
        VkResult begin_result = ffxFsr4VkBeginFrame(&fsr4_backend, frame_id);
        if (begin_result != VK_SUCCESS) {
            END_PERF_MARKER(cmd_buf, PROFILER_FSR);
            fsr4_reset_next = true;
            Com_WPrintf("FSR4: no retired Vulkan provider frame storage (%s)\n",
                        qvk_result_to_string(begin_result));
            return begin_result == VK_NOT_READY ? VK_NOT_READY : begin_result;
        }
        fsr4_frame_ids[qvk.current_frame_index] = frame_id;
    }
    dispatch_result = ffxFsr4V07Dispatch(&fsr4_context, &d.header);
    if (dispatch_result != FFX_API_RETURN_OK) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        fsr4_reset_next = true;
        Com_WPrintf("FSR4: dispatch failed (%d)\n", (int)dispatch_result);
        return VK_ERROR_UNKNOWN;
    }
    fsr4_reset_next = false;

    /* Q2RTX's post effects are currently fixed to TAA_OUTPUT.  Copy the
     * reconstructed linear HDR image there, then run bloom/tone mapping at
     * display resolution.  This keeps FSR before all post-processing. */
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        .image = qvk.images[VKPT_IMG_FSR_EASU_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    );
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    );
    VkImageCopy copy = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .extent = {frame->display_size.width, frame->display_size.height, 1}
    };
    vkCmdCopyImage(cmd_buf,
        qvk.images[VKPT_IMG_FSR_EASU_OUTPUT],
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        qvk.images[VKPT_IMG_TAA_OUTPUT],
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .image = qvk.images[VKPT_IMG_FSR_EASU_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );

    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
    return VK_SUCCESS;
}

VkResult vkpt_fsr_do(VkCommandBuffer cmd_buf)
{
#ifdef VKPT_FSR3
    if (unified_sr_is_enabled())
        return unified_sr_dispatch(cmd_buf);
    if (dlss_is_enabled())
        return dlss_dispatch(cmd_buf);
    if (xess_is_enabled())
        return xess_dispatch(cmd_buf);
    if (sgsr2_is_enabled())
        return sgsr2_dispatch(cmd_buf);
    if (nis_is_enabled())
        return nis_dispatch(cmd_buf);
    if (fsr3_315_is_enabled())
        return fsr3_315_dispatch(cmd_buf);
    if (fsr3_is_enabled())
        return fsr3_dispatch(cmd_buf);
#endif
    return fsr4_dispatch(cmd_buf);
}

VkResult vkpt_fsr_final_blit(VkCommandBuffer cmd_buf, bool warp)
{
    return vkpt_final_blit(cmd_buf, VKPT_IMG_TAA_OUTPUT,
                           qvk.extent_unscaled, false, warp);
}

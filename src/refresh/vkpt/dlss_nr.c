/*
Copyright (C) 2026 UniversalScalers-Vulkan / Q2RTX Contributors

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

#ifdef VKPT_FSR3
#include "ffx_vk_dlss_nr.h"
#include "ffx_vk_scaler_catalog.h"
#include "ffx_vk_unified_sr.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static cvar_t *cvar_flt_dlss_nr = NULL;
static cvar_t *cvar_flt_dlss_nr_scale = NULL;
static cvar_t *cvar_flt_dlss_nr_intensity = NULL;
static cvar_t *cvar_flt_dlss_nr_style = NULL;
static cvar_t *cvar_flt_dlss_nr_temporal = NULL;
static cvar_t *cvar_flt_dlss_nr_tier = NULL;
static cvar_t *cvar_flt_dlss_nr_available = NULL;
static cvar_t *cvar_flt_dlss_nr_tiers_available = NULL;
static cvar_t *cvar_flt_dlss_nr_unavailable_summary = NULL;
static cvar_t *cvar_flt_dlss_nr_reason = NULL;

static FfxVkDlssNrContext *dlss_nr_ctx = NULL;
static FfxVkDlssNrCapabilities dlss_nr_caps;
static bool dlss_nr_caps_probed = false;
static bool dlss_nr_caps_logged = false;
static bool dlss_nr_init_failed = false;
static uint32_t dlss_nr_ctx_width = 0;
static uint32_t dlss_nr_ctx_height = 0;
static int dlss_nr_ctx_mode = 0;
static int dlss_nr_ctx_tier = 0;
static float dlss_nr_ctx_scale = 0.0f;
static bool dlss_nr_ctx_temporal = false;
static int dlss_nr_failed_mode = 0;
static int dlss_nr_failed_tier = 0;
static float dlss_nr_failed_scale = 0.0f;
static bool dlss_nr_failed_temporal = false;
static bool dlss_nr_reset_next = true;
static uint64_t dlss_nr_last_frame = 0;

static bool file_exists_in_dir(const char *dir, const char *filename)
{
    if (!dir || !*dir || !filename || !*filename) {
        return false;
    }
    char path[MAX_OSPATH];
    Q_snprintf(path, sizeof(path), "%s/%s", dir, filename);
    FILE *f = fopen(path, "rb");
    if (!f) {
        return false;
    }
    fclose(f);
    return true;
}

static bool has_nr_model_pack(const char *dir)
{
    return file_exists_in_dir(dir, "CC_SILVER_AARDWOLD.bin") ||
           file_exists_in_dir(dir, "CC_SMALL_FP8.bin");
}

static bool locate_model_dir(char *out_dir, size_t out_size)
{
    const char *env_dir = getenv("FFX_VK_DLSS_NR_MODEL_DIR");
    if (has_nr_model_pack(env_dir)) {
        Q_strlcpy(out_dir, env_dir, out_size);
        return true;
    }

    char candidate[MAX_OSPATH];
    if (fs_gamedir[0]) {
        Q_snprintf(candidate, sizeof(candidate), "%s/dlss_models", fs_gamedir);
        if (has_nr_model_pack(candidate)) {
            Q_strlcpy(out_dir, candidate, out_size);
            return true;
        }
    }

    if (sys_basedir && sys_basedir->string[0]) {
        Q_snprintf(candidate, sizeof(candidate), "%s/%s/dlss_models",
                   sys_basedir->string, BASEGAME);
        if (has_nr_model_pack(candidate)) {
            Q_strlcpy(out_dir, candidate, out_size);
            return true;
        }
    }

    Q_snprintf(candidate, sizeof(candidate), "%s/dlss_models", BASEGAME);
    if (has_nr_model_pack(candidate)) {
        Q_strlcpy(out_dir, candidate, out_size);
        return true;
    }

    return false;
}

static void dlss_nr_build_eval_inputs(FfxVkGpuCapabilities *out_caps,
                                        FfxVkInstalledAssets *out_assets)
{
    memset(out_caps, 0, sizeof(*out_caps));
    memset(out_assets, 0, sizeof(*out_assets));
    if (qvk.physical_device)
        (void)ffxVkUnifiedSrQueryGpuCapabilities(qvk.physical_device, out_caps);

    out_caps->supportsFp16 = dlss_nr_caps_probed ? qvk.supports_fp16 : false;
    out_caps->supportsInt8 = dlss_nr_caps_probed ? qvk.supports_int8 : false;
    out_caps->supportsWmma &= qvk.supports_cooperative_matrix;
    out_caps->supportsCoopMat2Conversions &= qvk.supports_coopmat2_conversions;
    out_caps->supportsShaderFloat8 &= qvk.supports_shader_float8;
    out_caps->supportsShaderFloat8CoopMat = dlss_nr_caps_probed && dlss_nr_caps.supportsCoopMatFp8;
    if (!dlss_nr_caps_probed || !dlss_nr_caps.supportsCoopMatFp16) {
        out_caps->supportsWmma = false;
        out_caps->supportsTensorCores = false;
    }
    if (!dlss_nr_caps_probed || !dlss_nr_caps.supportsGenericWave32) {
        out_caps->supportsFp16 = false;
        out_caps->supportsInt8 = false;
    }

    char model_dir[MAX_OSPATH];
    if (locate_model_dir(model_dir, sizeof(model_dir))) {
        out_assets->hasDlssNrSilverAardwold = file_exists_in_dir(model_dir, "CC_SILVER_AARDWOLD.bin");
        out_assets->hasDlssNrSmallFp8 = file_exists_in_dir(model_dir, "CC_SMALL_FP8.bin");
    }
}

static void dlss_nr_publish_status(const char *reason)
{
    if (!cvar_flt_dlss_nr_available) {
        cvar_flt_dlss_nr_available = Cvar_Get("flt_dlss_nr_available", "1", CVAR_ROM);
    }
    if (!cvar_flt_dlss_nr_tiers_available) {
        cvar_flt_dlss_nr_tiers_available = Cvar_Get("flt_dlss_nr_tiers_available", "0", CVAR_ROM);
    }
    if (!cvar_flt_dlss_nr_unavailable_summary) {
        cvar_flt_dlss_nr_unavailable_summary = Cvar_Get("flt_dlss_nr_unavailable_summary", "", CVAR_ROM);
    }
    if (!cvar_flt_dlss_nr_reason) {
        cvar_flt_dlss_nr_reason = Cvar_Get("flt_dlss_nr_reason", "", CVAR_ROM);
    }

    FfxVkGpuCapabilities eval_caps;
    FfxVkInstalledAssets eval_assets;
    FfxVkChoiceAvailability mode_avail, tier_avail;
    dlss_nr_build_eval_inputs(&eval_caps, &eval_assets);
    ffxVkUnifiedSrEvaluateDlssNrTiers(&eval_caps, &eval_assets, &mode_avail, &tier_avail);

    Cvar_SetInteger(cvar_flt_dlss_nr_available, (int)mode_avail.enabledChoiceMask, FROM_CODE);
    Cvar_SetInteger(cvar_flt_dlss_nr_tiers_available, (int)tier_avail.enabledChoiceMask, FROM_CODE);

    char combined[512] = "";
    if (mode_avail.missingSummary[0] && tier_avail.missingSummary[0]) {
        Q_snprintf(combined, sizeof(combined), "%s; %s",
                   mode_avail.missingSummary, tier_avail.missingSummary);
    } else if (mode_avail.missingSummary[0]) {
        Q_strlcpy(combined, mode_avail.missingSummary, sizeof(combined));
    } else if (tier_avail.missingSummary[0]) {
        Q_strlcpy(combined, tier_avail.missingSummary, sizeof(combined));
    }
    Cvar_SetByVar(cvar_flt_dlss_nr_unavailable_summary, combined, FROM_CODE);

    if (reason && reason[0]) {
        Cvar_SetByVar(cvar_flt_dlss_nr_reason, reason, FROM_CODE);
    }
}

static bool locate_shader_dir(char *out_dir, size_t out_size)
{
    char candidate[MAX_OSPATH];
    if (fs_gamedir[0]) {
        Q_snprintf(candidate, sizeof(candidate), "%s/dlss_nr_shaders", fs_gamedir);
        if (file_exists_in_dir(candidate, "passes/nr_prep_in.comp.spv")) {
            Q_strlcpy(out_dir, candidate, out_size);
            return true;
        }
    }
    if (sys_basedir && sys_basedir->string[0]) {
        Q_snprintf(candidate, sizeof(candidate), "%s/%s/dlss_nr_shaders",
                   sys_basedir->string, BASEGAME);
        if (file_exists_in_dir(candidate, "passes/nr_prep_in.comp.spv")) {
            Q_strlcpy(out_dir, candidate, out_size);
            return true;
        }
    }
    return false;
}

static void dlss_nr_destroy_context(void)
{
    if (dlss_nr_ctx) {
        if (qvk.device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(qvk.device);
        }
        ffxVkDlssNrDestroy(dlss_nr_ctx);
        dlss_nr_ctx = NULL;
    }
    dlss_nr_ctx_width = 0;
    dlss_nr_ctx_height = 0;
    dlss_nr_ctx_mode = 0;
    dlss_nr_ctx_tier = 0;
    dlss_nr_ctx_scale = 0.0f;
    dlss_nr_ctx_temporal = false;
    dlss_nr_reset_next = true;
}

VkResult vkpt_dlss_nr_initialize(void)
{
    if (!cvar_flt_dlss_nr) {
        cvar_flt_dlss_nr = Cvar_Get("flt_dlss_nr", "off", CVAR_ARCHIVE);
    }
    if (!cvar_flt_dlss_nr_scale) {
        cvar_flt_dlss_nr_scale = Cvar_Get("flt_dlss_nr_scale", "0", CVAR_ARCHIVE);
    }
    if (!cvar_flt_dlss_nr_intensity) {
        cvar_flt_dlss_nr_intensity = Cvar_Get("flt_dlss_nr_intensity", "1.0", CVAR_ARCHIVE);
    }
    if (!cvar_flt_dlss_nr_style) {
        cvar_flt_dlss_nr_style = Cvar_Get("flt_dlss_nr_style", "default", CVAR_ARCHIVE);
    }
    if (!cvar_flt_dlss_nr_temporal) {
        cvar_flt_dlss_nr_temporal = Cvar_Get("flt_dlss_nr_temporal", "1", CVAR_ARCHIVE);
    }
    if (!cvar_flt_dlss_nr_tier) {
        cvar_flt_dlss_nr_tier = Cvar_Get("flt_dlss_nr_tier", "auto", CVAR_ARCHIVE);
    }
    if (!cvar_flt_dlss_nr_available) {
        cvar_flt_dlss_nr_available = Cvar_Get("flt_dlss_nr_available", "1", CVAR_ROM);
    }
    if (!cvar_flt_dlss_nr_tiers_available) {
        cvar_flt_dlss_nr_tiers_available = Cvar_Get("flt_dlss_nr_tiers_available", "0", CVAR_ROM);
    }
    if (!cvar_flt_dlss_nr_unavailable_summary) {
        cvar_flt_dlss_nr_unavailable_summary = Cvar_Get("flt_dlss_nr_unavailable_summary", "", CVAR_ROM);
    }
    if (!cvar_flt_dlss_nr_reason) {
        cvar_flt_dlss_nr_reason = Cvar_Get("flt_dlss_nr_reason", "off", CVAR_ROM);
    }
    {
        const char *canon_mode = ffxVkNeuralRenderModeToKey(
            (int)ffxVkNeuralRenderKeyToMode(cvar_flt_dlss_nr->string));
        if (Q_stricmp(cvar_flt_dlss_nr->string, canon_mode) != 0)
            Cvar_SetByVar(cvar_flt_dlss_nr, canon_mode, FROM_CODE);
        const char *canon_style = ffxVkNeuralRenderOptionValueToKey(
            FFX_VK_NR_OPTION_STYLE,
            ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_STYLE, cvar_flt_dlss_nr_style->string));
        if (canon_style && Q_stricmp(cvar_flt_dlss_nr_style->string, canon_style) != 0)
            Cvar_SetByVar(cvar_flt_dlss_nr_style, canon_style, FROM_CODE);
        const char *canon_tier = ffxVkNeuralRenderOptionValueToKey(
            FFX_VK_NR_OPTION_TIER,
            ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_TIER, cvar_flt_dlss_nr_tier->string));
        if (canon_tier && Q_stricmp(cvar_flt_dlss_nr_tier->string, canon_tier) != 0)
            Cvar_SetByVar(cvar_flt_dlss_nr_tier, canon_tier, FROM_CODE);
    }

    if (!dlss_nr_caps_probed && qvk.instance != VK_NULL_HANDLE &&
        qvk.physical_device != VK_NULL_HANDLE) {
        memset(&dlss_nr_caps, 0, sizeof(dlss_nr_caps));
        ffxVkDlssNrQueryCapabilities(qvk.instance, qvk.physical_device, &dlss_nr_caps);
        dlss_nr_caps.supportsCoopMatFp8 &=
            qvk.supports_cooperative_matrix && qvk.supports_shader_float8_coopmat &&
            qvk.supports_coopmat2_conversions && qvk.supports_fp16 && qvk.supports_int8;
        dlss_nr_caps.supportsCoopMatFp16 &=
            qvk.supports_cooperative_matrix && qvk.supports_fp16 && qvk.supports_int8;
        dlss_nr_caps.supportsGenericWave32 &= qvk.supports_fp16 && qvk.supports_int8;
        if (dlss_nr_caps.supportsCoopMatFp8)
            dlss_nr_caps.bestTier = FFX_VK_DLSS_NR_TIER_COOPMAT_FP8;
        else if (dlss_nr_caps.supportsCoopMatFp16)
            dlss_nr_caps.bestTier = FFX_VK_DLSS_NR_TIER_COOPMAT_FP16;
        else if (dlss_nr_caps.supportsGenericWave32)
            dlss_nr_caps.bestTier = FFX_VK_DLSS_NR_TIER_GENERIC_WAVE32;
        else
            dlss_nr_caps.bestTier = FFX_VK_DLSS_NR_TIER_UNAVAILABLE;
        dlss_nr_caps_probed = true;
        if (!dlss_nr_caps_logged) {
            dlss_nr_caps_logged = true;
            if (dlss_nr_caps.bestTier != FFX_VK_DLSS_NR_TIER_UNAVAILABLE) {
                Com_Printf("DLSS 5 NR capability: %s (fp8=%s, fp16=%s, wave32=%s)\n",
                           ffxVkDlssNrTierName(dlss_nr_caps.bestTier),
                           dlss_nr_caps.supportsCoopMatFp8 ? "yes" : "no",
                           dlss_nr_caps.supportsCoopMatFp16 ? "yes" : "no",
                           dlss_nr_caps.supportsGenericWave32 ? "yes" : "no");
            } else {
                Com_Printf("DLSS 5 NR capability: unavailable (%s)\n",
                           dlss_nr_caps.reason[0] ? dlss_nr_caps.reason : "unsupported device");
            }
        }
    }

    char model_dir[MAX_OSPATH];
    if (!dlss_nr_caps_probed || dlss_nr_caps.bestTier == FFX_VK_DLSS_NR_TIER_UNAVAILABLE) {
        dlss_nr_publish_status(dlss_nr_caps.reason[0] ? dlss_nr_caps.reason : "unavailable: unsupported GPU");
    } else if (!locate_model_dir(model_dir, sizeof(model_dir))) {
        dlss_nr_publish_status("unavailable: missing baseq2/dlss_models/*.bin");
    } else {
        dlss_nr_publish_status(va("off (ready: %s)", ffxVkDlssNrTierName(dlss_nr_caps.bestTier)));
    }

    dlss_nr_init_failed = false;
    dlss_nr_reset_next = true;
    return VK_SUCCESS;
}

VkResult vkpt_dlss_nr_destroy(void)
{
    dlss_nr_destroy_context();
    return VK_SUCCESS;
}

void vkpt_dlss_nr_record_cmd_buffer(VkCommandBuffer cmd_buf)
{
    const FfxVkNeuralRenderModeId want_mode_id = cvar_flt_dlss_nr
        ? ffxVkNeuralRenderKeyToMode(cvar_flt_dlss_nr->string)
        : FFX_VK_NR_OFF;
    if (want_mode_id == FFX_VK_NR_OFF) {
        if (dlss_nr_ctx) {
            dlss_nr_destroy_context();
            char model_dir[MAX_OSPATH];
            if (dlss_nr_caps_probed && dlss_nr_caps.bestTier != FFX_VK_DLSS_NR_TIER_UNAVAILABLE &&
                locate_model_dir(model_dir, sizeof(model_dir))) {
                dlss_nr_publish_status(va("off (ready: %s)", ffxVkDlssNrTierName(dlss_nr_caps.bestTier)));
            } else {
                dlss_nr_publish_status("off");
            }
        }
        dlss_nr_init_failed = false;
        return;
    }

    if (qvk.frame_menu_mode || !cmd_buf ||
        qvk.images[VKPT_IMG_TAA_OUTPUT] == VK_NULL_HANDLE ||
        qvk.images_views[VKPT_IMG_TAA_OUTPUT] == VK_NULL_HANDLE) {
        return;
    }

    if (!dlss_nr_caps_probed ||
        dlss_nr_caps.bestTier == FFX_VK_DLSS_NR_TIER_UNAVAILABLE) {
        return;
    }

    const uint32_t display_w = qvk.extent_taa_output.width;
    const uint32_t display_h = qvk.extent_taa_output.height;
    if (display_w == 0 || display_h == 0) {
        return;
    }

    float want_scale = cvar_flt_dlss_nr_scale ? cvar_flt_dlss_nr_scale->value : 0.0f;
    if (!isfinite(want_scale) || want_scale <= 0.0f) {
        want_scale = 0.0f; /* Auto: 0.5 on Generic Wave32, 1.0 on CoopMat */
    } else if (want_scale < 0.25f) {
        want_scale = 0.25f;
    } else if (want_scale > 1.0f) {
        want_scale = 1.0f;
    }

    const bool want_temporal =
        (!cvar_flt_dlss_nr_temporal || cvar_flt_dlss_nr_temporal->integer != 0) &&
        qvk.images[VKPT_IMG_FLAT_MOTION] != VK_NULL_HANDLE &&
        qvk.images_views[VKPT_IMG_FLAT_MOTION] != VK_NULL_HANDLE;

    const int want_mode = (int)want_mode_id;
    int want_tier = cvar_flt_dlss_nr_tier
        ? ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_TIER, cvar_flt_dlss_nr_tier->string)
        : (int)FFX_VK_DLSS_NR_TIER_AUTO;
    if (want_tier == FFX_VK_DLSS_NR_TIER_COOPMAT_FP8 && !dlss_nr_caps.supportsCoopMatFp8)
        want_tier = FFX_VK_DLSS_NR_TIER_AUTO;
    else if (want_tier == FFX_VK_DLSS_NR_TIER_COOPMAT_FP16 && !dlss_nr_caps.supportsCoopMatFp16)
        want_tier = FFX_VK_DLSS_NR_TIER_AUTO;
    else if (want_tier == FFX_VK_DLSS_NR_TIER_GENERIC_WAVE32 && !dlss_nr_caps.supportsGenericWave32)
        want_tier = FFX_VK_DLSS_NR_TIER_AUTO;

    if (dlss_nr_init_failed &&
        dlss_nr_failed_mode == want_mode &&
        dlss_nr_failed_tier == want_tier &&
        fabsf(dlss_nr_failed_scale - want_scale) < 0.001f &&
        dlss_nr_failed_temporal == want_temporal) {
        return;
    }

    if (!dlss_nr_ctx ||
        dlss_nr_ctx_mode != want_mode ||
        dlss_nr_ctx_tier != want_tier ||
        dlss_nr_ctx_width != display_w ||
        dlss_nr_ctx_height != display_h ||
        fabsf(dlss_nr_ctx_scale - want_scale) >= 0.001f ||
        dlss_nr_ctx_temporal != want_temporal) {
        dlss_nr_destroy_context();

        char model_dir[MAX_OSPATH];
        if (!locate_model_dir(model_dir, sizeof(model_dir))) {
            Com_WPrintf("DLSS 5 NR: model pack (CC_SILVER_AARDWOLD.bin / CC_SMALL_FP8.bin) not found under dlss_models/; disabling.\n");
            dlss_nr_init_failed = true;
            dlss_nr_failed_mode = want_mode;
            dlss_nr_failed_tier = want_tier;
            dlss_nr_failed_scale = want_scale;
            dlss_nr_failed_temporal = want_temporal;
            dlss_nr_publish_status("unavailable: missing baseq2/dlss_models/*.bin");
            return;
        }

        char shader_dir[MAX_OSPATH];
        const bool have_override_shaders = locate_shader_dir(shader_dir, sizeof(shader_dir));

        FfxVkDlssNrCreateInfo ci;
        memset(&ci, 0, sizeof(ci));
        ci.instance = qvk.instance;
        ci.physicalDevice = qvk.physical_device;
        ci.device = qvk.device;
        ci.queue = qvk.queue_graphics;
        ci.queueFamilyIndex = (uint32_t)qvk.queue_idx_graphics;
        ci.displayWidth = display_w;
        ci.displayHeight = display_h;
        ci.modelScale = want_scale;
        ci.modelDir = model_dir;
        ci.shaderDir = have_override_shaders ? shader_dir : NULL;
        ci.model = (want_mode == FFX_VK_NR_SMALL_FP8)
            ? FFX_VK_DLSS_NR_MODEL_SMALL_FP8 : FFX_VK_DLSS_NR_MODEL_AUTO;
        ci.preferredTier = (FfxVkDlssNrTier)want_tier;
        ci.enableTemporal = want_temporal;
        ci.enableBufferDeviceAddress = true;

        char err[256] = {0};
        VkResult cr = ffxVkDlssNrCreate(&ci, &dlss_nr_ctx, err, sizeof(err));
        if (cr != VK_SUCCESS || !dlss_nr_ctx) {
            Com_WPrintf("DLSS 5 NR: context creation failed (%s): %s\n",
                        qvk_result_to_string(cr), err[0] ? err : "unknown error");
            dlss_nr_ctx = NULL;
            dlss_nr_init_failed = true;
            dlss_nr_failed_mode = want_mode;
            dlss_nr_failed_tier = want_tier;
            dlss_nr_failed_scale = want_scale;
            dlss_nr_failed_temporal = want_temporal;
            dlss_nr_publish_status(va("failed: %s", err[0] ? err : qvk_result_to_string(cr)));
            return;
        }

        dlss_nr_init_failed = false;
        dlss_nr_ctx_mode = want_mode;
        dlss_nr_ctx_tier = want_tier;
        dlss_nr_ctx_width = display_w;
        dlss_nr_ctx_height = display_h;
        dlss_nr_ctx_scale = want_scale;
        dlss_nr_ctx_temporal = want_temporal;
        dlss_nr_reset_next = true;

        uint32_t mw = 0, mh = 0;
        ffxVkDlssNrGetModelExtent(dlss_nr_ctx, &mw, &mh);
        const char *tier_name = ffxVkDlssNrTierName(ffxVkDlssNrGetActiveTier(dlss_nr_ctx));
        Com_Printf("DLSS 5 NR active: tier=%s display=%ux%u model=%ux%u temporal=%s\n",
                   tier_name, display_w, display_h, mw, mh,
                   want_temporal ? "on" : "off");
        dlss_nr_publish_status(va("active: %s (%ux%u, %s)", tier_name, mw, mh,
                                  want_temporal ? "temporal" : "spatial"));
    }

    float intensity = cvar_flt_dlss_nr_intensity ? cvar_flt_dlss_nr_intensity->value : 1.0f;
    if (!isfinite(intensity)) {
        intensity = 1.0f;
    } else if (intensity < 0.0f) {
        intensity = 0.0f;
    } else if (intensity > 1.0f) {
        intensity = 1.0f;
    }

    int style_val = cvar_flt_dlss_nr_style
        ? ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_STYLE, cvar_flt_dlss_nr_style->string)
        : (int)FFX_VK_DLSS_NR_STYLE_DEFAULT;
    if (style_val < (int)FFX_VK_DLSS_NR_STYLE_DEFAULT ||
        style_val > (int)FFX_VK_DLSS_NR_STYLE_CINEMATIC) {
        style_val = (int)FFX_VK_DLSS_NR_STYLE_DEFAULT;
    }

    const bool reset_history = dlss_nr_reset_next ||
                               (qvk.frame_counter <= 1) ||
                               (qvk.frame_counter > dlss_nr_last_frame + 1);

    IMAGE_BARRIER(cmd_buf,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL);

    FfxVkDlssNrDispatchDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.commandBuffer = cmd_buf;
    desc.colorInput = qvk.images[VKPT_IMG_TAA_OUTPUT];
    desc.colorInputView = qvk.images_views[VKPT_IMG_TAA_OUTPUT];
    desc.colorOutput = qvk.images[VKPT_IMG_TAA_OUTPUT];
    desc.colorOutputView = qvk.images_views[VKPT_IMG_TAA_OUTPUT];
    desc.colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    desc.inputLayout = VK_IMAGE_LAYOUT_GENERAL;
    desc.outputLayout = VK_IMAGE_LAYOUT_GENERAL;
    desc.inputIsLinear = true;

    if (want_temporal) {
        desc.motionImage = qvk.images[VKPT_IMG_FLAT_MOTION];
        desc.motionView = qvk.images_views[VKPT_IMG_FLAT_MOTION];
        desc.motionFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
        desc.motionLayout = VK_IMAGE_LAYOUT_GENERAL;
        desc.motionWidth = qvk.extent_render.width;
        desc.motionHeight = qvk.extent_render.height;
        desc.motionScaleX = 1.0f;
        desc.motionScaleY = 1.0f;
        desc.useTemporal = true;
    }

    desc.intensity = intensity;
    desc.style = (FfxVkDlssNrStyle)style_val;
    desc.reset = reset_history;

    VkResult dr = ffxVkDlssNrDispatch(dlss_nr_ctx, &desc);
    if (dr != VK_SUCCESS) {
        Com_WPrintf("DLSS 5 NR: dispatch failed (%s)\n", qvk_result_to_string(dr));
        dlss_nr_reset_next = true;
    } else {
        dlss_nr_reset_next = false;
        dlss_nr_last_frame = qvk.frame_counter;
    }

    IMAGE_BARRIER(cmd_buf,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL);
}

#else

VkResult vkpt_dlss_nr_initialize(void)
{
    return VK_SUCCESS;
}

VkResult vkpt_dlss_nr_destroy(void)
{
    return VK_SUCCESS;
}

void vkpt_dlss_nr_record_cmd_buffer(VkCommandBuffer cmd_buf)
{
    (void)cmd_buf;
}

#endif /* VKPT_FSR3 */

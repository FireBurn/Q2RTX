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

#ifdef VKPT_UNIVERSAL_SCALERS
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

static UsVkNrContext *dlss_nr_ctx = NULL;
static UsVkNrCapabilities dlss_nr_caps;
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
    const char *env_dir = getenv("USVK_DLSS_NR_MODEL_DIR");
    if (!has_nr_model_pack(env_dir))
        env_dir = getenv("FFX_VK_DLSS_NR_MODEL_DIR");
    if (has_nr_model_pack(env_dir)) {
        Q_strlcpy(out_dir, env_dir, out_size);
        return true;
    }

    const char *shared = vkpt_upscaler_shared_folder("dlss_models");
    if (has_nr_model_pack(shared)) {
        Q_strlcpy(out_dir, shared, out_size);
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

static void dlss_nr_build_eval_inputs(UsVkGpuCapabilities *out_caps,
                                        UsVkInstalledAssets *out_assets)
{
    *out_caps = qvk.usvk_caps;
    memset(out_assets, 0, sizeof(*out_assets));

    out_caps->supportsDlssNrWave32 &= dlss_nr_caps_probed && dlss_nr_caps.supportsWave32SwMma;
    out_caps->supportsDlssNrCoopMatFp16 &= dlss_nr_caps_probed && dlss_nr_caps.supportsCoopMatFp16;
    out_caps->supportsDlssNrCoopMatFp8 &= dlss_nr_caps_probed && dlss_nr_caps.supportsCoopMatFp8;

    char model_dir[MAX_OSPATH];
    if (locate_model_dir(model_dir, sizeof(model_dir))) {
        out_assets->hasNrFullModel = file_exists_in_dir(model_dir, "CC_SILVER_AARDWOLD.bin");
        out_assets->hasNrCompactFp8Model = file_exists_in_dir(model_dir, "CC_SMALL_FP8.bin");
    }
    if (vkpt_upscaler_is_fetching()) /* the menu should not undo a choice that is about to work */
        out_assets->hasNrFullModel = out_assets->hasNrCompactFp8Model = true;
}

static uint32_t build_choice_mask_and_summary(
    const UsVkChoiceAvailability *avail,
    size_t count,
    const char *(*name_fn)(int idx),
    char *out_summary,
    size_t summary_size)
{
    uint32_t mask = 0u;
    size_t pos = 0;

    if (out_summary && summary_size)
        out_summary[0] = '\0';

    for (size_t i = 0; i < count && i < 32; ++i) {
        if (avail[i].available) {
            mask |= (1u << (unsigned)i);
        } else if (avail[i].reason[0] && out_summary && summary_size > pos + 4) {
            const char *label = name_fn ? name_fn((int)i) : NULL;
            int n = Q_snprintf(out_summary + pos, summary_size - pos,
                               "%s%s%s%s",
                               pos ? "; " : "",
                               label ? label : "",
                               label ? ": " : "",
                               avail[i].reason);
            if (n > 0)
                pos += min((size_t)n, summary_size - pos - 1);
        }
    }
    return mask;
}

static const char *nr_mode_label(int idx)
{
    const UsVkNrDescriptor *d = usvkNrGetDescriptor((UsVkNrModeId)idx);
    return d ? d->label : NULL;
}

static const char *nr_tier_label(int idx)
{
    return usvkNrGetTierName((UsVkNrTier)idx);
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

    UsVkGpuCapabilities eval_caps;
    UsVkInstalledAssets eval_assets;
    UsVkChoiceAvailability mode_avail[USVK_NR_MODE_COUNT];
    UsVkChoiceAvailability tier_avail[USVK_NR_TIER_COUNT];
    dlss_nr_build_eval_inputs(&eval_caps, &eval_assets);
    usvkEvaluateDlssNrOptions(&eval_caps, &eval_assets, mode_avail, USVK_NR_MODE_COUNT, tier_avail, USVK_NR_TIER_COUNT);

    char mode_summary[256] = "";
    char tier_summary[256] = "";
    const uint32_t mode_mask = build_choice_mask_and_summary(
        mode_avail, USVK_NR_MODE_COUNT, nr_mode_label, mode_summary, sizeof(mode_summary));
    const uint32_t tier_mask = build_choice_mask_and_summary(
        tier_avail, USVK_NR_TIER_COUNT, nr_tier_label, tier_summary, sizeof(tier_summary));

    Cvar_SetInteger(cvar_flt_dlss_nr_available, (int)mode_mask, FROM_CODE);
    Cvar_SetInteger(cvar_flt_dlss_nr_tiers_available, (int)tier_mask, FROM_CODE);

    char combined[512] = "";
    if (mode_summary[0] && tier_summary[0]) {
        Q_snprintf(combined, sizeof(combined), "%s; %s", mode_summary, tier_summary);
    } else if (mode_summary[0]) {
        Q_strlcpy(combined, mode_summary, sizeof(combined));
    } else if (tier_summary[0]) {
        Q_strlcpy(combined, tier_summary, sizeof(combined));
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
        if (file_exists_in_dir(candidate, "passes/nr_prep_in.spv")) {
            Q_strlcpy(out_dir, candidate, out_size);
            return true;
        }
    }
    if (sys_basedir && sys_basedir->string[0]) {
        Q_snprintf(candidate, sizeof(candidate), "%s/%s/dlss_nr_shaders",
                   sys_basedir->string, BASEGAME);
        if (file_exists_in_dir(candidate, "passes/nr_prep_in.spv")) {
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
        usvkNrDestroy(dlss_nr_ctx);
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
        const char *canon_mode = usvkNrGetKey(
            usvkNrGetModeByKey(cvar_flt_dlss_nr->string));
        if (Q_stricmp(cvar_flt_dlss_nr->string, canon_mode) != 0)
            Cvar_SetByVar(cvar_flt_dlss_nr, canon_mode, FROM_CODE);
        const char *canon_style = usvkNrOptionValueToKey(
            USVK_NR_OPTION_STYLE,
            usvkNrOptionKeyToValue(USVK_NR_OPTION_STYLE, cvar_flt_dlss_nr_style->string));
        if (canon_style && Q_stricmp(cvar_flt_dlss_nr_style->string, canon_style) != 0)
            Cvar_SetByVar(cvar_flt_dlss_nr_style, canon_style, FROM_CODE);
        const char *canon_tier = usvkNrOptionValueToKey(
            USVK_NR_OPTION_TIER,
            usvkNrOptionKeyToValue(USVK_NR_OPTION_TIER, cvar_flt_dlss_nr_tier->string));
        if (canon_tier && Q_stricmp(cvar_flt_dlss_nr_tier->string, canon_tier) != 0)
            Cvar_SetByVar(cvar_flt_dlss_nr_tier, canon_tier, FROM_CODE);
    }

    if (!dlss_nr_caps_probed && qvk.instance != VK_NULL_HANDLE &&
        qvk.physical_device != VK_NULL_HANDLE) {
        memset(&dlss_nr_caps, 0, sizeof(dlss_nr_caps));
        usvkNrQueryCapabilities(qvk.instance, qvk.physical_device, &dlss_nr_caps);
        dlss_nr_caps.supportsCoopMatFp8 &=
            qvk.usvk_caps.supportsDlssNrCoopMatFp8;
        dlss_nr_caps.supportsCoopMatFp16 &=
            qvk.usvk_caps.supportsDlssNrCoopMatFp16;
        dlss_nr_caps.supportsWave32SwMma &=
            qvk.usvk_caps.supportsDlssNrWave32;
        if (dlss_nr_caps.supportsCoopMatFp8)
            dlss_nr_caps.recommendedTier = USVK_NR_TIER_COOPMAT_FP8;
        else if (dlss_nr_caps.supportsCoopMatFp16)
            dlss_nr_caps.recommendedTier = USVK_NR_TIER_COOPMAT_FP16;
        else if (dlss_nr_caps.supportsWave32SwMma)
            dlss_nr_caps.recommendedTier = USVK_NR_TIER_WAVE32_SW;
        else
            dlss_nr_caps.recommendedTier = USVK_NR_TIER_AUTO;
        dlss_nr_caps_probed = true;
        if (!dlss_nr_caps_logged) {
            dlss_nr_caps_logged = true;
            if (dlss_nr_caps.supportsWave32SwMma) {
                Com_Printf("DLSS 5 NR capability: %s (fp8=%s, fp16=%s, wave32=%s)\n",
                           usvkNrGetTierName(dlss_nr_caps.recommendedTier),
                           dlss_nr_caps.supportsCoopMatFp8 ? "yes" : "no",
                           dlss_nr_caps.supportsCoopMatFp16 ? "yes" : "no",
                           dlss_nr_caps.supportsWave32SwMma ? "yes" : "no");
            } else {
                Com_Printf("DLSS 5 NR capability: unavailable (%s)\n",
                           dlss_nr_caps.reason[0] ? dlss_nr_caps.reason : "unsupported device");
            }
        }
    }

    vkpt_dlss_nr_files_changed();
    return VK_SUCCESS;
}

void vkpt_dlss_nr_files_changed(void)
{
    char model_dir[MAX_OSPATH];
    if (!cvar_flt_dlss_nr)
        return;
    if (dlss_nr_ctx) {
        dlss_nr_publish_status(NULL);
        return;
    }
    if (!dlss_nr_caps_probed || !dlss_nr_caps.supportsWave32SwMma) {
        dlss_nr_publish_status(dlss_nr_caps.reason[0] ? dlss_nr_caps.reason : "unavailable: unsupported GPU");
    } else if (!locate_model_dir(model_dir, sizeof(model_dir))) {
        dlss_nr_publish_status("unavailable: its files are not here");
    } else {
        dlss_nr_publish_status(va("off (ready: %s)", usvkNrGetTierName(dlss_nr_caps.recommendedTier)));
    }

    dlss_nr_init_failed = false;
    dlss_nr_reset_next = true;
}

VkResult vkpt_dlss_nr_destroy(void)
{
    dlss_nr_destroy_context();
    return VK_SUCCESS;
}

bool vkpt_dlss_nr_is_requested(void)
{
    cvar_t *upscaler_cvar = Cvar_FindVar("flt_upscaler");
    return upscaler_cvar &&
        usvkScalerGetIdByKey(upscaler_cvar->string) == USVK_SCALER_DLSS5;
}

void vkpt_dlss_nr_record_cmd_buffer(VkCommandBuffer cmd_buf)
{
    const bool dlss5_selected = vkpt_dlss_nr_is_requested();
    if (cvar_flt_dlss_nr) {
        const char *want_str = dlss5_selected ? "auto" : "off";
        if (Q_stricmp(cvar_flt_dlss_nr->string, want_str) != 0)
            Cvar_SetByVar(cvar_flt_dlss_nr, want_str, FROM_CODE);
    }
    const UsVkNrModeId want_mode_id = dlss5_selected
        ? USVK_NR_AUTO
        : USVK_NR_OFF;
    if (want_mode_id == USVK_NR_OFF) {
        if (dlss_nr_ctx) {
            dlss_nr_destroy_context();
            char model_dir[MAX_OSPATH];
            if (dlss_nr_caps_probed && dlss_nr_caps.supportsWave32SwMma &&
                locate_model_dir(model_dir, sizeof(model_dir))) {
                dlss_nr_publish_status(va("off (ready: %s)", usvkNrGetTierName(dlss_nr_caps.recommendedTier)));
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

    if (!dlss_nr_caps_probed || !dlss_nr_caps.supportsWave32SwMma) {
        return;
    }

    const uint32_t display_w = qvk.extent_taa_output.width;
    const uint32_t display_h = qvk.extent_taa_output.height;
    if (display_w == 0 || display_h == 0) {
        return;
    }

    float want_scale = cvar_flt_dlss_nr_scale ? cvar_flt_dlss_nr_scale->value : 0.0f;
    if (!isfinite(want_scale) || want_scale <= 0.0f) {
        want_scale = 0.0f; /* Auto: 0.5 on Wave32 SW, 1.0 on CoopMat */
    } else if (want_scale < 0.25f) {
        want_scale = 0.25f;
    } else if (want_scale > 1.0f) {
        want_scale = 1.0f;
    }

    const bool want_temporal =
        (!cvar_flt_dlss_nr_temporal ||
         usvkNrOptionKeyToValue(USVK_NR_OPTION_TEMPORAL, cvar_flt_dlss_nr_temporal->string) != 0) &&
        qvk.images[VKPT_IMG_FLAT_MOTION] != VK_NULL_HANDLE &&
        qvk.images_views[VKPT_IMG_FLAT_MOTION] != VK_NULL_HANDLE;

    const int want_mode = (int)want_mode_id;
    int want_tier = cvar_flt_dlss_nr_tier
        ? usvkNrOptionKeyToValue(USVK_NR_OPTION_TIER, cvar_flt_dlss_nr_tier->string)
        : (int)USVK_NR_TIER_AUTO;
    if (want_tier == USVK_NR_TIER_COOPMAT_FP8 && !dlss_nr_caps.supportsCoopMatFp8)
        want_tier = USVK_NR_TIER_AUTO;
    else if (want_tier == USVK_NR_TIER_COOPMAT_FP16 && !dlss_nr_caps.supportsCoopMatFp16)
        want_tier = USVK_NR_TIER_AUTO;
    else if (want_tier == USVK_NR_TIER_WAVE32_SW && !dlss_nr_caps.supportsWave32SwMma)
        want_tier = USVK_NR_TIER_AUTO;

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
            if (vkpt_upscaler_is_fetching()) {
                const char *status = "getting its files, then it starts by itself";
                if (strcmp(cvar_flt_dlss_nr_reason->string, status) != 0)
                    dlss_nr_publish_status(status);
                return;
            }
            Com_WPrintf("DLSS 5: its files are not here. They are downloaded at the start if flt_fetch_models is 1.\n");
            dlss_nr_init_failed = true;
            dlss_nr_failed_mode = want_mode;
            dlss_nr_failed_tier = want_tier;
            dlss_nr_failed_scale = want_scale;
            dlss_nr_failed_temporal = want_temporal;
            dlss_nr_publish_status("unavailable: its files are not here");
            return;
        }

        char shader_dir[MAX_OSPATH];
        const bool have_override_shaders = locate_shader_dir(shader_dir, sizeof(shader_dir));

        UsVkNrCreateInfo ci;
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
        ci.model = (UsVkNrModeId)want_mode;
        ci.preferredTier = (UsVkNrTier)want_tier;
        ci.enableTemporal = want_temporal;
        ci.enableBufferDeviceAddress = qvk.usvk_caps.supportsBufferDeviceAddress;

        char err[256] = {0};
        UsVkResult cr = usvkNrCreate(&ci, &dlss_nr_ctx, err, sizeof(err));
        if (cr != USVK_OK || !dlss_nr_ctx) {
            Com_WPrintf("DLSS 5 NR: context creation failed (%s): %s\n",
                        usvkResultToString(cr), err[0] ? err : "unknown error");
            dlss_nr_ctx = NULL;
            dlss_nr_init_failed = true;
            dlss_nr_failed_mode = want_mode;
            dlss_nr_failed_tier = want_tier;
            dlss_nr_failed_scale = want_scale;
            dlss_nr_failed_temporal = want_temporal;
            dlss_nr_publish_status(va("failed: %s", err[0] ? err : usvkResultToString(cr)));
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
        usvkNrGetModelExtent(dlss_nr_ctx, &mw, &mh);
        const char *tier_name = usvkNrGetTierName(usvkNrGetActiveTier(dlss_nr_ctx));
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
        ? usvkNrOptionKeyToValue(USVK_NR_OPTION_STYLE, cvar_flt_dlss_nr_style->string)
        : (int)USVK_NR_STYLE_DEFAULT;
    if (style_val < (int)USVK_NR_STYLE_DEFAULT ||
        style_val > (int)USVK_NR_STYLE_CINEMATIC) {
        style_val = (int)USVK_NR_STYLE_DEFAULT;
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

    UsVkNrDispatchDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.commandBuffer = cmd_buf;
    desc.colorInput = qvk.images[VKPT_IMG_TAA_OUTPUT];
    desc.colorInputView = qvk.images_views[VKPT_IMG_TAA_OUTPUT];
    desc.colorOutput = qvk.images[VKPT_IMG_TAA_OUTPUT];
    desc.colorOutputView = qvk.images_views[VKPT_IMG_TAA_OUTPUT];
    desc.inputLayout = VK_IMAGE_LAYOUT_GENERAL;
    desc.outputLayout = VK_IMAGE_LAYOUT_GENERAL;
    desc.inputIsLinear = true;
    /* The HDR tone mapper outputs scRGB with EV 0 at tm_hdr_peak_nits. */
    if (qvk.surf_is_hdr)
        desc.whiteLevel = vkpt_refdef.uniform_buffer.tm_hdr_peak_nits / 80.0f;

    if (want_temporal) {
        desc.motionImage = qvk.images[VKPT_IMG_FLAT_MOTION];
        desc.motionFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
        desc.motionLayout = VK_IMAGE_LAYOUT_GENERAL;
        desc.motionWidth = qvk.extent_render.width;
        desc.motionHeight = qvk.extent_render.height;
        desc.motionTextureWidth = qvk.extent_screen_images.width;
        desc.motionTextureHeight = qvk.extent_screen_images.height;
        desc.motionScaleX = 1.0f;
        desc.motionScaleY = 1.0f;
        desc.useTemporal = true;
    }

    desc.intensity = intensity;
    desc.style = (UsVkNrStyle)style_val;
    desc.reset = reset_history;

    UsVkResult dr = usvkNrDispatch(dlss_nr_ctx, &desc);
    if (dr != USVK_OK) {
        Com_WPrintf("DLSS 5 NR: dispatch failed (%s)\n", usvkResultToString(dr));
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

void vkpt_dlss_nr_files_changed(void)
{
}

bool vkpt_dlss_nr_is_requested(void)
{
    return false;
}

void vkpt_dlss_nr_record_cmd_buffer(VkCommandBuffer cmd_buf)
{
    (void)cmd_buf;
}

#endif /* VKPT_UNIVERSAL_SCALERS */

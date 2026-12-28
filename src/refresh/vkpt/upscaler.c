/*
Copyright (C) 2026 Q2RTX contributors.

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

/*
 * Native Vulkan upscaler & frame-generation integration backed directly by
 * UniversalScalers-Vulkan. No scaler is named here: the library says which there are, what they need and
 * why one cannot run.
 */

#include "vkpt.h"
#include "shader/constants.h"
#include "system/system.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── Cvars ───────────────────────────────────────────────────────────────── */

cvar_t *cvar_flt_upscaler = NULL;
static cvar_t *cvar_flt_fetch_models = NULL;
static bool fetching;

cvar_t *cvar_flt_upscaler_active = NULL;
cvar_t *cvar_flt_upscaler_reason = NULL;

cvar_t *cvar_flt_frame_generation_active = NULL;
cvar_t *cvar_flt_frame_generation_reason = NULL;
cvar_t *cvar_flt_frame_generation_rendered_fps = NULL;
cvar_t *cvar_flt_frame_generation_generated_fps = NULL;
cvar_t *cvar_flt_frame_generation_debug_capture = NULL;
cvar_t *cvar_flt_temporal_debug_view = NULL;

#ifdef VKPT_UNIVERSAL_SCALERS
#include "refresh/scaler_cvars.h"

/* ── Engine Asset Loader (VFS + filesystem) ──────────────────────────────── */

static bool read_disk_file(const char *path, uint8_t **out_bytes, size_t *out_size)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return false;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return false;
    }
    long len = ftell(f);
    if (len <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return false;
    }
    uint8_t *buf = malloc((size_t)len);
    if (!buf) {
        fclose(f);
        return false;
    }
    size_t read_bytes = fread(buf, 1, (size_t)len, f);
    fclose(f);
    if (read_bytes != (size_t)len) {
        free(buf);
        return false;
    }
    *out_bytes = buf;
    *out_size = read_bytes;
    return true;
}

static bool disk_file_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return false;
    fclose(f);
    return true;
}

static bool q2_asset_read(void *user_data, const char *relative_path,
                          uint8_t **out_bytes, size_t *out_size)
{
    (void)user_data;
    if (!relative_path || !*relative_path || !out_bytes || !out_size)
        return false;
    *out_bytes = NULL;
    *out_size = 0;

    char path[MAX_OSPATH];
    if (fs_gamedir[0]) {
        Q_snprintf(path, sizeof(path), "%s/%s", fs_gamedir, relative_path);
        if (read_disk_file(path, out_bytes, out_size))
            return true;
    }
    if (sys_basedir && sys_basedir->string[0]) {
        Q_snprintf(path, sizeof(path), "%s/%s/%s", sys_basedir->string, BASEGAME, relative_path);
        if (read_disk_file(path, out_bytes, out_size))
            return true;
    }
    Q_snprintf(path, sizeof(path), "%s/%s", BASEGAME, relative_path);
    if (read_disk_file(path, out_bytes, out_size))
        return true;

    void *vfs_buf = NULL;
    int vfs_len = FS_LoadFile(relative_path, &vfs_buf);
    if (vfs_len > 0 && vfs_buf) {
        uint8_t *copy = malloc((size_t)vfs_len);
        if (copy) {
            memcpy(copy, vfs_buf, (size_t)vfs_len);
            *out_bytes = copy;
            *out_size = (size_t)vfs_len;
        }
        FS_FreeFile(vfs_buf);
        return copy != NULL;
    }
    return false;
}

static void q2_asset_free(void *user_data, uint8_t *bytes)
{
    (void)user_data;
    free(bytes);
}

static bool q2_asset_exists(void *user_data, const char *relative_path)
{
    (void)user_data;
    if (!relative_path || !*relative_path)
        return false;

    char path[MAX_OSPATH];
    if (fs_gamedir[0]) {
        Q_snprintf(path, sizeof(path), "%s/%s", fs_gamedir, relative_path);
        if (disk_file_exists(path))
            return true;
    }
    if (sys_basedir && sys_basedir->string[0]) {
        Q_snprintf(path, sizeof(path), "%s/%s/%s", sys_basedir->string, BASEGAME, relative_path);
        if (disk_file_exists(path))
            return true;
    }
    Q_snprintf(path, sizeof(path), "%s/%s", BASEGAME, relative_path);
    if (disk_file_exists(path))
        return true;

    return FS_LoadFile(relative_path, NULL) > 0;
}

static UsVkAssetLoader q2_asset_loader = {
    .userData = NULL,
    .readBinary = q2_asset_read,
    .freeBinary = q2_asset_free,
    .fileExists = q2_asset_exists,
};

static UsVkAssets *shared_assets = NULL;
static cvar_t *option_cvars[USVK_MAX_OPTIONS];
static cvar_t *cvar_flt_scaler_available = NULL;
static cvar_t *cvar_flt_scaler_missing = NULL;

static const UsVkAssetLoader *asset_loader(void)
{
    return shared_assets ? usvkAssetsGetLoader(shared_assets) : &q2_asset_loader;
}

/* ── Upscaler & Frame-Generation State ───────────────────────────────────── */

typedef struct UpscalerConfigKey {
    UsVkSettings settings;
    uint32_t display_w;
    uint32_t display_h;
    bool hdr;
} UpscalerConfigKey;

static UsVkUpscalerContext *upscaler_ctx = NULL;
static UpscalerConfigKey upscaler_ctx_key;
static UsVkUpscalerStatus upscaler_status;
static bool upscaler_reset_next = true;
static bool upscaler_has_failed_key = false;
static UpscalerConfigKey upscaler_failed_key;
static char upscaler_failed_reason[256] = "";
static uint64_t upscaler_last_frame = 0;
static uint64_t upscaler_frame_ids[MAX_FRAMES_IN_FLIGHT];

static UsVkInstalledAssets cached_assets;
static bool cached_assets_valid = false;

static UsVkFrameGenContext *framegen_ctx = NULL;
static bool framegen_ctx_ok = false;
/* Why the last attempt failed, and for what; the same attempt is not repeated. */
static char framegen_failure[128];
static VkExtent2D framegen_failure_size;
static UsVkFrameGenBackend framegen_failure_backend;
static bool framegen_reset_next = true;
static uint32_t framegen_ctx_dw = 0;
static uint32_t framegen_ctx_dh = 0;
static bool framegen_ctx_hdr = false;
static UsVkFrameGenBackend framegen_ctx_backend;
static uint64_t framegen_frame_ids[MAX_FRAMES_IN_FLIGHT];

static unsigned fg_low_rate_frames = 0;
static unsigned fg_recovery_frames = 0;
static bool fg_rate_blocked = false;
static uint64_t fg_last_rate_frame_id = 0;
static bool fg_rate_frame_seen = false;
static bool fg_rate_admitted_previous_frame = false;
static float fg_enable_baseline_fps = 0.0f;
static float fg_active_input_fps = 0.0f;
static float fg_recovery_required_fps = 0.0f;
static float fg_recovery_input_fps = 0.0f;

/* ── Cvar Helpers ────────────────────────────────────────────────────────── */

static UsVkSettings current_settings(void)
{
    UsVkSettings settings;
    usvkSettingsInit(&settings, cvar_flt_upscaler ? cvar_flt_upscaler->string : NULL);
    for (int i = 0; i < USVK_MAX_OPTIONS; ++i) {
        if (option_cvars[i])
            usvkSettingsSet(&settings, (UsVkScalerOptionId)i, option_cvars[i]->string);
    }
    return settings;
}

static UsVkScalerStage requested_stage(void)
{
    return cvar_flt_upscaler
        ? usvkScalerGetStage(usvkScalerGetIdByKey(cvar_flt_upscaler->string)) : USVK_STAGE_NONE;
}

static bool frame_generation_cvar_enabled(void)
{
    return current_settings().values[USVK_OPTION_FRAME_GEN] != 0.0f;
}

static void refresh_asset_probe(void);

/* Any scaler can feed any frame generator: depth and motion come from the renderer. */
static bool select_framegen_backend(UsVkFrameGenBackend *out_backend, const char **out_why)
{
    if (!cached_assets_valid)
        refresh_asset_probe();
    const UsVkSettings settings = current_settings();
    return usvkSelectFrameGen(&qvk.usvk_caps, &cached_assets, &settings, out_backend, out_why);
}

static UsVkFrameGenBackend requested_framegen_backend(void)
{
    UsVkFrameGenBackend backend;
    (void)select_framegen_backend(&backend, NULL);
    return backend;
}

static bool config_key_equal(const UpscalerConfigKey *a, const UpscalerConfigKey *b)
{
    return a->display_w == b->display_w && a->display_h == b->display_h && a->hdr == b->hdr &&
        !usvkSettingsNeedNewUpscaler(&a->settings, &b->settings);
}

static void refresh_asset_probe(void)
{
    usvkProbeInstalledAssets(asset_loader(), &cached_assets);
    cached_assets_valid = true;
}

/* ── Capability & Status Publishing ──────────────────────────────────────── */

static void publish_scaler_availability(void)
{
    static char last_state[512];
    if (!cvar_flt_scaler_available)
        return;
    if (!cached_assets_valid)
        refresh_asset_probe();

    /* Files on their way count as here, or the menu would undo a choice that is about to work. */
    const UsVkInstalledAssets *assets = fetching ? NULL : &cached_assets;
    const UsVkSettings settings = current_settings();
    char text[512];
    usvkDescribeUnavailable(&qvk.usvk_caps, assets, &settings, text, sizeof(text));
    if (strcmp(cvar_flt_scaler_missing->string, text) != 0)
        Cvar_SetByVar(cvar_flt_scaler_missing, text, FROM_CODE);

    /* The rest changes only with the files. */
    Q_snprintf(text, sizeof(text), "%d", fetching);
    for (size_t i = 0; !fetching && i < sizeof(cached_assets); ++i)
        Q_strlcat(text, ((const char *)&cached_assets)[i] ? "1" : "0", sizeof(text));
    if (cvar_flt_scaler_available->integer && !strcmp(last_state, text))
        return;
    Q_strlcpy(last_state, text, sizeof(last_state));

    uint32_t mask = 0u;
    for (uint32_t i = 0; i < usvkScalerGetCount() && i < 32u; ++i) {
        if (usvkCheckScalerSupport(&qvk.usvk_caps, assets, (UsVkScalerId)i, NULL))
            mask |= 1u << i;
        usvkDescribeScaler(&qvk.usvk_caps, assets, (UsVkScalerId)i, text, sizeof(text));
        Cvar_SetByVar(Cvar_Get(scaler_reason_cvar((UsVkScalerId)i), "", CVAR_ROM | CVAR_NOARCHIVE), text, FROM_CODE);
    }
    Cvar_SetInteger(cvar_flt_scaler_available, (int)mask, FROM_CODE);

    for (uint32_t i = 0; i < usvkScalerOptionGetCount() && i < USVK_MAX_OPTIONS; ++i) {
        UsVkChoiceAvailability avail[32];
        const uint32_t count = usvkEvaluateOption(&qvk.usvk_caps, assets, (UsVkScalerOptionId)i, avail, 32u);
        mask = 0u;
        for (uint32_t c = 0; c < count && c < 32u; ++c)
            mask |= avail[c].available ? 1u << c : 0u;
        if (count)
            Cvar_SetInteger(Cvar_Get(scaler_option_available_cvar((UsVkScalerOptionId)i), "0",
                                     CVAR_ROM | CVAR_NOARCHIVE), (int)mask, FROM_CODE);
    }
}

static void publish_upscaler_status(UsVkScalerId active, const char *reason)
{
    static int last_active = -1;
    static char last_reason[256];

    const char *active_key = usvkScalerGetKey(active);
    const char *text = (reason && reason[0]) ? reason : "off";

    if (cvar_flt_upscaler_active)
        Cvar_SetByVar(cvar_flt_upscaler_active, active_key, FROM_CODE);
    if (cvar_flt_upscaler_reason)
        Cvar_SetByVar(cvar_flt_upscaler_reason, text, FROM_CODE);

    if (last_active != (int)active || strcmp(last_reason, text) != 0) {
        Com_Printf("Upscaler: %s\n", text);
        last_active = (int)active;
        Q_strlcpy(last_reason, text, sizeof(last_reason));
    }
}

/* ── Context Lifecycle ───────────────────────────────────────────────────── */

static void destroy_upscaler_context(void)
{
    if (upscaler_ctx) {
        if (qvk.device != VK_NULL_HANDLE)
            vkDeviceWaitIdle(qvk.device);
        usvkUpscalerDestroy(upscaler_ctx);
        upscaler_ctx = NULL;
    }
    memset(&upscaler_ctx_key, 0, sizeof(upscaler_ctx_key));
    memset(&upscaler_status, 0, sizeof(upscaler_status));
    memset(upscaler_frame_ids, 0, sizeof(upscaler_frame_ids));
    upscaler_reset_next = true;
}

/* Makes the upscaler that the settings ask for, unless it is there already or has failed before. */
static bool upscaler_ensure_context(VkExtent2D display)
{
    UpscalerConfigKey want = {
        .settings = current_settings(),
        .display_w = display.width,
        .display_h = display.height,
        .hdr = qvk.surf_is_hdr != 0,
    };

    if (!want.display_w || !want.display_h || qvk.device == VK_NULL_HANDLE)
        return false;
    if (upscaler_ctx && config_key_equal(&upscaler_ctx_key, &want))
        return true;
    if (upscaler_has_failed_key && config_key_equal(&upscaler_failed_key, &want))
        return false;

    destroy_upscaler_context();

    UsVkUpscalerCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.instance = qvk.instance;
    ci.physicalDevice = qvk.physical_device;
    ci.device = qvk.device;
    ci.graphicsQueue = qvk.queue_graphics;
    ci.queueFamilyIndex = (uint32_t)qvk.queue_idx_graphics;
    ci.settings = &want.settings;
    ci.maxRenderExtent = (UsVkExtent2D){ want.display_w, want.display_h };
    ci.maxOutputExtent = (UsVkExtent2D){ want.display_w, want.display_h };
    ci.colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    ci.flags = USVK_UPSCALER_FLAG_HDR_INPUT | USVK_UPSCALER_FLAG_ENABLE_SHARPENING;
    ci.frameSlots = MAX_FRAMES_IN_FLIGHT;
    ci.assetLoader = asset_loader();
    ci.capabilities = &qvk.usvk_caps;
    char error[200];
    ci.errorText = error;
    ci.errorTextSize = sizeof(error);

    const UsVkResult res = usvkUpscalerCreate(&ci, &upscaler_ctx);
    if (res != USVK_OK) {
        upscaler_ctx = NULL;
        upscaler_has_failed_key = true;
        upscaler_failed_key = want;
        if (fetching)
            Q_strlcpy(upscaler_failed_reason, "getting its files, then it starts by itself", sizeof(upscaler_failed_reason));
        else
            Q_snprintf(upscaler_failed_reason, sizeof(upscaler_failed_reason), "fallback: %s", error);
        return false;
    }

    upscaler_ctx_key = want;
    upscaler_has_failed_key = false;
    (void)usvkUpscalerGetStatus(upscaler_ctx, &upscaler_status);

    uint64_t dev_bytes = 0;
    (void)usvkUpscalerGetMemoryUsage(upscaler_ctx, &dev_bytes, NULL);
    Com_Printf("Upscaler ready: %s (%ux%u%s)\n", upscaler_status.reason, want.display_w, want.display_h,
               dev_bytes ? va(", %.2f MiB VRAM", (double)dev_bytes / (1024.0 * 1024.0)) : "");
    return true;
}

static bool upscaler_frame_is_eligible(void)
{
    if (qvk.device_count != 1 ||
        vkpt_refdef.uniform_buffer.pt_projection != PROJECTION_RECTILINEAR)
        return false;
    if (!qvk.extent_render.width || !qvk.extent_render.height ||
        qvk.extent_render.width > qvk.extent_unscaled.width ||
        qvk.extent_render.height > qvk.extent_unscaled.height)
        return false;
    return true;
}

/* True if the upscaler takes the place of the game's own anti-aliasing in this frame. */
static bool resolve_upscaler(UsVkScalerId *out_active, const char **out_reason)
{
    const UsVkScalerStage stage = requested_stage();
    const char *reason;
    UsVkScalerId active = USVK_SCALER_OFF;
    bool ok = false;

    if (stage == USVK_STAGE_NONE) {
        if (upscaler_ctx)
            destroy_upscaler_context();
        upscaler_has_failed_key = false;
        reason = "off";
    } else if (stage == USVK_STAGE_AFTER_TONE_MAPPING) {
        /* vkpt_upscaler_do_after_tone_mapping makes this one. */
        const bool running = upscaler_ctx &&
            usvkScalerGetStage(upscaler_status.activeScaler) == USVK_STAGE_AFTER_TONE_MAPPING;
        active = usvkScalerGetIdByKey(cvar_flt_upscaler->string);
        reason = running ? upscaler_status.reason : upscaler_has_failed_key ? upscaler_failed_reason : "starting";
    } else if (!upscaler_ensure_context(qvk.extent_unscaled)) {
        reason = upscaler_has_failed_key ? upscaler_failed_reason : "fallback: upscaler unavailable";
    } else if (!upscaler_frame_is_eligible()) {
        reason = qvk.device_count != 1
            ? "fallback: multi-GPU device group unsupported"
            : "fallback: non-rectilinear projection";
    } else {
        active = upscaler_status.activeScaler;
        reason = upscaler_status.reason;
        ok = true;
    }
    if (out_active)
        *out_active = active;
    if (out_reason)
        *out_reason = reason;
    return ok;
}

/* ── Image Helpers ───────────────────────────────────────────────────────── */

static UsVkImage make_temporal_usvk_image(const VkptTemporalImage *src, VkImageLayout current_layout)
{
    UsVkImage img;
    memset(&img, 0, sizeof(img));
    if (!src)
        return img;
    img.image = src->image;
    img.view = src->view;
    img.vkFormat = src->format;
    img.format = usvkVkFormatToSurfaceFormat(src->format);
    img.extent = (UsVkExtent2D){ src->allocation_extent.width, src->allocation_extent.height };
    img.mipLevels = 1u;
    img.layout = usvkVkLayoutToImageLayout(current_layout);
    return img;
}

static UsVkImage make_screen_usvk_image(unsigned image_index, VkExtent2D extent, VkFormat format)
{
    UsVkImage img;
    memset(&img, 0, sizeof(img));
    img.image = qvk.images[image_index];
    img.view = qvk.images_views[image_index];
    img.vkFormat = format;
    img.format = usvkVkFormatToSurfaceFormat(format);
    img.extent = (UsVkExtent2D){ extent.width, extent.height };
    img.mipLevels = 1u;
    img.layout = USVK_IMAGE_LAYOUT_GENERAL;
    return img;
}

static UsVkFrameGenImage make_fg_image(
    unsigned int image_index, VkExtent2D extent, VkImageLayout layout)
{
    UsVkFrameGenImage result;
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

static UsVkFrameGenImage make_fg_temporal_image(const VkptTemporalImage *image)
{
    UsVkFrameGenImage result;
    memset(&result, 0, sizeof(result));
    result.image = image->image;
    result.format = image->format;
    result.width = image->allocation_extent.width;
    result.height = image->allocation_extent.height;
    result.layout = VK_IMAGE_LAYOUT_GENERAL;
    result.usage = image->usage;
    return result;
}

static void copy_upscaled_output_to_taa(
    VkCommandBuffer cmd_buf, const VkptTemporalFrame *frame)
{
    VkImageSubresourceRange color_range = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    VkImageCopy copy = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .extent = { frame->display_size.width, frame->display_size.height, 1 }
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

/* ── Frame Generation Lifecycle ─────────────────── */

static void destroy_frame_generation_context(void)
{
    if (framegen_ctx) {
        if (qvk.device != VK_NULL_HANDLE)
            vkDeviceWaitIdle(qvk.device);
        usvkFrameGenDestroy(framegen_ctx);
        framegen_ctx = NULL;
    }
    framegen_ctx_ok = false;
    framegen_ctx_dw = 0;
    framegen_ctx_dh = 0;
    framegen_ctx_hdr = false;
    memset(framegen_frame_ids, 0, sizeof(framegen_frame_ids));
    framegen_reset_next = true;
}

static VkResult create_frame_generation_context(void)
{
    destroy_frame_generation_context();

    if (!qvk.physical_device || !qvk.device ||
        !qvk.extent_unscaled.width || !qvk.extent_unscaled.height)
        return VK_NOT_READY;

    if (!cached_assets_valid)
        refresh_asset_probe();

    UsVkFrameGenBackend backend;
    const char *fg_why = NULL;
    if (!select_framegen_backend(&backend, &fg_why)) {
        framegen_ctx_ok = false;
        Com_WPrintf("Frame generation (%s): unavailable (%s)\n",
                    usvkFrameGenGetBackendName(backend), fg_why ? fg_why : "unsupported");
        return VK_NOT_READY;
    }
    if (framegen_failure[0] && framegen_failure_backend == backend &&
        framegen_failure_size.width == qvk.extent_unscaled.width &&
        framegen_failure_size.height == qvk.extent_unscaled.height)
        return VK_NOT_READY;
    framegen_failure[0] = 0;

    UsVkFrameGenCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.physicalDevice = qvk.physical_device;
    ci.device = qvk.device;
    ci.maxRenderWidth = qvk.extent_unscaled.width;
    ci.maxRenderHeight = qvk.extent_unscaled.height;
    ci.displayWidth = qvk.extent_unscaled.width;
    ci.displayHeight = qvk.extent_unscaled.height;
    ci.colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    ci.flags = USVK_FRAMEGEN_FLAG_LINEAR_COLOR;
    ci.backend = backend;
    ci.assetLoader = asset_loader();

    UsVkResult res = usvkFrameGenCreate(&ci, &framegen_ctx);
    if (res != USVK_OK || !framegen_ctx) {
        framegen_ctx = NULL;
        framegen_ctx_ok = false;
        Q_snprintf(framegen_failure, sizeof(framegen_failure), "unavailable: %s at %ux%u: %s",
                   usvkFrameGenGetBackendName(backend), qvk.extent_unscaled.width, qvk.extent_unscaled.height,
                   res == USVK_ERROR_UNSUPPORTED ? "output size not supported" : usvkResultToString(res));
        framegen_failure_size = qvk.extent_unscaled;
        framegen_failure_backend = backend;
        return VK_NOT_READY;
    }

    framegen_ctx_ok = true;
    framegen_ctx_dw = qvk.extent_unscaled.width;
    framegen_ctx_dh = qvk.extent_unscaled.height;
    framegen_ctx_hdr = (qvk.surf_is_hdr != 0);
    framegen_ctx_backend = backend;
    framegen_reset_next = true;
    return VK_SUCCESS;
}

static void frame_generation_publish_logical_rate(float input_fps, bool active)
{
    char rendered_text[32];
    char generated_text[32];
    uint32_t mult = vkpt_upscaler_frame_generation_multiplier();

    Q_snprintf(rendered_text, sizeof(rendered_text), "%.1f", input_fps);
    Q_snprintf(generated_text, sizeof(generated_text), "%.1f",
               active ? input_fps * (float)mult : 0.0f);
    if (cvar_flt_frame_generation_rendered_fps)
        Cvar_SetByVar(cvar_flt_frame_generation_rendered_fps, rendered_text, FROM_CODE);
    if (cvar_flt_frame_generation_generated_fps)
        Cvar_SetByVar(cvar_flt_frame_generation_generated_fps, generated_text, FROM_CODE);
}

static bool frame_generation_rate_is_eligible(void)
{
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    const float minimum_fps = current_settings().values[USVK_OPTION_FRAME_GEN_MIN_FPS];

    if (minimum_fps <= 0.0f) {
        if (frame && frame->frame_time_ms > 0.0f && frame->frame_time_ms <= 1000.0f &&
            (!fg_rate_frame_seen || fg_last_rate_frame_id != frame->frame_id)) {
            fg_last_rate_frame_id = frame->frame_id;
            fg_rate_frame_seen = true;
            frame_generation_publish_logical_rate(1000.0f / frame->frame_time_ms,
                fg_rate_admitted_previous_frame);
        }
        fg_low_rate_frames = 0;
        fg_recovery_frames = 0;
        fg_rate_blocked = false;
        fg_enable_baseline_fps = 0.0f;
        fg_active_input_fps = 0.0f;
        fg_recovery_required_fps = 0.0f;
        fg_recovery_input_fps = 0.0f;
        return true;
    }

    if (!frame || frame->frame_time_ms <= 0.0f || frame->frame_time_ms > 1000.0f)
        return !fg_rate_blocked;

    if (fg_rate_frame_seen && fg_last_rate_frame_id == frame->frame_id)
        return !fg_rate_blocked;
    fg_last_rate_frame_id = frame->frame_id;
    fg_rate_frame_seen = true;

    const float input_fps = 1000.0f / frame->frame_time_ms;
    const bool was_active = fg_rate_admitted_previous_frame;
    frame_generation_publish_logical_rate(input_fps, was_active);

    if (!fg_rate_blocked) {
        if (was_active) {
            fg_active_input_fps = fg_active_input_fps > 0.0f
                ? fg_active_input_fps * 0.75f + input_fps * 0.25f
                : input_fps;
        } else {
            fg_enable_baseline_fps = input_fps;
            fg_active_input_fps = 0.0f;
        }
        if (input_fps < minimum_fps) {
            fg_recovery_frames = 0;
            if (++fg_low_rate_frames >= 4u) {
                fg_rate_blocked = true;
                fg_recovery_input_fps = 0.0f;
                fg_recovery_required_fps = Q_clipf(minimum_fps * 4.0f,
                    minimum_fps + 2.0f, 240.0f);
                if (fg_enable_baseline_fps > 0.0f && fg_active_input_fps > 0.0f) {
                    const float active_fraction = fg_active_input_fps / fg_enable_baseline_fps;
                    if (active_fraction > 0.1f && active_fraction < 1.0f) {
                        const float measured = Q_clipf(
                            minimum_fps / active_fraction + 2.0f,
                            minimum_fps + 2.0f, 240.0f);
                        if (measured > fg_recovery_required_fps)
                            fg_recovery_required_fps = measured;
                    }
                }
            }
        } else {
            fg_low_rate_frames = 0;
        }
    } else {
        fg_recovery_input_fps = fg_recovery_input_fps > 0.0f
            ? fg_recovery_input_fps * 0.75f + input_fps * 0.25f
            : input_fps;
        if (input_fps >= fg_recovery_required_fps) {
            fg_low_rate_frames = 0;
            if (++fg_recovery_frames >= 8u) {
                fg_recovery_frames = 0;
                fg_rate_blocked = false;
                fg_enable_baseline_fps = fg_recovery_input_fps;
                fg_active_input_fps = 0.0f;
                fg_recovery_required_fps = 0.0f;
            }
        } else {
            fg_recovery_frames = 0;
        }
    }
    return !fg_rate_blocked;
}

#endif /* VKPT_UNIVERSAL_SCALERS */

/* ── Public Engine Interface ─────────────────────────────────────────────── */

void vkpt_upscaler_init_cvars(void)
{
    if (cvar_flt_upscaler)
        return;

    cvar_flt_upscaler               = Cvar_Get("flt_upscaler", "off", CVAR_ARCHIVE);
    cvar_flt_fetch_models           = Cvar_Get("flt_fetch_models", "1", CVAR_ARCHIVE);
    cvar_flt_upscaler_active        = Cvar_Get("flt_upscaler_active", "off", CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_upscaler_reason        = Cvar_Get("flt_upscaler_reason", "off", CVAR_ROM | CVAR_NOARCHIVE);

    cvar_flt_frame_generation_active           = Cvar_Get("flt_frame_generation_active", "0", CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_frame_generation_reason           = Cvar_Get("flt_frame_generation_reason", "off", CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_frame_generation_rendered_fps     = Cvar_Get("flt_frame_generation_rendered_fps", "0", CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_frame_generation_generated_fps    = Cvar_Get("flt_frame_generation_generated_fps", "0", CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_frame_generation_debug_capture    = Cvar_Get("flt_frame_generation_debug_capture", "0", CVAR_NOARCHIVE);
    cvar_t *stale_debug_view = Cvar_FindVar("flt_temporal_debug_view");
    const bool reset_stale_debug_view = stale_debug_view &&
        (stale_debug_view->flags & CVAR_ARCHIVE) != 0;
    cvar_flt_temporal_debug_view = Cvar_Get("flt_temporal_debug_view", "0", CVAR_NOARCHIVE);
    if (reset_stale_debug_view && cvar_flt_temporal_debug_view->integer != 0)
        Cvar_SetByVar(cvar_flt_temporal_debug_view, "0", FROM_CODE);

#ifdef VKPT_UNIVERSAL_SCALERS
    cvar_flt_scaler_available = Cvar_Get("flt_scaler_available", "0", CVAR_ROM | CVAR_NOARCHIVE);
    cvar_flt_scaler_missing = Cvar_Get("flt_scaler_missing", "", CVAR_ROM | CVAR_NOARCHIVE);

    const UsVkScalerId scaler = usvkScalerGetIdByKey(cvar_flt_upscaler->string);
    if (Q_stricmp(cvar_flt_upscaler->string, usvkScalerGetKey(scaler)) != 0)
        Cvar_SetByVar(cvar_flt_upscaler, usvkScalerGetKey(scaler), FROM_CODE);

    for (uint32_t i = 0; i < usvkScalerOptionGetCount() && i < USVK_MAX_OPTIONS; ++i) {
        const UsVkScalerOptionId option = (UsVkScalerOptionId)i;
        char name[64], text[32];
        scaler_option_cvar(option, name, text);
        /* What the menu kept, for an option that had another name in the renderer before. */
        const cvar_t *kept = Cvar_FindVar(scaler_menu_cvar(scaler, option));
        option_cvars[i] = Cvar_Get(name, kept ? kept->string : text, CVAR_ARCHIVE);
    }
    const UsVkSettings settings = current_settings();
    for (int i = 0; i < USVK_MAX_OPTIONS; ++i) {
        char text[32];
        if (!option_cvars[i])
            continue;
        usvkSettingsGetText(&settings, (UsVkScalerOptionId)i, text, sizeof(text));
        if (strcmp(option_cvars[i]->string, text) != 0)
            Cvar_SetByVar(option_cvars[i], text, FROM_CODE);
    }
#endif
}

void vkpt_upscaler_on_change(xchanged_t changed)
{
    cvar_flt_upscaler->changed = changed;
#ifdef VKPT_UNIVERSAL_SCALERS
    for (int i = 0; i < USVK_MAX_OPTIONS; ++i) {
        if (option_cvars[i])
            option_cvars[i]->changed = changed;
    }
#endif
}

void vkpt_upscaler_request_reset(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    upscaler_reset_next = true;
    framegen_reset_next = true;
    fg_low_rate_frames = 0;
    fg_recovery_frames = 0;
    fg_rate_blocked = false;
    fg_rate_frame_seen = false;
    fg_rate_admitted_previous_frame = false;
    fg_enable_baseline_fps = 0.0f;
    fg_active_input_fps = 0.0f;
    fg_recovery_required_fps = 0.0f;
    fg_recovery_input_fps = 0.0f;
#endif
}

#ifdef VKPT_UNIVERSAL_SCALERS
static void open_assets(void)
{
    char setup_dir[MAX_OSPATH], adopt_dir[MAX_OSPATH];
    Q_snprintf(setup_dir, sizeof(setup_dir), "%s/" BASEGAME "/tools/universal-scalers", sys_basedir->string);
    // Where versions before 2.1 of the library had them.
    Q_snprintf(adopt_dir, sizeof(adopt_dir), "%s/" BASEGAME,
               sys_homedir->string[0] ? sys_homedir->string : sys_basedir->string);
    Q_snprintf(q2_asset_loader.rootDir, sizeof(q2_asset_loader.rootDir), "%s/" BASEGAME, sys_basedir->string);
    const UsVkAssetsInfo info = {
        .application = "q2rtx",
        .ownFiles = &q2_asset_loader,
        .setupDir = setup_dir,
        .adoptDir = adopt_dir,
    };
    const UsVkResult result = usvkAssetsOpen(&info, &shared_assets);
    if (result != USVK_OK)
        Com_WPrintf("Upscaler files: the shared folder cannot be used (%s)\n", usvkResultToString(result));
}

static void fetch_missing_models(void)
{
    if (!cvar_flt_fetch_models->integer || !usvkAssetsNeedFetch(shared_assets, &qvk.usvk_caps))
        return;
    const UsVkResult result = usvkAssetsFetch(shared_assets, &qvk.usvk_caps);
    if (result == USVK_OK) {
        fetching = true;
        Com_Printf("Upscaler files: preparing in the background. Set flt_fetch_models 0 to prevent this.\n");
        publish_scaler_availability();
    } else
        Com_WPrintf("Upscaler files: usvk-setup, which prepares them, does not start (%s)\n", usvkResultToString(result));
}

// True once, when there may be new files.
static bool poll_models(void)
{
    char line[256];
    UsVkFetchState state;
    while ((state = usvkAssetsPoll(shared_assets, line, sizeof(line))) == USVK_FETCH_RUNNING && line[0])
        Com_Printf("%s\n", line);
    fetching = state == USVK_FETCH_RUNNING;
    if (state == USVK_FETCH_FAILED)
        Com_WPrintf("Upscaler files: not everything could be prepared. This is tried again at the next start.\n");
    return state == USVK_FETCH_DONE || state == USVK_FETCH_FAILED;
}

#endif

VkResult vkpt_upscaler_initialize(void)
{
    vkpt_upscaler_init_cvars();
#ifdef VKPT_UNIVERSAL_SCALERS
    Com_Printf("UniversalScalers-Vulkan %s\n", usvkGetLibraryDescription());
    open_assets();
    refresh_asset_probe();
    publish_scaler_availability();
    fetch_missing_models();
#endif
    return VK_SUCCESS;
}

VkResult vkpt_upscaler_destroy(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    destroy_frame_generation_context();
    destroy_upscaler_context();
    usvkAssetsClose(shared_assets);
    shared_assets = NULL;
    upscaler_has_failed_key = false;
#endif
    return VK_SUCCESS;
}

VkResult vkpt_upscaler_create_pipelines(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    refresh_asset_probe();
    (void)resolve_upscaler(NULL, NULL);
    framegen_failure[0] = 0;
    if (vkpt_upscaler_frame_generation_is_requested() &&
        (!framegen_ctx_ok ||
         framegen_ctx_backend != requested_framegen_backend() ||
         framegen_ctx_dw != qvk.extent_unscaled.width ||
         framegen_ctx_dh != qvk.extent_unscaled.height ||
         framegen_ctx_hdr != (qvk.surf_is_hdr != 0))) {
        (void)create_frame_generation_context();
    }
    publish_scaler_availability();
#endif
    return VK_SUCCESS;
}

VkResult vkpt_upscaler_destroy_pipelines(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    destroy_frame_generation_context();
    destroy_upscaler_context();
#endif
    return VK_SUCCESS;
}

bool vkpt_upscaler_is_requested(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    return requested_stage() != USVK_STAGE_NONE;
#else
    return false;
#endif
}

bool vkpt_upscaler_is_after_tone_mapping(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    return requested_stage() == USVK_STAGE_AFTER_TONE_MAPPING;
#else
    return false;
#endif
}

bool vkpt_upscaler_is_enabled(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    UsVkScalerId active = USVK_SCALER_OFF;
    const char *reason = "off";
    bool enabled = resolve_upscaler(&active, &reason);
    publish_scaler_availability();
    publish_upscaler_status(active, reason);
    return enabled;
#else
    return false;
#endif
}

bool vkpt_upscaler_uses_unified_drs(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    return requested_stage() == USVK_STAGE_BEFORE_TONE_MAPPING &&
           current_settings().values[USVK_OPTION_QUALITY] == (float)USVK_QUALITY_CUSTOM;
#else
    return false;
#endif
}

bool vkpt_upscaler_get_exact_render_extent(VkExtent2D display_extent, VkExtent2D *out_extent)
{
    if (!out_extent || !display_extent.width || !display_extent.height)
        return false;
#ifdef VKPT_UNIVERSAL_SCALERS
    const UsVkSettings settings = current_settings();
    const UsVkQualityPreset quality = (UsVkQualityPreset)settings.values[USVK_OPTION_QUALITY];
    if (requested_stage() != USVK_STAGE_BEFORE_TONE_MAPPING || quality == USVK_QUALITY_CUSTOM)
        return false;
    UsVkExtent2D render_ext = { 0, 0 };
    if (usvkUpscalerGetExactRenderExtent(settings.scaler, quality, 1.0f,
            (UsVkExtent2D){ display_extent.width, display_extent.height }, &render_ext)) {
        out_extent->width = render_ext.width;
        out_extent->height = render_ext.height;
        return true;
    }
#endif
    return false;
}

int vkpt_upscaler_requested_render_scale(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    const UsVkQualityPreset quality = (UsVkQualityPreset)current_settings().values[USVK_OPTION_QUALITY];
    if (requested_stage() != USVK_STAGE_BEFORE_TONE_MAPPING || quality == USVK_QUALITY_CUSTOM)
        return 0;
    const float factor = usvkQualityPresetGetUpscaleFactor(quality);
    if (factor <= 1.0f)
        return 100;
    return (int)Q_clip(lroundf(100.0f / factor), 25, 100);
#else
    return 0;
#endif
}

bool vkpt_upscaler_needs_upscale(void)
{
    return false;
}

uint32_t vkpt_upscaler_jitter_phase_count(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    if (!vkpt_upscaler_is_enabled() || !upscaler_ctx)
        return 0u;
    if (!(upscaler_status.traits & USVK_TRAIT_JITTER))
        return 0u;
    int32_t phases = usvkUpscalerGetJitterPhaseCount(
        upscaler_status.activeScaler, qvk.extent_render.width, qvk.extent_unscaled.width);
    return phases > 0 ? (uint32_t)phases : 0u;
#else
    return 0u;
#endif
}

void vkpt_upscaler_update_ubo(QVKUniformBuffer_t *ubo)
{
    (void)ubo;
}

bool vkpt_upscaler_debug_select(VkImageView *image_view, VkExtent2D *extent,
    VkptTemporalDebugView *view, char *reason, size_t reason_size)
{
    if (reason && reason_size)
        reason[0] = '\0';
    if (!image_view || !extent || !view || !cvar_flt_temporal_debug_view)
        return false;

    *view = (VkptTemporalDebugView)cvar_flt_temporal_debug_view->integer;
#ifdef VKPT_UNIVERSAL_SCALERS
    if (*view == VKPT_TEMPORAL_DEBUG_FRAMEGEN_OUTPUT) {
        if (!framegen_ctx_ok || !framegen_ctx) {
            if (reason && reason_size)
                Q_snprintf(reason, reason_size,
                           "analytical frame-generation output is unavailable");
            return false;
        }
        *image_view = qvk.images_views[VKPT_IMG_FSR_FRAMEGEN_OUTPUT];
        *extent = qvk.extent_unscaled;
        return *image_view && extent->width && extent->height;
    }
    if (*view == VKPT_TEMPORAL_DEBUG_FSR_RECONSTRUCTED) {
        if (!vkpt_upscaler_is_enabled()) {
            if (reason && reason_size)
                Q_snprintf(reason, reason_size,
                           "no active temporal upscaler output");
            return false;
        }
        *image_view = qvk.images_views[VKPT_IMG_FSR_EASU_OUTPUT];
        *extent = qvk.extent_taa_images;
        return *image_view && extent->width && extent->height;
    }
#endif
    if (reason && reason_size)
        Q_snprintf(reason, reason_size, "upscaler debug view unavailable");
    return false;
}

VkResult vkpt_upscaler_do(VkCommandBuffer cmd_buf)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    UsVkScalerId active = USVK_SCALER_OFF;
    if (!resolve_upscaler(&active, NULL) || !upscaler_ctx)
        return VK_SUCCESS;

    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    const uint32_t traits = upscaler_status.traits;
    const bool needs_motion = (traits & USVK_TRAIT_MOTION_VECTORS) != 0u;
    const bool needs_view_z = (traits & USVK_TRAIT_VIEW_DEPTH) != 0u;
    const bool needs_depth = needs_view_z || (traits & USVK_TRAIT_DEVICE_DEPTH) != 0u;
    const bool needs_masks = (traits & USVK_TRAIT_REACTIVE_MASKS) != 0u;
    uint32_t required_inputs = VKPT_TEMPORAL_INPUT_SCENE_COLOR;
    if (needs_motion)
        required_inputs |= VKPT_TEMPORAL_INPUT_MOTION_VECTORS;
    if (needs_depth)
        required_inputs |= needs_view_z ? VKPT_TEMPORAL_INPUT_VIEW_Z : VKPT_TEMPORAL_INPUT_DEVICE_DEPTH;
    if (needs_masks) {
        required_inputs |= VKPT_TEMPORAL_INPUT_REACTIVE_MASK |
                           VKPT_TEMPORAL_INPUT_TRANSPARENCY_AND_COMPOSITION_MASK;
    }

    char temporal_reason[128];
    if (!vkpt_temporal_validate_current_frame(required_inputs,
            temporal_reason, sizeof(temporal_reason)) ||
        (needs_motion &&
         (!(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION) ||
          (needs_depth && !needs_view_z && frame->inputs.device_depth_description.convention !=
                         VKPT_TEMPORAL_DEPTH_DEVICE_ZERO_TO_ONE)))) {
        Com_WPrintf("Upscaler: temporal inputs rejected: %s\n",
                    temporal_reason[0] ? temporal_reason : "unsupported projection/depth contract");
        upscaler_reset_next = true;
        return VK_NOT_READY;
    }

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);

    const VkptTemporalImage *depth_input = needs_view_z
        ? &frame->inputs.view_z
        : &frame->inputs.device_depth;
    const VkptTemporalImage *provider_inputs[] = {
        &frame->inputs.scene_color,
        needs_motion ? &frame->inputs.motion_vectors : NULL,
        needs_depth ? depth_input : NULL,
        needs_masks ? &frame->inputs.reactive_mask : NULL,
        needs_masks ? &frame->inputs.transparency_and_composition_mask : NULL,
    };
    VkImageSubresourceRange color_range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    for (size_t i = 0; i < q_countof(provider_inputs); ++i) {
        const VkptTemporalImage *input = provider_inputs[i];
        if (!input)
            continue;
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

    const bool preserve_drs_history = (traits & USVK_TRAIT_KEEPS_HISTORY_ON_RESIZE) &&
        frame->reset_reasons == VKPT_TEMPORAL_RESET_RENDER_SIZE_CHANGED &&
        frame->previous_render_size.width != 0 &&
        frame->previous_render_size.height != 0;

    UsVkUpscalerDispatchDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.commandBuffer = cmd_buf;
    desc.color = make_temporal_usvk_image(&frame->inputs.scene_color, VK_IMAGE_LAYOUT_GENERAL);
    if (needs_depth)
        desc.depth = make_temporal_usvk_image(depth_input, VK_IMAGE_LAYOUT_GENERAL);
    if (needs_motion)
        desc.motionVectors = make_temporal_usvk_image(&frame->inputs.motion_vectors, VK_IMAGE_LAYOUT_GENERAL);
    if (needs_masks) {
        desc.reactiveMask = make_temporal_usvk_image(&frame->inputs.reactive_mask, VK_IMAGE_LAYOUT_GENERAL);
        desc.transparencyAndComposition = make_temporal_usvk_image(
            &frame->inputs.transparency_and_composition_mask, VK_IMAGE_LAYOUT_GENERAL);
    }
    desc.output = make_screen_usvk_image(VKPT_IMG_FSR_EASU_OUTPUT,
        qvk.extent_taa_images, VK_FORMAT_R16G16B16A16_SFLOAT);

    desc.renderSize = (UsVkExtent2D){ frame->render_size.width, frame->render_size.height };
    desc.outputSize = (UsVkExtent2D){ frame->display_size.width, frame->display_size.height };
    desc.jitterOffset = (UsVkFloat2){
        -frame->camera.jitter_render_pixels[0],
        -frame->camera.jitter_render_pixels[1]
    };
    desc.motionVectorScale = (UsVkFloat2){
        frame->inputs.motion_description.to_render_pixels[0] != 0.0f
            ? frame->inputs.motion_description.to_render_pixels[0]
            : (float)frame->render_size.width,
        frame->inputs.motion_description.to_render_pixels[1] != 0.0f
            ? frame->inputs.motion_description.to_render_pixels[1]
            : (float)frame->render_size.height
    };
    desc.cameraNear = frame->camera.near_plane > 0.0f ? frame->camera.near_plane : 0.1f;
    desc.cameraFar = frame->camera.far_plane > desc.cameraNear ? frame->camera.far_plane : 10000.0f;
    desc.cameraFovVerticalRadians = frame->camera.vertical_fov_radians > 0.0f
        ? frame->camera.vertical_fov_radians : 1.0f;
    desc.viewSpaceToMeters = frame->camera.view_space_to_meters > 0.0f
        ? frame->camera.view_space_to_meters : 1.0f;
    desc.frameTimeMilliseconds = frame->frame_time_ms > 0.0f
        ? frame->frame_time_ms : 16.667f;
    desc.preExposure = (float)STORAGE_SCALE_HDR;
    const UsVkSettings settings = current_settings();
    desc.settings = &settings;
    desc.reset = upscaler_reset_next || (!frame->history_valid && !preserve_drs_history);
    desc.frameIndex = frame->frame_id ? frame->frame_id : (uint64_t)qvk.frame_counter + 1u;
    desc.frameSlot = qvk.current_frame_index;

    UsVkResult res = usvkUpscalerDispatch(upscaler_ctx, &desc);
    if (res != USVK_OK) {
        END_PERF_MARKER(cmd_buf, PROFILER_FSR);
        upscaler_reset_next = true;
        Com_WPrintf("Upscaler: dispatch failed (%s)\n", usvkResultToString(res));
        return VK_ERROR_UNKNOWN;
    }

    upscaler_frame_ids[qvk.current_frame_index] = desc.frameIndex;
    upscaler_reset_next = false;
    copy_upscaled_output_to_taa(cmd_buf, frame);
    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
    return VK_SUCCESS;
#else
    (void)cmd_buf;
    return VK_SUCCESS;
#endif
}

void vkpt_upscaler_do_after_tone_mapping(VkCommandBuffer cmd_buf)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    if (!vkpt_upscaler_is_after_tone_mapping() || qvk.frame_menu_mode || !upscaler_ensure_context(qvk.extent_taa_output))
        return;

    BEGIN_PERF_MARKER(cmd_buf, PROFILER_FSR);
    IMAGE_BARRIER(cmd_buf,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL);

    const UsVkSettings settings = current_settings();
    UsVkUpscalerDispatchDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.commandBuffer = cmd_buf;
    desc.color = make_screen_usvk_image(VKPT_IMG_TAA_OUTPUT, qvk.extent_taa_images, VK_FORMAT_R16G16B16A16_SFLOAT);
    desc.output = desc.color;
    desc.motionVectors = make_screen_usvk_image(VKPT_IMG_FLAT_MOTION, qvk.extent_screen_images, VK_FORMAT_R16G16B16A16_SFLOAT);
    desc.renderSize = (UsVkExtent2D){ qvk.extent_render.width, qvk.extent_render.height };
    desc.outputSize = (UsVkExtent2D){ qvk.extent_taa_output.width, qvk.extent_taa_output.height };
    /* The HDR tone mapper outputs scRGB with EV 0 at tm_hdr_peak_nits. */
    if (qvk.surf_is_hdr)
        desc.whiteLevel = vkpt_refdef.uniform_buffer.tm_hdr_peak_nits / 80.0f;
    desc.settings = &settings;
    desc.reset = upscaler_reset_next || qvk.frame_counter > upscaler_last_frame + 1u;
    desc.frameIndex = (uint64_t)qvk.frame_counter + 1u;
    desc.frameSlot = qvk.current_frame_index;

    const UsVkResult res = usvkUpscalerDispatch(upscaler_ctx, &desc);
    if (res != USVK_OK)
        Com_WPrintf("Upscaler: dispatch failed (%s)\n", usvkResultToString(res));
    upscaler_reset_next = res != USVK_OK;
    upscaler_last_frame = qvk.frame_counter;

    IMAGE_BARRIER(cmd_buf,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL);
    END_PERF_MARKER(cmd_buf, PROFILER_FSR);
#else
    (void)cmd_buf;
#endif
}

VkResult vkpt_upscaler_final_blit(VkCommandBuffer cmd_buf, bool warp)
{
    return vkpt_final_blit(cmd_buf, VKPT_IMG_TAA_OUTPUT,
                           qvk.extent_unscaled, false, warp);
}

void vkpt_upscaler_retire(uint32_t frame_slot)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    if (poll_models()) {
        refresh_asset_probe();
        publish_scaler_availability();
        upscaler_has_failed_key = false;
        framegen_failure[0] = 0;
        /* What runs may be a stand-in for what has now arrived. */
        destroy_upscaler_context();
    }
    if (frame_slot < MAX_FRAMES_IN_FLIGHT && upscaler_frame_ids[frame_slot] && upscaler_ctx) {
        (void)usvkUpscalerRetireFrame(upscaler_ctx, upscaler_frame_ids[frame_slot]);
        upscaler_frame_ids[frame_slot] = 0u;
    }
    vkpt_upscaler_frame_generation_retire(frame_slot);
#else
    (void)frame_slot;
#endif
}

uint32_t vkpt_upscaler_frame_generation_multiplier(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    const int most = (int)usvkFrameGenMaxMultiplier(requested_framegen_backend());
    return (uint32_t)Q_clip((int)current_settings().values[USVK_OPTION_FRAME_GEN_MULTIPLIER], 2, most);
#else
    return 2u;
#endif
}

const char *vkpt_upscaler_frame_generation_active_label(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    return va("%s active (%ux)", usvkFrameGenGetBackendName(framegen_ctx_backend),
              qvk.framegen_slot_count);
#else
    return "off";
#endif
}

const char *vkpt_upscaler_frame_generation_failure(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    if (framegen_failure[0])
        return framegen_failure;
#endif
    return "fallback: upscaler/frame-generation temporal contract unavailable";
}

void vkpt_upscaler_frame_generation_publish_idle_status(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    if (frame_generation_cvar_enabled()) {
        const char *why = NULL;
        if (!select_framegen_backend(NULL, &why)) {
            vkpt_upscaler_frame_generation_publish_status(false,
                why ? va("unavailable: %s", why) : "unavailable");
            return;
        }
    }
#endif
    vkpt_upscaler_frame_generation_publish_status(false, "off");
}

bool vkpt_upscaler_frame_generation_is_requested(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    if (!frame_generation_cvar_enabled())
        return false;
    if (cvar_flt_temporal_debug_view &&
        cvar_flt_temporal_debug_view->integer != VKPT_TEMPORAL_DEBUG_OFF)
        return false;
    return select_framegen_backend(NULL, NULL);
#else
    return false;
#endif
}

bool vkpt_upscaler_frame_generation_is_ready(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    if (!frame_generation_cvar_enabled())
        return false;
    if (cvar_flt_temporal_debug_view &&
        cvar_flt_temporal_debug_view->integer != VKPT_TEMPORAL_DEBUG_OFF)
        return false;
    if (!resolve_upscaler(NULL, NULL) && !vkpt_upscaler_is_after_tone_mapping())
        return false;
    const UsVkFrameGenBackend want_backend = requested_framegen_backend();

    return framegen_ctx_ok && framegen_ctx &&
           framegen_ctx_backend == want_backend &&
           framegen_ctx_dw == qvk.extent_unscaled.width &&
           framegen_ctx_dh == qvk.extent_unscaled.height &&
           qvk.extent_taa_output.width == qvk.extent_unscaled.width &&
           qvk.extent_taa_output.height == qvk.extent_unscaled.height;
#else
    return false;
#endif
}

bool vkpt_upscaler_frame_generation_prepare_present(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    if (!vkpt_upscaler_frame_generation_is_requested())
        return false;
    if (!frame_generation_rate_is_eligible()) {
        char reason[128];
        fg_rate_admitted_previous_frame = false;
        Q_snprintf(reason, sizeof(reason),
                   "fallback: rendered input below %.0f FPS threshold",
                   current_settings().values[USVK_OPTION_FRAME_GEN_MIN_FPS]);
        vkpt_upscaler_frame_generation_publish_status(false, reason);
        return false;
    }
    const bool need_create = !framegen_ctx_ok || !framegen_ctx ||
        framegen_ctx_backend != requested_framegen_backend() ||
        framegen_ctx_dw != qvk.extent_unscaled.width ||
        framegen_ctx_dh != qvk.extent_unscaled.height ||
        framegen_ctx_hdr != (qvk.surf_is_hdr != 0);
    if (need_create && create_frame_generation_context() != VK_SUCCESS) {
        fg_rate_admitted_previous_frame = false;
        return false;
    }
    fg_rate_admitted_previous_frame = vkpt_upscaler_frame_generation_is_ready();
    return fg_rate_admitted_previous_frame;
#else
    return false;
#endif
}

bool vkpt_upscaler_frame_generation_reset_pending(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    return framegen_reset_next || !frame || !frame->history_valid;
#else
    return false;
#endif
}

void vkpt_upscaler_frame_generation_publish_status(bool active, const char *reason)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    static int last_active = -1;
    static char last_reason[128];
    char active_text[8];

    if (!active) {
        framegen_reset_next = true;
        if (cvar_flt_frame_generation_generated_fps)
            Cvar_SetByVar(cvar_flt_frame_generation_generated_fps, "0", FROM_CODE);
        if (!frame_generation_cvar_enabled() &&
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
#else
    (void)active;
    (void)reason;
#endif
}

#ifdef VKPT_UNIVERSAL_SCALERS
static UsVkFrameGenDispatchDesc framegen_dispatch;

static VkResult dispatch_generated_frame(VkCommandBuffer cmd_buf, uint32_t slot, uint32_t slot_count)
{
    const VkImageSubresourceRange color_range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    framegen_dispatch.commandBuffer = cmd_buf;
    framegen_dispatch.interpolationPhase = (float)(slot + 1u) / (float)slot_count;
    const UsVkResult r = usvkFrameGenDispatch(framegen_ctx, &framegen_dispatch);
    if (r != USVK_OK) {
        framegen_reset_next = true;
        Com_WPrintf("Frame generation (%s): dispatch failed (%s)\n",
                    usvkFrameGenGetBackendName(framegen_ctx_backend), usvkResultToString(r));
        return VK_ERROR_UNKNOWN;
    }

    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        .image = qvk.images[VKPT_IMG_FSR_FRAMEGEN_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );
    return VK_SUCCESS;
}
#endif

VkResult vkpt_upscaler_frame_generation_record_slot(VkCommandBuffer cmd_buf,
    uint32_t slot, uint32_t slot_count)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    const VkImageSubresourceRange color_range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (!framegen_ctx)
        return VK_NOT_READY;
    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .image = qvk.images[VKPT_IMG_FSR_FRAMEGEN_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );
    return dispatch_generated_frame(cmd_buf, slot, slot_count);
#else
    (void)cmd_buf;
    (void)slot;
    (void)slot_count;
    return VK_NOT_READY;
#endif
}

VkResult vkpt_upscaler_frame_generation_record(VkCommandBuffer cmd_buf,
    uint32_t slot_count, bool *out_generated_frame_safe)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    const uint32_t required_inputs =
        VKPT_TEMPORAL_INPUT_MOTION_VECTORS |
        VKPT_TEMPORAL_INPUT_DEVICE_DEPTH;
    char temporal_reason[128];
    VkImageSubresourceRange color_range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

    if (out_generated_frame_safe)
        *out_generated_frame_safe = false;

    if (!vkpt_upscaler_frame_generation_is_ready() || !framegen_ctx)
        return VK_NOT_READY;
    if (!vkpt_temporal_validate_current_frame(required_inputs,
            temporal_reason, sizeof(temporal_reason)) ||
        !(frame->flags & VKPT_TEMPORAL_FRAME_RECTILINEAR_PROJECTION) ||
        frame->inputs.device_depth_description.convention !=
            VKPT_TEMPORAL_DEPTH_DEVICE_ZERO_TO_ONE) {
        framegen_reset_next = true;
        Com_WPrintf("Frame generation: temporal inputs rejected: %s\n",
                    temporal_reason[0] ? temporal_reason : "unsupported projection/depth convention");
        return VK_NOT_READY;
    }

    const bool reset = framegen_reset_next || !frame->history_valid;
    framegen_frame_ids[qvk.current_frame_index] = frame->frame_id;

    IMAGE_BARRIER_STAGES(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .image = qvk.images[VKPT_IMG_TAA_OUTPUT],
        .subresourceRange = color_range,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    );
    const VkptTemporalImage *fg_inputs[] = {
        &frame->inputs.device_depth, &frame->inputs.motion_vectors
    };
    for (size_t i = 0; i < sizeof(fg_inputs) / sizeof(fg_inputs[0]); ++i) {
        const VkptTemporalImage *input = fg_inputs[i];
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

    UsVkFrameGenPrepareDesc fg_prep;
    memset(&fg_prep, 0, sizeof(fg_prep));
    fg_prep.commandBuffer = cmd_buf;
    fg_prep.frameIndex = frame->frame_id;
    fg_prep.color = make_fg_image(VKPT_IMG_TAA_OUTPUT, qvk.extent_taa_output, VK_IMAGE_LAYOUT_GENERAL);
    fg_prep.depth = make_fg_temporal_image(&frame->inputs.device_depth);
    fg_prep.motionVectors = make_fg_temporal_image(&frame->inputs.motion_vectors);
    fg_prep.renderWidth = frame->render_size.width;
    fg_prep.renderHeight = frame->render_size.height;
    fg_prep.jitterOffsetX = -frame->camera.jitter_render_pixels[0];
    fg_prep.jitterOffsetY = -frame->camera.jitter_render_pixels[1];
    fg_prep.motionVectorScaleX = frame->inputs.motion_description.to_render_pixels[0];
    fg_prep.motionVectorScaleY = frame->inputs.motion_description.to_render_pixels[1];
    fg_prep.frameTimeMilliseconds = frame->frame_time_ms > 0.0f ? frame->frame_time_ms : 16.667f;
    fg_prep.minLuminance = 0.0f;
    fg_prep.maxLuminance = qvk.surf_is_hdr ? 1000.0f : 1.0f;
    fg_prep.transferFunction = qvk.surf_is_hdr
        ? USVK_FRAMEGEN_TRANSFER_SCRGB : USVK_FRAMEGEN_TRANSFER_SRGB;
    fg_prep.cameraNear = frame->camera.near_plane;
    fg_prep.cameraFar = frame->camera.far_plane;
    fg_prep.viewSpaceToMeters = frame->camera.view_space_to_meters;
    fg_prep.cameraVerticalFovRadians = frame->camera.vertical_fov_radians;
    memcpy(fg_prep.cameraPosition, frame->camera.position, sizeof(fg_prep.cameraPosition));
    memcpy(fg_prep.cameraUp, frame->camera.up, sizeof(fg_prep.cameraUp));
    memcpy(fg_prep.cameraRight, frame->camera.right, sizeof(fg_prep.cameraRight));
    memcpy(fg_prep.cameraForward, frame->camera.forward, sizeof(fg_prep.cameraForward));
    fg_prep.reset = reset;

    UsVkResult r = usvkFrameGenPrepare(framegen_ctx, &fg_prep);
    if (r != USVK_OK) {
        framegen_reset_next = true;
        Com_WPrintf("Frame generation (%s): prepare failed (%s)\n",
                    usvkFrameGenGetBackendName(framegen_ctx_backend),
                    usvkResultToString(r));
        return VK_ERROR_UNKNOWN;
    }

    UsVkFrameGenDispatchDesc fg_disp;
    memset(&fg_disp, 0, sizeof(fg_disp));
    fg_disp.commandBuffer = cmd_buf;
    fg_disp.frameIndex = fg_prep.frameIndex;
    fg_disp.color = fg_prep.color;
    fg_disp.output = make_fg_image(VKPT_IMG_FSR_FRAMEGEN_OUTPUT, qvk.extent_unscaled, VK_IMAGE_LAYOUT_GENERAL);
    fg_disp.displayWidth = frame->display_size.width;
    fg_disp.displayHeight = frame->display_size.height;
    fg_disp.interpolationWidth = frame->display_size.width;
    fg_disp.interpolationHeight = frame->display_size.height;
    fg_disp.frameTimeMilliseconds = fg_prep.frameTimeMilliseconds;
    fg_disp.cameraNear = fg_prep.cameraNear;
    fg_disp.cameraFar = fg_prep.cameraFar;
    fg_disp.viewSpaceToMeters = fg_prep.viewSpaceToMeters;
    fg_disp.cameraVerticalFovRadians = fg_prep.cameraVerticalFovRadians;
    fg_disp.minLuminance = fg_prep.minLuminance;
    fg_disp.maxLuminance = fg_prep.maxLuminance;
    fg_disp.transferFunction = fg_prep.transferFunction;
    fg_disp.reset = fg_prep.reset;

    framegen_dispatch = fg_disp;
    const VkResult dispatched = dispatch_generated_frame(cmd_buf, 0, slot_count);
    if (dispatched != VK_SUCCESS)
        return dispatched;

    framegen_reset_next = false;
    if (out_generated_frame_safe)
        *out_generated_frame_safe = !reset;
    return VK_SUCCESS;
#else
    (void)cmd_buf;
    (void)slot_count;
    if (out_generated_frame_safe)
        *out_generated_frame_safe = false;
    return VK_NOT_READY;
#endif
}

void vkpt_upscaler_frame_generation_retire(uint32_t frame_slot)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    const uint64_t frame_id = frame_slot < MAX_FRAMES_IN_FLIGHT
        ? framegen_frame_ids[frame_slot] : 0u;
    if (!frame_id || !framegen_ctx)
        return;
    (void)usvkFrameGenRetireFrame(framegen_ctx, frame_id);
    framegen_frame_ids[frame_slot] = 0u;
#else
    (void)frame_slot;
#endif
}

void vkpt_upscaler_print_diagnostics(void)
{
#ifdef VKPT_UNIVERSAL_SCALERS
    const VkptTemporalFrame *frame = vkpt_temporal_get_frame();
    const UsVkScalerId requested = current_settings().scaler;
    UsVkScalerId active = USVK_SCALER_OFF;
    const char *reason = "off";
    const bool resolved = resolve_upscaler(&active, &reason);
    const UsVkScalerDescriptor *req_desc = usvkScalerGetDescriptor(requested);
    const UsVkScalerDescriptor *act_desc = usvkScalerGetDescriptor(active);

    Com_Printf("UniversalScalers diagnostics:\n");
    Com_Printf("  GPU tier: %s (%s)\n",
               usvkGetGpuSummary(&qvk.usvk_caps), qvk.usvk_caps.deviceName);
    Com_Printf("  requested: %s (%s), resolved: %s (%s)\n",
               req_desc ? req_desc->label : "unknown",
               usvkScalerGetKey(requested),
               act_desc ? act_desc->label : "unknown",
               usvkScalerGetKey(active));
    Com_Printf("  status: %s\n", reason);

    size_t gpu_frame_samples = 0, gpu_fsr_samples = 0, gpu_fg_samples = 0;
    const double gpu_frame_ms = vkpt_get_profiler_average(PROFILER_FRAME_TIME, &gpu_frame_samples);
    const double gpu_fsr_ms = vkpt_get_profiler_average(PROFILER_FSR, &gpu_fsr_samples);
    const double gpu_fg_ms = vkpt_get_profiler_average(PROFILER_FRAME_GENERATION, &gpu_fg_samples);
    Com_Printf("  GPU timings: frame=%.3f ms (%zu), upscaler=%.3f ms (%zu), framegen=%.3f ms (%zu)\n",
               gpu_frame_ms, gpu_frame_samples, gpu_fsr_ms, gpu_fsr_samples, gpu_fg_ms, gpu_fg_samples);

    if (qvk.extent_unscaled.width && qvk.extent_unscaled.height) {
        Com_Printf("  extents: render=%ux%u -> display=%ux%u (%.1f%% pixel load)\n",
                   qvk.extent_render.width, qvk.extent_render.height,
                   qvk.extent_unscaled.width, qvk.extent_unscaled.height,
                   100.0 * (double)qvk.extent_render.width * qvk.extent_render.height /
                   ((double)qvk.extent_unscaled.width * qvk.extent_unscaled.height));
    }

    if (upscaler_ctx) {
        uint64_t dev_bytes = 0, host_bytes = 0;
        if (usvkUpscalerGetMemoryUsage(upscaler_ctx, &dev_bytes, &host_bytes) == USVK_OK) {
            Com_Printf("  upscaler memory: %.2f MiB device, %.2f KiB host\n",
                       (double)dev_bytes / (1024.0 * 1024.0),
                       (double)host_bytes / 1024.0);
        }
    }

    if (framegen_ctx_ok && framegen_ctx) {
        uint64_t fg_total = 0, fg_alias = 0;
        if (usvkFrameGenGetMemoryUsage(framegen_ctx, &fg_total, &fg_alias) == USVK_OK) {
            Com_Printf("  framegen memory: %.2f MiB total (%.2f MiB aliasable)\n",
                       (double)fg_total / (1024.0 * 1024.0),
                       (double)fg_alias / (1024.0 * 1024.0));
        }
    }

    if (frame) {
        Com_Printf("  temporal: v%u frame=%llu history=%u reset=0x%x\n",
                   frame->contract_version,
                   (unsigned long long)frame->frame_id,
                   frame->history_valid,
                   frame->reset_reasons);
    }
    Com_Printf("  active dispatch: %s\n", resolved ? "eligible" : "fallback");
#else
    Com_Printf("UniversalScalers: not compiled\n");
#endif
}

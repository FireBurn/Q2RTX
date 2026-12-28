/* SPDX-License-Identifier: GPL-2.0-or-later
 * What the renderer and the menu call the settings of UniversalScalers-Vulkan. No scaler is named here: a new one, or
 * a new option, needs no change in Q2RTX. */
#pragma once

#include "usvk_catalog.h"

/* Options that are the engine's own idea too, and keep its names and defaults. */
static const struct {
    UsVkScalerOptionId option;
    const char *name;
    const char *value;
} engine_scaler_options[] = {
    { USVK_OPTION_QUALITY,              "flt_upscaler_quality",                  "performance" },
    { USVK_OPTION_SHARPNESS,            "flt_upscaler_sharpness",                "0" },
    { USVK_OPTION_REACTIVE_MASK,        "flt_upscaler_reactive_mask",            "on" },
    { USVK_OPTION_FRAME_GEN,            "flt_frame_generation",                  "off" },
    { USVK_OPTION_FRAME_GEN_BACKEND,    "flt_frame_generation_backend",          "auto" },
    { USVK_OPTION_FRAME_GEN_MULTIPLIER, "flt_frame_generation_multiplier",       "2" },
    { USVK_OPTION_FRAME_GEN_MIN_FPS,    "flt_frame_generation_min_rendered_fps", "30" },
};

/* The cvar that the renderer uses, and its default. */
static inline void scaler_option_cvar(UsVkScalerOptionId option, char name[64], char value[32])
{
    for (size_t i = 0; i < q_countof(engine_scaler_options); ++i) {
        if (engine_scaler_options[i].option == option) {
            Q_strlcpy(name, engine_scaler_options[i].name, 64);
            Q_strlcpy(value, engine_scaler_options[i].value, 32);
            return;
        }
    }
    UsVkSettings defaults;
    usvkSettingsInit(&defaults, NULL);
    Q_snprintf(name, 64, "flt_%s", usvkScalerOptionGetDescriptor(option)->key);
    usvkSettingsGetText(&defaults, option, value, 32);
}

/* The cvar where the menu keeps what was last chosen for one scaler. */
static inline const char *scaler_menu_cvar(UsVkScalerId scaler, UsVkScalerOptionId option)
{
    return va("ui_scaler_%s_%s", usvkScalerGetKey(scaler), usvkScalerOptionGetDescriptor(option)->key);
}

/* Bit n: choice n of the option works here. Zero: not known yet. */
static inline const char *scaler_option_available_cvar(UsVkScalerOptionId option)
{
    return va("flt_scaler_%s_available", usvkScalerOptionGetDescriptor(option)->key);
}

static inline const char *scaler_reason_cvar(UsVkScalerId scaler)
{
    return va("flt_scaler_%s_reason", usvkScalerGetKey(scaler));
}

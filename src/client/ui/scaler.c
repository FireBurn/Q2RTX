/* SPDX-License-Identifier: GPL-2.0-or-later
 * Q2RTX bindings and widgets for the reusable scaler catalog.
 */
#include "ui.h"

#if REF_VKPT
#include "ffx_vk_scaler_catalog.h"

static cvar_t *model_cvar;
static cvar_t *available_models;
static cvar_t *unavailable_line_cvar;
static cvar_t *settings[FFX_VK_SCALER_COUNT][FFX_VK_SCALER_OPTION_COUNT];

enum {
    SCALER_ITEM_SELECTOR = -1,
    SCALER_ITEM_CONTROLLER = -2,
    SCALER_ITEM_UNAVAILABLE = -3,
    NR_ITEM_SELECTOR = -10,
    NR_ITEM_UNAVAILABLE = -11,
};

static int mask_popcount(uint32_t mask)
{
    int count = 0;
    while (mask) {
        count += (int)(mask & 1u);
        mask >>= 1;
    }
    return count;
}

static bool option_visible(menuCommon_t *item);

static void sync_spin_choice_mask(menuSpinControl_t *s, uint32_t mask,
                                  const char *fallback_val, bool gray_single_concrete)
{
    if (!s || s->numItems <= 0)
        return;
    s->enabledMask = mask;
    if (mask != 0u) {
        const uint32_t check_mask = gray_single_concrete ? (mask & ~1u) : mask;
        if (mask_popcount(check_mask) <= 1)
            s->generic.flags |= QMF_GRAYED;
        else
            s->generic.flags &= ~QMF_GRAYED;

        int cur = -1;
        if (s->cvar) {
            for (int i = 0; i < s->numItems; ++i) {
                if (s->itemvalues[i] && !Q_stricmp(s->itemvalues[i], s->cvar->string)) {
                    cur = i;
                    break;
                }
            }
        }
        if (cur < 0 || cur >= 32 || (mask & (1u << (unsigned)cur)) == 0u) {
            int fallback_idx = 0;
            if (fallback_val) {
                for (int i = 0; i < s->numItems; ++i) {
                    if (s->itemvalues[i] && !Q_stricmp(s->itemvalues[i], fallback_val) &&
                        i < 32 && (mask & (1u << (unsigned)i)) != 0u) {
                        fallback_idx = i;
                        break;
                    }
                }
            }
            if (fallback_idx >= 32 || (mask & (1u << (unsigned)fallback_idx)) == 0u) {
                for (int i = 0; i < s->numItems && i < 32; ++i) {
                    if (mask & (1u << (unsigned)i)) {
                        fallback_idx = i;
                        break;
                    }
                }
            }
            if (fallback_idx >= 0 && fallback_idx < s->numItems) {
                s->curvalue = fallback_idx;
                if (s->cvar && s->itemvalues[fallback_idx] &&
                    Q_stricmp(s->cvar->string, s->itemvalues[fallback_idx]) != 0)
                    Cvar_SetByVar(s->cvar, s->itemvalues[fallback_idx], FROM_CODE);
            }
        } else {
            s->curvalue = cur;
        }
    } else {
        s->generic.flags &= ~QMF_GRAYED;
    }
}

static void sync_scaler_capability_ui(menuFrameWork_t *menu)
{
    if (!menu || !menu->nitems)
        return;

    const unsigned ready = available_models ? (unsigned)available_models->integer : 0u;
    if (ready != 0u && menu->items[0]) {
        menuSpinControl_t *selector = (menuSpinControl_t *)menu->items[0];
        uint32_t selector_mask = 0u;
        for (int i = 0; i < FFX_VK_SCALER_COUNT && i < 32; ++i) {
            const FfxVkScalerModel *m = ffxVkScalerModelByDisplayOrder(i);
            if (m && (ready & (1u << (unsigned)m->id)) != 0u)
                selector_mask |= (1u << (unsigned)i);
        }
        if (selector_mask != 0u)
            sync_spin_choice_mask(selector, selector_mask, "off", false);
    }

    for (int i = 0; i < menu->nitems; ++i) {
        menuCommon_t *item = menu->items[i];
        if (!item || item->visible != option_visible || item->id < 0)
            continue;
        int opt = item->id % FFX_VK_SCALER_OPTION_COUNT;
        const char *cvar_name = NULL;
        if (opt == FFX_VK_SCALER_OPTION_VARIANT)
            cvar_name = "flt_scaler_fsr4_variants_available";
        else if (opt == FFX_VK_SCALER_OPTION_XESS_VARIANT)
            cvar_name = "flt_scaler_xess_variants_available";
        else if (opt == FFX_VK_SCALER_OPTION_DLSS_BACKEND)
            cvar_name = "flt_scaler_dlss_backends_available";
        if (!cvar_name)
            continue;
        cvar_t *avail = Cvar_FindVar(cvar_name);
        if (avail && avail->integer != 0)
            sync_spin_choice_mask((menuSpinControl_t *)item, (uint32_t)avail->integer, "auto", true);
    }

    if (unavailable_line_cvar) {
        const int model = (int)ffxVkScalerKeyToId(model_cvar ? model_cvar->string : "");
        const char *text = "";
        if (model == FFX_VK_SCALER_FSR4_NEURAL) {
            cvar_t *v = Cvar_FindVar("flt_scaler_fsr4_variants_missing");
            if (v && v->string[0])
                text = v->string;
        } else if (model == FFX_VK_SCALER_INTEL_XESS) {
            cvar_t *v = Cvar_FindVar("flt_scaler_xess_variants_missing");
            if (v && v->string[0])
                text = v->string;
        } else if (model == FFX_VK_SCALER_NVIDIA_DLSS) {
            cvar_t *v = Cvar_FindVar("flt_scaler_dlss_backends_missing");
            if (v && v->string[0])
                text = v->string;
        }
        if (!text[0]) {
            cvar_t *v = Cvar_FindVar("flt_scaler_unavailable_summary");
            if (v && v->string[0])
                text = v->string;
        }
        if (strcmp(unavailable_line_cvar->string, text) != 0)
            Cvar_SetByVar(unavailable_line_cvar, text, FROM_CODE);
    }
}

static bool unavailable_visible(menuCommon_t *item)
{
    (void)item;
    return unavailable_line_cvar && unavailable_line_cvar->string[0] != '\0';
}

static void update_description(menuFrameWork_t *menu)
{
    menuCommon_t *selector = menu->items[0];
    int model_id = (int)ffxVkScalerKeyToId(model_cvar->string);
    const FfxVkScalerModel *model = ffxVkScalerModel(model_id);
    Z_Free(selector->status);
    const char *description = model ? model->description : "Unknown model selection.";
    if (model) {
        cvar_t *reason = Cvar_FindVar(va("flt_scaler_%s_reason", model->key));
        if (reason && reason->string[0])
            description = reason->string;
    }
    selector->status = UI_CopyString(description);
    if (selector->flags & QMF_HASFOCUS)
        menu->status = selector->status;
}

static float option_float_value(int option, const cvar_t *cvar)
{
    const FfxVkScalerOption *o = ffxVkScalerOption(option);
    if (!o || !cvar)
        return 0.0f;
    if (o->type == FFX_VK_SCALER_OPTION_ENUM)
        return (float)ffxVkScalerOptionKeyToValue(option, cvar->string);
    return cvar->value;
}

/* Only engine bindings belong here. Labels, values and applicability come
 * from the library, which has no knowledge of Q2RTX cvars or menus.
 */
static const char *binding(int model, int option)
{
    switch (option) {
    case FFX_VK_SCALER_OPTION_QUALITY: return "flt_fsr_quality";
    case FFX_VK_SCALER_OPTION_SHARPNESS:
        return model == FFX_VK_SCALER_FSR4_NEURAL ?
            "flt_fsr4_sharpening" : "flt_fsr3_sharpening";
    case FFX_VK_SCALER_OPTION_AUTO_EXPOSURE: return "flt_fsr4_auto_exposure";
    case FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION: return "flt_fsr4_dynamic_resolution";
    case FFX_VK_SCALER_OPTION_VARIANT: return "flt_fsr4_variant";
    case FFX_VK_SCALER_OPTION_DLSS_PRESET: return "flt_dlss_preset";
    case FFX_VK_SCALER_OPTION_XESS_VARIANT: return "flt_xess_variant";
    case FFX_VK_SCALER_OPTION_DLSS_BACKEND: return "flt_dlss_backend";
    default: return NULL;
    }
}

static void add_catalog_option_widget(
    menuFrameWork_t *menu,
    const FfxVkScalerOption *o,
    cvar_t *cvar,
    int item_id,
    bool (*visible_fn)(menuCommon_t *),
    menuSound_t (*change_fn)(menuCommon_t *))
{
    menuCommon_t *item;
    if (o->type == FFX_VK_SCALER_OPTION_RANGE) {
        menuSlider_t *s = UI_Mallocz(sizeof(*s));
        item = &s->generic;
        item->type = MTYPE_SLIDER;
        s->cvar = cvar;
        s->minvalue = o->minimum;
        s->maxvalue = o->maximum;
        s->step = o->step;
        s->format = UI_CopyString("%.2f");
    } else {
        menuSpinControl_t *s = UI_Mallocz(sizeof(*s));
        item = &s->generic;
        item->type = MTYPE_PAIRS;
        s->cvar = cvar;
        s->numItems = (int)o->choiceCount;
        s->itemnames = UI_Mallocz((o->choiceCount + 1) * sizeof(char *));
        s->itemvalues = UI_Mallocz((o->choiceCount + 1) * sizeof(char *));
        for (size_t j = 0; j < o->choiceCount; ++j) {
            s->itemnames[j] = UI_CopyString(o->choices[j].label);
            if (o->type == FFX_VK_SCALER_OPTION_ENUM && o->choices[j].key)
                s->itemvalues[j] = UI_CopyString(o->choices[j].key);
            else
                s->itemvalues[j] = UI_CopyString(va("%d", o->choices[j].value));
        }
    }
    item->id = item_id;
    item->name = UI_CopyString(o->label);
    item->status = UI_CopyString(o->description);
    item->visible = visible_fn;
    item->change = change_fn;
    Menu_AddItem(menu, item);
}

static bool option_visible(menuCommon_t *item)
{
    if (item->id < 0)
        return false;
    int model = item->id / FFX_VK_SCALER_OPTION_COUNT;
    int option = item->id % FFX_VK_SCALER_OPTION_COUNT;
    float values[FFX_VK_SCALER_OPTION_COUNT] = { 0 };
    for (int i = 0; i < FFX_VK_SCALER_OPTION_COUNT; ++i)
        values[i] = option_float_value(i, settings[model][i]);
    return (int)ffxVkScalerKeyToId(model_cvar->string) == model &&
        ffxVkScalerOptionConfigurable(model, option, values,
            (unsigned)available_models->integer);
}

static bool controller_visible(menuCommon_t *item)
{
    (void)item;
    int model = (int)ffxVkScalerKeyToId(model_cvar->string);
    int option = FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION;
    return ffxVkScalerOptionConfigurable(model, option, NULL,
        (unsigned)available_models->integer) && settings[model][option] &&
        settings[model][option]->integer != 0;
}

static menuSound_t open_controller(menuCommon_t *item)
{
    (void)item;
    Cbuf_AddText(&cmd_buffer, "pushmenu dynamic_resolution\n");
    return QMS_SILENT;
}

static void apply_settings(void)
{
    int model = (int)ffxVkScalerKeyToId(model_cvar->string);
    const char *canon = ffxVkScalerIdToKey(model);
    if (Q_stricmp(model_cvar->string, canon) != 0)
        Cvar_SetByVar(model_cvar, canon, FROM_MENU);
    if (!ffxVkScalerModel(model))
        return;
    /* Explicit Off must not reactivate the deprecated FSR enable alias. */
    Cvar_Set("flt_fsr_enable", "0");
    for (int i = 0; i < FFX_VK_SCALER_OPTION_COUNT; ++i) {
        cvar_t *value = settings[model][i];
        if (!value)
            continue;
        const FfxVkScalerOption *o = ffxVkScalerOption(i);
        if (o && o->type == FFX_VK_SCALER_OPTION_ENUM) {
            int resolved = ffxVkScalerOptionKeyToValue(i, value->string);
            if (!ffxVkScalerOptionValueValid(model, i, (float)resolved))
                resolved = (int)o->defaultValue;
            const char *key = ffxVkScalerOptionValueToKey(i, resolved);
            const char *str = key ? key : "auto";
            if (Q_stricmp(value->string, str) != 0)
                Cvar_SetByVar(value, str, FROM_MENU);
            Cvar_Set(binding(model, i), str);
        } else {
            if (!ffxVkScalerOptionValueValid(model, i, value->value))
                Cvar_SetValue(value, o->defaultValue, FROM_MENU);
            Cvar_SetByVar(Cvar_WeakGet(binding(model, i)), value->string, FROM_MENU);
        }
    }
}

static void scaler_pop(menuFrameWork_t *menu)
{
    /* Widgets use distinct per-model cvars: hidden items cannot overwrite the
     * active model's values, including on pop after several model switches.
     */
    Menu_Pop(menu);
    apply_settings();
    update_description(menu);
}

static bool scaler_push(menuFrameWork_t *menu)
{
    /* Preserve console/config edits to the active engine settings on entry. */
    int model = (int)ffxVkScalerKeyToId(model_cvar->string);
    const char *canon_model = ffxVkScalerIdToKey(model);
    if (Q_stricmp(model_cvar->string, canon_model) != 0)
        Cvar_SetByVar(model_cvar, canon_model, FROM_CODE);
    if (ffxVkScalerModel(model)) {
        for (int i = 0; i < FFX_VK_SCALER_OPTION_COUNT; ++i) {
            cvar_t *saved = settings[model][i];
            if (!saved)
                continue;
            const FfxVkScalerOption *o = ffxVkScalerOption(i);
            cvar_t *effective = Cvar_FindVar(binding(model, i));
            if (!effective)
                continue;
            if (o && o->type == FFX_VK_SCALER_OPTION_ENUM) {
                const char *key = ffxVkScalerOptionValueToKey(
                    i, ffxVkScalerOptionKeyToValue(i, effective->string));
                if (key)
                    Cvar_SetByVar(saved, key, FROM_CODE);
            } else if (ffxVkScalerOptionValueValid(model, i, effective->value)) {
                Cvar_SetByVar(saved, effective->string, FROM_CODE);
            }
        }
    }
    sync_scaler_capability_ui(menu);
    update_description(menu);
    return Menu_Push(menu);
}

static menuSound_t settings_changed(menuCommon_t *item)
{
    scaler_pop(item->parent);
    sync_scaler_capability_ui(item->parent);
    Menu_Init(item->parent);
    return QMS_SILENT;
}

static void scaler_draw(menuFrameWork_t *menu)
{
    /* A renderer rebuild can change readiness while this page is open. */
    sync_scaler_capability_ui(menu);
    for (int i = 0; i < menu->nitems; ++i) {
        menuCommon_t *item = menu->items[i];
        if (item->visible && item->visible(item) == !!(item->flags & QMF_HIDDEN)) {
            update_description(menu);
            Menu_Init(menu);
            break;
        }
    }
    Menu_Draw(menu);
}

void UI_AddScalerSettings(menuFrameWork_t *menu)
{
    /* The selector must be the first item: this also prevents accidental
     * insertion of two independent settings groups into one menu. */
    if (menu->nitems) {
        Com_WPrintf("scaler_settings must be the first menu control\n");
        return;
    }
    menuSpinControl_t *selector = UI_Mallocz(sizeof(*selector));
    model_cvar = Cvar_Get("flt_upscaler", "off", CVAR_ARCHIVE);
    available_models = Cvar_WeakGet("flt_scaler_available");
    unavailable_line_cvar = Cvar_Get("ui_scaler_unavailable_line", "", CVAR_ROM | CVAR_NOARCHIVE);
    selector->generic.id = SCALER_ITEM_SELECTOR;
    selector->generic.type = MTYPE_PAIRS;
    selector->generic.name = UI_CopyString("model");
    selector->generic.status = UI_CopyString("Choose an upscaler model. Supports AMD FSR 3.1.6 / FSR 4.1.2 (RDNA2 INT8), Intel XeSS 2.0.2/3.0, NVIDIA DLSS 4.5 / d4r (Models K/M/L), Qualcomm SGSR 2, and NVIDIA NIS v1.0.3.");
    selector->generic.change = settings_changed;
    selector->cvar = model_cvar;
    selector->numItems = FFX_VK_SCALER_COUNT;
    selector->itemnames = UI_Mallocz((FFX_VK_SCALER_COUNT + 1) * sizeof(char *));
    selector->itemvalues = UI_Mallocz((FFX_VK_SCALER_COUNT + 1) * sizeof(char *));
    for (int i = 0; i < FFX_VK_SCALER_COUNT; ++i) {
        const FfxVkScalerModel *m = ffxVkScalerModelByDisplayOrder(i);
        selector->itemnames[i] = UI_CopyString(m->label);
        selector->itemvalues[i] = UI_CopyString(m->key);
    }
    Menu_AddItem(menu, selector);

    for (int model = 0; model < FFX_VK_SCALER_COUNT; ++model) {
        const FfxVkScalerModel *m = ffxVkScalerModel(model);
        for (int i = 0; i < FFX_VK_SCALER_OPTION_COUNT; ++i) {
            if (!ffxVkScalerHasOption(model, i))
                continue;
            const FfxVkScalerOption *o = ffxVkScalerOption(i);
            char name[128], initial[32];
            Q_snprintf(name, sizeof(name), "ui_scaler_%s_%s", m->key, o->key);
            cvar_t *legacy = Cvar_FindVar(binding(model, i));
            if (o->type == FFX_VK_SCALER_OPTION_ENUM) {
                const char *key = legacy
                    ? ffxVkScalerOptionValueToKey(i, ffxVkScalerOptionKeyToValue(i, legacy->string))
                    : ffxVkScalerOptionValueToKey(i, (int)o->defaultValue);
                Q_strlcpy(initial, key ? key : "auto", sizeof(initial));
            } else if (legacy && ffxVkScalerOptionValueValid(model, i, legacy->value)) {
                Q_strlcpy(initial, legacy->string, sizeof(initial));
            } else {
                Q_snprintf(initial, sizeof(initial), "%g", o->defaultValue);
            }
            /* Seed new preferences from existing engine settings. Cvar_Get
             * retains an already archived per-model value on later loads. */
            settings[model][i] = Cvar_Get(name, initial, CVAR_ARCHIVE);
            add_catalog_option_widget(menu, o, settings[model][i],
                model * FFX_VK_SCALER_OPTION_COUNT + i, option_visible, settings_changed);
        }
    }
    menuAction_t *controller = UI_Mallocz(sizeof(*controller));
    controller->generic.id = SCALER_ITEM_CONTROLLER;
    controller->generic.type = MTYPE_ACTION;
    controller->generic.name = UI_CopyString("dynamic resolution controller...");
    controller->generic.status = UI_CopyString("Configure the engine's dynamic-resolution timing and scale bounds.");
    controller->generic.uiFlags = UI_CENTER;
    controller->generic.visible = controller_visible;
    controller->generic.activate = open_controller;
    Menu_AddItem(menu, controller);

    menuStatic_t *unavailable = UI_Mallocz(sizeof(*unavailable));
    unavailable->generic.id = SCALER_ITEM_UNAVAILABLE;
    unavailable->generic.type = MTYPE_STATIC;
    unavailable->generic.flags = QMF_GRAYED;
    unavailable->generic.name = UI_CopyString("unavailable");
    unavailable->generic.status = UI_CopyString("Models or variants skipped because this GPU lacks required Vulkan features or model files.");
    unavailable->generic.visible = unavailable_visible;
    unavailable->cvar = unavailable_line_cvar;
    unavailable->maxChars = 52;
    Menu_AddItem(menu, unavailable);

    menu->push = scaler_push;
    menu->pop = scaler_pop;
    menu->draw = scaler_draw;
}

/* ── DLSS 5 Neural Rendering (post-tone-mapping) catalog UI ──────────────── */

static cvar_t *nr_mode_cvar;
static cvar_t *nr_available_cvar;
static cvar_t *nr_tiers_available_cvar;
static cvar_t *nr_unavailable_cvar;
static cvar_t *nr_option_cvars[FFX_VK_NR_OPTION_COUNT];

static const char *nr_binding(int option)
{
    switch (option) {
    case FFX_VK_NR_OPTION_SCALE: return "flt_dlss_nr_scale";
    case FFX_VK_NR_OPTION_INTENSITY: return "flt_dlss_nr_intensity";
    case FFX_VK_NR_OPTION_STYLE: return "flt_dlss_nr_style";
    case FFX_VK_NR_OPTION_TEMPORAL: return "flt_dlss_nr_temporal";
    case FFX_VK_NR_OPTION_TIER: return "flt_dlss_nr_tier";
    default: return NULL;
    }
}

static bool nr_option_visible(menuCommon_t *item);

static bool nr_unavailable_visible(menuCommon_t *item)
{
    (void)item;
    return nr_unavailable_cvar && nr_unavailable_cvar->string[0] != '\0';
}

static void sync_nr_capability_ui(menuFrameWork_t *menu)
{
    if (!menu || !menu->nitems)
        return;
    const unsigned ready = nr_available_cvar ? (unsigned)nr_available_cvar->integer : 0u;
    if (ready != 0u && menu->items[0]) {
        uint32_t mode_mask = 0u;
        for (int i = 0; i < FFX_VK_NR_COUNT && i < 32; ++i) {
            const FfxVkNeuralRenderMode *m = ffxVkNeuralRenderMode(i);
            if (m && (ready & (1u << (unsigned)m->id)) != 0u)
                mode_mask |= (1u << (unsigned)i);
        }
        if (mode_mask != 0u)
            sync_spin_choice_mask((menuSpinControl_t *)menu->items[0], mode_mask, "off", false);
    }

    const uint32_t tier_mask = nr_tiers_available_cvar ? (uint32_t)nr_tiers_available_cvar->integer : 0u;
    if (tier_mask != 0u) {
        for (int i = 0; i < menu->nitems; ++i) {
            menuCommon_t *item = menu->items[i];
            if (item && item->visible == nr_option_visible && item->id == FFX_VK_NR_OPTION_TIER) {
                sync_spin_choice_mask((menuSpinControl_t *)item, tier_mask, "auto", true);
                break;
            }
        }
    }
}

static void nr_update_description(menuFrameWork_t *menu)
{
    menuCommon_t *selector = menu->items[0];
    int mode_id = (int)ffxVkNeuralRenderKeyToMode(nr_mode_cvar->string);
    const FfxVkNeuralRenderMode *mode = ffxVkNeuralRenderMode(mode_id);
    Z_Free(selector->status);
    const char *description = mode ? mode->description : "Unknown neural rendering mode.";
    cvar_t *reason = Cvar_FindVar("flt_dlss_nr_reason");
    if (reason && reason->string[0] &&
        (!mode || !((unsigned)nr_available_cvar->integer & (1u << (unsigned)mode->id)) ||
         mode->id != FFX_VK_NR_OFF)) {
        description = reason->string;
    }
    selector->status = UI_CopyString(description);
    if (selector->flags & QMF_HASFOCUS)
        menu->status = selector->status;
}

static bool nr_option_visible(menuCommon_t *item)
{
    if (item->id < 0)
        return false;
    int mode = (int)ffxVkNeuralRenderKeyToMode(nr_mode_cvar->string);
    return ffxVkNeuralRenderOptionConfigurable(mode, item->id,
        (unsigned)nr_available_cvar->integer);
}

static menuSound_t nr_changed(menuCommon_t *item)
{
    Menu_Pop(item->parent);
    int mode = (int)ffxVkNeuralRenderKeyToMode(nr_mode_cvar->string);
    const char *canon = ffxVkNeuralRenderModeToKey(mode);
    if (Q_stricmp(nr_mode_cvar->string, canon) != 0)
        Cvar_SetByVar(nr_mode_cvar, canon, FROM_MENU);
    for (int i = 0; i < FFX_VK_NR_OPTION_COUNT; ++i) {
        cvar_t *v = nr_option_cvars[i];
        if (!v || !ffxVkNeuralRenderHasOption(mode, i))
            continue;
        const FfxVkScalerOption *o = ffxVkNeuralRenderOption(i);
        if (o && o->type == FFX_VK_SCALER_OPTION_ENUM) {
            const char *key = ffxVkNeuralRenderOptionValueToKey(
                i, ffxVkNeuralRenderOptionKeyToValue(i, v->string));
            if (key && Q_stricmp(v->string, key) != 0)
                Cvar_SetByVar(v, key, FROM_MENU);
        } else if (!ffxVkNeuralRenderOptionValueValid(mode, i, v->value)) {
            Cvar_SetValue(v, o->defaultValue, FROM_MENU);
        }
    }
    sync_nr_capability_ui(item->parent);
    nr_update_description(item->parent);
    Menu_Init(item->parent);
    return QMS_SILENT;
}

static bool nr_push(menuFrameWork_t *menu)
{
    int mode = (int)ffxVkNeuralRenderKeyToMode(nr_mode_cvar->string);
    const char *canon = ffxVkNeuralRenderModeToKey(mode);
    if (Q_stricmp(nr_mode_cvar->string, canon) != 0)
        Cvar_SetByVar(nr_mode_cvar, canon, FROM_CODE);
    cvar_t *style = nr_option_cvars[FFX_VK_NR_OPTION_STYLE];
    if (style) {
        const char *key = ffxVkNeuralRenderOptionValueToKey(
            FFX_VK_NR_OPTION_STYLE,
            ffxVkNeuralRenderOptionKeyToValue(FFX_VK_NR_OPTION_STYLE, style->string));
        if (key && Q_stricmp(style->string, key) != 0)
            Cvar_SetByVar(style, key, FROM_CODE);
    }
    sync_nr_capability_ui(menu);
    nr_update_description(menu);
    return Menu_Push(menu);
}

static void nr_draw(menuFrameWork_t *menu)
{
    sync_nr_capability_ui(menu);
    for (int i = 0; i < menu->nitems; ++i) {
        menuCommon_t *item = menu->items[i];
        if (item->visible && item->visible(item) == !!(item->flags & QMF_HIDDEN)) {
            nr_update_description(menu);
            Menu_Init(menu);
            break;
        }
    }
    Menu_Draw(menu);
}

void UI_AddNeuralRenderSettings(menuFrameWork_t *menu)
{
    if (menu->nitems) {
        Com_WPrintf("dlss_nr_settings must be the first menu control\n");
        return;
    }
    nr_mode_cvar = Cvar_Get("flt_dlss_nr", "off", CVAR_ARCHIVE);
    nr_available_cvar = Cvar_WeakGet("flt_dlss_nr_available");
    nr_tiers_available_cvar = Cvar_WeakGet("flt_dlss_nr_tiers_available");
    nr_unavailable_cvar = Cvar_WeakGet("flt_dlss_nr_unavailable_summary");

    menuSpinControl_t *selector = UI_Mallocz(sizeof(*selector));
    selector->generic.id = NR_ITEM_SELECTOR;
    selector->generic.type = MTYPE_PAIRS;
    selector->generic.name = UI_CopyString("neural rendering");
    selector->generic.status = UI_CopyString("Post-tone-mapping DLSS 5 Neural Rendering (card-agnostic Wave32 Software MMA / CoopMat).");
    selector->generic.change = nr_changed;
    selector->cvar = nr_mode_cvar;
    selector->numItems = FFX_VK_NR_COUNT;
    selector->itemnames = UI_Mallocz((FFX_VK_NR_COUNT + 1) * sizeof(char *));
    selector->itemvalues = UI_Mallocz((FFX_VK_NR_COUNT + 1) * sizeof(char *));
    for (int i = 0; i < FFX_VK_NR_COUNT; ++i) {
        const FfxVkNeuralRenderMode *m = ffxVkNeuralRenderMode(i);
        selector->itemnames[i] = UI_CopyString(m->label);
        selector->itemvalues[i] = UI_CopyString(m->key);
    }
    Menu_AddItem(menu, selector);

    for (int i = 0; i < FFX_VK_NR_OPTION_COUNT; ++i) {
        const FfxVkScalerOption *o = ffxVkNeuralRenderOption(i);
        char def[32];
        if (o->type == FFX_VK_SCALER_OPTION_ENUM) {
            const char *key = ffxVkNeuralRenderOptionValueToKey(i, (int)o->defaultValue);
            Q_strlcpy(def, key ? key : "default", sizeof(def));
        } else {
            Q_snprintf(def, sizeof(def), "%g", o->defaultValue);
        }
        nr_option_cvars[i] = Cvar_Get(nr_binding(i), def, CVAR_ARCHIVE);
        add_catalog_option_widget(menu, o, nr_option_cvars[i], i,
            nr_option_visible, nr_changed);
    }

    menuStatic_t *unavailable = UI_Mallocz(sizeof(*unavailable));
    unavailable->generic.id = NR_ITEM_UNAVAILABLE;
    unavailable->generic.type = MTYPE_STATIC;
    unavailable->generic.flags = QMF_GRAYED;
    unavailable->generic.name = UI_CopyString("unavailable");
    unavailable->generic.status = UI_CopyString("DLSS 5 Neural Rendering models or compute tiers unavailable on this GPU.");
    unavailable->generic.visible = nr_unavailable_visible;
    unavailable->cvar = nr_unavailable_cvar;
    unavailable->maxChars = 52;
    Menu_AddItem(menu, unavailable);

    nr_update_description(menu);
    menu->push = nr_push;
    menu->draw = nr_draw;
}
#else
void UI_AddScalerSettings(menuFrameWork_t *menu)
{
    (void)menu;
}
void UI_AddNeuralRenderSettings(menuFrameWork_t *menu)
{
    (void)menu;
}
#endif

/* SPDX-License-Identifier: GPL-2.0-or-later
 * Q2RTX bindings and widgets for the reusable UniversalScalers catalog.
 */
#include "ui.h"

#if REF_VKPT && defined(VKPT_UNIVERSAL_SCALERS)
#include "usvk_catalog.h"

static cvar_t *model_cvar;
static cvar_t *available_models;
static cvar_t *unavailable_line_cvar;
static cvar_t *settings[USVK_SCALER_COUNT][USVK_OPTION_COUNT];

enum {
    SCALER_ITEM_SELECTOR = -1,
    SCALER_ITEM_CONTROLLER = -2,
    SCALER_ITEM_UNAVAILABLE = -3,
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
        sync_spin_choice_mask(selector, (uint32_t)ready, "off", false);
    }

    for (int i = 0; i < menu->nitems; ++i) {
        menuCommon_t *item = menu->items[i];
        if (!item || item->visible != option_visible || item->id < 0)
            continue;
        int model = item->id / USVK_OPTION_COUNT;
        int opt = item->id % USVK_OPTION_COUNT;
        if (model == USVK_SCALER_FSR4 && opt == USVK_OPTION_FRAME_GEN) {
            cvar_t *fg_avail = Cvar_FindVar("flt_scaler_fsr4_fg_available");
            if (fg_avail && fg_avail->integer == 0)
                item->flags |= QMF_GRAYED;
            else
                item->flags &= ~QMF_GRAYED;
            continue;
        }
        const char *cvar_name = NULL;
        if (opt == USVK_OPTION_FSR4_VARIANT)
            cvar_name = "flt_scaler_fsr4_variants_available";
        else if (opt == USVK_OPTION_XESS_VARIANT)
            cvar_name = "flt_scaler_xess_variants_available";
        else if (opt == USVK_OPTION_DLSS_BACKEND)
            cvar_name = "flt_scaler_dlss_backends_available";
        else if (opt == USVK_OPTION_DLSS5_TIER)
            cvar_name = "flt_dlss_nr_tiers_available";
        if (!cvar_name)
            continue;
        cvar_t *avail = Cvar_FindVar(cvar_name);
        if (avail && avail->integer != 0)
            sync_spin_choice_mask((menuSpinControl_t *)item, (uint32_t)avail->integer, "auto", true);
    }

    if (unavailable_line_cvar) {
        const UsVkScalerId model = usvkScalerGetIdByKey(model_cvar ? model_cvar->string : "");
        const char *text = "";
        if (model == USVK_SCALER_FSR4) {
            static char fsr4_combined[512];
            fsr4_combined[0] = '\0';
            cvar_t *v = Cvar_FindVar("flt_scaler_fsr4_variants_missing");
            cvar_t *fg_avail = Cvar_FindVar("flt_scaler_fsr4_fg_available");
            cvar_t *fg_why = Cvar_FindVar("flt_scaler_fsr4_fg_reason");
            if (v && v->string[0])
                Q_strlcpy(fsr4_combined, v->string, sizeof(fsr4_combined));
            if (fg_avail && fg_avail->integer == 0 && fg_why && fg_why->string[0]) {
                if (fsr4_combined[0])
                    Q_strlcat(fsr4_combined, "; ", sizeof(fsr4_combined));
                Q_strlcat(fsr4_combined, va("Frame Gen: %s", fg_why->string),
                          sizeof(fsr4_combined));
            }
            if (fsr4_combined[0])
                text = fsr4_combined;
        } else if (model == USVK_SCALER_XESS) {
            cvar_t *v = Cvar_FindVar("flt_scaler_xess_variants_missing");
            if (v && v->string[0])
                text = v->string;
        } else if (model == USVK_SCALER_DLSS) {
            cvar_t *v = Cvar_FindVar("flt_scaler_dlss_backends_missing");
            if (v && v->string[0])
                text = v->string;
        } else if (model == USVK_SCALER_DLSS5) {
            cvar_t *v = Cvar_FindVar("flt_dlss_nr_unavailable_summary");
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
    UsVkScalerId model_id = usvkScalerGetIdByKey(model_cvar ? model_cvar->string : "");
    const UsVkScalerDescriptor *model = usvkScalerGetDescriptor(model_id);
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

static float option_float_value(UsVkScalerOptionId option, const cvar_t *cvar)
{
    const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor(option);
    if (!o || !cvar)
        return 0.0f;
    if (o->type == USVK_OPTION_TYPE_ENUM || o->type == USVK_OPTION_TYPE_BOOL)
        return (float)usvkScalerOptionKeyToValue(option, cvar->string);
    return cvar->value;
}

static const char *binding(UsVkScalerOptionId option)
{
    switch (option) {
    case USVK_OPTION_QUALITY:              return "flt_upscaler_quality";
    case USVK_OPTION_SHARPNESS:            return "flt_upscaler_sharpness";
    case USVK_OPTION_FSR4_VARIANT:         return "flt_fsr4_variant";
    case USVK_OPTION_XESS_VARIANT:         return "flt_xess_variant";
    case USVK_OPTION_DLSS_BACKEND:         return "flt_dlss_backend";
    case USVK_OPTION_DLSS_PRESET:          return "flt_dlss_preset";
    case USVK_OPTION_REACTIVE_MASK:        return "flt_upscaler_reactive_mask";
    case USVK_OPTION_FRAME_GEN:            return "flt_frame_generation";
    case USVK_OPTION_FRAME_GEN_MULTIPLIER: return "flt_frame_generation_multiplier";
    case USVK_OPTION_FRAME_GEN_MIN_FPS:    return "flt_frame_generation_min_rendered_fps";
    case USVK_OPTION_DLSS5_SCALE:          return "flt_dlss_nr_scale";
    case USVK_OPTION_DLSS5_INTENSITY:      return "flt_dlss_nr_intensity";
    case USVK_OPTION_DLSS5_STYLE:          return "flt_dlss_nr_style";
    case USVK_OPTION_DLSS5_TEMPORAL:       return "flt_dlss_nr_temporal";
    case USVK_OPTION_DLSS5_TIER:           return "flt_dlss_nr_tier";
    default:                               return NULL;
    }
}

static bool option_writes_numeric_bool(UsVkScalerOptionId option)
{
    return option == USVK_OPTION_FRAME_GEN ||
           option == USVK_OPTION_DLSS5_TEMPORAL;
}

static void add_catalog_option_widget(
    menuFrameWork_t *menu,
    const UsVkOptionDescriptor *o,
    cvar_t *cvar,
    int item_id,
    bool (*visible_fn)(menuCommon_t *),
    menuSound_t (*change_fn)(menuCommon_t *))
{
    menuCommon_t *item;
    if (o->type == USVK_OPTION_TYPE_RANGE) {
        menuSlider_t *s = UI_Mallocz(sizeof(*s));
        item = &s->generic;
        item->type = MTYPE_SLIDER;
        s->cvar = cvar;
        s->minvalue = o->minimum;
        s->maxvalue = o->maximum;
        s->step = o->step;
        s->format = UI_CopyString(o->step >= 1.0f ? "%.0f" : "%.2f");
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
            if (o->choices[j].key)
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
    UsVkScalerId model = (UsVkScalerId)(item->id / USVK_OPTION_COUNT);
    UsVkScalerOptionId option = (UsVkScalerOptionId)(item->id % USVK_OPTION_COUNT);
    (void)option_float_value;
    if (usvkScalerGetIdByKey(model_cvar ? model_cvar->string : "") != model)
        return false;
    if (!usvkScalerOptionConfigurable(model, option,
            available_models ? (unsigned)available_models->integer : 0u))
        return false;
    if (model == USVK_SCALER_FSR3 &&
        (option == USVK_OPTION_FRAME_GEN_MULTIPLIER ||
         option == USVK_OPTION_FRAME_GEN_MIN_FPS)) {
        cvar_t *fg = settings[USVK_SCALER_FSR3][USVK_OPTION_FRAME_GEN];
        if (!fg || usvkScalerOptionKeyToValue(USVK_OPTION_FRAME_GEN, fg->string) == 0)
            return false;
    }
    if (model == USVK_SCALER_FSR4 && option == USVK_OPTION_FRAME_GEN_MIN_FPS) {
        cvar_t *fg_avail = Cvar_FindVar("flt_scaler_fsr4_fg_available");
        if (fg_avail && fg_avail->integer == 0)
            return false;
        cvar_t *fg = settings[USVK_SCALER_FSR4][USVK_OPTION_FRAME_GEN];
        if (!fg || usvkScalerOptionKeyToValue(USVK_OPTION_FRAME_GEN, fg->string) == 0)
            return false;
    }
    return true;
}

static bool controller_visible(menuCommon_t *item)
{
    (void)item;
    UsVkScalerId model = usvkScalerGetIdByKey(model_cvar ? model_cvar->string : "");
    if (model == USVK_SCALER_OFF)
        return false;
    cvar_t *q = settings[model][USVK_OPTION_QUALITY];
    return q && usvkQualityPresetFromKey(q->string) == USVK_QUALITY_CUSTOM &&
        usvkScalerOptionConfigurable(model, USVK_OPTION_QUALITY,
            available_models ? (unsigned)available_models->integer : 0u);
}

static menuSound_t open_controller(menuCommon_t *item)
{
    (void)item;
    Cbuf_AddText(&cmd_buffer, "pushmenu dynamic_resolution\n");
    return QMS_SILENT;
}

static void apply_settings(void)
{
    UsVkScalerId model = usvkScalerGetIdByKey(model_cvar ? model_cvar->string : "");
    const char *canon = usvkScalerGetKey(model);
    if (model_cvar && Q_stricmp(model_cvar->string, canon) != 0)
        Cvar_SetByVar(model_cvar, canon, FROM_MENU);
    if (!usvkScalerGetDescriptor(model))
        return;

    for (int i = 0; i < USVK_OPTION_COUNT; ++i) {
        cvar_t *value = settings[model][i];
        if (!value)
            continue;
        const UsVkScalerOptionId opt = (UsVkScalerOptionId)i;
        const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor(opt);
        const char *target = binding(opt);
        if (!o || !target)
            continue;
        if (o->type == USVK_OPTION_TYPE_ENUM || o->type == USVK_OPTION_TYPE_BOOL) {
            int resolved = usvkScalerOptionKeyToValue(opt, value->string);
            if (!usvkScalerOptionValueValid(model, opt, (float)resolved))
                resolved = (int)o->defaultValue;
            const char *key = usvkScalerOptionValueToKey(opt, resolved);
            const char *str = key ? key : "auto";
            if (Q_stricmp(value->string, str) != 0)
                Cvar_SetByVar(value, str, FROM_MENU);
            Cvar_Set(target, option_writes_numeric_bool(opt) ? (resolved ? "1" : "0") : str);
        } else {
            if (!usvkScalerOptionValueValid(model, opt, value->value))
                Cvar_SetValue(value, o->defaultValue, FROM_MENU);
            Cvar_SetByVar(Cvar_WeakGet(target), value->string, FROM_MENU);
        }
    }
    Cvar_Set("flt_dlss_nr", (model == USVK_SCALER_DLSS5) ? "auto" : "off");
}

static void scaler_pop(menuFrameWork_t *menu)
{
    Menu_Pop(menu);
    apply_settings();
    update_description(menu);
}

static bool scaler_push(menuFrameWork_t *menu)
{
    UsVkScalerId model = usvkScalerGetIdByKey(model_cvar ? model_cvar->string : "");
    const char *canon_model = usvkScalerGetKey(model);
    if (model_cvar && Q_stricmp(model_cvar->string, canon_model) != 0)
        Cvar_SetByVar(model_cvar, canon_model, FROM_CODE);
    if (usvkScalerGetDescriptor(model)) {
        for (int i = 0; i < USVK_OPTION_COUNT; ++i) {
            cvar_t *saved = settings[model][i];
            if (!saved)
                continue;
            const UsVkScalerOptionId opt = (UsVkScalerOptionId)i;
            const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor(opt);
            cvar_t *effective = Cvar_FindVar(binding(opt));
            if (!o || !effective)
                continue;
            if (o->type == USVK_OPTION_TYPE_ENUM || o->type == USVK_OPTION_TYPE_BOOL) {
                const char *key = usvkScalerOptionValueToKey(
                    opt, usvkScalerOptionKeyToValue(opt, effective->string));
                if (key)
                    Cvar_SetByVar(saved, key, FROM_CODE);
            } else if (usvkScalerOptionValueValid(model, opt, effective->value)) {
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
    selector->generic.status = UI_CopyString(
        "Choose a super-resolution or neural model: AMD FSR 3.1.6 / FSR 4.1.2, Intel XeSS 2.0.2, NVIDIA DLSS 4.5 / DLSS 5, Qualcomm SGSR 2, or NVIDIA NIS v1.0.3.");
    selector->generic.change = settings_changed;
    selector->cvar = model_cvar;
    selector->numItems = USVK_SCALER_COUNT;
    selector->itemnames = UI_Mallocz((USVK_SCALER_COUNT + 1) * sizeof(char *));
    selector->itemvalues = UI_Mallocz((USVK_SCALER_COUNT + 1) * sizeof(char *));
    for (int i = 0; i < USVK_SCALER_COUNT; ++i) {
        const UsVkScalerDescriptor *m = usvkScalerGetDescriptor((UsVkScalerId)i);
        selector->itemnames[i] = UI_CopyString(m ? m->label : "Off");
        selector->itemvalues[i] = UI_CopyString(m ? m->key : "off");
    }
    Menu_AddItem(menu, selector);

    for (int model = 0; model < USVK_SCALER_COUNT; ++model) {
        const UsVkScalerDescriptor *m = usvkScalerGetDescriptor((UsVkScalerId)model);
        for (int i = 0; i < USVK_OPTION_COUNT; ++i) {
            const UsVkScalerOptionId opt = (UsVkScalerOptionId)i;
            if (!usvkScalerHasOption((UsVkScalerId)model, opt))
                continue;
            const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor(opt);
            char name[128], initial[32];
            Q_snprintf(name, sizeof(name), "ui_scaler_%s_%s", m->key, o->key);
            cvar_t *legacy = Cvar_FindVar(binding(opt));
            if (o->type == USVK_OPTION_TYPE_ENUM || o->type == USVK_OPTION_TYPE_BOOL) {
                const char *key = legacy
                    ? usvkScalerOptionValueToKey(opt, usvkScalerOptionKeyToValue(opt, legacy->string))
                    : usvkScalerOptionValueToKey(opt, (int)o->defaultValue);
                Q_strlcpy(initial, key ? key : "auto", sizeof(initial));
            } else if (legacy && usvkScalerOptionValueValid((UsVkScalerId)model, opt, legacy->value)) {
                Q_strlcpy(initial, legacy->string, sizeof(initial));
            } else {
                Q_snprintf(initial, sizeof(initial), "%g", o->defaultValue);
            }
            settings[model][i] = Cvar_Get(name, initial, CVAR_ARCHIVE);
            add_catalog_option_widget(menu, o, settings[model][i],
                model * USVK_OPTION_COUNT + i, option_visible, settings_changed);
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
#else
void UI_AddScalerSettings(menuFrameWork_t *menu)
{
    (void)menu;
}
#endif

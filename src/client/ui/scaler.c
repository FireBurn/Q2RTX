/* SPDX-License-Identifier: GPL-2.0-or-later
 * A menu of whatever scalers and options UniversalScalers-Vulkan has.
 */
#include "ui.h"

#if REF_VKPT && defined(VKPT_UNIVERSAL_SCALERS)
#include "refresh/scaler_cvars.h"

#define MAX_SCALERS 32

static UsVkScalerId menu_order[MAX_SCALERS];
static cvar_t *model_cvar;
static cvar_t *available_models;
static cvar_t *missing_cvar;
static cvar_t *settings[MAX_SCALERS][USVK_MAX_OPTIONS];

enum {
    SCALER_ITEM_SELECTOR = -1,
    SCALER_ITEM_CONTROLLER = -2,
    SCALER_ITEM_UNAVAILABLE = -3,
};

static UsVkScalerId selected_model(void)
{
    return usvkScalerGetIdByKey(model_cvar ? model_cvar->string : "");
}

static bool model_ready(UsVkScalerId model)
{
    return available_models && ((unsigned)available_models->integer & (1u << (unsigned)model)) != 0u;
}

static UsVkSettings menu_settings(void)
{
    UsVkSettings s;
    usvkSettingsInit(&s, model_cvar ? model_cvar->string : "");
    for (int i = 0; i < USVK_MAX_OPTIONS; ++i) {
        if (settings[s.scaler][i])
            usvkSettingsSet(&s, (UsVkScalerOptionId)i, settings[s.scaler][i]->string);
    }
    return s;
}

/* Greys a control with nothing to choose, and leaves a choice that does not work here. */
static void sync_choices(menuSpinControl_t *s, uint32_t mask, bool has_auto)
{
    if (!mask)
        return;
    s->enabledMask = mask;
    const uint32_t concrete = has_auto ? mask & ~1u : mask;
    if (concrete & (concrete - 1u))
        s->generic.flags &= ~QMF_GRAYED;
    else
        s->generic.flags |= QMF_GRAYED;

    int first = -1;
    for (int i = 0; i < s->numItems && i < 32; ++i) {
        if (!(mask & (1u << (unsigned)i)))
            continue;
        if (first < 0)
            first = i;
        if (!Q_stricmp(s->itemvalues[i], s->cvar->string)) {
            s->curvalue = i;
            return;
        }
    }
    if (first >= 0) {
        s->curvalue = first;
        Cvar_SetByVar(s->cvar, s->itemvalues[first], FROM_CODE);
    }
}

static bool option_visible(menuCommon_t *item)
{
    const UsVkSettings s = menu_settings();
    return item->id / (int)USVK_MAX_OPTIONS == (int)s.scaler && model_ready(s.scaler) &&
        usvkSettingsShowOption(&s, (UsVkScalerOptionId)(item->id % (int)USVK_MAX_OPTIONS));
}

static void sync_availability(menuFrameWork_t *menu)
{
    menuSpinControl_t *selector = (menuSpinControl_t *)menu->items[0];
    uint32_t ready = 0u;
    for (int i = 0; i < selector->numItems; ++i)
        ready |= model_ready(menu_order[i]) ? 1u << (unsigned)i : 0u;
    sync_choices(selector, ready, false);
    for (int i = 0; i < menu->nitems; ++i) {
        menuCommon_t *item = menu->items[i];
        if (item->visible != option_visible || item->type != MTYPE_PAIRS || !option_visible(item))
            continue;
        const UsVkScalerOptionId option = (UsVkScalerOptionId)(item->id % (int)USVK_MAX_OPTIONS);
        const cvar_t *available = Cvar_FindVar(scaler_option_available_cvar(option));
        const UsVkOptionDescriptor *o = usvkScalerOptionGetDescriptor(option);
        if (available)
            sync_choices((menuSpinControl_t *)item, (uint32_t)available->integer,
                         o->type == USVK_OPTION_TYPE_ENUM && !Q_stricmp(o->choices[0].key, "auto") && !o->choices[0].value);
    }
}

static bool unavailable_visible(menuCommon_t *item)
{
    (void)item;
    return missing_cvar->string[0] != '\0';
}

static void update_description(menuFrameWork_t *menu)
{
    menuCommon_t *selector = menu->items[0];
    const UsVkScalerId model = selected_model();
    const cvar_t *reason = Cvar_FindVar(scaler_reason_cvar(model));
    Z_Free(selector->status);
    selector->status = UI_CopyString(reason && reason->string[0]
        ? reason->string : usvkScalerGetDescriptor(model)->description);
    if (selector->flags & QMF_HASFOCUS)
        menu->status = selector->status;
}

static void add_option_widget(menuFrameWork_t *menu, UsVkScalerId model, const UsVkOptionDescriptor *o,
                              cvar_t *cvar, menuSound_t (*change)(menuCommon_t *))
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
            s->itemvalues[j] = UI_CopyString(o->choices[j].key);
        }
    }
    item->id = (int)model * (int)USVK_MAX_OPTIONS + o->id;
    item->name = UI_CopyString(o->label);
    item->status = UI_CopyString(o->description);
    item->visible = option_visible;
    item->change = change;
    Menu_AddItem(menu, item);
}

static bool controller_visible(menuCommon_t *item)
{
    (void)item;
    const UsVkSettings s = menu_settings();
    return model_ready(s.scaler) && usvkSettingsShowOption(&s, USVK_OPTION_QUALITY) &&
        s.values[USVK_OPTION_QUALITY] == (float)USVK_QUALITY_CUSTOM;
}

static menuSound_t open_controller(menuCommon_t *item)
{
    (void)item;
    Cbuf_AddText(&cmd_buffer, "pushmenu dynamic_resolution\n");
    return QMS_SILENT;
}

/* Between what the menu keeps for the scaler and what the renderer uses. */
static void copy_settings(bool to_renderer)
{
    const UsVkScalerId model = selected_model();
    if (Q_stricmp(model_cvar->string, usvkScalerGetKey(model)) != 0)
        Cvar_SetByVar(model_cvar, usvkScalerGetKey(model), to_renderer ? FROM_MENU : FROM_CODE);
    for (int i = 0; i < USVK_MAX_OPTIONS; ++i) {
        cvar_t *kept = settings[model][i];
        if (!kept)
            continue;
        const UsVkScalerOptionId option = (UsVkScalerOptionId)i;
        char name[64], text[32];
        scaler_option_cvar(option, name, text);
        cvar_t *used = Cvar_FindVar(name);
        if (!used)
            continue;
        UsVkSettings s;
        usvkSettingsInit(&s, NULL);
        usvkSettingsSet(&s, option, to_renderer ? kept->string : used->string);
        usvkSettingsGetText(&s, option, text, sizeof(text));
        if (strcmp(kept->string, text) != 0)
            Cvar_SetByVar(kept, text, to_renderer ? FROM_MENU : FROM_CODE);
        if (to_renderer)
            Cvar_SetByVar(used, text, FROM_MENU);
    }
}

static void scaler_pop(menuFrameWork_t *menu)
{
    Menu_Pop(menu);
    copy_settings(true);
    update_description(menu);
}

static bool scaler_push(menuFrameWork_t *menu)
{
    copy_settings(false);
    sync_availability(menu);
    update_description(menu);
    return Menu_Push(menu);
}

static menuSound_t settings_changed(menuCommon_t *item)
{
    scaler_pop(item->parent);
    sync_availability(item->parent);
    Menu_Init(item->parent);
    return QMS_SILENT;
}

static void scaler_draw(menuFrameWork_t *menu)
{
    sync_availability(menu);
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
    int count = 0, id;
    for (uint32_t row = 0; count < MAX_SCALERS && (id = usvkScalerGetMenuScaler(row)) >= 0; ++row) {
        if (id < MAX_SCALERS)
            menu_order[count++] = (UsVkScalerId)id;
    }
    menuSpinControl_t *selector = UI_Mallocz(sizeof(*selector));
    model_cvar = Cvar_Get("flt_upscaler", "off", CVAR_ARCHIVE);
    available_models = Cvar_WeakGet("flt_scaler_available");
    missing_cvar = Cvar_Get("flt_scaler_missing", "", CVAR_ROM | CVAR_NOARCHIVE);
    selector->generic.id = SCALER_ITEM_SELECTOR;
    selector->generic.type = MTYPE_PAIRS;
    selector->generic.name = UI_CopyString("model");
    selector->generic.status = UI_CopyString("Choose a super-resolution or neural model.");
    selector->generic.change = settings_changed;
    selector->cvar = model_cvar;
    selector->numItems = count;
    selector->itemnames = UI_Mallocz(((size_t)count + 1) * sizeof(char *));
    selector->itemvalues = UI_Mallocz(((size_t)count + 1) * sizeof(char *));
    for (int i = 0; i < count; ++i) {
        const UsVkScalerDescriptor *m = usvkScalerGetDescriptor(menu_order[i]);
        selector->itemnames[i] = UI_CopyString(m->label);
        selector->itemvalues[i] = UI_CopyString(m->key);
    }
    Menu_AddItem(menu, selector);

    for (int i = 0; i < count; ++i) {
        const UsVkScalerId model = menu_order[i];
        int option;
        for (uint32_t row = 0; (option = usvkScalerGetMenuOption(model, row)) >= 0; ++row) {
            if (option >= (int)USVK_MAX_OPTIONS)
                continue;
            char name[64], value[32];
            scaler_option_cvar((UsVkScalerOptionId)option, name, value);
            const cvar_t *used = Cvar_FindVar(name);
            /* The frame generator starts as the one that matches, not as another scaler's choice. */
            settings[model][option] = Cvar_Get(scaler_menu_cvar(model, (UsVkScalerOptionId)option),
                                               used && option != USVK_OPTION_FRAME_GEN_BACKEND ? used->string : value,
                                               CVAR_ARCHIVE);
            add_option_widget(menu, model, usvkScalerOptionGetDescriptor((UsVkScalerOptionId)option),
                              settings[model][option], settings_changed);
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
    unavailable->cvar = missing_cvar;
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

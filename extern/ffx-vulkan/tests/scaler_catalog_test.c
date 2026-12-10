/* SPDX-License-Identifier: MIT */
#include "ffx_vk_scaler_catalog.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

int main(void)
{
    CHECK(!ffxVkScalerModel(-1));
    CHECK(!ffxVkScalerModel(FFX_VK_SCALER_COUNT));
    CHECK(!ffxVkScalerOption(-1));
    CHECK(!ffxVkScalerOption(FFX_VK_SCALER_OPTION_COUNT));
    CHECK(!ffxVkScalerOptionValueValid(-1, 0, 0));
    CHECK(!ffxVkScalerOptionValueValid(1, -1, 0));
    CHECK(!ffxVkScalerOptionValueValid(1, 100, 0));
    for (int m = 0; m < FFX_VK_SCALER_COUNT; ++m) {
        const FfxVkScalerModel *model = ffxVkScalerModel(m);
        CHECK((int)model->id == m && model->key[0] && model->label[0]);
        for (int n = 0; n < m; ++n)
            CHECK(strcmp(model->key, ffxVkScalerModel(n)->key));
        for (int o = 0; o < FFX_VK_SCALER_OPTION_COUNT; ++o) {
            const FfxVkScalerOption *option = ffxVkScalerOption(o);
            bool supported = ffxVkScalerHasOption(m, o);
            CHECK(ffxVkScalerOptionVisible(m, o, NULL) == supported);
            CHECK(ffxVkScalerOptionValueValid(m, o, option->defaultValue) == supported);
            CHECK(!ffxVkScalerOptionValueValid(m, o, NAN));
            CHECK(!ffxVkScalerOptionValueValid(m, o, INFINITY));
            CHECK(!ffxVkScalerOptionValueValid(m, o, option->minimum - 1));
            CHECK(!ffxVkScalerOptionValueValid(m, o, option->maximum + 1));
        }
    }
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_OFF, FFX_VK_SCALER_OPTION_QUALITY));
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_INTEL_XESS, FFX_VK_SCALER_OPTION_AUTO_EXPOSURE));
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_NVIDIA_DLSS, FFX_VK_SCALER_OPTION_SHARPNESS));
    CHECK(!ffxVkScalerOptionConfigurable(-1, 0, NULL, ~0u));
    CHECK(!ffxVkScalerOptionConfigurable(FFX_VK_SCALER_COUNT, 0, NULL, ~0u));
    CHECK(!ffxVkScalerOptionConfigurable(FFX_VK_SCALER_FSR4_NEURAL, 0, NULL, 0));
    CHECK(ffxVkScalerOptionConfigurable(FFX_VK_SCALER_FSR4_NEURAL, 0, NULL, 1u << FFX_VK_SCALER_FSR4_NEURAL));
    CHECK(!ffxVkScalerOptionValueValid(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_QUALITY, 1.5f));
    CHECK(!ffxVkScalerOptionValueValid(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_AUTO_EXPOSURE, 0.5f));
    CHECK(ffxVkScalerOptionValueValid(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_SHARPNESS, 0.333f));
    float settings[FFX_VK_SCALER_OPTION_COUNT] = { 2, 0.4f, 0, 1, 0, 0 };
    CHECK(!ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_QUALITY, settings));
    CHECK(ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_SHARPNESS, settings));
    CHECK(ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_VARIANT, settings));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_VARIANT));
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_FSR3_1_4, FFX_VK_SCALER_OPTION_VARIANT));
    CHECK(ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR3_1_5, FFX_VK_SCALER_OPTION_QUALITY, settings));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_NVIDIA_DLSS, FFX_VK_SCALER_OPTION_DLSS_PRESET));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_QUALCOMM_SGSR2, FFX_VK_SCALER_OPTION_QUALITY));
    CHECK(!ffxVkScalerHasOption(FFX_VK_SCALER_QUALCOMM_SGSR2, FFX_VK_SCALER_OPTION_SHARPNESS));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_NVIDIA_NIS, FFX_VK_SCALER_OPTION_QUALITY));
    CHECK(ffxVkScalerHasOption(FFX_VK_SCALER_NVIDIA_NIS, FFX_VK_SCALER_OPTION_SHARPNESS));
    settings[FFX_VK_SCALER_OPTION_DYNAMIC_RESOLUTION] = 0;
    CHECK(ffxVkScalerOptionVisible(FFX_VK_SCALER_FSR4_NEURAL, FFX_VK_SCALER_OPTION_QUALITY, settings));
    CHECK(settings[FFX_VK_SCALER_OPTION_QUALITY] == 2);
    CHECK(ffxVkScalerModel(FFX_VK_SCALER_INTEL_XESS)->implementation == FFX_VK_SCALER_IMPLEMENTATION_NATIVE);
    CHECK(ffxVkScalerModel(FFX_VK_SCALER_NVIDIA_DLSS)->implementation == FFX_VK_SCALER_IMPLEMENTATION_NATIVE);

    CHECK(!ffxVkScalerModelByDisplayOrder(-1));
    CHECK(!ffxVkScalerModelByDisplayOrder(FFX_VK_SCALER_COUNT));
    unsigned seen = 0u;
    for (int i = 0; i < FFX_VK_SCALER_COUNT; ++i) {
        const FfxVkScalerModel *m = ffxVkScalerModelByDisplayOrder(i);
        CHECK(m != NULL);
        seen |= (1u << (unsigned)m->id);
    }
    CHECK(seen == ((1u << FFX_VK_SCALER_COUNT) - 1u));
    CHECK(ffxVkScalerModelByDisplayOrder(0)->id == FFX_VK_SCALER_OFF);
    CHECK(ffxVkScalerModelByDisplayOrder(1)->id == FFX_VK_SCALER_UNIFIED_AUTO);
    CHECK(ffxVkScalerModelByDisplayOrder(2)->id == FFX_VK_SCALER_FSR3_1_4);
    CHECK(ffxVkScalerModelByDisplayOrder(3)->id == FFX_VK_SCALER_FSR3_1_5);
    CHECK(ffxVkScalerModelByDisplayOrder(4)->id == FFX_VK_SCALER_FSR4_NEURAL);
    CHECK(ffxVkScalerModelByDisplayOrder(5)->id == FFX_VK_SCALER_NVIDIA_NIS);
    CHECK(ffxVkScalerModelByDisplayOrder(6)->id == FFX_VK_SCALER_NVIDIA_DLSS);
    CHECK(ffxVkScalerModelByDisplayOrder(7)->id == FFX_VK_SCALER_INTEL_XESS);
    CHECK(ffxVkScalerModelByDisplayOrder(8)->id == FFX_VK_SCALER_QUALCOMM_SGSR2);
    return 0;
}

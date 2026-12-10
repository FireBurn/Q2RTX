// SPDX-License-Identifier: MIT
// UniversalScalers-Vulkan public C11/C++17 API for Card-Agnostic DLSS 5 Neural Rendering.
// Wraps the MIT-licensed DLSSNR-AMD Vulkan runtime (Copyright (c) 2026 mochizuki0323)
// with Wave32 software MMA fallback (AMD RDNA2, etc.), FP16 CoopMat (RDNA3 / RTX / Arc),
// and FP8 CoopMat (RDNA4 / RTX 50).

#ifndef FFX_VK_DLSS_NR_H
#define FFX_VK_DLSS_NR_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum FfxVkDlssNrTier {
    FFX_VK_DLSS_NR_TIER_AUTO = 0,
    FFX_VK_DLSS_NR_TIER_GENERIC_WAVE32 = 1,
    FFX_VK_DLSS_NR_TIER_COOPMAT_FP16 = 2,
    FFX_VK_DLSS_NR_TIER_COOPMAT_FP8 = 3,
    FFX_VK_DLSS_NR_TIER_UNAVAILABLE = 4
} FfxVkDlssNrTier;

typedef enum FfxVkDlssNrStyle {
    FFX_VK_DLSS_NR_STYLE_DEFAULT = 0,
    FFX_VK_DLSS_NR_STYLE_NATURAL = 1,
    FFX_VK_DLSS_NR_STYLE_CINEMATIC = 2
} FfxVkDlssNrStyle;

typedef enum FfxVkDlssNrModel {
    FFX_VK_DLSS_NR_MODEL_AUTO = 0,
    FFX_VK_DLSS_NR_MODEL_SILVER_AARDWOLD = 1,
    FFX_VK_DLSS_NR_MODEL_SMALL_FP8 = 2
} FfxVkDlssNrModel;

typedef struct FfxVkDlssNrCapabilities {
    FfxVkDlssNrTier bestTier;
    bool supportsGenericWave32;
    bool supportsCoopMatFp16;
    bool supportsCoopMatFp8;
    char reason[256];
} FfxVkDlssNrCapabilities;

typedef struct FfxVkDlssNrCreateInfo {
    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    VkQueue queue;
    uint32_t queueFamilyIndex;
    uint32_t displayWidth;
    uint32_t displayHeight;
    float modelScale; /* <=0 => auto (0.5f on Generic Wave32, 1.0f on CoopMat); clamped [0.25, 1.0] */
    const char *modelDir;  /* directory containing CC_SILVER_AARDWOLD.bin / CC_SMALL_FP8.bin */
    const char *shaderDir; /* directory containing tier subdirs + passes/ (NULL => build default) */
    FfxVkDlssNrModel model;
    FfxVkDlssNrTier preferredTier;
    bool enableTemporal;
    bool enableBufferDeviceAddress;
} FfxVkDlssNrCreateInfo;

typedef struct FfxVkDlssNrDispatchDesc {
    VkCommandBuffer commandBuffer;
    VkImage colorInput;
    VkImageView colorInputView;
    VkImage colorOutput;
    VkImageView colorOutputView;
    VkFormat colorFormat;
    VkImageLayout inputLayout;
    VkImageLayout outputLayout;
    bool inputIsLinear;
    VkImage motionImage;       /* optional */
    VkImageView motionView;
    VkFormat motionFormat;
    VkImageLayout motionLayout;
    uint32_t motionWidth;      /* 0 => displayWidth */
    uint32_t motionHeight;     /* 0 => displayHeight */
    float motionScaleX;
    float motionScaleY;
    VkImage depthImage;        /* optional */
    VkImageView depthView;
    VkFormat depthFormat;
    VkImageLayout depthLayout;
    bool depthInverted;
    float intensity;           /* 0.0f .. 1.0f */
    FfxVkDlssNrStyle style;
    bool reset;
    bool useTemporal;
} FfxVkDlssNrDispatchDesc;

typedef struct FfxVkDlssNrContext_T FfxVkDlssNrContext;

const char *ffxVkDlssNrTierName(FfxVkDlssNrTier tier);

VkResult ffxVkDlssNrQueryCapabilities(
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    FfxVkDlssNrCapabilities *outCaps);

VkResult ffxVkDlssNrCreate(
    const FfxVkDlssNrCreateInfo *createInfo,
    FfxVkDlssNrContext **outContext,
    char *outError,
    uint32_t outErrorSize);

VkResult ffxVkDlssNrDispatch(
    FfxVkDlssNrContext *context,
    const FfxVkDlssNrDispatchDesc *dispatchDesc);

void ffxVkDlssNrDestroy(FfxVkDlssNrContext *context);

FfxVkDlssNrTier ffxVkDlssNrGetActiveTier(const FfxVkDlssNrContext *context);

void ffxVkDlssNrGetModelExtent(
    const FfxVkDlssNrContext *context,
    uint32_t *outWidth,
    uint32_t *outHeight);

float ffxVkDlssNrGetLastGpuMs(const FfxVkDlssNrContext *context);

#ifdef __cplusplus
}
#endif

#endif /* FFX_VK_DLSS_NR_H */

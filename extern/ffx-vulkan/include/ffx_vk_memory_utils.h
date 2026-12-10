/* SPDX-License-Identifier: MIT
 * Portable Vulkan memory-type selection helper.
 * Skips protected, unrequested device-coherent, and unrequested lazily-allocated
 * memory types, and falls back gracefully on Unified Memory Architecture (UMA) GPUs
 * where device-local heaps are also host-visible.
 */
#ifndef FFX_VK_MEMORY_UTILS_H
#define FFX_VK_MEMORY_UTILS_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#if defined(__cplusplus)
extern "C" {
#endif

static inline uint32_t ffxVkSelectMemoryTypeIndex(
    const VkPhysicalDeviceMemoryProperties *props,
    uint32_t typeBits,
    VkMemoryPropertyFlags required,
    VkBool32 deviceCoherentEnabled,
    VkMemoryPropertyFlags *outFlags)
{
    uint32_t bestCandidate = UINT32_MAX;
    uint32_t umaFallback = UINT32_MAX;
    VkMemoryPropertyFlags bestFlags = 0u;
    VkMemoryPropertyFlags umaFlags = 0u;

    if (outFlags)
        *outFlags = 0u;
    if (!props || typeBits == 0u)
        return UINT32_MAX;

    for (uint32_t i = 0u; i < props->memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        if ((typeBits & (1u << i)) == 0u)
            continue;

        const VkMemoryPropertyFlags flags = props->memoryTypes[i].propertyFlags;

        /* VK_AMD_device_coherent_memory exposes memory types even when the
         * logical device did not enable that feature (VUID-02790). */
        if (deviceCoherentEnabled != VK_TRUE &&
            (flags & VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD) != 0u)
            continue;

        /* Protected memory requires the protectedMemory device feature and
         * protected command buffers; ordinary command buffers read garbage (VUID-01872). */
        if ((flags & VK_MEMORY_PROPERTY_PROTECTED_BIT) != 0u &&
            (required & VK_MEMORY_PROPERTY_PROTECTED_BIT) == 0u)
            continue;

        /* Lazily allocated memory cannot back normal buffers or images unless
         * explicitly requested for transient attachments. */
        if ((flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) != 0u &&
            (required & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) == 0u)
            continue;

        if ((flags & required) != required)
            continue;

        /* On discrete GPUs prefer invisible DEVICE_LOCAL heaps; retain the first
         * DEVICE_LOCAL | HOST_VISIBLE match as fallback for UMA devices (Apple, APUs). */
        if (required == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT &&
            (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u) {
            if (umaFallback == UINT32_MAX) {
                umaFallback = i;
                umaFlags = flags;
            }
            continue;
        }

        if (bestCandidate == UINT32_MAX) {
            bestCandidate = i;
            bestFlags = flags;
        }

        /* Prefer HOST_COHERENT immediately when HOST_VISIBLE is requested. */
        if ((required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u &&
            (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u) {
            if (outFlags)
                *outFlags = flags;
            return i;
        }

        /* For pure DEVICE_LOCAL, the first non-host-visible plain local type is ideal. */
        if (required == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            if (outFlags)
                *outFlags = flags;
            return i;
        }
    }

    if (bestCandidate != UINT32_MAX) {
        if (outFlags)
            *outFlags = bestFlags;
        return bestCandidate;
    }

    if (umaFallback != UINT32_MAX) {
        if (outFlags)
            *outFlags = umaFlags;
        return umaFallback;
    }

    return UINT32_MAX;
}

#if defined(__cplusplus)
}
#endif

#endif /* FFX_VK_MEMORY_UTILS_H */

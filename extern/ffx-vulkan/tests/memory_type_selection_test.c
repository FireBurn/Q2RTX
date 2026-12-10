/* SPDX-License-Identifier: MIT
 * Unit tests for ffxVkSelectMemoryTypeIndex across discrete, PHOENIX protected,
 * UMA/Apple Silicon, AMD device-coherent, lazily-allocated, and host-visible layouts.
 */
#include "ffx_vk_memory_utils.h"
#include <assert.h>
#include <string.h>

static VkPhysicalDeviceMemoryProperties make_props(
    const VkMemoryPropertyFlags *flags, uint32_t count)
{
    VkPhysicalDeviceMemoryProperties props;
    memset(&props, 0, sizeof(props));
    props.memoryTypeCount = count;
    for (uint32_t i = 0u; i < count; ++i) {
        props.memoryTypes[i].propertyFlags = flags[i];
        props.memoryTypes[i].heapIndex = 0u;
    }
    return props;
}

int main(void)
{
    VkMemoryPropertyFlags out = 0u;

    /* 1. Null/zero edge cases */
    assert(ffxVkSelectMemoryTypeIndex(NULL, 0xFFu, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, &out) == UINT32_MAX);
    assert(out == 0u);

    /* 2. RADV PHOENIX / Z1 Extreme layout: protected DEVICE_LOCAL types listed AFTER plain */
    {
        const VkMemoryPropertyFlags phoenix[] = {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD,
        };
        VkPhysicalDeviceMemoryProperties p = make_props(phoenix, 5u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x1Fu, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, &out) == 1u);
        assert((out & VK_MEMORY_PROPERTY_PROTECTED_BIT) == 0u);
        assert(ffxVkSelectMemoryTypeIndex(&p, (1u << 3) | (1u << 4), VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, &out) == UINT32_MAX);
        assert(ffxVkSelectMemoryTypeIndex(&p, (1u << 3), VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT, VK_FALSE, &out) == 3u);
    }

    /* 3. Discrete GPU prefers invisible DEVICE_LOCAL over BAR (DEVICE_LOCAL | HOST_VISIBLE) */
    {
        const VkMemoryPropertyFlags discrete[] = {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        };
        VkPhysicalDeviceMemoryProperties p = make_props(discrete, 2u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x03u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, &out) == 1u);
        assert((out & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0u);
    }

    /* 4. Apple Silicon / UMA: all DEVICE_LOCAL types are also HOST_VISIBLE -> fallback must succeed */
    {
        const VkMemoryPropertyFlags uma[] = {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        };
        VkPhysicalDeviceMemoryProperties p = make_props(uma, 2u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x03u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, &out) == 0u);
        assert((out & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u);
    }

    /* 5. UMA with protected type first -> skips protected, uses plain UMA fallback */
    {
        const VkMemoryPropertyFlags umaProtected[] = {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        };
        VkPhysicalDeviceMemoryProperties p = make_props(umaProtected, 2u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x03u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, &out) == 1u);
    }

    /* 6. VK_AMD_device_coherent_memory gating */
    {
        const VkMemoryPropertyFlags coherent[] = {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        };
        VkPhysicalDeviceMemoryProperties p = make_props(coherent, 2u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x01u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, NULL) == UINT32_MAX);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x03u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, NULL) == 1u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x01u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_TRUE, NULL) == 0u);
    }

    /* 7. Lazily allocated memory is skipped unless explicitly requested */
    {
        const VkMemoryPropertyFlags lazy[] = {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        };
        VkPhysicalDeviceMemoryProperties p = make_props(lazy, 2u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x01u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, NULL) == UINT32_MAX);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x03u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, NULL) == 1u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x03u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, VK_FALSE, NULL) == 0u);
    }

    /* 8. Host visible prefers HOST_COHERENT, falls back to non-coherent */
    {
        const VkMemoryPropertyFlags host[] = {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        };
        VkPhysicalDeviceMemoryProperties p = make_props(host, 2u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x03u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_FALSE, &out) == 1u);
        assert((out & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0x01u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_FALSE, &out) == 0u);
    }

    /* 9. Zero typeBits or empty properties */
    {
        const VkMemoryPropertyFlags simple[] = { VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT };
        VkPhysicalDeviceMemoryProperties p = make_props(simple, 1u);
        assert(ffxVkSelectMemoryTypeIndex(&p, 0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, NULL) == UINT32_MAX);
        p.memoryTypeCount = 0u;
        assert(ffxVkSelectMemoryTypeIndex(&p, 1u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_FALSE, NULL) == UINT32_MAX);
    }

    return 0;
}

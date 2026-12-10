/*
Copyright (C) 2018 Christoph Schied
Copyright (C) 2019, NVIDIA CORPORATION. All rights reserved.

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

#include "shared/shared.h"
#include "common/bsp.h"
#include "common/cmd.h"
#include "common/common.h"
#include "common/cvar.h"
#include "common/files.h"
#include "common/math.h"
#include "client/video.h"
#include "client/client.h"
#include "refresh/debug.h"
#include "refresh/refresh.h"
#include "refresh/images.h"
#include "refresh/models.h"
#include "system/hunk.h"
#include "vkpt.h"
#include "material.h"
#include "fog.h"
#include "cameras.h"
#include "physical_sky.h"
#include "conversion.h"
#include "../../client/client.h"
#include "../../client/ui/ui.h"

#include "shader/vertex_buffer.h"

#include <vulkan/vulkan.h>
#include <SDL2/SDL.h>
#include <SDL2/SDL_vulkan.h>

#ifdef VKPT_UNIVERSAL_SCALERS
#include "usvk.h"
#endif
#include "video_recorder.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

cvar_t *cvar_profiler = NULL;
cvar_t *cvar_profiler_samples = NULL;
cvar_t *cvar_profiler_scale = NULL;
cvar_t *cvar_hdr = NULL;
cvar_t *cvar_vsync = NULL;
cvar_t *cvar_pt_caustics = NULL;
cvar_t *cvar_pt_enable_nodraw = NULL;
cvar_t *cvar_pt_enable_surface_lights = NULL;
cvar_t *cvar_pt_enable_surface_lights_warp = NULL;
cvar_t* cvar_pt_surface_lights_fake_emissive_algo = NULL;
cvar_t* cvar_pt_surface_lights_threshold = NULL;
cvar_t* cvar_pt_bsp_radiance_scale = NULL;
cvar_t *cvar_pt_bsp_sky_lights = NULL;
cvar_t *cvar_pt_accumulation_rendering = NULL;
cvar_t *cvar_pt_accumulation_rendering_framenum = NULL;
cvar_t *cvar_pt_projection = NULL;
cvar_t *cvar_pt_dof = NULL;
cvar_t* cvar_pt_freecam = NULL;
cvar_t *cvar_pt_nearest = NULL;
cvar_t *cvar_pt_bilerp_chars = NULL;
cvar_t *cvar_pt_bilerp_pics = NULL;
cvar_t *cvar_pt_waterwarp = NULL;
cvar_t *cvar_drs_enable = NULL;
cvar_t *cvar_drs_target = NULL;
cvar_t *cvar_drs_minscale = NULL;
cvar_t *cvar_drs_maxscale = NULL;
cvar_t *cvar_drs_adjust_up = NULL;
cvar_t *cvar_drs_adjust_down = NULL;
cvar_t *cvar_drs_gain = NULL;
cvar_t *cvar_drs_last_scale = NULL;
cvar_t *cvar_tm_blend_enable = NULL;
cvar_t *cvar_ui_hdr_nits = NULL; /* HDR mode UI (stretch pic) brightness in nits */
extern cvar_t *scr_viewsize;
extern cvar_t *cvar_bloom_enable;
extern cvar_t* cvar_flt_taa;
static int drs_current_scale = 0;
static int drs_effective_scale = 0;
static bool drs_last_frame_world = false;

cvar_t* cvar_min_driver_version_nvidia = NULL;
cvar_t* cvar_min_driver_version_amd = NULL;
cvar_t *cvar_ray_tracing_api = NULL;
cvar_t *cvar_vk_validation = NULL;

#if USE_DEBUG
cvar_t *cvar_pt_test_shell = NULL;
#endif

extern uiStatic_t uis;

#ifdef VKPT_DEVICE_GROUPS
cvar_t *cvar_sli = NULL;
#endif

#ifdef VKPT_IMAGE_DUMPS
cvar_t *cvar_dump_image = NULL;
#endif

byte cluster_debug_mask[VIS_MAX_BYTES];
int cluster_debug_index;

#define UBO_CVAR_DO(name, default_value) cvar_t *cvar_##name;
UBO_CVAR_LIST
#undef UBO_CVAR_DO

static bsp_t *bsp_world_model;

static bool temporal_frame_valid = false;

static int world_anim_frame = 0;

static vec3_t avg_envmap_color = { 0.f };

static image_t *water_normal_texture = NULL;

int num_accumulated_frames = 0;

static bool frame_ready = false;

static float sky_rotation = 0.f;
static int sky_autorotate = 0;
static vec3_t sky_axis = { 0.f };

#define NUM_TAA_SAMPLES 128
static vec2_t taa_samples[NUM_TAA_SAMPLES];

typedef enum {
	VKPT_INIT_DEFAULT            = (0),
	VKPT_INIT_SWAPCHAIN_RECREATE = (1 << 1),
	VKPT_INIT_RELOAD_SHADER      = (1 << 2),
} VkptInitFlags_t;

typedef struct VkptInit_s {
	const char *name;
	VkResult (*initialize)(void);
	VkResult (*destroy)(void);
	VkptInitFlags_t flags;
	int is_initialized;
} VkptInit_t;
VkptInit_t vkpt_initialization[] = {
	{ "profiler", vkpt_profiler_initialize,            vkpt_profiler_destroy,                VKPT_INIT_DEFAULT,            0 },
	{ "vbo",      vkpt_vertex_buffer_create,           vkpt_vertex_buffer_destroy,           VKPT_INIT_DEFAULT,            0 },
	{ "ubo",      vkpt_uniform_buffer_create,          vkpt_uniform_buffer_destroy,          VKPT_INIT_DEFAULT,            0 },
	{ "textures", vkpt_textures_initialize,            vkpt_textures_destroy,                VKPT_INIT_DEFAULT,            0 },
	{ "shadowmap", 	vkpt_shadow_map_initialize,        vkpt_shadow_map_destroy,              VKPT_INIT_DEFAULT,            0 },
	{ "shadowmap|", vkpt_shadow_map_create_pipelines,  vkpt_shadow_map_destroy_pipelines,    VKPT_INIT_RELOAD_SHADER ,     0 },
	{ "images",   vkpt_create_images,                  vkpt_destroy_images,                  VKPT_INIT_SWAPCHAIN_RECREATE, 0 },
	{ "draw",     vkpt_draw_initialize,                vkpt_draw_destroy,                    VKPT_INIT_DEFAULT,            0 },
	{ "pt",       vkpt_pt_init,                        vkpt_pt_destroy,                      VKPT_INIT_DEFAULT,            0 },
	{ "pt|",      vkpt_pt_create_pipelines,            vkpt_pt_destroy_pipelines,            VKPT_INIT_RELOAD_SHADER,      0 },
	{ "draw|",    vkpt_draw_create_pipelines,          vkpt_draw_destroy_pipelines,          VKPT_INIT_SWAPCHAIN_RECREATE
																						   | VKPT_INIT_RELOAD_SHADER,      0 },
	{ "debug",    vkpt_debugdraw_create,               vkpt_debugdraw_destroy,               VKPT_INIT_DEFAULT,            0 },
	{ "debug|",   vkpt_debugdraw_create_pipelines,     vkpt_debugdraw_destroy_pipelines,     VKPT_INIT_SWAPCHAIN_RECREATE
																						   | VKPT_INIT_RELOAD_SHADER,      0 },
	{ "vbo|",     vkpt_vertex_buffer_create_pipelines, vkpt_vertex_buffer_destroy_pipelines, VKPT_INIT_RELOAD_SHADER,      0 },
	{ "asvgf",    vkpt_asvgf_initialize,               vkpt_asvgf_destroy,                   VKPT_INIT_DEFAULT,            0 },
	{ "asvgf|",   vkpt_asvgf_create_pipelines,         vkpt_asvgf_destroy_pipelines,         VKPT_INIT_RELOAD_SHADER,      0 },
	{ "bloom",    vkpt_bloom_initialize,               vkpt_bloom_destroy,                   VKPT_INIT_DEFAULT,            0 },
	{ "bloom|",   vkpt_bloom_create_pipelines,         vkpt_bloom_destroy_pipelines,         VKPT_INIT_RELOAD_SHADER,      0 },
	{ "tonemap",  vkpt_tone_mapping_initialize,        vkpt_tone_mapping_destroy,            VKPT_INIT_DEFAULT,            0 },
	{ "tonemap|", vkpt_tone_mapping_create_pipelines,  vkpt_tone_mapping_destroy_pipelines,  VKPT_INIT_RELOAD_SHADER,      0 },
	{ "upscaler", vkpt_upscaler_initialize,            vkpt_upscaler_destroy,                VKPT_INIT_DEFAULT,            0 },
	{ "upscaler|",vkpt_upscaler_create_pipelines,      vkpt_upscaler_destroy_pipelines,      VKPT_INIT_SWAPCHAIN_RECREATE
	                                                                                         | VKPT_INIT_RELOAD_SHADER,      0 },
	{ "dlss_nr",  vkpt_dlss_nr_initialize,             vkpt_dlss_nr_destroy,                 VKPT_INIT_SWAPCHAIN_RECREATE, 0 },

	{ "physicalSky", vkpt_physical_sky_initialize,         vkpt_physical_sky_destroy,            VKPT_INIT_DEFAULT,        0 },
	{ "physicalSky|", vkpt_physical_sky_create_pipelines,  vkpt_physical_sky_destroy_pipelines,  VKPT_INIT_RELOAD_SHADER,  0 },
	{ "godrays",    vkpt_initialize_god_rays,           vkpt_destroy_god_rays,              VKPT_INIT_DEFAULT,             0 },
	{ "godrays|",   vkpt_god_rays_create_pipelines,     vkpt_god_rays_destroy_pipelines,    VKPT_INIT_RELOAD_SHADER,       0 },
	{ "godraysI",   vkpt_god_rays_update_images,        vkpt_god_rays_noop,                 VKPT_INIT_SWAPCHAIN_RECREATE,  0 },
};

// Values returned by pick_surface_format_*
typedef struct picked_surface_format_s {
	// Swapchain surface format
	VkSurfaceFormatKHR surface_fmt;
	// Swapchain image view format. This will always be an *_SRGB format, while the surface format may not.
	VkFormat swapchain_view_fmt;
} picked_surface_format_t;

void debug_output(const char* format, ...);
static void recreate_swapchain(void);

static void viewsize_changed(cvar_t *self)
{
	Cvar_ClampInteger(scr_viewsize, 25, 200);
	Com_Printf("Resolution scale: %d%%\n", scr_viewsize->integer);
}

static void pt_nearest_changed(cvar_t* self)
{
	vkpt_invalidate_texture_descriptors();
}

static void drs_target_changed(cvar_t *self)
{
	Cvar_ClampInteger(self, 30, 240);
}

static void drs_minscale_changed(cvar_t *self)
{
	Cvar_ClampInteger(self, 25, 100);
}

static void drs_maxscale_changed(cvar_t *self)
{
	Cvar_ClampInteger(self, 50, 200);
}

static void accumulation_cvar_changed(cvar_t* self)
{
	// Reset accumulation rendering on DoF parameter change
	num_accumulated_frames = 0;
}

static inline bool extents_equal(VkExtent2D a, VkExtent2D b)
{
	return a.width == b.width && a.height == b.height;
}

static VkExtent2D get_render_extent(void)
{
	VkExtent2D result;
	if (vkpt_upscaler_get_exact_render_extent(qvk.extent_unscaled, &result))
	{
		/* Q2RTX traces primary/lighting rays in two half-width checkerboard
		 * fields, so the engine render width must remain even; recovered
		 * providers with odd input widths crop the top-left valid rectangle. */
		result.width = (result.width + 1) & ~1;
		return result;
	}

	int scale = vkpt_upscaler_requested_render_scale();
	const bool fsr_dynamic_resolution = vkpt_upscaler_is_requested() && scale == 0;
	/* Fixed-ratio FSR models own their exact scale. The explicit FSR4 DRS model
	 * returns zero here, deliberately restoring the existing bounded profiler
	 * controller instead of using a static graph at an arbitrary ratio. */
	if(scale <= 0 && drs_effective_scale)
	{
		scale = drs_effective_scale;
	}
	/* An upscaler's render input must not exceed its display output. The legacy
	 * Q2RTX DRS controller legitimately permits supersampling up to 200% when
	 * TAA is selected, but the explicit FSR4 DRS model must cap that controller
	 * at native resolution. */
	if(scale <= 0)
	{
		scale = scr_viewsize->integer;
		if(cvar_drs_enable->integer)
		{
			// Ensure render extent stays below get_screen_image_extent() result
			scale = min(cvar_drs_maxscale->integer, scale);
		}
	}
	if (fsr_dynamic_resolution)
		scale = min(scale, 100);

	result.width = (uint32_t)(qvk.extent_unscaled.width * (float)scale / 100.f);
	result.height = (uint32_t)(qvk.extent_unscaled.height * (float)scale / 100.f);

	result.width = (result.width + 1) & ~1;

	return result;
}

static VkExtent2D get_screen_image_extent(void)
{
	VkExtent2D result;
	if (vkpt_upscaler_is_requested())
	{
		/* Fixed-model providers always reconstruct to the display extent.  Ignore
		 * legacy DRS allocation ranges while one is requested. */
		result = qvk.extent_unscaled;
	}
	else if (cvar_drs_enable->integer)
	{
		int image_scale = max(cvar_drs_minscale->integer, cvar_drs_maxscale->integer);

		result.width = (uint32_t)(qvk.extent_unscaled.width * (float)image_scale / 100.f);
		result.height = (uint32_t)(qvk.extent_unscaled.height * (float)image_scale / 100.f);
	}
	else
	{
		result.width = max(qvk.extent_render.width, qvk.extent_unscaled.width);
		result.height = max(qvk.extent_render.height, qvk.extent_unscaled.height);
	}

	/* Temporal providers may dispatch in 8-pixel output tiles.  Keep image
	 * allocations padded even when a window extent is not tile-aligned; valid
	 * render/display extents remain unchanged. */
	result.width = (result.width + 7u) & ~7u;
	result.height = (result.height + 7u) & ~7u;

	return result;
}

void vkpt_reset_accumulation()
{
	num_accumulated_frames = 0;
}

VkResult
vkpt_initialize_all(VkptInitFlags_t init_flags)
{
	vkDeviceWaitIdle(qvk.device);

	qvk.extent_render = get_render_extent();
	qvk.extent_screen_images = get_screen_image_extent();

	qvk.extent_taa_images.width = max(qvk.extent_screen_images.width, qvk.extent_unscaled.width);
	qvk.extent_taa_images.height = max(qvk.extent_screen_images.height, qvk.extent_unscaled.height);
	qvk.extent_taa_images.width = (qvk.extent_taa_images.width + 7u) & ~7u;
	qvk.extent_taa_images.height = (qvk.extent_taa_images.height + 7u) & ~7u;

	qvk.gpu_slice_width = (qvk.extent_render.width + qvk.device_count - 1) / qvk.device_count;

	for(int i = 0; i < LENGTH(vkpt_initialization); i++) {
		VkptInit_t *init = vkpt_initialization + i;
		if((init->flags & init_flags) != init_flags)
			continue;
		
		// some entries will respond to multiple events --- do not initialize twice
		if (init->is_initialized)
			continue;

		init->is_initialized = init->initialize
			? (init->initialize() == VK_SUCCESS)
			: 1;
		assert(init->is_initialized);

		if (!init->is_initialized)
		  Com_Error(ERR_FATAL, "Couldn't initialize %s.\n", init->name);
	}

	if ((VKPT_INIT_DEFAULT & init_flags) == init_flags)
	{
		if (!initialize_transparency())
			return VK_RESULT_MAX_ENUM;
	}

	vkpt_textures_prefetch();

	water_normal_texture = IMG_Find("textures/water_n.tga", IT_SKIN, IF_PERMANENT);

	return VK_SUCCESS;
}

VkResult
vkpt_destroy_all(VkptInitFlags_t destroy_flags)
{
	vkDeviceWaitIdle(qvk.device);

	for(int i = LENGTH(vkpt_initialization) - 1; i >= 0; i--) {
		VkptInit_t *init = vkpt_initialization + i;
		if((init->flags & destroy_flags) != destroy_flags)
			continue;
		
		// some entries will respond to multiple events --- do not destroy twice
		if (!init->is_initialized)
			continue;

		init->is_initialized = init->destroy
			? !(init->destroy() == VK_SUCCESS)
			: 0;
		assert(!init->is_initialized);
	}

	if ((VKPT_INIT_DEFAULT & destroy_flags) == destroy_flags)
	{
		destroy_transparency();
		vkpt_light_buffers_destroy();
	}

	return VK_SUCCESS;
}

void
vkpt_reload_shader(void)
{
	char buf[1024];
#ifdef _WIN32
	FILE *f = _popen("compile_shaders.bat", "r");
#else
	FILE *f = popen("make -j compile_shaders", "r");
#endif
	if(f) {
		while(fgets(buf, sizeof buf, f)) {
			Com_Printf("%s", buf);
		}
#ifdef _WIN32
		_pclose(f);
#else
		pclose(f);
#endif
	}

	vkpt_destroy_shader_modules();
	vkpt_load_shader_modules();

	vkpt_destroy_all(VKPT_INIT_RELOAD_SHADER);
	vkpt_initialize_all(VKPT_INIT_RELOAD_SHADER);
}

static void vkpt_reload_textures(void)
{
	IMG_ReloadAll();
}

//
//
//

vkpt_refdef_t vkpt_refdef = {
	.z_near = 1.0f,
	.z_far  = 4096.0f,
};

QVK_t qvk = {
	.draw_width         = 1920,
	.draw_height        = 1080,
	.frame_counter      = 0,
};

#define VK_EXTENSION_DO(a) PFN_##a q##a = 0;
LIST_EXTENSIONS_ACCEL_STRUCT
LIST_EXTENSIONS_RAY_PIPELINE
LIST_EXTENSIONS_DEBUG
LIST_EXTENSIONS_INSTANCE
#undef VK_EXTENSION_DO

const char *vk_validation_layers[] = {
	"VK_LAYER_KHRONOS_validation"
};

const char *vk_requested_instance_extensions[] = {
	VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
	VK_EXT_DEBUG_REPORT_EXTENSION_NAME,
#ifdef VKPT_DEVICE_GROUPS
	VK_KHR_DEVICE_GROUP_CREATION_EXTENSION_NAME,
#endif
};

const char *vk_requested_device_extensions_common[] = {
	VK_KHR_SWAPCHAIN_EXTENSION_NAME,
#ifdef VKPT_DEVICE_GROUPS
	VK_KHR_DEVICE_GROUP_EXTENSION_NAME,
	VK_KHR_BIND_MEMORY_2_EXTENSION_NAME,
#endif
};

const char *vk_requested_device_extensions_ray_pipeline[] = {
	VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
	VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
	VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
	VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
};

const char* vk_requested_device_extensions_ray_query[] = {
	VK_KHR_RAY_QUERY_EXTENSION_NAME,
	VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
	VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
};

#define OPTIONAL_INSTANCE_EXTENSIONS		\
	VK_OPT_EXT_DO(VK_EXT_SWAPCHAIN_COLOR_SPACE)

enum optional_instance_extension_id
{
#define VK_OPT_EXT_DO(ext)	OPT_EXT_ ## ext,
	OPTIONAL_INSTANCE_EXTENSIONS
#undef VK_OPT_EXT_DO
	NUM_OPTIONAL_INSTANCE_EXTENSIONS
};

static const char *optional_instance_extension_name[NUM_OPTIONAL_INSTANCE_EXTENSIONS] = {
#define VK_OPT_EXT_DO(ext)	ext ## _EXTENSION_NAME,
	OPTIONAL_INSTANCE_EXTENSIONS
#undef VK_OPT_EXT_DO
};

#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
#define VKPT_OPT_EXT_FLOAT8 VK_OPT_EXT_DO(VK_EXT_SHADER_FLOAT8)
#else
#define VKPT_OPT_EXT_FLOAT8
#endif

#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
#define VKPT_OPT_EXT_COOPMAT2 VK_OPT_EXT_DO(VK_NV_COOPERATIVE_MATRIX_2)
#else
#define VKPT_OPT_EXT_COOPMAT2
#endif

#define OPTIONAL_DEVICE_EXTENSIONS						\
	VK_OPT_EXT_DO(VK_KHR_LINE_RASTERIZATION)			\
	VK_OPT_EXT_DO(VK_KHR_SHADER_NON_SEMANTIC_INFO)		\
	VK_OPT_EXT_DO(VK_EXT_DEBUG_MARKER)					\
	VK_OPT_EXT_DO(VK_KHR_COMPUTE_SHADER_DERIVATIVES)	\
	VK_OPT_EXT_DO(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT) \
	VK_OPT_EXT_DO(VK_KHR_COOPERATIVE_MATRIX)			\
	VKPT_OPT_EXT_FLOAT8									\
	VKPT_OPT_EXT_COOPMAT2

enum optional_device_extension_id
{
#define VK_OPT_EXT_DO(ext)	OPT_EXT_ ## ext,
	OPTIONAL_DEVICE_EXTENSIONS
#undef VK_OPT_EXT_DO
	NUM_OPTIONAL_DEVICE_EXTENSIONS
};

static const char *optional_device_extension_name[NUM_OPTIONAL_DEVICE_EXTENSIONS] = {
#define VK_OPT_EXT_DO(ext)	ext ## _EXTENSION_NAME,
	OPTIONAL_DEVICE_EXTENSIONS
#undef VK_OPT_EXT_DO
};

static const VkApplicationInfo vk_app_info = {
	.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	.pApplicationName   = "quake 2 pathtracing",
	.applicationVersion = VK_MAKE_VERSION(1, 0, 0),
	.pEngineName        = "vkpt",
	.engineVersion      = VK_MAKE_VERSION(1, 0, 0),
	.apiVersion         = VK_API_VERSION_1_3,
};

/* use this to override file names */
static const char *shader_module_file_names[NUM_QVK_SHADER_MODULES];

void
get_vk_extension_list(
		const char *layer,
		uint32_t *num_extensions,
		VkExtensionProperties **ext)
{
	_VK(vkEnumerateInstanceExtensionProperties(layer, num_extensions, NULL));
	*ext = malloc(sizeof(**ext) * *num_extensions);
	_VK(vkEnumerateInstanceExtensionProperties(layer, num_extensions, *ext));
}

void
get_vk_layer_list(
		uint32_t *num_layers,
		VkLayerProperties **ext)
{
	_VK(vkEnumerateInstanceLayerProperties(num_layers, NULL));
	*ext = malloc(sizeof(**ext) * *num_layers);
	_VK(vkEnumerateInstanceLayerProperties(num_layers, *ext));
}

static VKAPI_ATTR VkBool32 VKAPI_CALL
vk_debug_callback(
		VkDebugUtilsMessageSeverityFlagBitsEXT severity,
		VkDebugUtilsMessageTypeFlagsEXT type,
		const VkDebugUtilsMessengerCallbackDataEXT* callback_data,
		void *user_data)
{
	Com_EPrintf("validation layer %i %i: %s\n", (int32_t)type, (int32_t)severity,  callback_data->pMessage);
	debug_output("Vulkan error: %s\n", callback_data->pMessage);

	if (callback_data->cmdBufLabelCount)
	{
		Com_EPrintf("~~~ ");
		for (uint32_t i = 0; i < callback_data->cmdBufLabelCount; ++i)
		{
			const VkDebugUtilsLabelEXT* label = &callback_data->pCmdBufLabels[i];
			Com_EPrintf("%s ~ ", label->pLabelName);
		}
		Com_EPrintf("\n");
	}

	if (callback_data->objectCount)
	{
		for (uint32_t i = 0; i < callback_data->objectCount; ++i)
		{
			const VkDebugUtilsObjectNameInfoEXT* obj = &callback_data->pObjects[i];
			Com_EPrintf("--- %s %i\n", obj->pObjectName, (int32_t)obj->objectType);
		}
	}

	Com_EPrintf("\n");
	return VK_FALSE;
}

VkResult
qvkCreateDebugUtilsMessengerEXT(
		VkInstance instance,
		const VkDebugUtilsMessengerCreateInfoEXT* pCreateInfo,
		const VkAllocationCallbacks* pAllocator,
		VkDebugUtilsMessengerEXT* pCallback)
{
	PFN_vkCreateDebugUtilsMessengerEXT func = (PFN_vkCreateDebugUtilsMessengerEXT)
		vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
	if(func)
		return func(instance, pCreateInfo, pAllocator, pCallback);
	return VK_ERROR_EXTENSION_NOT_PRESENT;
}

VkResult
qvkDestroyDebugUtilsMessengerEXT(
		VkInstance instance,
		VkDebugUtilsMessengerEXT callback,
		const VkAllocationCallbacks* pAllocator)
{
	PFN_vkDestroyDebugUtilsMessengerEXT func = (PFN_vkDestroyDebugUtilsMessengerEXT)
		vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
	if(func) {
		func(instance, callback, pAllocator);
		return VK_SUCCESS;
	}
	return VK_ERROR_EXTENSION_NOT_PRESENT;
}

static bool pick_surface_format_hdr(picked_surface_format_t* picked_fmt, const VkSurfaceFormatKHR avail_surface_formats[], size_t num_avail_surface_formats)
{
	VkSurfaceFormatKHR acceptable_formats[] = {
		{ VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT }
	};

	for(int i = 0; i < LENGTH(acceptable_formats); i++) {
		for(int j = 0; j < num_avail_surface_formats; j++) {
			if((acceptable_formats[i].format == avail_surface_formats[j].format)
				&& (acceptable_formats[i].colorSpace == avail_surface_formats[j].colorSpace)){
				picked_fmt->surface_fmt = avail_surface_formats[j];
				picked_fmt->swapchain_view_fmt = avail_surface_formats[j].format;
				return true;
			}
		}
	}
	return false;
}

static bool pick_surface_format_sdr(picked_surface_format_t* picked_fmt, const VkSurfaceFormatKHR avail_surface_formats[], size_t num_avail_surface_formats)
{
	struct {
		VkFormat format;
		VkFormat swapchain_view_fmt;
	} acceptable_formats[] = {
		{VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB},
		{VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB},
		{VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB},
		{VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB},
	};

	for(int i = 0; i < LENGTH(acceptable_formats); i++) {
		for(int j = 0; j < num_avail_surface_formats; j++) {
			if(acceptable_formats[i].format == avail_surface_formats[j].format) {
				picked_fmt->surface_fmt = avail_surface_formats[j];
				picked_fmt->swapchain_view_fmt = acceptable_formats[i].swapchain_view_fmt;
				return true;
			}
		}
	}
	return false;
}

VkResult
create_swapchain(void)
{
	num_accumulated_frames = 0;

	/* create swapchain (query details and ignore them afterwards :-) )*/
	VkSurfaceCapabilitiesKHR surf_capabilities;
	vkGetPhysicalDeviceSurfaceCapabilitiesKHR(qvk.physical_device, qvk.surface, &surf_capabilities);

	if (surf_capabilities.currentExtent.width == 0 || surf_capabilities.currentExtent.height == 0)
		return VK_SUCCESS;

	uint32_t num_formats = 0;
	vkGetPhysicalDeviceSurfaceFormatsKHR(qvk.physical_device, qvk.surface, &num_formats, NULL);
	VkSurfaceFormatKHR *avail_surface_formats = alloca(sizeof(VkSurfaceFormatKHR) * num_formats);
	vkGetPhysicalDeviceSurfaceFormatsKHR(qvk.physical_device, qvk.surface, &num_formats, avail_surface_formats);
	/* Com_Printf("num surface formats: %d\n", num_formats);

	Com_Printf("available surface formats:\n");
	for(int i = 0; i < num_formats; i++)
		Com_Printf("  %s\n", vk_format_to_string(avail_surface_formats[i].format)); */ 


	picked_surface_format_t picked_format;
	bool surface_format_found = false;
	if(cvar_hdr->integer != 0) {
		surface_format_found = qvk.supports_colorspace && pick_surface_format_hdr(&picked_format, avail_surface_formats, num_formats);
		qvk.surf_is_hdr = surface_format_found;
		if(!surface_format_found) {
			Com_WPrintf("HDR was requested but no supported surface format was found.\n");
			Cvar_SetByVar(cvar_hdr, "0", FROM_CODE);
			}
	} else {
		qvk.surf_is_hdr = false;
	}
	if(!surface_format_found) {
		// HDR disabled, or fallback to SDR
		surface_format_found = pick_surface_format_sdr(&picked_format, avail_surface_formats, num_formats);
	}
	if(!surface_format_found) {
		Com_EPrintf("no acceptable surface format available!\n");
		return 1;
	}
	qvk.surf_format = picked_format.surface_fmt;

	uint32_t num_present_modes = 0;
	vkGetPhysicalDeviceSurfacePresentModesKHR(qvk.physical_device, qvk.surface, &num_present_modes, NULL);
	VkPresentModeKHR *avail_present_modes = alloca(sizeof(VkPresentModeKHR) * num_present_modes);
	vkGetPhysicalDeviceSurfacePresentModesKHR(qvk.physical_device, qvk.surface, &num_present_modes, avail_present_modes);
	qvk.surf_vsync = (cvar_vsync->integer != 0);
	/* A generated/real pair is only meaningful if the presentation engine
	 * displays both in order. FIFO is universally available and preserves that
	 * queueing contract; MAILBOX may replace the generated image and IMMEDIATE
	 * may tear it. This correctness-first policy intentionally overrides the
	 * normal low-latency mode while frame generation is requested. A temporal
	 * debug view replaces final presentation and suspends FG, so this must match
	 * R_BeginFrame_RTX's policy or every debug frame recreates the swapchain. */
#ifdef VKPT_UNIVERSAL_SCALERS
	qvk.surf_framegen_fifo = cvar_flt_frame_generation &&
		cvar_flt_frame_generation->integer != 0 &&
		(!cvar_flt_temporal_debug_view ||
		 cvar_flt_temporal_debug_view->integer == VKPT_TEMPORAL_DEBUG_OFF);

	UsVkFrameGenSyncPolicy sync_policy = (qvk.surf_vsync == 0)
		? USVK_FRAMEGEN_SYNC_RELAXED_FIFO
		: USVK_FRAMEGEN_SYNC_STRICT_FIFO;

	qvk.present_mode = usvkFrameGenSelectPresentModeEx(
		qvk.surf_framegen_fifo, qvk.surf_vsync, sync_policy, avail_present_modes,
		num_present_modes);
	if (qvk.surf_framegen_fifo) {
		if (qvk.present_mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR)
			Com_Printf("FSR3 FG: Relaxed FIFO / VRR presentation pacing selected for generated-real pairs.\n");
		else
			Com_Printf("FSR3 FG: FIFO presentation pacing selected for generated-real pairs.\n");
	}
#else
	qvk.surf_framegen_fifo = false;
	qvk.present_mode = qvk.surf_vsync ? VK_PRESENT_MODE_FIFO_KHR : VK_PRESENT_MODE_MAILBOX_KHR;
#endif

	if(surf_capabilities.currentExtent.width != ~0u) {
		qvk.extent_unscaled = surf_capabilities.currentExtent;
	}
	else {
		qvk.extent_unscaled.width = min(surf_capabilities.maxImageExtent.width, qvk.draw_width);
		qvk.extent_unscaled.height = min(surf_capabilities.maxImageExtent.height, qvk.draw_height);

		qvk.extent_unscaled.width = max(surf_capabilities.minImageExtent.width, qvk.extent_unscaled.width);
		qvk.extent_unscaled.height = max(surf_capabilities.minImageExtent.height, qvk.extent_unscaled.height);
	}

	/* Two or more images may be acquired by an FG render while the presentation engine
	 * retains its minimum set. Scale swapchain requirements with multiplier (min + multiplier). */
#ifdef VKPT_UNIVERSAL_SCALERS
	uint32_t fg_multiplier = (cvar_flt_frame_generation_multiplier && cvar_flt_frame_generation_multiplier->integer >= 2)
		? (uint32_t)Q_clip(cvar_flt_frame_generation_multiplier->integer, 2, USVK_FRAMEGEN_MAX_SLOTS)
		: 2u;
	qvk.framegen_required_swap_chain_images =
		usvkFrameGenRequiredImageCountMulti(surf_capabilities.minImageCount, fg_multiplier, true);
	uint32_t num_images = usvkFrameGenRequestedImageCountMulti(
		surf_capabilities.minImageCount, surf_capabilities.maxImageCount,
		fg_multiplier, qvk.surf_framegen_fifo);
#else
	qvk.framegen_required_swap_chain_images = surf_capabilities.minImageCount;
	uint32_t num_images = surf_capabilities.minImageCount + 1;
	if (surf_capabilities.maxImageCount > 0)
		num_images = min(num_images, surf_capabilities.maxImageCount);
#endif

	VkSwapchainCreateInfoKHR swpch_create_info = {
		.sType                 = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
		.surface               = qvk.surface,
		.minImageCount         = num_images,
		.imageFormat           = qvk.surf_format.format,
		.imageColorSpace       = qvk.surf_format.colorSpace,
		.imageExtent           = qvk.extent_unscaled,
		.imageArrayLayers      = 1, /* only needs to be changed for stereoscopic rendering */ 
		.imageUsage            = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
							   | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
							   | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
		.imageSharingMode      = VK_SHARING_MODE_EXCLUSIVE, /* VK_SHARING_MODE_CONCURRENT if not using same queue */
		.queueFamilyIndexCount = 0,
		.pQueueFamilyIndices   = NULL,
		.preTransform          = surf_capabilities.currentTransform,
		.compositeAlpha        = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, /* no alpha for window transparency */
		.presentMode           = qvk.present_mode,
		.clipped               = VK_FALSE, /* do not render pixels that are occluded by other windows */
		//.clipped               = VK_TRUE, /* do not render pixels that are occluded by other windows */
		.oldSwapchain          = VK_NULL_HANDLE, /* need to provide previous swapchain in case of window resize */
	};

	if(vkCreateSwapchainKHR(qvk.device, &swpch_create_info, NULL, &qvk.swap_chain) != VK_SUCCESS) {
		Com_EPrintf("error creating swapchain\n");
		return 1;
	}

	vkGetSwapchainImagesKHR(qvk.device, qvk.swap_chain, &qvk.num_swap_chain_images, NULL);
	assert(qvk.num_swap_chain_images);
	qvk.swap_chain_images = malloc(qvk.num_swap_chain_images * sizeof(*qvk.swap_chain_images));
	vkGetSwapchainImagesKHR(qvk.device, qvk.swap_chain, &qvk.num_swap_chain_images, qvk.swap_chain_images);
	qvk.swap_chain_image_initialized = calloc(qvk.num_swap_chain_images,
		sizeof(*qvk.swap_chain_image_initialized));
	if (!qvk.swap_chain_image_initialized) {
		Com_EPrintf("out of memory tracking swapchain image state\n");
		free(qvk.swap_chain_images);
		qvk.swap_chain_images = NULL;
		qvk.num_swap_chain_images = 0;
		vkDestroySwapchainKHR(qvk.device, qvk.swap_chain, NULL);
		qvk.swap_chain = VK_NULL_HANDLE;
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	}

	qvk.swap_chain_image_views = malloc(qvk.num_swap_chain_images * sizeof(*qvk.swap_chain_image_views));
	for(int i = 0; i < qvk.num_swap_chain_images; i++) {
		VkImageViewCreateInfo img_create_info = {
			.sType      = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image      = qvk.swap_chain_images[i],
			.viewType   = VK_IMAGE_VIEW_TYPE_2D,
			.format     = picked_format.swapchain_view_fmt,
#if 1
			.components = {
				VK_COMPONENT_SWIZZLE_R,
				VK_COMPONENT_SWIZZLE_G,
				VK_COMPONENT_SWIZZLE_B,
				VK_COMPONENT_SWIZZLE_A
			},
#endif
			.subresourceRange = {
				.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel   = 0,
				.levelCount     = 1,
				.baseArrayLayer = 0,
				.layerCount     = 1
			}
		};

		if(vkCreateImageView(qvk.device, &img_create_info, NULL, qvk.swap_chain_image_views + i) != VK_SUCCESS) {
			Com_EPrintf("error creating image view!");

			for (int j = 0; j < i; ++j)
				vkDestroyImageView(qvk.device, qvk.swap_chain_image_views[j], NULL);
			free(qvk.swap_chain_image_views);
			qvk.swap_chain_image_views = NULL;

			free(qvk.swap_chain_images);
			qvk.swap_chain_images = NULL;
			free(qvk.swap_chain_image_initialized);
			qvk.swap_chain_image_initialized = NULL;

			qvk.num_swap_chain_images = 0;
			vkDestroySwapchainKHR(qvk.device, qvk.swap_chain, NULL);
			qvk.swap_chain = VK_NULL_HANDLE;
			return VK_ERROR_INITIALIZATION_FAILED;
		}
	}

	const size_t render_semaphore_count =
		(size_t)qvk.num_swap_chain_images * (size_t)qvk.device_count;
	qvk.swap_chain_render_finished = calloc(render_semaphore_count,
		sizeof(*qvk.swap_chain_render_finished));
	if (!qvk.swap_chain_render_finished) {
		Com_EPrintf("out of memory allocating swapchain render semaphores\n");
		for (uint32_t i = 0; i < qvk.num_swap_chain_images; ++i)
			vkDestroyImageView(qvk.device, qvk.swap_chain_image_views[i], NULL);
		free(qvk.swap_chain_image_views);
		free(qvk.swap_chain_images);
		free(qvk.swap_chain_image_initialized);
		qvk.swap_chain_image_views = NULL;
		qvk.swap_chain_images = NULL;
		qvk.swap_chain_image_initialized = NULL;
		qvk.num_swap_chain_images = 0;
		vkDestroySwapchainKHR(qvk.device, qvk.swap_chain, NULL);
		qvk.swap_chain = VK_NULL_HANDLE;
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	}

	VkSemaphoreCreateInfo render_semaphore_info = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
	};
	for (size_t i = 0; i < render_semaphore_count; ++i) {
		VkResult result = vkCreateSemaphore(qvk.device, &render_semaphore_info,
			NULL, &qvk.swap_chain_render_finished[i]);
		if (result != VK_SUCCESS) {
			Com_EPrintf("error creating swapchain render semaphore\n");
			for (size_t j = 0; j < i; ++j)
				vkDestroySemaphore(qvk.device,
					qvk.swap_chain_render_finished[j], NULL);
			free(qvk.swap_chain_render_finished);
			qvk.swap_chain_render_finished = NULL;
			for (uint32_t j = 0; j < qvk.num_swap_chain_images; ++j)
				vkDestroyImageView(qvk.device, qvk.swap_chain_image_views[j], NULL);
			free(qvk.swap_chain_image_views);
			free(qvk.swap_chain_images);
			free(qvk.swap_chain_image_initialized);
			qvk.swap_chain_image_views = NULL;
			qvk.swap_chain_images = NULL;
			qvk.swap_chain_image_initialized = NULL;
			qvk.num_swap_chain_images = 0;
			vkDestroySwapchainKHR(qvk.device, qvk.swap_chain, NULL);
			qvk.swap_chain = VK_NULL_HANDLE;
			return result;
		}
	}

	return VK_SUCCESS;
}

VkResult
create_command_pool_and_fences(void)
{
	VkCommandPoolCreateInfo cmd_pool_create_info = {
		.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.queueFamilyIndex = qvk.queue_idx_graphics,
		.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
	};

	/* command pool and buffers */
	_VK(vkCreateCommandPool(qvk.device, &cmd_pool_create_info, NULL, &qvk.cmd_buffers_graphics.command_pool));
	
	cmd_pool_create_info.queueFamilyIndex = qvk.queue_idx_transfer;
	_VK(vkCreateCommandPool(qvk.device, &cmd_pool_create_info, NULL, &qvk.cmd_buffers_transfer.command_pool));

	/* fences and semaphores */
	for (int frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++)
	{
		VkSemaphoreCreateInfo framegen_semaphore_info = {
			.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO
		};
		_VK(vkCreateSemaphore(qvk.device, &framegen_semaphore_info, NULL,
			&qvk.framegen_image_available[frame]));
		ATTACH_LABEL_VARIABLE(qvk.framegen_image_available[frame], SEMAPHORE);
		for (int gpu = 0; gpu < qvk.device_count; gpu++)
		{
			semaphore_group_t* group = &qvk.semaphores[frame][gpu];

			VkSemaphoreCreateInfo semaphore_info = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		
			_VK(vkCreateSemaphore(qvk.device, &semaphore_info, NULL, &group->image_available));
			_VK(vkCreateSemaphore(qvk.device, &semaphore_info, NULL, &group->render_finished));
			_VK(vkCreateSemaphore(qvk.device, &semaphore_info, NULL, &group->transfer_finished));
			_VK(vkCreateSemaphore(qvk.device, &semaphore_info, NULL, &group->trace_finished));

			ATTACH_LABEL_VARIABLE(group->image_available, SEMAPHORE);
			ATTACH_LABEL_VARIABLE(group->render_finished, SEMAPHORE);
			ATTACH_LABEL_VARIABLE(group->transfer_finished, SEMAPHORE);
			ATTACH_LABEL_VARIABLE(group->trace_finished, SEMAPHORE);

			group->trace_signaled = false;
		}
	}

	VkFenceCreateInfo fence_info = {
		.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
		.flags = VK_FENCE_CREATE_SIGNALED_BIT, /* fence's initial state set to be signaled
												  to make program not hang */
	};
	for(int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
		_VK(vkCreateFence(qvk.device, &fence_info, NULL, qvk.fences_frame_sync + i));
		ATTACH_LABEL_VARIABLE(qvk.fences_frame_sync[i], FENCE);
	}

	return VK_SUCCESS;
}

static void
append_string_list(const char** dst, uint32_t* dst_count, uint32_t dst_capacity, const char** src, uint32_t src_count)
{
	assert(*dst_count + src_count <= dst_capacity);
	dst += *dst_count;
	memcpy((void*)dst, src, sizeof(char*) * src_count);
	*dst_count += src_count;
}

bool
init_vulkan(void)
{
	Com_Printf("----- init_vulkan -----\n");

	/* layers */
	get_vk_layer_list(&qvk.num_layers, &qvk.layers);
	Com_Printf("Available Vulkan layers: \n");
	for(int i = 0; i < qvk.num_layers; i++) {
		Com_Printf("  %s\n", qvk.layers[i].layerName);
	}
	
	/* instance extensions */

	if (!SDL_Vulkan_GetInstanceExtensions(qvk.window, &qvk.num_sdl2_extensions, NULL)) {
		Com_EPrintf("Couldn't get SDL2 Vulkan extension count\n");
		return false;
	}

	qvk.sdl2_extensions = malloc(sizeof(char*) * qvk.num_sdl2_extensions);
	if (!SDL_Vulkan_GetInstanceExtensions(qvk.window, &qvk.num_sdl2_extensions, qvk.sdl2_extensions)) {
		Com_EPrintf("Couldn't get SDL2 Vulkan extensions\n");
		return false;
	}

	Com_Printf("Vulkan instance extensions required by SDL2: \n");
	for (int i = 0; i < qvk.num_sdl2_extensions; i++) {
		Com_Printf("  %s\n", qvk.sdl2_extensions[i]);
	}

	int num_inst_ext_max = qvk.num_sdl2_extensions + LENGTH(vk_requested_instance_extensions) + NUM_OPTIONAL_INSTANCE_EXTENSIONS;
	const char **ext = alloca(sizeof(const char *) * num_inst_ext_max);
	int num_inst_ext_combined = 0;
	memcpy(ext + num_inst_ext_combined, qvk.sdl2_extensions, qvk.num_sdl2_extensions * sizeof(*qvk.sdl2_extensions));
	num_inst_ext_combined += qvk.num_sdl2_extensions;
	memcpy(ext + num_inst_ext_combined, vk_requested_instance_extensions, sizeof(vk_requested_instance_extensions));
	num_inst_ext_combined += LENGTH(vk_requested_instance_extensions);

	bool available_optional_instance_extensions[NUM_OPTIONAL_INSTANCE_EXTENSIONS] = { false };

	get_vk_extension_list(NULL, &qvk.num_extensions, &qvk.extensions); /* valid here? */
	int num_inst_ext_required = num_inst_ext_combined;
	Com_Printf("Supported Vulkan instance extensions: \n");
	for(int i = 0; i < qvk.num_extensions; i++) {
		int requested = 0;
		for(int j = 0; j < num_inst_ext_required; j++) {
			if(!strcmp(qvk.extensions[i].extensionName, ext[j])) {
				requested = 1;
				break;
			}
		}
		for(int j = 0; j < NUM_OPTIONAL_INSTANCE_EXTENSIONS; j++) {
			const char *ext_name = optional_instance_extension_name[j];
			if(!strcmp(qvk.extensions[i].extensionName, ext_name)) {
				requested = 1;
				ext[num_inst_ext_combined++] = ext_name;
				available_optional_instance_extensions[j] = true;
				break;
			}
		}
		Com_Printf("  %s%s\n", qvk.extensions[i].extensionName, requested ? " (requested)" : "");
	}

	/* create instance */
	VkInstanceCreateInfo inst_create_info = {
		.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
		.pApplicationInfo        = &vk_app_info,
		.enabledExtensionCount   = num_inst_ext_combined,
		.ppEnabledExtensionNames = (const char * const*)ext,
	};

	qvk.enable_validation = false;

	if (cvar_vk_validation->integer)
	{
		inst_create_info.ppEnabledLayerNames = vk_validation_layers;
		inst_create_info.enabledLayerCount = LENGTH(vk_validation_layers);
		qvk.enable_validation = true;
	}

	VkResult result = vkCreateInstance(&inst_create_info, NULL, &qvk.instance);

	if (result == VK_ERROR_LAYER_NOT_PRESENT)
	{
		Com_WPrintf("Vulkan validation layer is requested through cvar %s but is not available.\n", cvar_vk_validation->name);

		// Try again, this time without the validation layer

		inst_create_info.enabledLayerCount = 0;
		result = vkCreateInstance(&inst_create_info, NULL, &qvk.instance);
		qvk.enable_validation = false;
	}
	else if (cvar_vk_validation->integer)
	{
		Com_WPrintf("Vulkan validation layer is enabled, expect degraded game performance.\n");
	}

	if (result != VK_SUCCESS)
	{
		Com_Error(ERR_FATAL, "Failed to initialize a Vulkan instance.\nError code: %s", qvk_result_to_string(result));
		return false;
	}

#define VK_EXTENSION_DO(a) \
		q##a = (PFN_##a) vkGetInstanceProcAddr(qvk.instance, #a); \
		if (!q##a) { Com_EPrintf("warning: could not load instance function %s\n", #a); }
	LIST_EXTENSIONS_INSTANCE
#undef VK_EXTENSION_DO

	/* setup debug callback */
	VkDebugUtilsMessengerCreateInfoEXT dbg_create_info = {
		.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
		.messageSeverity =
			VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
			| VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
		.messageType =
			  VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
			| VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
		.pfnUserCallback = vk_debug_callback,
		.pUserData = NULL
	};

	_VK(qvkCreateDebugUtilsMessengerEXT(qvk.instance, &dbg_create_info, NULL, &qvk.dbg_messenger));

	/* create surface */
	if(!SDL_Vulkan_CreateSurface(qvk.window, qvk.instance, &qvk.surface)) {
		Com_EPrintf("SDL2 could not create a surface!\n");
		return false;
	}

	/* pick physical device (iterate over all but pick device 0 anyways) */
	uint32_t num_devices = 0;
	_VK(vkEnumeratePhysicalDevices(qvk.instance, &num_devices, NULL));
	if(num_devices == 0)
		return false;
	VkPhysicalDevice *devices = alloca(sizeof(VkPhysicalDevice) *num_devices);
	_VK(vkEnumeratePhysicalDevices(qvk.instance, &num_devices, devices));

#ifdef VKPT_DEVICE_GROUPS
	uint32_t num_device_groups = 0;
	bool device_group_ready = false;

	if (cvar_sli->integer) {
		VkResult device_group_result = vkEnumeratePhysicalDeviceGroups(
			qvk.instance, &num_device_groups, NULL);
		if (device_group_result != VK_SUCCESS) {
			Com_WPrintf("SLI: could not enumerate Vulkan device groups (%s); using a single device.\n",
				qvk_result_to_string(device_group_result));
			num_device_groups = 0;
		}
	}

	VkDeviceGroupDeviceCreateInfo device_group_create_info;
	VkPhysicalDeviceGroupProperties device_group_info = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES,
		.pNext = NULL,
	};

	if(num_device_groups > 0) {
		/* We only need the first group. Vulkan returns VK_INCOMPLETE when
		 * more groups exist than the one requested here; that first group is
		 * nevertheless valid and must not be reported as a renderer error. */
		num_device_groups = 1;
		VkResult device_group_result = vkEnumeratePhysicalDeviceGroups(
			qvk.instance, &num_device_groups, &device_group_info);
		if (device_group_result == VK_SUCCESS || device_group_result == VK_INCOMPLETE)
			device_group_ready = num_device_groups == 1;
		else
			Com_WPrintf("SLI: could not query Vulkan device group 0 (%s); using a single device.\n",
				qvk_result_to_string(device_group_result));

		if (device_group_ready) {
			if (device_group_info.physicalDeviceCount > VKPT_MAX_GPUS)
			{
				Com_EPrintf("SLI: device group 0 has %d devices, which is more than maximum supported count (%d).\n",
					device_group_info.physicalDeviceCount, VKPT_MAX_GPUS);
				return false;
			}

			device_group_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO;
			device_group_create_info.pNext = NULL;
			device_group_create_info.physicalDeviceCount = device_group_info.physicalDeviceCount;
			device_group_create_info.pPhysicalDevices = device_group_info.physicalDevices;

			qvk.device_count = device_group_create_info.physicalDeviceCount;
			for(int i = 0; i < qvk.device_count; i++) {
				qvk.device_group_physical_devices[i] = device_group_create_info.pPhysicalDevices[i];
			}
			Com_Printf("SLI: using device group 0 with %d device(s).\n", qvk.device_count);
		}
	}
	if (!device_group_ready)
	{
		qvk.device_count = 1;
		if (!cvar_sli->integer)
			Com_Printf("SLI: multi-GPU support disabled through the 'sli' console variable.\n");
		else
			Com_Printf("SLI: no device groups found, using a single device.\n");
	}
#else
	qvk.device_count = 1;
#endif

	int picked_device_with_ray_pipeline = -1;
	int picked_device_with_ray_query = -1;
	VkDriverId picked_driver_ray_query = VK_DRIVER_ID_MAX_ENUM;
	qvk.use_ray_query = false;

	for(int i = 0; i < num_devices; i++) 
	{
		VkPhysicalDeviceDriverProperties driver_properties = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
			.pNext = NULL
		};

		VkPhysicalDeviceProperties2 dev_properties2 = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
			.pNext = &driver_properties
		};
		vkGetPhysicalDeviceProperties2(devices[i], &dev_properties2);

		VkPhysicalDeviceFeatures dev_features;
		vkGetPhysicalDeviceFeatures(devices[i], &dev_features);

		Com_Printf("Physical device %d: %s\n", i, dev_properties2.properties.deviceName);

		uint32_t num_ext;
		vkEnumerateDeviceExtensionProperties(devices[i], NULL, &num_ext, NULL);

		VkExtensionProperties *ext_properties = alloca(sizeof(VkExtensionProperties) * num_ext);
		vkEnumerateDeviceExtensionProperties(devices[i], NULL, &num_ext, ext_properties);

		Com_Printf("Supported Vulkan device extensions:\n");
		for(int j = 0; j < num_ext; j++) 
		{
			Com_Printf("  %s\n", ext_properties[j].extensionName);

			if(!strcmp(ext_properties[j].extensionName, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)) 
			{
				if (picked_device_with_ray_pipeline < 0)
				{
					picked_device_with_ray_pipeline = i;
				}
			}

			if (!strcmp(ext_properties[j].extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME))
			{
				if (picked_device_with_ray_query < 0)
				{
					picked_device_with_ray_query = i;
					picked_driver_ray_query = driver_properties.driverID;
				}
			}
		}
	}

	int picked_device = -1;

	if (!Q_strcasecmp(cvar_ray_tracing_api->string, "query") && picked_device_with_ray_query >= 0)
	{
		qvk.use_ray_query = true;
		picked_device = picked_device_with_ray_query;
	}
	else if (!Q_strcasecmp(cvar_ray_tracing_api->string, "pipeline") && picked_device_with_ray_pipeline >= 0)
	{
		qvk.use_ray_query = false;
		picked_device = picked_device_with_ray_pipeline;
	}
	
	if (picked_device < 0)
	{
		if (Q_strcasecmp(cvar_ray_tracing_api->string, "auto"))
		{
			Com_WPrintf("Requested Ray Tracing API (%s) is not available, switching to automatic selection.\n", cvar_ray_tracing_api->string);
		}

		if (picked_driver_ray_query == VK_DRIVER_ID_NVIDIA_PROPRIETARY)
		{
			// Prefer KHR_ray_query on NVIDIA drivers, if available.
			qvk.use_ray_query = true;
			picked_device = picked_device_with_ray_query;
		}
		else if (picked_device_with_ray_pipeline >= 0)
		{
			// Prefer KHR_ray_tracing_pipeline otherwise
			qvk.use_ray_query = false;
			picked_device = picked_device_with_ray_pipeline;
		}
		else if (picked_device_with_ray_query >= 0)
		{
			qvk.use_ray_query = true;
			picked_device = picked_device_with_ray_query;
		}
	}

	if (picked_device < 0)
	{
		Com_Error(ERR_FATAL, "No ray tracing capable GPU found.");
	}

	qvk.physical_device = devices[picked_device];

	{
		VkPhysicalDeviceDriverProperties driver_properties = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
			.pNext = NULL
		};

		VkPhysicalDeviceProperties2 dev_properties2 = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
			.pNext = &driver_properties
		};

		vkGetPhysicalDeviceProperties2(devices[picked_device], &dev_properties2);

		// Store the timestamp period to get correct profiler results
		qvk.timestampPeriod = dev_properties2.properties.limits.timestampPeriod;

		Com_Printf("Picked physical device %d: %s\n", picked_device, dev_properties2.properties.deviceName);
		Com_Printf("Using %s\n", (qvk.use_ray_query ? VK_KHR_RAY_QUERY_EXTENSION_NAME : VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME));

#ifdef _WIN32
		if (dev_properties2.properties.vendorID == 0x10de) // NVIDIA vendor ID
		{
			uint32_t driver_major = (dev_properties2.properties.driverVersion >> 22) & 0x3ff;
			uint32_t driver_minor = (dev_properties2.properties.driverVersion >> 14) & 0xff;

			Com_Printf("NVIDIA GPU detected. Driver version: %u.%02u\n", driver_major, driver_minor);
			
			uint32_t required_major = 0;
			uint32_t required_minor = 0;
			int nfields = sscanf(cvar_min_driver_version_nvidia->string, "%u.%u", &required_major, &required_minor);
			if (nfields == 2)
			{
				if (driver_major < required_major || driver_major == required_major && driver_minor < required_minor)
				{
					Com_Error(ERR_FATAL, "This game requires NVIDIA Graphics Driver version to be at least %u.%02u, "
						"while the installed version is %u.%02u.\nPlease update the NVIDIA Graphics Driver.",
						required_major, required_minor, driver_major, driver_minor);
				}
			}
		}
		else if (driver_properties.driverID == VK_DRIVER_ID_AMD_PROPRIETARY)
		{
			Com_Printf("AMD GPU detected. Driver version: %s\n", driver_properties.driverInfo);

			uint32_t present_major = 0;
			uint32_t present_minor = 0;
			uint32_t present_patch = 0;
			int nfields_present = sscanf(driver_properties.driverInfo, "%u.%u.%u", &present_major, &present_minor, &present_patch);

			uint32_t required_major = 0;
			uint32_t required_minor = 0;
			uint32_t required_patch = 0;
			int nfields_required = sscanf(cvar_min_driver_version_amd->string, "%u.%u.%u", &required_major, &required_minor, &required_patch);

			if (nfields_present == 3 && nfields_required == 3)
			{
				if (present_major < required_major || present_major == required_major && present_minor < required_minor || present_major == required_major && present_minor == required_minor && present_patch < required_patch)
				{
					Com_Error(ERR_FATAL, "This game requires AMD Radeon Software version to be at least %s, while the installed version is %s.\nPlease update the AMD Radeon Software.",
						cvar_min_driver_version_amd->string, driver_properties.driverInfo);
				}
			}
		}
#endif
	}

	// Collect available "optional" extensions
	bool available_optional_device_extensions[NUM_OPTIONAL_DEVICE_EXTENSIONS] = { false };
	{
		uint32_t num_ext;
		vkEnumerateDeviceExtensionProperties(qvk.physical_device, NULL, &num_ext, NULL);

		VkExtensionProperties *ext_properties = alloca(sizeof(VkExtensionProperties) * num_ext);
		vkEnumerateDeviceExtensionProperties(qvk.physical_device, NULL, &num_ext, ext_properties);

		for (int test_ext = 0; test_ext < NUM_OPTIONAL_DEVICE_EXTENSIONS; test_ext++) {
			for (uint32_t dev_ext = 0; dev_ext < num_ext; dev_ext++) {
				if(strcmp(ext_properties[dev_ext].extensionName, optional_device_extension_name[test_ext]) == 0) {
					available_optional_device_extensions[test_ext] = true;
					break;
				}
			}
		}
	}

	// Query optional arithmetic features used by renderer/provider paths.  Do
	// not request unsupported FSR4 features unconditionally: Q2RTX must still
	// start on devices that will use TAA/FSR3 fallbacks.
	VkPhysicalDevice16BitStorageFeatures features_16bit_storage = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
	};
	{
		VkPhysicalDeviceVulkan12Features device_features_1_2 = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
			.pNext = &features_16bit_storage
		};
		VkPhysicalDeviceVulkan13Features device_features_1_3 = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
			.pNext = &device_features_1_2
		};
		VkPhysicalDeviceFeatures2 device_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2_KHR,
			.pNext = &device_features_1_3
		};
		VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR device_features_derivatives = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
		};
		VkPhysicalDeviceLineRasterizationFeaturesKHR device_features_lines = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR,
		};
		VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR device_features_wml = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
		};
		VkPhysicalDeviceCooperativeMatrixFeaturesKHR device_features_coopmat = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
		};
		VkPhysicalDeviceVariablePointersFeatures device_features_varptr = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES,
		};
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
		VkPhysicalDeviceShaderFloat8FeaturesEXT device_features_float8 = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT,
		};
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
		VkPhysicalDeviceCooperativeMatrix2FeaturesNV device_features_coopmat2 = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV,
		};
#endif
		device_features_varptr.pNext = device_features.pNext;
		device_features.pNext = &device_features_varptr;
		if (available_optional_device_extensions[OPT_EXT_VK_KHR_COMPUTE_SHADER_DERIVATIVES]) {
			device_features_derivatives.pNext = device_features.pNext;
			device_features.pNext = &device_features_derivatives;
		}
		if (available_optional_device_extensions[OPT_EXT_VK_KHR_LINE_RASTERIZATION]) {
			device_features_lines.pNext = device_features.pNext;
			device_features.pNext = &device_features_lines;
		}
		if (available_optional_device_extensions[OPT_EXT_VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT]) {
			device_features_wml.pNext = device_features.pNext;
			device_features.pNext = &device_features_wml;
		}
		if (available_optional_device_extensions[OPT_EXT_VK_KHR_COOPERATIVE_MATRIX]) {
			device_features_coopmat.pNext = device_features.pNext;
			device_features.pNext = &device_features_coopmat;
		}
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
		if (available_optional_device_extensions[OPT_EXT_VK_EXT_SHADER_FLOAT8]) {
			device_features_float8.pNext = device_features.pNext;
			device_features.pNext = &device_features_float8;
		}
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
		if (available_optional_device_extensions[OPT_EXT_VK_NV_COOPERATIVE_MATRIX_2]) {
			device_features_coopmat2.pNext = device_features.pNext;
			device_features.pNext = &device_features_coopmat2;
		}
#endif
		vkGetPhysicalDeviceFeatures2(qvk.physical_device, &device_features);
		qvk.supports_fp16 = device_features_1_2.shaderFloat16 && features_16bit_storage.storageBuffer16BitAccess;
		qvk.supports_int16 = device_features.features.shaderInt16;
		qvk.supports_int8 = device_features_1_2.shaderInt8;
		qvk.supports_dot4 = device_features_1_3.shaderIntegerDotProduct;
		qvk.supports_compute_derivatives =
			available_optional_device_extensions[OPT_EXT_VK_KHR_COMPUTE_SHADER_DERIVATIVES] &&
			device_features_derivatives.computeDerivativeGroupLinear;
		qvk.supports_storage_image_extended_formats =
			device_features.features.shaderStorageImageExtendedFormats;
		qvk.supports_storage_image_read_without_format =
			device_features.features.shaderStorageImageReadWithoutFormat;
		qvk.supports_storage_image_write_without_format =
			device_features.features.shaderStorageImageWriteWithoutFormat;
		qvk.supports_uniform_buffer_standard_layout =
			device_features_1_2.uniformBufferStandardLayout;
		qvk.supports_ubo_nonuniform_indexing =
			device_features_1_2.shaderUniformBufferArrayNonUniformIndexing;
		qvk.supports_storage_image_nonuniform_indexing =
			device_features_1_2.shaderStorageImageArrayNonUniformIndexing;
		qvk.supports_debug_lines = device_features.features.fillModeNonSolid && device_features.features.wideLines;
		qvk.supports_smooth_lines = qvk.supports_debug_lines && device_features_lines.smoothLines;
		qvk.supports_storage_buffer_8bit = device_features_1_2.storageBuffer8BitAccess;
		qvk.supports_subgroup_extended_types = device_features_1_2.shaderSubgroupExtendedTypes;
		qvk.supports_vulkan_memory_model = device_features_1_2.vulkanMemoryModel;
		qvk.supports_vulkan_memory_model_device_scope = device_features_1_2.vulkanMemoryModelDeviceScope;
		qvk.supports_scalar_block_layout = device_features_1_2.scalarBlockLayout;
		qvk.supports_subgroup_size_control = device_features_1_3.subgroupSizeControl;
		qvk.supports_synchronization2 = device_features_1_3.synchronization2;
		qvk.supports_workgroup_memory_explicit_layout =
			available_optional_device_extensions[OPT_EXT_VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT] &&
			device_features_wml.workgroupMemoryExplicitLayout &&
			device_features_wml.workgroupMemoryExplicitLayout8BitAccess &&
			device_features_wml.workgroupMemoryExplicitLayout16BitAccess;
		qvk.supports_cooperative_matrix =
			available_optional_device_extensions[OPT_EXT_VK_KHR_COOPERATIVE_MATRIX] &&
			device_features_coopmat.cooperativeMatrix;
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
		qvk.supports_shader_float8 =
			available_optional_device_extensions[OPT_EXT_VK_EXT_SHADER_FLOAT8] &&
			device_features_float8.shaderFloat8;
		qvk.supports_shader_float8_coopmat =
			qvk.supports_shader_float8 &&
			device_features_float8.shaderFloat8CooperativeMatrix;
#else
		qvk.supports_shader_float8 = false;
		qvk.supports_shader_float8_coopmat = false;
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
		qvk.supports_coopmat2_conversions =
			available_optional_device_extensions[OPT_EXT_VK_NV_COOPERATIVE_MATRIX_2] &&
			device_features_coopmat2.cooperativeMatrixConversions;
#else
		qvk.supports_coopmat2_conversions = false;
#endif
		qvk.supports_variable_pointers =
			device_features_varptr.variablePointers &&
			device_features_varptr.variablePointersStorageBuffer;
	}
	Com_Printf("FP16 support: %s\n", qvk.supports_fp16 ? "yes" : "no");
	Com_Printf("INT8/DOT4 support: %s/%s\n",
		qvk.supports_int8 ? "yes" : "no", qvk.supports_dot4 ? "yes" : "no");
	Com_Printf("Compute derivative group-linear support: %s\n",
		qvk.supports_compute_derivatives ? "yes" : "no");
	Com_Printf("ML CoopMat/FP8/CoopMat2/VarPtr support: %s/%s/%s/%s\n",
		qvk.supports_cooperative_matrix ? "yes" : "no",
		qvk.supports_shader_float8_coopmat ? "yes" : "no",
		qvk.supports_coopmat2_conversions ? "yes" : "no",
		qvk.supports_variable_pointers ? "yes" : "no");
	Com_Printf("Debug lines support: %s%s\n", qvk.supports_debug_lines ? "yes" : "no", qvk.supports_smooth_lines ? " (smooth)" : "");

	vkGetPhysicalDeviceMemoryProperties(qvk.physical_device, &qvk.mem_properties);

	/* queue family and create physical device */
	uint32_t num_queue_families = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(qvk.physical_device, &num_queue_families, NULL);
	VkQueueFamilyProperties *queue_families = alloca(sizeof(VkQueueFamilyProperties) * num_queue_families);
	vkGetPhysicalDeviceQueueFamilyProperties(qvk.physical_device, &num_queue_families, queue_families);

	// Com_Printf("num queue families: %d\n", num_queue_families);

	qvk.queue_idx_graphics = -1;
	qvk.queue_idx_transfer = -1;

	for(int i = 0; i < num_queue_families; i++) {
		if(!queue_families[i].queueCount)
			continue;
		VkBool32 present_support = 0;
		vkGetPhysicalDeviceSurfaceSupportKHR(qvk.physical_device, i, qvk.surface, &present_support);

		const int supports_graphics = queue_families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT;
		const int supports_compute = queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT;
		const int supports_transfer = queue_families[i].queueFlags & VK_QUEUE_TRANSFER_BIT;

		if(supports_graphics && supports_compute && qvk.queue_idx_graphics < 0) {
			if(!present_support)
				continue;
			qvk.queue_idx_graphics = i;
		}
		if(supports_transfer && (qvk.queue_idx_transfer < 0 || qvk.queue_idx_graphics == qvk.queue_idx_transfer)) {
			qvk.queue_idx_transfer = i;
		}
	}

	if(qvk.queue_idx_graphics < 0 || qvk.queue_idx_transfer < 0) {
		Com_Error(ERR_FATAL, "Could not find a suitable Vulkan queue family!\n");
		return false;
	}
	
	float queue_priorities = 1.0f;
	int num_create_queues = 0;
	VkDeviceQueueCreateInfo queue_create_info[3];

	{
		VkDeviceQueueCreateInfo q = {
			.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
			.queueCount       = 1,
			.pQueuePriorities = &queue_priorities,
			.queueFamilyIndex = qvk.queue_idx_graphics,
		};

		queue_create_info[num_create_queues++] = q;
	};
	if(qvk.queue_idx_transfer != qvk.queue_idx_graphics) {
		VkDeviceQueueCreateInfo q = {
			.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
			.queueCount       = 1,
			.pQueuePriorities = &queue_priorities,
			.queueFamilyIndex = qvk.queue_idx_transfer,
		};
		queue_create_info[num_create_queues++] = q;
	};

#ifdef VKPT_DEVICE_GROUPS
	if (qvk.device_count > 1) {
		features_16bit_storage.pNext = &device_group_create_info;
	}
#endif

	VkPhysicalDeviceAccelerationStructureFeaturesKHR physical_device_as_features = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
		.pNext = &features_16bit_storage,
		.accelerationStructure = VK_TRUE,
	};

	VkPhysicalDeviceRayTracingPipelineFeaturesKHR physical_device_rt_pipeline_features = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
		.pNext = &physical_device_as_features,
		.rayTracingPipeline = VK_TRUE
	};

	VkPhysicalDeviceRayQueryFeaturesKHR physical_device_ray_query_features = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
		.pNext = &physical_device_as_features,
		.rayQuery = VK_TRUE
	};

	VkPhysicalDeviceVulkan12Features device_features_vk12 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.descriptorIndexing = VK_TRUE,
		.storageBuffer8BitAccess = qvk.supports_storage_buffer_8bit,
		.shaderFloat16 = qvk.supports_fp16,
		.shaderInt8 = qvk.supports_int8,
		.shaderSubgroupExtendedTypes = qvk.supports_subgroup_extended_types,
		.uniformBufferStandardLayout = qvk.supports_uniform_buffer_standard_layout,
		.scalarBlockLayout = qvk.supports_scalar_block_layout,
		.shaderUniformBufferArrayNonUniformIndexing = qvk.supports_ubo_nonuniform_indexing,
		.shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
		.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE,
		.shaderStorageImageArrayNonUniformIndexing = qvk.supports_storage_image_nonuniform_indexing,
		.runtimeDescriptorArray = VK_TRUE,
		.samplerFilterMinmax = VK_TRUE,
		.vulkanMemoryModel = qvk.supports_vulkan_memory_model,
		.vulkanMemoryModelDeviceScope = qvk.supports_vulkan_memory_model_device_scope,
		.bufferDeviceAddress = VK_TRUE,
		.bufferDeviceAddressMultiDevice = qvk.device_count > 1 ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceVulkan13Features device_features_vk13 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		.pNext = &device_features_vk12,
		.subgroupSizeControl = qvk.supports_subgroup_size_control,
		.synchronization2 = qvk.supports_synchronization2,
		.shaderIntegerDotProduct = qvk.supports_dot4,
	};
#ifdef VKPT_UNIVERSAL_SCALERS
	UsVkGpuCapabilities usvk_hw_caps;
	UsVkRequiredDeviceFeatures usvk_req;
	memset(&usvk_hw_caps, 0, sizeof(usvk_hw_caps));
	memset(&usvk_req, 0, sizeof(usvk_req));
	if (usvkQueryDeviceCapabilities(qvk.physical_device, &usvk_hw_caps) &&
		usvkQueryRequiredDeviceFeatures(qvk.physical_device, &usvk_req)) {
		device_features_vk12.bufferDeviceAddress |= usvk_req.vk12.bufferDeviceAddress;
		device_features_vk12.runtimeDescriptorArray |= usvk_req.vk12.runtimeDescriptorArray;
		device_features_vk12.uniformBufferStandardLayout |= usvk_req.vk12.uniformBufferStandardLayout;
		device_features_vk12.scalarBlockLayout |= usvk_req.vk12.scalarBlockLayout;
		device_features_vk12.vulkanMemoryModel |= usvk_req.vk12.vulkanMemoryModel;
		device_features_vk12.vulkanMemoryModelDeviceScope |= usvk_req.vk12.vulkanMemoryModelDeviceScope;
		device_features_vk13.computeFullSubgroups = usvk_req.vk13.computeFullSubgroups;
	}
#endif
	VkPhysicalDeviceFeatures2 device_features = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2_KHR,
		.pNext = &device_features_vk13,
		.features = {
			.robustBufferAccess = VK_TRUE,
			.fullDrawIndexUint32 = VK_TRUE,
			.imageCubeArray = VK_TRUE,
			.independentBlend = VK_TRUE,
			.geometryShader = VK_FALSE,
			.tessellationShader = VK_FALSE,
			.sampleRateShading = VK_FALSE,
			.dualSrcBlend = VK_FALSE,
			.logicOp = VK_FALSE,
			.multiDrawIndirect = VK_FALSE,
			.drawIndirectFirstInstance = VK_FALSE,
			.depthClamp = VK_FALSE,
			.depthBiasClamp = VK_FALSE,
			.fillModeNonSolid = qvk.supports_debug_lines,
			.depthBounds = VK_FALSE,
			.wideLines = qvk.supports_debug_lines,
			.largePoints = VK_FALSE,
			.alphaToOne = VK_FALSE,
			.multiViewport = VK_FALSE,
			.samplerAnisotropy = VK_TRUE,
			.textureCompressionETC2 = VK_FALSE,
			.textureCompressionASTC_LDR = VK_FALSE,
			.textureCompressionBC = VK_FALSE,
			.occlusionQueryPrecise = VK_FALSE,
			.pipelineStatisticsQuery = VK_TRUE,
			.vertexPipelineStoresAndAtomics = VK_FALSE,
			.fragmentStoresAndAtomics = VK_FALSE,
			.shaderTessellationAndGeometryPointSize = VK_FALSE,
			.shaderImageGatherExtended = VK_FALSE,
			.shaderStorageImageExtendedFormats = qvk.supports_storage_image_extended_formats,
			.shaderStorageImageMultisample = VK_FALSE,
			.shaderStorageImageReadWithoutFormat = qvk.supports_storage_image_read_without_format,
			.shaderStorageImageWriteWithoutFormat = qvk.supports_storage_image_write_without_format,
			.shaderUniformBufferArrayDynamicIndexing = VK_TRUE,
			.shaderSampledImageArrayDynamicIndexing = VK_TRUE,
			.shaderStorageBufferArrayDynamicIndexing = VK_TRUE,
			.shaderStorageImageArrayDynamicIndexing = VK_TRUE,
			.shaderClipDistance = VK_FALSE,
			.shaderCullDistance = VK_FALSE,
			.shaderFloat64 = VK_FALSE,
			.shaderInt64 = VK_FALSE,
			.shaderInt16 = qvk.supports_int16,
			.shaderResourceResidency = VK_FALSE,
			.shaderResourceMinLod = VK_FALSE,
			.sparseBinding = VK_FALSE,
			.sparseResidencyBuffer = VK_FALSE,
			.sparseResidencyImage2D = VK_FALSE,
			.sparseResidencyImage3D = VK_FALSE,
			.sparseResidency2Samples = VK_FALSE,
			.sparseResidency4Samples = VK_FALSE,
			.sparseResidency8Samples = VK_FALSE,
			.sparseResidency16Samples = VK_FALSE,
			.sparseResidencyAliased = VK_FALSE,
			.variableMultisampleRate = VK_FALSE,
			.inheritedQueries = VK_FALSE,
		}
	};
	VkDeviceCreateInfo dev_create_info = {
		.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext                   = &device_features,
		.pQueueCreateInfos       = queue_create_info,
		.queueCreateInfoCount    = num_create_queues
	};

	uint32_t max_extension_count = LENGTH(vk_requested_device_extensions_common);
	max_extension_count += max(LENGTH(vk_requested_device_extensions_ray_pipeline), LENGTH(vk_requested_device_extensions_ray_query));
	max_extension_count += NUM_OPTIONAL_DEVICE_EXTENSIONS;
#ifdef VKPT_UNIVERSAL_SCALERS
	max_extension_count += USVK_MAX_DEVICE_EXTENSIONS;
#endif

	const char** device_extensions = alloca(sizeof(char*) * max_extension_count);
	uint32_t device_extension_count = 0;

	append_string_list(device_extensions, &device_extension_count, max_extension_count, 
		vk_requested_device_extensions_common, LENGTH(vk_requested_device_extensions_common));

	if (qvk.use_ray_query)
	{
		append_string_list(device_extensions, &device_extension_count, max_extension_count,
			vk_requested_device_extensions_ray_query, LENGTH(vk_requested_device_extensions_ray_query));

		device_features_vk12.pNext = &physical_device_ray_query_features;
	}
	else
	{
		append_string_list(device_extensions, &device_extension_count, max_extension_count,
			vk_requested_device_extensions_ray_pipeline, LENGTH(vk_requested_device_extensions_ray_pipeline));

		device_features_vk12.pNext = &physical_device_rt_pipeline_features;
	}
	
	// Add detected optional device extensions
	for (int i = 0; i < NUM_OPTIONAL_DEVICE_EXTENSIONS; i++) {
		if (available_optional_device_extensions[i])
			append_string_list(device_extensions, &device_extension_count, max_extension_count,
							   optional_device_extension_name + i, 1);
	}
#ifdef VKPT_UNIVERSAL_SCALERS
	for (uint32_t i = 0; i < usvk_req.extensionCount; i++) {
		const char *req_ext = usvk_req.extensionNames[i];
		bool already_added = false;
		for (uint32_t j = 0; j < device_extension_count; j++) {
			if (strcmp(device_extensions[j], req_ext) == 0) {
				already_added = true;
				break;
			}
		}
		if (!already_added)
			append_string_list(device_extensions, &device_extension_count, max_extension_count, &req_ext, 1);
	}
#endif

	dev_create_info.enabledExtensionCount = device_extension_count;
	dev_create_info.ppEnabledExtensionNames = device_extensions;

	VkPhysicalDeviceLineRasterizationFeaturesKHR line_rast_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR,
		.smoothLines = VK_TRUE,
	};
	if (qvk.supports_smooth_lines) {
		line_rast_feat.pNext = device_features.pNext;
		device_features.pNext = &line_rast_feat;
	}

	VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR cs_deriv_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
		.computeDerivativeGroupLinear = VK_TRUE,
	};
	if (qvk.supports_compute_derivatives) {
		cs_deriv_feat.pNext = device_features.pNext;
		device_features.pNext = &cs_deriv_feat;
	}

	VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wml_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
		.workgroupMemoryExplicitLayout = VK_TRUE,
		.workgroupMemoryExplicitLayout8BitAccess = VK_TRUE,
		.workgroupMemoryExplicitLayout16BitAccess = VK_TRUE,
	};
	if (qvk.supports_workgroup_memory_explicit_layout) {
		wml_feat.pNext = device_features.pNext;
		device_features.pNext = &wml_feat;
	}

	VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopmat_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
		.cooperativeMatrix = VK_TRUE,
	};
	if (qvk.supports_cooperative_matrix) {
		coopmat_feat.pNext = device_features.pNext;
		device_features.pNext = &coopmat_feat;
	}

	VkPhysicalDeviceVariablePointersFeatures varptr_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES,
		.variablePointersStorageBuffer = VK_TRUE,
		.variablePointers = VK_TRUE,
	};
	if (qvk.supports_variable_pointers) {
		varptr_feat.pNext = device_features.pNext;
		device_features.pNext = &varptr_feat;
	}

#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
	VkPhysicalDeviceShaderFloat8FeaturesEXT float8_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT,
		.shaderFloat8 = qvk.supports_shader_float8,
		.shaderFloat8CooperativeMatrix = qvk.supports_shader_float8_coopmat,
	};
	if (qvk.supports_shader_float8) {
		float8_feat.pNext = device_features.pNext;
		device_features.pNext = &float8_feat;
	}
#endif

#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
	VkPhysicalDeviceCooperativeMatrix2FeaturesNV coopmat2_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV,
		.cooperativeMatrixConversions = VK_TRUE,
	};
	if (qvk.supports_coopmat2_conversions) {
		coopmat2_feat.pNext = device_features.pNext;
		device_features.pNext = &coopmat2_feat;
	}
#endif

#ifdef VKPT_UNIVERSAL_SCALERS
	usvkIntersectEnabledCapabilities(&usvk_hw_caps, &dev_create_info, &qvk.usvk_caps);
	Com_Printf("UniversalScalers GPU tier: %s\n", usvkGetGpuSummary(&qvk.usvk_caps));
#endif

	/* create device and queue */
	result = vkCreateDevice(qvk.physical_device, &dev_create_info, NULL, &qvk.device);
	if (result != VK_SUCCESS)
	{
		Com_Error(ERR_FATAL, "Failed to create a Vulkan device.\nError code: %s", qvk_result_to_string(result));
		return false;
	}

	vkGetDeviceQueue(qvk.device, qvk.queue_idx_graphics, 0, &qvk.queue_graphics);
	vkGetDeviceQueue(qvk.device, qvk.queue_idx_transfer, 0, &qvk.queue_transfer);

#define VK_EXTENSION_DO(a) \
	q##a = (PFN_##a) vkGetDeviceProcAddr(qvk.device, #a); \
	if(!q##a) { Com_EPrintf("warning: could not load function %s\n", #a); }

	LIST_EXTENSIONS_ACCEL_STRUCT

	if (!qvk.use_ray_query)
	{
		LIST_EXTENSIONS_RAY_PIPELINE
	}

	if(available_optional_device_extensions[OPT_EXT_VK_EXT_DEBUG_MARKER])
	{
		LIST_EXTENSIONS_DEBUG
	}

#undef VK_EXTENSION_DO

	Com_Printf("-----------------------\n");

	qvk.supports_colorspace = available_optional_instance_extensions[OPT_EXT_VK_EXT_SWAPCHAIN_COLOR_SPACE];

	return true;
}

static VkShaderModule
create_shader_module_from_file(const char *name, const char *enum_name, bool is_rt_shader)
{
	const char* suffix = "";
	if (is_rt_shader)
	{
		if (qvk.use_ray_query)
			suffix = ".query";
		else
			suffix = ".pipeline";
	}

	char path[1024];
	snprintf(path, sizeof path, "shader_vkpt/%s%s.spv", name ? name : (enum_name + 8), suffix);
	if(!name) {
		int len = 0;
		for(len = 0; path[len]; len++)
			path[len] = tolower(path[len]);
		while(--len >= 0) {
			if(path[len] == '_') {
				path[len] = '.';
				break;
			}
		}
	}

	char *data;
	size_t size;

	size = FS_LoadFile(path, (void**)&data);
	if(!data) {
		Com_EPrintf("Couldn't find shader module %s!\n", path);
		return VK_NULL_HANDLE;
	}

	VkShaderModule module;

	VkShaderModuleCreateInfo create_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = (uint32_t *) data,
	};

	_VK(vkCreateShaderModule(qvk.device, &create_info, NULL, &module));

	Z_Free(data);

	return module;
}

VkResult
vkpt_load_shader_modules()
{
	VkResult ret = VK_SUCCESS;
#define SHADER_MODULE_DO(a) do { \
	qvk.shader_modules[a] = create_shader_module_from_file(shader_module_file_names[a], #a, IS_RT_SHADER); \
	ret = (ret == VK_SUCCESS && qvk.shader_modules[a]) ? VK_SUCCESS : VK_ERROR_INITIALIZATION_FAILED; \
	if(qvk.shader_modules[a]) { \
		ATTACH_LABEL_VARIABLE_NAME((uint64_t)qvk.shader_modules[a], SHADER_MODULE, #a); \
	}\
	} while(0);

#define IS_RT_SHADER false
	LIST_SHADER_MODULES;
#undef IS_RT_SHADER
#define IS_RT_SHADER true
	LIST_RT_RGEN_SHADER_MODULES
	if(!qvk.use_ray_query)
	{
		LIST_RT_PIPELINE_SHADER_MODULES
	}
#undef IS_RT_SHADER

#undef SHADER_MODULE_DO
	return ret;
}

VkResult
vkpt_destroy_shader_modules()
{
	for (int i = 0; i < NUM_QVK_SHADER_MODULES; i++)
	{
		vkDestroyShaderModule(qvk.device, qvk.shader_modules[i], NULL);
		qvk.shader_modules[i] = VK_NULL_HANDLE;
	}

	return VK_SUCCESS;
}

VkResult
destroy_swapchain(void)
{
	for (size_t i = 0;
		i < (size_t)qvk.num_swap_chain_images * (size_t)qvk.device_count;
		++i) {
		if (qvk.swap_chain_render_finished &&
			qvk.swap_chain_render_finished[i] != VK_NULL_HANDLE)
			vkDestroySemaphore(qvk.device, qvk.swap_chain_render_finished[i], NULL);
	}
	free(qvk.swap_chain_render_finished);
	qvk.swap_chain_render_finished = NULL;

	for(int i = 0; i < qvk.num_swap_chain_images; i++) {
		vkDestroyImageView  (qvk.device, qvk.swap_chain_image_views[i], NULL);
		qvk.swap_chain_image_views[i] = VK_NULL_HANDLE;
	}
	free(qvk.swap_chain_image_views);
	qvk.swap_chain_image_views = NULL;

	free(qvk.swap_chain_images);
	qvk.swap_chain_images = NULL;
	free(qvk.swap_chain_image_initialized);
	qvk.swap_chain_image_initialized = NULL;

	qvk.num_swap_chain_images = 0;

	vkDestroySwapchainKHR(qvk.device, qvk.swap_chain, NULL);
	qvk.swap_chain = VK_NULL_HANDLE;

	return VK_SUCCESS;
}

int
destroy_vulkan(void)
{
	vkDeviceWaitIdle(qvk.device);

	destroy_swapchain();
	vkDestroySurfaceKHR(qvk.instance, qvk.surface,    NULL);

	for (int frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++)
	{
		vkDestroySemaphore(qvk.device, qvk.framegen_image_available[frame], NULL);
		for (int gpu = 0; gpu < qvk.device_count; gpu++)
		{
			semaphore_group_t* group = &qvk.semaphores[frame][gpu];

			vkDestroySemaphore(qvk.device, group->image_available, NULL);
			vkDestroySemaphore(qvk.device, group->render_finished, NULL);
			vkDestroySemaphore(qvk.device, group->transfer_finished, NULL);
			vkDestroySemaphore(qvk.device, group->trace_finished, NULL);
		}
	}

	for(int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
		vkDestroyFence(qvk.device, qvk.fences_frame_sync[i], NULL);
	}

	vkpt_free_command_buffers(&qvk.cmd_buffers_graphics);
	vkpt_free_command_buffers(&qvk.cmd_buffers_transfer);

	vkDestroyCommandPool(qvk.device, qvk.cmd_buffers_graphics.command_pool, NULL);
	vkDestroyCommandPool(qvk.device, qvk.cmd_buffers_transfer.command_pool, NULL);

	vkDestroyDevice(qvk.device,   NULL);
	_VK(qvkDestroyDebugUtilsMessengerEXT(qvk.instance, qvk.dbg_messenger, NULL));
	vkDestroyInstance(qvk.instance, NULL);

	free(qvk.extensions);
	qvk.extensions = NULL;
	qvk.num_extensions = 0;

	free(qvk.layers);
	qvk.layers = NULL;
	qvk.num_layers = 0;

	// Clear the extension function pointers to make sure they don't refer non-requested extensions after vid_restart
#define VK_EXTENSION_DO(a) q##a = NULL;
	LIST_EXTENSIONS_ACCEL_STRUCT
	LIST_EXTENSIONS_RAY_PIPELINE
	LIST_EXTENSIONS_DEBUG
	LIST_EXTENSIONS_INSTANCE
#undef VK_EXTENSION_DO

	return 0;
}

typedef struct entity_hash_s {
	unsigned int mesh : 8;
	unsigned int model : 9;
	unsigned int entity : 14;
	unsigned int bsp : 1;
} entity_hash_t;

static int entity_frame_num = 0;
static uint32_t model_entity_ids[2][MAX_MODEL_INSTANCES];
static int model_entity_id_count[2];
static int iqm_matrix_count[2];
static ModelInstance model_instances_prev[MAX_MODEL_INSTANCES];

#define MAX_MODEL_LIGHTS 16384
static int num_model_lights = 0;
static light_poly_t model_lights[MAX_MODEL_LIGHTS];

static pbr_material_t const * get_mesh_material(const entity_t* entity, const maliasmesh_t* mesh)
{
	if (entity->skin)
	{
		return MAT_ForSkin(IMG_ForHandle(entity->skin));
	}

	int skinnum = 0;
	if (mesh->materials[entity->skinnum])
		skinnum = entity->skinnum;

	return mesh->materials[skinnum];
}

typedef struct {
	uint32_t material_id;
	uint32_t shell;
} material_and_shell_t;

static material_and_shell_t compute_mesh_material_flags(const entity_t* entity, const model_t* model,
	const maliasmesh_t* mesh, bool is_viewer_weapon, bool is_double_sided, float alpha)
{
	pbr_material_t const* material = get_mesh_material(entity, mesh);
	material_and_shell_t mat_shell = {.material_id = 0, .shell = 0};

	if (!material)
	{
		Com_EPrintf("Cannot find material for model '%s'\n", model->name);
		return mat_shell;
	}

	uint32_t material_id = material->flags;

	if (MAT_IsKind(material_id, MATERIAL_KIND_INVISIBLE))
		return mat_shell; // skip the mesh

	if (MAT_IsKind(material_id, MATERIAL_KIND_CHROME))
		material_id = MAT_SetKind(material_id, MATERIAL_KIND_CHROME_MODEL);

	if (MAT_IsKind(material_id, MATERIAL_KIND_TRANSPARENT) || (MAT_IsKind(material_id, MATERIAL_KIND_REGULAR) && (alpha < 1.0f)))
		material_id = MAT_SetKind(material_id, MATERIAL_KIND_TRANSP_MODEL);

	if (model->model_class == MCLASS_EXPLOSION)
	{
		material_id = MAT_SetKind(material_id, MATERIAL_KIND_EXPLOSION);
		material_id |= MATERIAL_FLAG_LIGHT;
	}

	if (is_viewer_weapon)
		material_id |= MATERIAL_FLAG_WEAPON;

	if (is_double_sided)
		material_id |= MATERIAL_FLAG_DOUBLE_SIDED;

	if (!MAT_IsKind(material_id, MATERIAL_KIND_GLASS))
	{
	#if USE_DEBUG
		if (cvar_pt_test_shell->integer != 0)
			mat_shell.shell = cvar_pt_test_shell->integer;
	#endif

		if ((entity->flags & RF_IR_VISIBLE) && (vkpt_refdef.fd->rdflags & RDF_IRGOGGLES)) {
			// IR googgles: force red shell
			mat_shell.shell |= SHELL_RED;
		} else {
			if (entity->flags & RF_SHELL_HALF_DAM)
				mat_shell.shell |= SHELL_HALF_DAM;
			if (entity->flags & RF_SHELL_DOUBLE)
				mat_shell.shell |= SHELL_DOUBLE;
			if (entity->flags & RF_SHELL_RED)
				mat_shell.shell |= SHELL_RED;
			if (entity->flags & RF_SHELL_GREEN)
				mat_shell.shell |= SHELL_GREEN;
			if (entity->flags & RF_SHELL_BLUE)
				mat_shell.shell |= SHELL_BLUE;
		}
	}

	if (mesh->handedness)
		material_id |= MATERIAL_FLAG_HANDEDNESS;

	mat_shell.material_id = material_id;

	return mat_shell;
}

static void fill_model_instance(ModelInstance* instance, const entity_t* entity, const model_t* model, const maliasmesh_t* mesh,
	const float* transform, material_and_shell_t mat_shell, int instance_index, int iqm_matrix_index)
{
	int cluster = -1;
	if (bsp_world_model)
		cluster = BSP_PointLeaf(bsp_world_model->nodes, entity->origin)->cluster;
	
	int frame = entity->frame;
	int oldframe = entity->oldframe;
	if (frame >= model->numframes) frame = 0;
	if (oldframe >= model->numframes) oldframe = 0;

	memcpy(instance->transform, transform, sizeof(float) * 16);
	memcpy(instance->transform_prev, transform, sizeof(float) * 16);
	instance->material = mat_shell.material_id;
	instance->shell = mat_shell.shell;
	instance->cluster = cluster;
	instance->source_buffer_idx = (int)(model - r_models) + VERTEX_BUFFER_FIRST_MODEL;
	instance->prim_count = mesh->numtris;
	instance->prim_offset_curr_pose_curr_frame = mesh->tri_offset + frame * mesh->numtris;
	instance->prim_offset_prev_pose_curr_frame = mesh->tri_offset + oldframe * mesh->numtris;
	instance->prim_offset_curr_pose_prev_frame = instance->prim_offset_curr_pose_curr_frame;
	instance->prim_offset_prev_pose_prev_frame = instance->prim_offset_prev_pose_curr_frame;
	instance->pose_lerp_curr_frame = entity->backlerp;
	instance->pose_lerp_prev_frame = instance->pose_lerp_curr_frame;
	instance->iqm_matrix_offset_curr_frame = iqm_matrix_index;
	instance->iqm_matrix_offset_prev_frame = instance->iqm_matrix_offset_curr_frame;
	instance->alpha_and_frame = floatToHalf((entity->flags & RF_TRANSLUCENT) ? entity->alpha : 1.0f);
	instance->render_buffer_idx = 0; // to be filled later
	instance->render_prim_offset = 0;

	// If this is a static wall light model, the renderer creates a custom set of light polys
	// for this model. Mark the material with the light flag to avoid double contribution and noise
	// from the GI rays. This (together with the custom lights) is a hack that should be replaced
	// by a better model that has a separate mesh for the light rod.
	if (model->model_class == MCLASS_STATIC_LIGHT)
		instance->material |= MATERIAL_FLAG_LIGHT;
}

static void add_dlight_spot(const dlight_t* light, DynLightData* dynlight_data)
{
	// Copy spot data
	VectorCopy(light->spot.direction, dynlight_data->spot_direction);
	switch(light->spot.emission_profile)
	{
	case DLIGHT_SPOT_EMISSION_PROFILE_FALLOFF:
		dynlight_data->type |= DYNLIGHT_SPOT_EMISSION_PROFILE_FALLOFF << 16;
		dynlight_data->spot_data = floatToHalf(light->spot.cos_total_width) | (floatToHalf(light->spot.cos_falloff_start) << 16);
		break;
	case DLIGHT_SPOT_EMISSION_PROFILE_AXIS_ANGLE_TEXTURE:
		dynlight_data->type |= DYNLIGHT_SPOT_EMISSION_PROFILE_AXIS_ANGLE_TEXTURE << 16;
		dynlight_data->spot_data = floatToHalf(light->spot.total_width) | (light->spot.texture << 16);
		break;
	}
}

static void
add_dlights(const dlight_t* lights, int num_lights, QVKUniformBuffer_t* ubo)
{
	ubo->num_dyn_lights = 0;

	for (int i = 0; i < num_lights; i++)
	{
		const dlight_t* light = lights + i;

		DynLightData* dynlight_data = ubo->dyn_light_data + ubo->num_dyn_lights;
		VectorCopy(light->origin, dynlight_data->center);
		VectorScale(light->color, light->intensity / 25.f, dynlight_data->color);
		dynlight_data->radius = light->radius;
		switch(light->light_type) {
		case DLIGHT_SPHERE:
			dynlight_data->type = DYNLIGHT_SPHERE;
			break;
		case DLIGHT_SPOT:
			dynlight_data->type = DYNLIGHT_SPOT;
			add_dlight_spot(light, dynlight_data);
			break;
		}

		ubo->num_dyn_lights++;
	}
}

static inline void transform_point(const float* p, const float* matrix, float* result)
{
	vec4_t point = { p[0], p[1], p[2], 1.f };
	vec4_t transformed;
	mult_matrix_vector(transformed, matrix, point);
	VectorCopy(transformed, result); // vec4 -> vec3
}

static void instance_model_lights(int num_light_polys, const light_poly_t* light_polys, const float* transform)
{
	for (int nlight = 0; nlight < num_light_polys; nlight++)
	{
		if (num_model_lights >= MAX_MODEL_LIGHTS)
		{
			assert(!"Model light count overflow");
			break;
		}

		const light_poly_t* src_light = light_polys + nlight;
		light_poly_t* dst_light = model_lights + num_model_lights;

		// Transform the light's positions and center
		transform_point(src_light->positions + 0, transform, dst_light->positions + 0);
		transform_point(src_light->positions + 3, transform, dst_light->positions + 3);
		transform_point(src_light->positions + 6, transform, dst_light->positions + 6);
		transform_point(src_light->off_center, transform, dst_light->off_center);

		// Find the cluster based on the center. Maybe it's OK to use the model's cluster, need to test.
		dst_light->cluster = BSP_PointLeaf(bsp_world_model->nodes, dst_light->off_center)->cluster;

		// We really need to map these lights to a cluster
		if (dst_light->cluster < 0)
			continue;

		// Copy the other light properties
		VectorCopy(src_light->color, dst_light->color);
		dst_light->material = src_light->material;
		dst_light->style = src_light->style;

		num_model_lights++;
	}
}
static const mat4 g_identity_transform = {
	{ 1.f, 0.f, 0.f, 0.f },
	{ 0.f, 1.f, 0.f, 0.f },
	{ 0.f, 0.f, 1.f, 0.f },
	{ 0.f, 0.f, 0.f, 1.f }
};

static void process_bsp_entity(const entity_t* entity, int* instance_count)
{
	InstanceBuffer* uniform_instance_buffer = &vkpt_refdef.uniform_instance_buffer;

	const int current_instance_idx = *instance_count;
	if (current_instance_idx >= MAX_MODEL_INSTANCES)
	{
		assert(!"Entity count overflow");
		return;
	}
	
	float transform[16];
	create_entity_matrix(transform, (entity_t*)entity);

	bsp_model_t* model = vkpt_refdef.bsp_mesh_world.models + (~entity->model);

	vec3_t origin;
	transform_point(model->center, transform, origin);
	int cluster = BSP_PointLeaf(bsp_world_model->nodes, origin)->cluster;

	if (cluster < 0)
	{
		// In some cases, a model slides into a wall, like a push button, so that its center 
		// is no longer in any BSP node. We still need to assign a cluster to the model,
		// so try the corners of the model instead, see if any of them has a valid cluster.

		for (int corner = 0; corner < 8; corner++)
		{
			vec3_t corner_pt = {
				(corner & 1) ? model->aabb_max[0] : model->aabb_min[0],
				(corner & 2) ? model->aabb_max[1] : model->aabb_min[1],
				(corner & 4) ? model->aabb_max[2] : model->aabb_min[2]
			};

			vec3_t corner_pt_world;
			transform_point(corner_pt, transform, corner_pt_world);

			cluster = BSP_PointLeaf(bsp_world_model->nodes, corner_pt_world)->cluster;

			if (cluster >= 0)
				break;
		}
	}

	entity_hash_t hash;
	hash.entity = entity->id;
	hash.model = ~entity->model;
	hash.mesh = 0;
	hash.bsp = 1;

	memcpy(&model_entity_ids[entity_frame_num][current_instance_idx], &hash, sizeof(uint32_t));

	float model_alpha = (entity->flags & RF_TRANSLUCENT) ? entity->alpha : 1.f;
	ModelInstance* mi = uniform_instance_buffer->model_instances + current_instance_idx;
	memcpy(&mi->transform, transform, sizeof(transform));
	memcpy(&mi->transform_prev, transform, sizeof(transform));
	mi->material = 0;
	mi->cluster = cluster;
	mi->source_buffer_idx = VERTEX_BUFFER_WORLD;
	mi->prim_count = model->geometry.prim_counts[0];
	mi->prim_offset_curr_pose_curr_frame = 0; // bsp models are not processed by the instancing shader
	mi->prim_offset_prev_pose_curr_frame = 0;
	mi->prim_offset_curr_pose_prev_frame = 0;
	mi->prim_offset_prev_pose_prev_frame = 0;
	mi->pose_lerp_curr_frame = 0.f;
	mi->pose_lerp_prev_frame = 0.f;
	mi->iqm_matrix_offset_curr_frame = -1;
	mi->iqm_matrix_offset_prev_frame = -1;
	mi->alpha_and_frame = (entity->frame << 16) | floatToHalf(model_alpha);
	mi->render_buffer_idx = VERTEX_BUFFER_WORLD;
	mi->render_prim_offset = model->geometry.prim_offsets[0];
	
	instance_model_lights(model->num_light_polys, model->light_polys, transform);

	if (model->geometry.accel)
	{
		vkpt_pt_instance_model_blas(&model->geometry, mi->transform, VERTEX_BUFFER_WORLD, current_instance_idx, (model_alpha < 1.f) ? AS_FLAG_TRANSPARENT : 0);
	}

	if (!model->transparent)
	{
		vkpt_shadow_map_add_instance(transform, qvk.buf_world.buffer, vkpt_refdef.bsp_mesh_world.vertex_data_offset
			+ mi->render_prim_offset * sizeof(prim_positions_t), mi->prim_count);
	}

	(*instance_count)++;
}

#define MESH_FILTER_TRANSPARENT 1
#define MESH_FILTER_OPAQUE 2
#define MESH_FILTER_MASKED 4
#define MESH_FILTER_ALL 7

static void process_regular_entity(
	const entity_t* entity, 
	const model_t* model, 
	bool is_viewer_weapon, 
	bool is_double_sided, 
	int* instance_count, 
	int* animated_count, 
	int* num_instanced_prim, 
	int mesh_filter, 
	bool* contains_transparent,
	bool* contains_masked,
	int* iqm_matrix_offset,
	float* iqm_matrix_data)
{
	InstanceBuffer* uniform_instance_buffer = &vkpt_refdef.uniform_instance_buffer;

	float transform[16];
	if (is_viewer_weapon)
		create_viewweapon_matrix(transform, (entity_t *)entity);
	else
		create_entity_matrix(transform, (entity_t*)entity);
	
	int current_instance_index = *instance_count;
	int current_animated_index = *animated_count;
	int current_num_instanced_prim = *num_instanced_prim;

	if (contains_transparent)
		*contains_transparent = false;

	int iqm_matrix_index = -1;
	if (model->iqmData && model->iqmData->num_poses)
	{
		iqm_matrix_index = *iqm_matrix_offset;
		
		if (iqm_matrix_index + model->iqmData->num_poses > MAX_IQM_MATRICES)
		{
			assert(!"IQM matrix buffer overflow");
			return;
		}
		
		R_ComputeIQMTransforms(model->iqmData, entity, iqm_matrix_data + (iqm_matrix_index * 12));
		
		*iqm_matrix_offset += (int)model->iqmData->num_poses;
	}

	float alpha = (entity->flags & RF_TRANSLUCENT) ? entity->alpha : 1.f;

	bool use_static_blas = vkpt_model_is_static(model) && (mesh_filter != MESH_FILTER_ALL);

	const model_vbo_t* vbo = vkpt_get_model_vbo(model);

	if (use_static_blas)
	{
		const model_geometry_t* geom = NULL;

		if (mesh_filter & MESH_FILTER_MASKED)
			geom = &vbo->geom_masked;
		else if (mesh_filter & MESH_FILTER_TRANSPARENT)
			geom = &vbo->geom_transparent;
		else
			geom = &vbo->geom_opaque;
		
		if (geom->accel)
		{
			// ugly typecast
			mat4 transform_;
			memcpy(transform_, transform, sizeof(mat4));

			uint32_t model_index = (uint32_t)(model - r_models);

			vkpt_pt_instance_model_blas(geom, transform_, VERTEX_BUFFER_FIRST_MODEL + model_index, current_instance_index, (alpha < 1.f) ? AS_FLAG_TRANSPARENT : 0);
		}
	}

	for (int i = 0; i < model->nummeshes; i++)
	{
		const maliasmesh_t* mesh = model->meshes + i;

		if (current_instance_index >= MAX_MODEL_INSTANCES)
		{
			assert(!"Model instance count overflow");
			break;
		}

		if (!use_static_blas && current_animated_index >= MAX_MODEL_INSTANCES)
		{
			assert(!"Animated model count overflow");
			break;
		}

		if (mesh->tri_offset < 0)
		{
			// failed to upload the vertex data - don't instance this mesh
			continue;
		}

		material_and_shell_t mat_shell = compute_mesh_material_flags(entity, model, mesh, is_viewer_weapon, is_double_sided, alpha);

		if (!mat_shell.material_id)
			continue;

		if (MAT_IsMasked(mat_shell.material_id))
		{
			if (contains_masked)
				*contains_masked = true;

			if (!(mesh_filter & MESH_FILTER_MASKED))
				continue;
		}
		else if (MAT_IsTransparent(mat_shell.material_id) || (alpha < 1.0f))
		{
			if(contains_transparent)
				*contains_transparent = true;

			if(!(mesh_filter & MESH_FILTER_TRANSPARENT))
				continue;
		}
		else
		{
			if (!(mesh_filter & MESH_FILTER_OPAQUE))
				continue;
		}

		entity_hash_t hash;
		hash.entity = entity->id;
		hash.model = entity->model;
		hash.mesh = i;
		hash.bsp = 0;

		memcpy(&model_entity_ids[entity_frame_num][current_instance_index], &hash, sizeof(uint32_t));
		
		ModelInstance* mi = uniform_instance_buffer->model_instances + current_instance_index;

		fill_model_instance(mi, entity, model, mesh, transform, mat_shell,
			current_instance_index, iqm_matrix_index);

		if (use_static_blas)
		{
			mi->render_buffer_idx = mi->source_buffer_idx;
			mi->render_prim_offset = mi->prim_offset_curr_pose_curr_frame;

			if (!MAT_IsTransparent(mat_shell.material_id))
			{
				vkpt_shadow_map_add_instance(transform, vbo->buffer.buffer, vbo->vertex_data_offset
					+ mi->render_prim_offset * sizeof(prim_positions_t), mi->prim_count);
			}
		}
		else
		{
			uniform_instance_buffer->animated_model_indices[current_animated_index] = current_instance_index;

			mi->render_buffer_idx = VERTEX_BUFFER_INSTANCED;
			mi->render_prim_offset = current_num_instanced_prim;

			current_animated_index++;
			current_num_instanced_prim += mesh->numtris;
		}

		current_instance_index++;
	}

	// add cylinder lights for wall lamps
	if (model->model_class == MCLASS_STATIC_LIGHT)
	{
		vec4_t begin, end, color;
		vec4_t offset1 = { 0.f, 0.5f, -10.f, 1.f };
		vec4_t offset2 = { 0.f, 0.5f,  10.f, 1.f };

		mult_matrix_vector(begin, transform, offset1);
		mult_matrix_vector(end, transform, offset2);
		VectorSet(color, 0.25f, 0.5f, 0.07f);

		vkpt_build_cylinder_light(model_lights, &num_model_lights, MAX_MODEL_LIGHTS, bsp_world_model, begin, end, color, 1.5f);
	}

	*instance_count = current_instance_index;
	*animated_count = current_animated_index;
	*num_instanced_prim = current_num_instanced_prim;
}

static void
prepare_entities(EntityUploadInfo* upload_info)
{
	entity_frame_num = !entity_frame_num;

	InstanceBuffer* instance_buffer = &vkpt_refdef.uniform_instance_buffer;
	
	static int transparent_model_indices[MAX_ENTITIES];
	static int masked_model_indices[MAX_ENTITIES];
	static int viewer_model_indices[MAX_ENTITIES];
	static int viewer_weapon_indices[MAX_ENTITIES];
	static int explosion_indices[MAX_ENTITIES];
	int transparent_model_num = 0;
	int masked_model_num = 0;
	int viewer_model_num = 0;
	int viewer_weapon_num = 0;
	int explosion_num = 0;

	int model_instance_idx = 0;
	int num_instanced_prim = 0; /* need to track this here to find lights */
	int instance_idx = 0;
	int iqm_matrix_offset = 0;

	const bool first_person_model = (cl_player_model->integer == CL_PLAYER_MODEL_FIRST_PERSON) && cl.baseclientinfo.model;

	for (int i = 0; i < vkpt_refdef.fd->num_entities; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + i;

		if (entity->model & 0x80000000)
		{
			process_bsp_entity(entity, &model_instance_idx); /* embedded in bsp */
		}
		else
		{
			const model_t* model = MOD_ForHandle(entity->model);
			if (model == NULL || model->meshes == NULL)
				continue;

			if (entity->flags & RF_VIEWERMODEL)
				viewer_model_indices[viewer_model_num++] = i;
			else if (entity->flags & RF_WEAPONMODEL)
				viewer_weapon_indices[viewer_weapon_num++] = i;
			else if (model->model_class == MCLASS_EXPLOSION || model->model_class == MCLASS_FLASH)
				explosion_indices[explosion_num++] = i;
			else
			{
				bool contains_transparent = false;
				bool contains_masked = false;
				process_regular_entity(entity, model, false, false, &model_instance_idx, &instance_idx, &num_instanced_prim,
					MESH_FILTER_OPAQUE, &contains_transparent, &contains_masked, &iqm_matrix_offset, qvk.iqm_matrices_shadow);

				if (contains_transparent)
					transparent_model_indices[transparent_model_num++] = i;
				if (contains_masked)
					masked_model_indices[masked_model_num++] = i;
			}

			if (model->num_light_polys > 0)
			{
				float transform[16];
				const bool is_viewer_weapon = (entity->flags & RF_WEAPONMODEL) != 0;
				if (is_viewer_weapon)
					create_viewweapon_matrix(transform, (entity_t*)entity);
				else
					create_entity_matrix(transform, (entity_t*)entity);

				instance_model_lights(model->num_light_polys, model->light_polys, transform);
			}
		}
	}

	upload_info->opaque_prim_count = num_instanced_prim;
	upload_info->transparent_prim_offset = num_instanced_prim;
	
	for (int i = 0; i < transparent_model_num; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + transparent_model_indices[i];

		const model_t* model = MOD_ForHandle(entity->model);
		process_regular_entity(entity, model, false, false, &model_instance_idx, &instance_idx, &num_instanced_prim,
			MESH_FILTER_TRANSPARENT, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);
	}

	upload_info->transparent_prim_count = num_instanced_prim - upload_info->transparent_prim_offset;
	upload_info->masked_prim_offset = num_instanced_prim;

	for (int i = 0; i < masked_model_num; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + masked_model_indices[i];
		
		const model_t* model = MOD_ForHandle(entity->model);
		process_regular_entity(entity, model, false, true, &model_instance_idx, &instance_idx, &num_instanced_prim,
			MESH_FILTER_MASKED, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);
	}

	upload_info->masked_prim_count = num_instanced_prim - upload_info->masked_prim_offset;
	upload_info->viewer_model_prim_offset = num_instanced_prim;
	
	if (first_person_model)
	{
		for (int i = 0; i < viewer_model_num; i++)
		{
			const entity_t* entity = vkpt_refdef.fd->entities + viewer_model_indices[i];
			const model_t* model = MOD_ForHandle(entity->model);
			process_regular_entity(entity, model, false, true, &model_instance_idx, &instance_idx, &num_instanced_prim,
				MESH_FILTER_ALL, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);
		}
	}

	upload_info->viewer_model_prim_count = num_instanced_prim - upload_info->viewer_model_prim_offset;
	upload_info->viewer_weapon_prim_offset = num_instanced_prim;

	upload_info->weapon_left_handed = false;
	
	for (int i = 0; i < viewer_weapon_num; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + viewer_weapon_indices[i];
		const model_t* model = MOD_ForHandle(entity->model);
		process_regular_entity(entity, model, true, false, &model_instance_idx, &instance_idx, &num_instanced_prim,
			MESH_FILTER_ALL, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);

		if (info_hand->integer == 1)
			upload_info->weapon_left_handed = true;
	}

	upload_info->viewer_weapon_prim_count = num_instanced_prim - upload_info->viewer_weapon_prim_offset;
	upload_info->explosions_prim_offset = num_instanced_prim;
	
	for (int i = 0; i < explosion_num; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + explosion_indices[i];
		const model_t* model = MOD_ForHandle(entity->model);
		process_regular_entity(entity, model, false, false, &model_instance_idx, &instance_idx, &num_instanced_prim,
			MESH_FILTER_ALL, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);
	}

	upload_info->explosions_prim_count = num_instanced_prim - upload_info->explosions_prim_offset;

	upload_info->num_instances = instance_idx;
	upload_info->num_prims  = num_instanced_prim;
	
	memset(instance_buffer->model_current_to_prev, -1, sizeof(instance_buffer->model_current_to_prev));
	memset(instance_buffer->model_prev_to_current, -1, sizeof(instance_buffer->model_prev_to_current));
	
	model_entity_id_count[entity_frame_num] = model_instance_idx;
	for(int i = 0; i < model_entity_id_count[entity_frame_num]; i++) {
		for(int j = 0; j < model_entity_id_count[!entity_frame_num]; j++) {
			entity_hash_t hash;
			memcpy(&hash, &model_entity_ids[entity_frame_num][i], sizeof(entity_hash_t));

			if(model_entity_ids[entity_frame_num][i] == model_entity_ids[!entity_frame_num][j] && hash.entity != 0u) {
				instance_buffer->model_current_to_prev[i] = j;
				instance_buffer->model_prev_to_current[j] = i;

				// Copy the "prev" instance paramters from the previous frame's instance buffer
				ModelInstance* mi_curr = instance_buffer->model_instances + i;
				ModelInstance* mi_prev = model_instances_prev + j;

				memcpy(mi_curr->transform_prev, mi_prev->transform, sizeof(mi_curr->transform_prev));
				mi_curr->prim_offset_curr_pose_prev_frame = mi_prev->prim_offset_curr_pose_curr_frame;
				mi_curr->prim_offset_prev_pose_prev_frame = mi_prev->prim_offset_prev_pose_curr_frame;
				mi_curr->pose_lerp_prev_frame = mi_prev->pose_lerp_curr_frame;
				mi_curr->iqm_matrix_offset_prev_frame = mi_prev->iqm_matrix_offset_curr_frame;
			}
		}
	}

	// Store the number of IQM matrices for the next frame
	iqm_matrix_count[entity_frame_num] = iqm_matrix_offset;

	if (iqm_matrix_count[entity_frame_num] > 0)
	{
		// If we had some matrices previously...
		if (iqm_matrix_count[!entity_frame_num] > 0)
		{
			// Copy over the previous frame IQM matrices into an offset location in the current frame buffer
			memcpy(qvk.iqm_matrices_shadow + (iqm_matrix_count[entity_frame_num] * 12),
				qvk.iqm_matrices_prev, iqm_matrix_count[!entity_frame_num] * 12 * sizeof(float));

			// Patch the previous matrix offsets to point at the new locations
			for (int i = 0; i < model_entity_id_count[entity_frame_num]; i++)
			{
				ModelInstance* instance = &instance_buffer->model_instances[i];
				if (instance->iqm_matrix_offset_prev_frame >= 0) {
					// Offset = current matrix count
					instance->iqm_matrix_offset_prev_frame += iqm_matrix_count[entity_frame_num];
				}
			}
		}

		// Store the current matrices for the next frame
		memcpy(qvk.iqm_matrices_prev, qvk.iqm_matrices_shadow, iqm_matrix_count[entity_frame_num] * 12 * sizeof(float));

		// Upload the current matrices to the staging buffer
		IqmMatrixBuffer* iqm_matrix_staging = buffer_map(&qvk.buf_iqm_matrices_staging[qvk.current_frame_index]);

		int total_matrix_count = (iqm_matrix_count[entity_frame_num] + iqm_matrix_count[!entity_frame_num]);
		memcpy(iqm_matrix_staging, qvk.iqm_matrices_shadow, total_matrix_count * 12 * sizeof(float));

		buffer_unmap(&qvk.buf_iqm_matrices_staging[qvk.current_frame_index]);
	}

	// Save the current model instances for the next frame
	memcpy(model_instances_prev, instance_buffer->model_instances, sizeof(ModelInstance) * model_entity_id_count[entity_frame_num]);
}

#ifdef VKPT_IMAGE_DUMPS
static void 
copy_to_dump_texture(VkCommandBuffer cmd_buf, int src_image_index)
{
	VkImage src_image = qvk.images[src_image_index];
	VkImage dst_image = qvk.dump_image;

	VkImageCopy image_copy_region = {
		.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.srcSubresource.mipLevel = 0,
		.srcSubresource.baseArrayLayer = 0,
		.srcSubresource.layerCount = 1,

		.srcOffset.x = 0,
		.srcOffset.y = 0,
		.srcOffset.z = 0,

		.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.dstSubresource.mipLevel = 0,
		.dstSubresource.baseArrayLayer = 0,
		.dstSubresource.layerCount = 1,

		.dstOffset.x = 0,
		.dstOffset.y = 0,
		.dstOffset.z = 0,

		.extent.width = IMG_WIDTH,
		.extent.height = IMG_HEIGHT,
		.extent.depth = 1
	};

	VkImageSubresourceRange subresource_range = {
		.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.baseMipLevel = 0,
		.levelCount = 1,
		.baseArrayLayer = 0,
		.layerCount = 1
	};

	IMAGE_BARRIER(cmd_buf,
		.image = src_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_GENERAL,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
	);

	IMAGE_BARRIER(cmd_buf,
		.image = dst_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_HOST_READ_BIT,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_GENERAL,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
	);

	vkCmdCopyImage(cmd_buf,
		src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		1, &image_copy_region);

	IMAGE_BARRIER(cmd_buf,
		.image = src_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_GENERAL
	);

	IMAGE_BARRIER(cmd_buf,
		.image = dst_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_GENERAL
	);
}
#endif

VkDescriptorSet qvk_get_current_desc_set_textures()
{
	return (qvk.frame_counter & 1) ? qvk.desc_set_textures_odd : qvk.desc_set_textures_even;
}

static void
process_render_feedback(ref_feedback_t *feedback, mleaf_t* viewleaf, bool* sun_visible, float* adapted_luminance)
{
	if (viewleaf)
		feedback->viewcluster = viewleaf->cluster;
	else
		feedback->viewcluster = -1;

	{
		static char const * unknown = "<unknown>";
		char const * view_material = unknown;
		char const * view_material_override = unknown;
		ReadbackBuffer readback;
		vkpt_readback(&readback);
		if (readback.material != ~0u)
		{
			int material_id = readback.material & MATERIAL_INDEX_MASK;
			feedback->view_material_index = material_id;
			pbr_material_t const* material = MAT_ForIndex(material_id);
			if (material)
			{
				image_t const* image = material->image_base;
				if (image)
				{
					view_material = image->name;
					view_material_override = image->filepath;
				}
			}
		}
		else
			feedback->view_material_index = -1;
		strcpy(feedback->view_material, view_material);
		strcpy(feedback->view_material_override, view_material_override);

		feedback->lookatcluster = readback.cluster;
		feedback->num_light_polys = 0;

		if (vkpt_refdef.bsp_mesh_world_loaded && feedback->lookatcluster >= 0 && feedback->lookatcluster < vkpt_refdef.bsp_mesh_world.num_clusters)
		{
			int* light_offsets = vkpt_refdef.bsp_mesh_world.cluster_light_offsets + feedback->lookatcluster;
			feedback->num_light_polys = light_offsets[1] - light_offsets[0];
		}

		VectorCopy(readback.hdr_color, feedback->hdr_color);
		feedback->adapted_luminance = readback.adapted_luminance;
		vkpt_physical_sky_set_resolved_sun_color(readback.resolved_sun_color);

		*sun_visible = readback.sun_luminance > 0.f;
		*adapted_luminance = readback.adapted_luminance;
	}
}

typedef struct reference_mode_s 
{
	bool enable_accumulation;
	bool enable_denoiser;
	float num_bounce_rays;
	float temporal_blend_factor;
	int reflect_refract;
} reference_mode_t;

static int
get_accumulation_rendering_framenum(void)
{
	return max(128, cvar_pt_accumulation_rendering_framenum->integer);
}

static bool is_accumulation_rendering_active(void)
{
	return cl_paused->integer == 2 && sv_paused->integer && cvar_pt_accumulation_rendering->integer > 0;
}

static void draw_shadowed_string(int x, int y, int flags, size_t maxlen, const char* s)
{
	R_SetColor(0xff000000u);
	SCR_DrawStringEx(x + 1, y + 1, flags, maxlen, s, SCR_GetFont());
	R_SetColor(~0u);
	SCR_DrawStringEx(x, y, flags, maxlen, s, SCR_GetFont());
}

static void
evaluate_reference_mode(reference_mode_t* ref_mode)
{
	if (is_accumulation_rendering_active())
	{
		num_accumulated_frames++;

		const int num_warmup_frames = 5;
		const int num_frames_to_accumulate = get_accumulation_rendering_framenum();

		ref_mode->enable_accumulation = true;
		ref_mode->enable_denoiser = false;
		ref_mode->num_bounce_rays = 2;
		ref_mode->temporal_blend_factor = 1.f / min(max(1, num_accumulated_frames - num_warmup_frames), num_frames_to_accumulate);
		ref_mode->reflect_refract = max(4, cvar_pt_reflect_refract->integer);

		switch (cvar_pt_accumulation_rendering->integer)
		{
		case 1: {
			char text[MAX_QPATH];
			float percentage = powf(max(0.f, (num_accumulated_frames - num_warmup_frames) / (float)num_frames_to_accumulate), 0.5f);
			Q_snprintf(text, sizeof(text), "Photo mode: accumulating samples... %d%%", (int)(min(1.f, percentage) * 100.f));

			int frames_after_accumulation_finished = num_accumulated_frames - num_warmup_frames - num_frames_to_accumulate;
			float hud_alpha = max(0.f, min(1.f, (50 - frames_after_accumulation_finished) * 0.02f)); // fade out for 50 frames after accumulation finishes

			int x = r_config.width / 4;
			int y = 30;
			R_SetScale(0.5f);
			R_SetAlphaScale(hud_alpha);
			draw_shadowed_string(x, y, UI_CENTER, MAX_QPATH, text);

			if (cvar_pt_dof->integer)
			{
				x = 5;
				y = r_config.height / 2 - 55;
				Q_snprintf(text, sizeof(text), "Focal Distance: %.1f", cvar_pt_focus->value);
				draw_shadowed_string(x, y, UI_LEFT, MAX_QPATH, text);

				y += 10;
				Q_snprintf(text, sizeof(text), "Aperture: %.2f", cvar_pt_aperture->value);
				draw_shadowed_string(x, y, UI_LEFT, MAX_QPATH, text);

				y += 10;
				draw_shadowed_string(x, y, UI_LEFT, MAX_QPATH, "Use Mouse Wheel, Shift, Ctrl to adjust");
			}

			R_SetAlphaScale(1.f);

			SCR_SetHudAlpha(hud_alpha);
			break;
		}
		case 2:
			SCR_SetHudAlpha(0.f);
			break;
		}
	}
	else
	{
		num_accumulated_frames = 0;

		ref_mode->enable_accumulation = false;
		ref_mode->enable_denoiser = !!cvar_flt_enable->integer;
		if (cvar_pt_num_bounce_rays->value == 0.5f)
			ref_mode->num_bounce_rays = 0.5f;
		else
			ref_mode->num_bounce_rays = max(0, min(2, round(cvar_pt_num_bounce_rays->value)));
		ref_mode->temporal_blend_factor = 0.f;
		ref_mode->reflect_refract = max(0, cvar_pt_reflect_refract->integer);
	}

	ref_mode->reflect_refract = min(10, ref_mode->reflect_refract);
}

static void
evaluate_taa_settings(const reference_mode_t* ref_mode)
{
	qvk.effective_aa_mode = AA_MODE_OFF;
	qvk.extent_taa_output = qvk.extent_render;

	/* Temporal super resolution replaces Q2RTX's TAA/TAAU and always produces
	 * a display-resolution scene for the existing post-processing chain. */
	if (vkpt_upscaler_is_enabled())
	{
		qvk.effective_aa_mode = AA_MODE_UPSCALE;
		qvk.extent_taa_output = qvk.extent_unscaled;
		return;
	}

	if (!ref_mode->enable_denoiser)
		return;

	int flt_taa = cvar_flt_taa->integer;
	// FSR RCAS needs upscaled input; if EASU was disabled, force to TAAU
	bool force_upscaling = vkpt_upscaler_is_enabled() && vkpt_upscaler_needs_upscale();
	if(force_upscaling)
	{
		flt_taa = AA_MODE_UPSCALE;
	}

	if (flt_taa == AA_MODE_TAA)
	{
		qvk.effective_aa_mode = AA_MODE_TAA;
	}
	else if (flt_taa == AA_MODE_UPSCALE) // TAAU or TAA+FSR
	{
		if (qvk.extent_render.width > qvk.extent_unscaled.width || qvk.extent_render.height > qvk.extent_unscaled.height)
		{
			qvk.effective_aa_mode = AA_MODE_TAA;
		}
		else
		{
			qvk.effective_aa_mode = AA_MODE_UPSCALE;
			if (!vkpt_upscaler_is_enabled() || force_upscaling)
				qvk.extent_taa_output = qvk.extent_unscaled;
		}
	}
}

static void
prepare_sky_matrix(float time, vec3_t sky_matrix[3])
{
	if (sky_rotation != 0.f)
	{
		SetupRotationMatrix(sky_matrix, sky_axis, (sky_autorotate ? time : 1.f) * sky_rotation);
	}
	else
	{
		VectorSet(sky_matrix[0], 1.f, 0.f, 0.f);
		VectorSet(sky_matrix[1], 0.f, 1.f, 0.f);
		VectorSet(sky_matrix[2], 0.f, 0.f, 1.f);
	}
}

static void
prepare_camera(const vec3_t position, const vec3_t direction, mat4_t data)
{
	vec3_t forward, right, up;
	VectorCopy(direction, forward);
	VectorNormalize(forward);

	if (fabsf(forward[2]) < 0.99f)
		VectorSet(up, 0.f, 0.f, 1.f);
	else
		VectorSet(up, 0.f, 1.f, 0.f);

	CrossProduct(forward, up, right);
	CrossProduct(right, forward, up);
	VectorNormalize(up);
	VectorNormalize(right);

	float aspect = 1.75f;
	float tan_half_fov_x = 1.f;
	float tan_half_fov_y = tan_half_fov_x / aspect;

	VectorCopy(position, data + 0);
	VectorCopy(forward, data + 4);
	VectorMA(data + 4, -tan_half_fov_x, right, data + 4);
	VectorMA(data + 4, tan_half_fov_y, up, data + 4);
	VectorScale(right, 2.f * tan_half_fov_x, data + 8);
	VectorScale(up, -2.f * tan_half_fov_y, data + 12);
}

static void
prepare_viewmatrix(refdef_t *fd)
{
	create_view_matrix(vkpt_refdef.view_matrix, fd);
	inverse(vkpt_refdef.view_matrix, vkpt_refdef.view_matrix_inv);
}

static void
prepare_ubo(refdef_t *fd, mleaf_t* viewleaf, const reference_mode_t* ref_mode, const vec3_t sky_matrix[3], bool render_world)
{
	const bsp_mesh_t* wm = &vkpt_refdef.bsp_mesh_world;

	float P[16];

	QVKUniformBuffer_t *ubo = &vkpt_refdef.uniform_buffer;
	memcpy(ubo->V_prev, ubo->V, sizeof(float) * 16);
	memcpy(ubo->P_prev, ubo->P, sizeof(float) * 16);
	memcpy(ubo->invP_prev, ubo->invP, sizeof(float) * 16);
	ubo->cylindrical_hfov_prev = ubo->cylindrical_hfov;
	ubo->prev_taa_output_width = ubo->taa_output_width;
	ubo->prev_taa_output_height = ubo->taa_output_height;

	{
		float raw_proj[16];
		create_projection_matrix(raw_proj, vkpt_refdef.z_near, vkpt_refdef.z_far, fd->fov_x, fd->fov_y);

		// In some cases (ex.: player setup), 'fd' will describe a viewport that is not full screen.
		// Simulate that with a projection matrix adjustment to avoid modifying the rendering code.

		float viewport_proj[16] = {
			[0] = (float)fd->width / (float)qvk.extent_unscaled.width,
			[12] = (float)(fd->x * 2 + fd->width - (int)qvk.extent_unscaled.width) / (float)qvk.extent_unscaled.width,
			[5] = (float)fd->height / (float)qvk.extent_unscaled.height,
			[13] = -(float)(fd->y * 2 + fd->height - (int)qvk.extent_unscaled.height) / (float)qvk.extent_unscaled.height,
			[10] = 1.f,
			[15] = 1.f
		};

		mult_matrix_matrix(P, viewport_proj, raw_proj);
	}
	memcpy(ubo->V, vkpt_refdef.view_matrix, sizeof(float) * 16);
	memcpy(ubo->P, P, sizeof(float) * 16);
	memcpy(ubo->invV, vkpt_refdef.view_matrix_inv, sizeof(float) * 16);
	inverse(P, *ubo->invP);

	float vfov = fd->fov_y * (float)M_PI / 180.f;
	float unscaled_aspect = (float)qvk.extent_unscaled.width / (float)qvk.extent_unscaled.height;
	float rad_per_pixel;
	float fov_scale[2] = { 0.f, 0.f };

	switch (cvar_pt_projection->integer)
	{
	case PROJECTION_PANINI:
		fov_scale[1] = tanf(vfov / 2.f);
		fov_scale[0] = fov_scale[1] * unscaled_aspect;
		break;
	case PROJECTION_STEREOGRAPHIC:
		fov_scale[1] = tanf(vfov / 2.f * STEREOGRAPHIC_ANGLE);
		fov_scale[0] = fov_scale[1] * unscaled_aspect;
		break;
	case PROJECTION_CYLINDRICAL:
		rad_per_pixel = atanf(tanf(fd->fov_y * (float)M_PI / 360.f) / ((float)qvk.extent_unscaled.height * 0.5f));
		ubo->cylindrical_hfov = rad_per_pixel * (float)qvk.extent_unscaled.width;
		break;
	case PROJECTION_EQUIRECTANGULAR:
		fov_scale[1] = vfov / 2.f;
		fov_scale[0] = fov_scale[1] * unscaled_aspect;
		break;
	case PROJECTION_MERCATOR:
		fov_scale[1] = logf(tanf((float)M_PI * 0.25f + (vfov / 2.f) * 0.5f));
		fov_scale[0] = fov_scale[1] * unscaled_aspect;
		break;
	}

	ubo->projection_fov_scale_prev[0] = ubo->projection_fov_scale[0];
	ubo->projection_fov_scale_prev[1] = ubo->projection_fov_scale[1];
	ubo->projection_fov_scale[0] = fov_scale[0];
	ubo->projection_fov_scale[1] = fov_scale[1];
	ubo->pt_projection = render_world ? cvar_pt_projection->integer : 0; // always use rectilinear projection when rendering the player setup view
	ubo->current_frame_idx = qvk.frame_counter;
	ubo->width = qvk.extent_render.width;
	ubo->height = qvk.extent_render.height;
	ubo->prev_width = qvk.extent_render_prev.width;
	ubo->prev_height = qvk.extent_render_prev.height;
	ubo->inv_width = 1.0f / (float)qvk.extent_render.width;
	ubo->inv_height = 1.0f / (float)qvk.extent_render.height;
	ubo->unscaled_width = qvk.extent_unscaled.width;
	ubo->unscaled_height = qvk.extent_unscaled.height;
	ubo->taa_image_width = qvk.extent_taa_images.width;
	ubo->taa_image_height = qvk.extent_taa_images.height;
	ubo->taa_output_width = qvk.extent_taa_output.width;
	ubo->taa_output_height = qvk.extent_taa_output.height;
	ubo->current_gpu_slice_width = qvk.gpu_slice_width;
	ubo->prev_gpu_slice_width = qvk.gpu_slice_width_prev;
	ubo->screen_image_width = qvk.extent_screen_images.width;
	ubo->screen_image_height = qvk.extent_screen_images.height;
	ubo->water_normal_texture = water_normal_texture - r_images;
	ubo->pt_swap_checkerboard = 0;
	ubo->ui_color_scale =
		qvk.surf_is_hdr ? (cvar_ui_hdr_nits->value * 0.0125) // an scRGB luminance of 1.0 is defined as 80 nits
						: 1.f /* no change */;

	qvk.extent_render_prev = qvk.extent_render;
	qvk.gpu_slice_width_prev = qvk.gpu_slice_width;

	int camera_cluster_contents = viewleaf ? viewleaf->contents : 0;

	if (camera_cluster_contents & CONTENTS_WATER)
		ubo->medium = MEDIUM_WATER;
	else if (camera_cluster_contents & CONTENTS_SLIME)
		ubo->medium = MEDIUM_SLIME;
	else if (camera_cluster_contents & CONTENTS_LAVA)
		ubo->medium = MEDIUM_LAVA;
	else
		ubo->medium = MEDIUM_NONE;

	ubo->time = fd->time;
	ubo->num_static_primitives = 0;
	if (wm->geom_opaque.prim_counts)      ubo->num_static_primitives += wm->geom_opaque.prim_counts[0];
	if (wm->geom_transparent.prim_counts) ubo->num_static_primitives += wm->geom_transparent.prim_counts[0];
	if (wm->geom_masked.prim_counts)      ubo->num_static_primitives += wm->geom_masked.prim_counts[0];
	ubo->num_static_lights = vkpt_refdef.bsp_mesh_world.num_light_polys;

	vkpt_fog_upload(ubo->fog_volumes);

#define UBO_CVAR_DO(name, default_value) ubo->name = cvar_##name->value;
	UBO_CVAR_LIST
#undef UBO_CVAR_DO

	bool fsr_enabled = vkpt_upscaler_is_enabled();

	if (!ref_mode->enable_denoiser)
	{
		// disable fake specular because it is not supported without denoiser, and the result
		// looks too dark with it missing
		ubo->pt_fake_roughness_threshold = 1.f;

		// swap the checkerboard fields every frame in reference or noisy mode to accumulate 
		// both reflection and refraction in every pixel
		ubo->pt_swap_checkerboard = (qvk.frame_counter & 1);

		if (ref_mode->enable_accumulation)
		{
			ubo->pt_texture_lod_bias = -log2f(sqrtf(get_accumulation_rendering_framenum()));

			// disable the other stabilization hacks
			ubo->pt_specular_anti_flicker = 0.f;
			ubo->pt_sun_bounce_range = 10000.f;
			ubo->pt_ndf_trim = 1.f;
		}
	}
	else if(fsr_enabled || (qvk.effective_aa_mode == AA_MODE_UPSCALE))
	{
		// adjust texture LOD bias to the resolution scale, i.e. use negative bias if scale is < 100
		float resolution_scale = (drs_effective_scale != 0) ? (float)drs_effective_scale : (float)scr_viewsize->integer;
		resolution_scale *= 0.01f;
		resolution_scale = Q_clipf(resolution_scale, 0.1f, 1.f);
		ubo->pt_texture_lod_bias = cvar_pt_texture_lod_bias->value + log2f(resolution_scale);
	}

	{
		// figure out if DoF should be enabled in the current rendering mode

		bool enable_dof = true;

		switch (cvar_pt_dof->integer)
		{
		case 0: enable_dof = false; break;
		case 1: enable_dof = ref_mode->enable_accumulation; break;
		case 2: enable_dof = !ref_mode->enable_denoiser; break;
		default: enable_dof = true; break;
		}

		if (cvar_pt_projection->integer != 0)
		{
			// DoF does not make physical sense with the cylindrical projection
			enable_dof = false;
		}

		if (!enable_dof)
		{
			// if DoF should not be enabled, make the aperture size zero
			ubo->pt_aperture = 0.f;
		}
	}

	// number of polygon vertices must be an integer
	ubo->pt_aperture_type = roundf(ubo->pt_aperture_type);

	ubo->temporal_blend_factor = ref_mode->temporal_blend_factor;
	ubo->flt_enable = ref_mode->enable_denoiser;
	ubo->flt_taa = qvk.effective_aa_mode;
	ubo->pt_num_bounce_rays = ref_mode->num_bounce_rays;
	ubo->pt_reflect_refract = ref_mode->reflect_refract;

	if (ref_mode->num_bounce_rays < 1.f)
		ubo->pt_specular_mis = 0; // disable MIS if there are no specular rays

	ubo->pt_min_log_sky_luminance = exp2f(ubo->pt_min_log_sky_luminance);
	ubo->pt_max_log_sky_luminance = exp2f(ubo->pt_max_log_sky_luminance);

	memcpy(ubo->cam_pos, fd->vieworg, sizeof(float) * 3);
	ubo->cluster_debug_index = cluster_debug_index;

	if (!temporal_frame_valid)
	{
		ubo->flt_temporal_lf = 0;
		ubo->flt_temporal_hf = 0;
		ubo->flt_temporal_spec = 0;
		ubo->flt_taa = 0;
	}

	uint32_t fsr_phases = fsr_enabled ? vkpt_upscaler_jitter_phase_count() : NUM_TAA_SAMPLES;
	if ((qvk.effective_aa_mode == AA_MODE_UPSCALE || fsr_enabled) && fsr_phases > 0u)
	{
		uint32_t phase_count = max(1u, min((uint32_t)NUM_TAA_SAMPLES, fsr_phases));
		int taa_index = (int)(qvk.frame_counter % phase_count);
		ubo->sub_pixel_jitter[0] = taa_samples[taa_index][0];
		ubo->sub_pixel_jitter[1] = taa_samples[taa_index][1];
	}
	else
	{
		ubo->sub_pixel_jitter[0] = 0.f;
		ubo->sub_pixel_jitter[1] = 0.f;
	}

	// Set up constants for FSR
	if (fsr_enabled)
	{
		vkpt_upscaler_update_ubo(ubo);
	}

	ubo->first_person_model = cl_player_model->integer == CL_PLAYER_MODEL_FIRST_PERSON;

	memset(ubo->environment_rotation_matrix, 0, sizeof(ubo->environment_rotation_matrix));
	VectorCopy(sky_matrix[0], ubo->environment_rotation_matrix[0]);
	VectorCopy(sky_matrix[1], ubo->environment_rotation_matrix[1]);
	VectorCopy(sky_matrix[2], ubo->environment_rotation_matrix[2]);
	
	add_dlights(vkpt_refdef.fd->dlights, vkpt_refdef.fd->num_dlights, ubo);

	if (wm->num_cameras > 0)
	{
		for (int n = 0; n < wm->num_cameras; n++)
		{
			prepare_camera(wm->cameras[n].pos, wm->cameras[n].dir, *ubo->security_camera_data[n]);
		}
	}
	else
	{
		ubo->pt_cameras = 0;
	}

	ubo->num_cameras = wm->num_cameras;
}


/* renders the map ingame */
void
R_RenderFrame_RTX(refdef_t *fd)
{
	if (!qvk.swap_chain)
		return;

	vkpt_refdef.fd = fd;
	bool render_world = (fd->rdflags & RDF_NOWORLDMODEL) == 0;

	static float previous_time = -1.f;
	float frame_time = min(1.f, max(0.f, fd->time - previous_time));
	previous_time = fd->time;

	vkpt_freecam_update(cls.frametime);

	static uint64_t previous_wallclock_us = 0;
	uint64_t current_wallclock_us = Sys_Microseconds();
	float frame_wallclock_time = (previous_wallclock_us != 0) ? (float)(current_wallclock_us - previous_wallclock_us) * 1e-6f : 0.f;
	previous_wallclock_us = current_wallclock_us;
	if (frame_wallclock_time > 1.0f)
		frame_wallclock_time = 0.016667f;

	if (!temporal_frame_valid)
	{
		if (vkpt_refdef.fd && vkpt_refdef.fd->lightstyles)
			memcpy(vkpt_refdef.prev_lightstyles, vkpt_refdef.fd->lightstyles, sizeof(vkpt_refdef.prev_lightstyles));
		else
			memset(vkpt_refdef.prev_lightstyles, 0, sizeof(vkpt_refdef.prev_lightstyles));
	}

	mleaf_t* viewleaf = bsp_world_model ? BSP_PointLeaf(bsp_world_model->nodes, fd->vieworg) : NULL;
	
	bool sun_visible_prev = false;
	static float prev_adapted_luminance = 0.f;
	float adapted_luminance = 0.f;
	process_render_feedback(&fd->feedback, viewleaf, &sun_visible_prev, &adapted_luminance);

	// Sometimes, the readback returns 1.0 luminance instead of the real value.
	// Ignore these mysterious spikes.
	if (adapted_luminance != 1.0f) 
		prev_adapted_luminance = adapted_luminance;
	
	if (prev_adapted_luminance <= 0.f)
		prev_adapted_luminance = 0.005f;

	LOG_FUNC();
	if (!vkpt_refdef.bsp_mesh_world_loaded && render_world)
	{
		drs_last_frame_world = false;
		return;
	}

	vec3_t sky_matrix[3];
	prepare_sky_matrix(fd->time, sky_matrix);

	sun_light_t sun_light = { 0 };
	if (render_world)
	{
		vkpt_evaluate_sun_light(&sun_light, sky_matrix, fd->time);

		if (!vkpt_physical_sky_needs_update())
			sun_light.visible = sun_light.visible && sun_visible_prev;
	}

	reference_mode_t ref_mode;
	evaluate_reference_mode(&ref_mode);
	evaluate_taa_settings(&ref_mode);
	/* A temporal provider owns valid history even when ASVGF is disabled.  Keep
	 * this separate from the denoiser state so FSR does not reset every frame in
	 * the useful raw/composited rendering configuration. */
	bool temporal_upscaler_ran = false;
	
	qvk.frame_menu_mode = cl_paused->integer == 1 && uis.menuDepth > 0 && render_world;

	int new_world_anim_frame = (int)(fd->time * 2);
	bool update_world_animations = (new_world_anim_frame != world_anim_frame);
	world_anim_frame = new_world_anim_frame;

	num_model_lights = 0;
	EntityUploadInfo upload_info = { 0 };
	vkpt_pt_reset_instances();
	vkpt_shadow_map_reset_instances();
	prepare_viewmatrix(fd);
	prepare_entities(&upload_info);
	if (bsp_world_model && render_world)
	{
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_opaque,      g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_transparent, g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_masked,      g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_sky,         g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_custom_sky,  g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);

		vkpt_build_beam_lights(model_lights, &num_model_lights, MAX_MODEL_LIGHTS, bsp_world_model, fd->entities, fd->num_entities, prev_adapted_luminance);
	}

	vkpt_vertex_buffer_ensure_primbuf_size(upload_info.num_prims);

	QVKUniformBuffer_t *ubo = &vkpt_refdef.uniform_buffer;
	prepare_ubo(fd, viewleaf, &ref_mode, sky_matrix, render_world);
	ubo->prev_adapted_luminance = prev_adapted_luminance;

	if (cvar_tm_blend_enable->integer)
		Vector4Copy(fd->blend, ubo->fs_blend_color);
	else
		Vector4Set(ubo->fs_blend_color, 0.f, 0.f, 0.f, 0.f);

	ubo->weapon_left_handed = upload_info.weapon_left_handed;

	if (vkpt_refdef.fd->rdflags & RDF_IRGOGGLES)
		Vector4Set(ubo->fs_colorize, 1.f, 0.f, 0.f, 0.8f);
	else
		Vector4Set(ubo->fs_colorize, 0.f, 0.f, 0.f, 0.f);

	vkpt_physical_sky_update_ubo(ubo, &sun_light, render_world);
	vkpt_bloom_update(ubo, frame_time, ubo->medium != MEDIUM_NONE, qvk.frame_menu_mode);
	vkpt_temporal_begin_frame(
		frame_wallclock_time > 0.f ? frame_wallclock_time : (frame_time > 0.f ? frame_time : 0.016667f),
		temporal_frame_valid, render_world, ref_mode.enable_denoiser);
	{
		vec3_t resolved_sun_color = { 0.0f, 0.0f, 0.0f };
		const bool have_resolved_sun_color = render_world &&
			sun_light.use_physical_sky && sun_light.visible &&
			vkpt_physical_sky_get_resolved_sun_color(resolved_sun_color);
		vkpt_temporal_set_dominant_light(sun_light.direction,
			resolved_sun_color, sun_light.angular_size_rad,
			have_resolved_sun_color);
	}

	if(update_world_animations)
		bsp_mesh_animate_light_polys(&vkpt_refdef.bsp_mesh_world);
	vec3_t sky_radiance;
	VectorScale(avg_envmap_color, ubo->pt_env_scale, sky_radiance);
	vkpt_light_buffer_upload_to_staging(render_world, &vkpt_refdef.bsp_mesh_world, bsp_world_model, num_model_lights, model_lights, sky_radiance);
	
	float shadowmap_view_proj[16];
	float shadowmap_depth_scale;
	vkpt_shadow_map_setup(
		&sun_light,
		vkpt_refdef.bsp_mesh_world.world_aabb.mins,
		vkpt_refdef.bsp_mesh_world.world_aabb.maxs,
		shadowmap_view_proj,
		&shadowmap_depth_scale,
		ref_mode.enable_accumulation && num_accumulated_frames > 1);

	vkpt_god_rays_prepare_ubo(
		ubo,
		&vkpt_refdef.bsp_mesh_world.world_aabb,
		*ubo->P,
		*ubo->V,
		shadowmap_view_proj,
		shadowmap_depth_scale);

	if (vkpt_debugdraw_have())
		vkpt_debugdraw_prepare();

	bool god_rays_enabled = vkpt_god_rays_enabled(&sun_light) && render_world;

	VkSemaphore transfer_semaphores[VKPT_MAX_GPUS];
	VkSemaphore trace_semaphores[VKPT_MAX_GPUS];
	VkSemaphore prev_trace_semaphores[VKPT_MAX_GPUS];
	VkSemaphore trace_wait_semaphores[VKPT_MAX_GPUS * 2];
	VkPipelineStageFlags wait_stages[VKPT_MAX_GPUS];
	VkPipelineStageFlags trace_wait_stages[VKPT_MAX_GPUS * 2];
	uint32_t device_indices[VKPT_MAX_GPUS];
	uint32_t trace_wait_device_indices[VKPT_MAX_GPUS * 2];
	uint32_t all_device_mask = (1 << qvk.device_count) - 1;
	bool* prev_trace_signaled = &qvk.semaphores[(qvk.current_frame_index - 1) % MAX_FRAMES_IN_FLIGHT][0].trace_signaled;
	bool* curr_trace_signaled = &qvk.semaphores[qvk.current_frame_index][0].trace_signaled;

	{
		// Transfer the light buffer from staging into device memory.
		// Previous frame's tracing still uses device memory, so only do the copy after that is finished.

		VkCommandBuffer transfer_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_transfer);

		vkpt_light_buffer_upload_staging(transfer_cmd_buf);
		vkpt_iqm_matrix_buffer_upload_staging(transfer_cmd_buf);

		for (int gpu = 0; gpu < qvk.device_count; gpu++)
		{
			device_indices[gpu] = gpu;
			transfer_semaphores[gpu] = qvk.semaphores[qvk.current_frame_index][gpu].transfer_finished;
			trace_semaphores[gpu] = qvk.semaphores[qvk.current_frame_index][gpu].trace_finished;
			prev_trace_semaphores[gpu] = qvk.semaphores[(qvk.current_frame_index - 1) % MAX_FRAMES_IN_FLIGHT][gpu].trace_finished;
			wait_stages[gpu] = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
		}
		/* Most frames consume the preceding slot's trace semaphore before that
		 * slot is reused. A map/menu transition can skip a logical render while
		 * still advancing its frame slot, leaving this slot's old trace signal
		 * pending. Consume either (or both) explicitly before this frame signals
		 * its trace semaphore again. This is independent of presentation, but FG
		 * makes the skipped-slot cadence easy to trigger. */
		int trace_wait_count = 0;
		if (*prev_trace_signaled) {
			for (int gpu = 0; gpu < qvk.device_count; gpu++) {
				trace_wait_semaphores[trace_wait_count] = prev_trace_semaphores[gpu];
				trace_wait_stages[trace_wait_count] = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
				trace_wait_device_indices[trace_wait_count++] = gpu;
			}
		}
		if (*curr_trace_signaled) {
			for (int gpu = 0; gpu < qvk.device_count; gpu++) {
				trace_wait_semaphores[trace_wait_count] = trace_semaphores[gpu];
				trace_wait_stages[trace_wait_count] = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
				trace_wait_device_indices[trace_wait_count++] = gpu;
			}
		}

		vkpt_submit_command_buffer(
			transfer_cmd_buf, 
			qvk.queue_transfer, 
			all_device_mask, 
			trace_wait_count, trace_wait_semaphores, trace_wait_stages,
			trace_wait_device_indices,
			qvk.device_count, transfer_semaphores, device_indices, 
			VK_NULL_HANDLE);

		*prev_trace_signaled = false;
		*curr_trace_signaled = false;
	}

	{
		VkCommandBuffer trace_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		update_transparency(trace_cmd_buf, *ubo->V, fd->particles, fd->num_particles, fd->entities, fd->num_entities);

		// Copy the UBO contents from the staging buffer.
		// Actual contents are uploaded to the staging UBO below, right before executing the command buffer.
		vkpt_uniform_buffer_copy_from_staging(trace_cmd_buf);

		// put a profiler query without a marker for the frame begin/end - because markers do not 
		// work well across different command lists
		_VK(vkpt_profiler_query(trace_cmd_buf, PROFILER_FRAME_TIME, PROFILER_START));

		BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_UPDATE_ENVIRONMENT);
		if (render_world)
		{
			vkpt_physical_sky_record_cmd_buffer(trace_cmd_buf);
		}
		END_PERF_MARKER(trace_cmd_buf, PROFILER_UPDATE_ENVIRONMENT);

		BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_INSTANCE_GEOMETRY);
		vkpt_instance_geometry(trace_cmd_buf, upload_info.num_instances, update_world_animations);
		END_PERF_MARKER(trace_cmd_buf, PROFILER_INSTANCE_GEOMETRY);

		BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_BVH_UPDATE);
		vkpt_pt_create_all_dynamic(trace_cmd_buf, qvk.current_frame_index, &upload_info);
		vkpt_pt_create_toplevel(trace_cmd_buf, qvk.current_frame_index, &upload_info, upload_info.weapon_left_handed);
		vkpt_pt_update_descripter_set_bindings(qvk.current_frame_index);
		END_PERF_MARKER(trace_cmd_buf, PROFILER_BVH_UPDATE);

		BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_SHADOW_MAP);
		if (god_rays_enabled)
		{
			vkpt_shadow_map_render(trace_cmd_buf, shadowmap_view_proj,
				vkpt_refdef.bsp_mesh_world.geom_opaque.prim_offsets[0] * 3,
				vkpt_refdef.bsp_mesh_world.geom_opaque.prim_counts[0] * 3,
				0,
				upload_info.opaque_prim_count * 3,
				vkpt_refdef.bsp_mesh_world.geom_transparent.prim_offsets[0] * 3,
				vkpt_refdef.bsp_mesh_world.geom_transparent.prim_counts[0] * 3);
		}
		END_PERF_MARKER(trace_cmd_buf, PROFILER_SHADOW_MAP);

		vkpt_pt_trace_primary_rays(trace_cmd_buf);

		// The host-side image of the uniform buffer is only ready after the `vkpt_pt_create_toplevel` call above
		_VK(vkpt_uniform_buffer_upload_to_staging());

		vkpt_submit_command_buffer(
			trace_cmd_buf,
			qvk.queue_graphics,
			all_device_mask,
			qvk.device_count, transfer_semaphores, wait_stages, device_indices,
			0, 0, 0,
			VK_NULL_HANDLE);
	}

	if (vkpt_debugdraw_have())
	{
		VkCommandBuffer lines_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		if (qvkCmdBeginDebugUtilsLabelEXT != NULL)
		{
			const VkDebugUtilsLabelEXT label = {
				.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
				.pLabelName = "debug lines"
			};
			qvkCmdBeginDebugUtilsLabelEXT(lines_cmd_buf, &label);
		}
		vkpt_debugdraw_draw(lines_cmd_buf);
		if (qvkCmdEndDebugUtilsLabelEXT != NULL)
			qvkCmdEndDebugUtilsLabelEXT(lines_cmd_buf);

		vkpt_submit_command_buffer_simple(lines_cmd_buf, qvk.queue_graphics, false);
	}

	{
		VkCommandBuffer trace_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		if (god_rays_enabled)
		{
			BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS);
			vkpt_record_god_rays_trace_command_buffer(trace_cmd_buf, 0);
			END_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS);
		}

		if (ref_mode.reflect_refract > 0)
		{
			BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_REFLECT_REFRACT_1);
			vkpt_pt_trace_reflections(trace_cmd_buf, 0);
			END_PERF_MARKER(trace_cmd_buf, PROFILER_REFLECT_REFRACT_1);
		}

		if (god_rays_enabled)
		{
			if (ref_mode.reflect_refract > 0)
			{
				BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS_REFLECT_REFRACT);
				vkpt_record_god_rays_trace_command_buffer(trace_cmd_buf, 1);
				END_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS_REFLECT_REFRACT);
			}

			BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS_FILTER);
			vkpt_record_god_rays_filter_command_buffer(trace_cmd_buf);
			END_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS_FILTER);
		}

		if (ref_mode.reflect_refract > 1)
		{
			BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_REFLECT_REFRACT_2);
			for (int pass = 0; pass < ref_mode.reflect_refract - 1; pass++)
			{
				vkpt_pt_trace_reflections(trace_cmd_buf, pass + 1);
			}
			END_PERF_MARKER(trace_cmd_buf, PROFILER_REFLECT_REFRACT_2);
		}

		if (ref_mode.enable_denoiser)
		{
			BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_ASVGF_GRADIENT_REPROJECT);
			vkpt_asvgf_gradient_reproject(trace_cmd_buf);
			END_PERF_MARKER(trace_cmd_buf, PROFILER_ASVGF_GRADIENT_REPROJECT);
		}

		vkpt_pt_trace_lighting(trace_cmd_buf, ref_mode.num_bounce_rays);
		
		vkpt_submit_command_buffer(
			trace_cmd_buf,
			qvk.queue_graphics,
			all_device_mask,
			0, 0, 0, 0,
			qvk.device_count, trace_semaphores, device_indices,
			VK_NULL_HANDLE);

		*curr_trace_signaled = true;
	}

	{
		VkCommandBuffer post_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		BEGIN_PERF_MARKER(post_cmd_buf, PROFILER_ASVGF_FULL);
		if (ref_mode.enable_denoiser)
		{
			vkpt_asvgf_filter(post_cmd_buf, cvar_pt_num_bounce_rays->value >= 0.5f);
		}
		else
		{
			vkpt_compositing(post_cmd_buf);
		}
		END_PERF_MARKER(post_cmd_buf, PROFILER_ASVGF_FULL);

		vkpt_interleave(post_cmd_buf);
		vkpt_temporal_mark_inputs_ready();

		if (vkpt_upscaler_is_enabled() && !qvk.frame_menu_mode)
		{
			VkResult upscaler_result = vkpt_upscaler_do(post_cmd_buf);
			temporal_upscaler_ran = upscaler_result == VK_SUCCESS;
			if (upscaler_result == VK_NOT_READY)
			{
				/* Input-contract rejection happens before the provider records
				 * commands, so Q2RTX TAA is a safe same-frame fallback. */
				vkpt_taa(post_cmd_buf);
			}
			else if (upscaler_result != VK_SUCCESS)
			{
				/* A provider failure may leave a partially recorded command
				 * stream.  Never submit it or feed stale TAA_OUTPUT to post. */
				Com_Error(ERR_FATAL,
					"Temporal upscaler dispatch failed (%s)",
					qvk_result_to_string(upscaler_result));
			}
		}
		else
		{
			vkpt_taa(post_cmd_buf);
		}

		BEGIN_PERF_MARKER(post_cmd_buf, PROFILER_BLOOM);
		if (cvar_bloom_enable->integer != 0 || qvk.frame_menu_mode)
		{
			vkpt_bloom_record_cmd_buffer(post_cmd_buf);
		}
		END_PERF_MARKER(post_cmd_buf, PROFILER_BLOOM);

#ifdef VKPT_IMAGE_DUMPS
		if (cvar_dump_image->integer)
		{
			copy_to_dump_texture(post_cmd_buf, VKPT_IMG_TAA_OUTPUT);
		}
#endif

		BEGIN_PERF_MARKER(post_cmd_buf, PROFILER_TONE_MAPPING);
		if (cvar_tm_enable->integer != 0)
		{
			vkpt_tone_mapping_record_cmd_buffer(post_cmd_buf, frame_time <= 0.f ? frame_wallclock_time : frame_time);
		}
		END_PERF_MARKER(post_cmd_buf, PROFILER_TONE_MAPPING);

		vkpt_dlss_nr_record_cmd_buffer(post_cmd_buf);

		if (qvk.framegen_present_active) {
			bool generated_frame_safe = false;
			BEGIN_PERF_MARKER(post_cmd_buf, PROFILER_FRAME_GENERATION);
			VkResult framegen_result = vkpt_upscaler_frame_generation_record(post_cmd_buf,
				&generated_frame_safe);
			END_PERF_MARKER(post_cmd_buf, PROFILER_FRAME_GENERATION);
			if (framegen_result == VK_SUCCESS) {
				/* A reset dispatch seeds optical-flow/interpolation history from
				 * the current real frame.  It has no valid preceding frame from
				 * which to synthesize an intermediate image, so presenting its
				 * output can expose undefined/stale vectors as a bright flicker.
				 * The paired presenter deliberately falls back to the real image
				 * for this one generated slot; the provider is then ready to
				 * interpolate the following history-valid frame. */
				qvk.framegen_generated_frame_ready =
#ifdef VKPT_UNIVERSAL_SCALERS
					usvkFrameGenShouldPresentGenerated(true,
						!generated_frame_safe);
#else
					false;
#endif
			} else {
				/* The real HUDless scene is already complete. Present it on both
				 * acquired images rather than using a failed/partial generated output. */
				qvk.framegen_generated_frame_ready = false;
				vkpt_upscaler_frame_generation_publish_status(false,
					"fallback: analytical interpolation rejected this frame");
				Com_WPrintf("FSR3 FG: interpolation skipped (%s); presenting real frame.\n",
					qvk_result_to_string(framegen_result));
			}
		}

		{
			VkBufferCopy copyRegion = { 0, 0, sizeof(ReadbackBuffer) };
			vkCmdCopyBuffer(post_cmd_buf, qvk.buf_readback.buffer, qvk.buf_readback_staging[qvk.current_frame_index].buffer, 1, &copyRegion);
		}

		_VK(vkpt_profiler_query(post_cmd_buf, PROFILER_FRAME_TIME, PROFILER_STOP));

		vkpt_submit_command_buffer_simple(post_cmd_buf, qvk.queue_graphics, true);
	}

	/* The next temporal frame may reuse history only if its producer actually
	 * ran.  A menu/bypass/fallback frame deliberately breaks provider history;
	 * the provider sees that through frame->history_valid and performs a reset. */
	temporal_frame_valid = ref_mode.enable_denoiser || temporal_upscaler_ran;
	
	frame_ready = true;
	drs_last_frame_world = true;

	if (vkpt_refdef.fd && vkpt_refdef.fd->lightstyles) {
		memcpy(vkpt_refdef.prev_lightstyles, vkpt_refdef.fd->lightstyles, sizeof(vkpt_refdef.prev_lightstyles));
	}

	R_ExpireDebugLines();
}

static void temporal_cvar_changed(cvar_t *self)
{
	temporal_frame_valid = false;
	vkpt_temporal_request_reset(VKPT_TEMPORAL_RESET_SETTINGS_CHANGED);
	vkpt_upscaler_request_reset();
}

static void projection_cvar_changed(cvar_t *self)
{
	accumulation_cvar_changed(self);
	temporal_cvar_changed(self);
}

static void
recreate_swapchain(void)
{
	vkpt_temporal_request_reset(
		VKPT_TEMPORAL_RESET_SWAPCHAIN_CHANGED |
		VKPT_TEMPORAL_RESET_DISPLAY_SIZE_CHANGED);
	vkDeviceWaitIdle(qvk.device);
	vkpt_destroy_all(VKPT_INIT_SWAPCHAIN_RECREATE);
	destroy_swapchain();
	SDL_Vulkan_GetDrawableSize(qvk.window, &qvk.draw_width, &qvk.draw_height);
	r_config.width = qvk.draw_width;
	r_config.height = qvk.draw_height;
	create_swapchain();
	vkpt_initialize_all(VKPT_INIT_SWAPCHAIN_RECREATE);

	qvk.wait_for_idle_frames = MAX_FRAMES_IN_FLIGHT * 2;
}

static int compare_doubles(const void* pa, const void* pb)
{
	double a = *(double*)pa;
	double b = *(double*)pb;

	if (a < b) return -1; 
	if (a > b) return 1;
	return 0;
}

// DRS (Dynamic Resolution Scaling) functions

static void drs_init(void)
{
	cvar_drs_enable = Cvar_Get("drs_enable", "0", CVAR_ARCHIVE);
	// Target FPS value
	cvar_drs_target = Cvar_Get("drs_target", "60", CVAR_ARCHIVE);
	cvar_drs_target->changed = drs_target_changed;
	// Minimum resolution scale in percents
	cvar_drs_minscale = Cvar_Get("drs_minscale", "50", 0);
	cvar_drs_minscale->changed = drs_minscale_changed;
	// Maximum resolution scale in percents
	cvar_drs_maxscale = Cvar_Get("drs_maxscale", "100", 0);
	cvar_drs_maxscale->changed = drs_maxscale_changed;
	// Resolution regulator parameters, see the `dynamic_resolution_scaling()` function
	cvar_drs_gain = Cvar_Get("drs_gain", "20", 0);
	cvar_drs_adjust_up = Cvar_Get("drs_adjust_up", "0.92", 0);
	cvar_drs_adjust_down = Cvar_Get("drs_adjust_down", "0.98", 0);

	// Value of drs_current_scale from last run. To start with a close-to-desired scale
	cvar_drs_last_scale = Cvar_Get("drs_last_scale", "0", CVAR_ARCHIVE);
}

static void drs_process(void)
{
#define SCALING_FRAMES 5
	static int num_valid_frames = 0;
	static double valid_frame_times[SCALING_FRAMES];

	if (cvar_drs_enable->integer == 0)
	{
		num_valid_frames = 0;

		if (is_accumulation_rendering_active())
			drs_effective_scale = max(100, scr_viewsize->integer);
		else
			drs_effective_scale = 0;

		return;
	}

	if (is_accumulation_rendering_active())
	{
		num_valid_frames = 0;
		drs_effective_scale = max(cvar_drs_minscale->integer, cvar_drs_maxscale->integer);
		return;
	}

	int last_scale = drs_current_scale;
	if(!last_scale)
		last_scale = cvar_drs_last_scale->integer;
	if(!last_scale)
		last_scale = scr_viewsize->integer;

	if (!drs_last_frame_world)
	{
		/* Last frame world was not rendered:
		* Frame times wouldn't be representative, so don't adjust DRS.
		* If DRS wasn't adjusted previously return a constrained default value */
		drs_effective_scale = max(cvar_drs_minscale->integer, min(cvar_drs_maxscale->integer, last_scale));
		return;
	}

	drs_effective_scale = last_scale;

	double ms = vkpt_get_profiler_result(PROFILER_FRAME_TIME);

	// 0ms frame may happen if we just played a cinematic
	if (ms <= 0 || ms > 1000)
		return;

	valid_frame_times[num_valid_frames] = ms;
	num_valid_frames++;

	if (num_valid_frames < SCALING_FRAMES)
		return;

	num_valid_frames = 0;

	qsort(valid_frame_times, SCALING_FRAMES, sizeof(double), compare_doubles);

	double representative_time = 0;
	for(int i = 1; i < SCALING_FRAMES - 1; i++)
		representative_time += valid_frame_times[i];
	representative_time /= (SCALING_FRAMES - 2);

	double target_time = 1000.0 / cvar_drs_target->value;
	double f = cvar_drs_gain->value * (1.0 - representative_time / target_time) - 1.0;

	int scale = drs_effective_scale;
	if (cvar_flt_upscaler && vkpt_upscaler_uses_unified_drs())
	{
		float current_scale_f = (float)drs_effective_scale;
#ifdef VKPT_UNIVERSAL_SCALERS
		float new_scale_f = usvkCalculateDrsScale(
			(float)representative_time,
			(float)target_time,
			current_scale_f,
			(float)cvar_drs_minscale->integer,
			(float)cvar_drs_maxscale->integer);
#else
		float new_scale_f = current_scale_f;
#endif
		scale = (int)roundf(new_scale_f);
	}
	else if (representative_time < target_time * cvar_drs_adjust_up->value)
	{
		f += 0.5;
		f = Q_clipf(f, 1, 10);
		scale += (int)f;
	}
	else if (representative_time > target_time * cvar_drs_adjust_down->value)
	{
		f -= 0.5;
		f = Q_clipf(f, -1, -10);
		scale += f;
	}

	drs_current_scale = max(cvar_drs_minscale->integer, min(cvar_drs_maxscale->integer, scale));
	drs_effective_scale = drs_current_scale;
}

void vkpt_drs_get_diagnostics(VkptDrsDiagnostics *diagnostics)
{
	if (!diagnostics)
		return;
	memset(diagnostics, 0, sizeof(*diagnostics));
	diagnostics->enabled = cvar_drs_enable && cvar_drs_enable->integer != 0;
	diagnostics->current_scale = drs_current_scale;
	diagnostics->effective_scale = drs_effective_scale;
	diagnostics->target_fps = cvar_drs_target ? cvar_drs_target->integer : 0;
	diagnostics->min_scale = cvar_drs_minscale ? cvar_drs_minscale->integer : 0;
	diagnostics->max_scale = cvar_drs_maxscale ? cvar_drs_maxscale->integer : 0;
}

/* Adapter for the reusable presenter policy. It keeps Q2RTX's device-group
 * acquire path private while making the two-image result contract reusable by
 * any Vulkan WSI host. */
static VkResult
acquire_framegen_swapchain_image(void *user_data, VkSemaphore image_available,
	uint32_t *image_index)
{
	(void)user_data;
#ifdef VKPT_DEVICE_GROUPS
	VkAcquireNextImageInfoKHR acquire_info = {
		.sType = VK_STRUCTURE_TYPE_ACQUIRE_NEXT_IMAGE_INFO_KHR,
		.swapchain = qvk.swap_chain,
		.timeout = ~((uint64_t)0),
		.semaphore = image_available,
		.fence = VK_NULL_HANDLE,
		.deviceMask = (1 << qvk.device_count) - 1,
	};
	return vkAcquireNextImage2KHR(qvk.device, &acquire_info, image_index);
#else
	return vkAcquireNextImageKHR(qvk.device, qvk.swap_chain, ~((uint64_t)0),
		image_available, VK_NULL_HANDLE, image_index);
#endif
}

void
R_BeginFrame_RTX(void)
{
	LOG_FUNC();
	/* Presentation images are acquired before R_RenderFrame_RTX determines
	 * whether a paused menu has a renderable world behind it.  Conservatively
	 * treat any paused UI as a menu frame here: interpolating a static/menu
	 * scene is both useless and can reserve a second swapchain image with stale
	 * temporal history.  R_RenderFrame_RTX refines the flag with render_world
	 * for its post-processing decisions. */
	qvk.frame_menu_mode = cl_paused->integer == 1 && uis.menuDepth > 0;
	/* SDL's Wayland backend reports focus transitions through CL_Activate(),
	 * but an inactive window can retain an old WSI image while the compositor
	 * throttles it.  Never interpolate across that presentation gap.  A reset
	 * is requested on both edges so the first restored frame is a real scene
	 * and FI/OF only resumes after fresh temporal history exists. */
	const bool framegen_window_active = cls.active == ACT_ACTIVATED;
	static bool framegen_previous_window_active = true;
#ifdef VKPT_UNIVERSAL_SCALERS
	if (usvkTemporalPresentationAvailabilityChanged(
		framegen_previous_window_active, framegen_window_active)) {
		framegen_previous_window_active = framegen_window_active;
		vkpt_temporal_request_reset(VKPT_TEMPORAL_RESET_FOCUS_CHANGED);
		vkpt_upscaler_request_reset();
	}
#endif

	qvk.current_frame_index = qvk.frame_counter % MAX_FRAMES_IN_FLIGHT;

	VkResult res_fence = vkWaitForFences(qvk.device, 1, qvk.fences_frame_sync + qvk.current_frame_index, VK_TRUE, ~((uint64_t) 0));
	
	if (res_fence == VK_ERROR_DEVICE_LOST)
	{
		// TODO implement a good error box or vid_restart or something
		Com_EPrintf("Device lost!\n");
		exit(1);
	}
	/* The per-slot fence covers the generated and real present submissions.
	 * Release only the SDK 3.1.6 bridge views associated with this completed
	 * slot; newer frame IDs may still be queued on the graphics queue. */
	vkpt_upscaler_retire(qvk.current_frame_index);

	bool mode_changed = (qvk.draw_width != r_config.width) || (qvk.draw_height != r_config.height);
	if (!qvk.swap_chain || mode_changed)
	{
		VkSurfaceCapabilitiesKHR surf_capabilities;
		vkGetPhysicalDeviceSurfaceCapabilitiesKHR(qvk.physical_device, qvk.surface, &surf_capabilities);

		// see if we're un-minimized again
		if (surf_capabilities.currentExtent.width != 0 && surf_capabilities.currentExtent.height != 0)
		{
			recreate_swapchain();
		}
	}

	drs_process();
	if (vkpt_upscaler_is_requested() && vkpt_upscaler_requested_render_scale() == 0) {
		/* Keep the profiler/controller state and feedback scale consistent with
		 * the FSR4 DRS input extent clamp in get_render_extent(). */
		drs_current_scale = min(drs_current_scale, 100);
		if (drs_effective_scale != 0)
			drs_effective_scale = min(drs_effective_scale, 100);
	}
	if (vkpt_refdef.fd)
	{
		int provider_scale = vkpt_upscaler_requested_render_scale();
		int effective_scale = (drs_effective_scale != 0)
			? drs_effective_scale : scr_viewsize->integer;
		if (vkpt_upscaler_is_requested() && provider_scale == 0)
			effective_scale = min(effective_scale, 100);
		vkpt_refdef.fd->feedback.resolution_scale = provider_scale > 0
			? provider_scale : effective_scale;
	}

	qvk.extent_render = get_render_extent();
	qvk.gpu_slice_width = (qvk.extent_render.width + qvk.device_count - 1) / qvk.device_count;
	
	VkExtent2D extent_screen_images = get_screen_image_extent();

	const bool temporal_debug_requested = cvar_flt_temporal_debug_view &&
		cvar_flt_temporal_debug_view->integer != VKPT_TEMPORAL_DEBUG_OFF;
	const bool framegen_present_requested = cvar_flt_frame_generation &&
		cvar_flt_frame_generation->integer != 0 && !temporal_debug_requested;
	const bool framegen_pacing_changed = qvk.surf_framegen_fifo !=
		framegen_present_requested;
	if(!extents_equal(extent_screen_images, qvk.extent_screen_images) || (!!cvar_hdr->integer != qvk.surf_is_hdr) || (!!cvar_vsync->integer != qvk.surf_vsync) || framegen_pacing_changed)
	{
		qvk.extent_screen_images = extent_screen_images;
		recreate_swapchain();
	}

	retry:;

	if (!qvk.swap_chain) // we're minimized, don't render
		return;
	/* cvars are initialized after the first startup swapchain on some paths.
	 * Rebuild once when FG is requested so the second acquire has two spare images.
	 * If the surface cannot supply minImageCount+2 images, the attempt flag prevents a
	 * recreate loop and FG remains safely disabled. */
	static bool framegen_swapchain_upgrade_attempted;
	if (!framegen_present_requested)
		framegen_swapchain_upgrade_attempted = false;
	else if (qvk.num_swap_chain_images < qvk.framegen_required_swap_chain_images &&
		!framegen_swapchain_upgrade_attempted) {
		framegen_swapchain_upgrade_attempted = true;
		recreate_swapchain();
		goto retry;
	}
	/* Frame interpolation presents generated then real images. Keep the normal
	 * one-image acquisition path as the fallback whenever its compute/presenter
	 * prerequisites are not met. Three images avoid blocking a two-acquire frame
	 * behind the presentation engine on minimum-double-buffer swapchains. */
	const bool framegen_present_was_active = qvk.framegen_present_active;
	qvk.framegen_present_active = framegen_present_requested && framegen_window_active && !qvk.frame_menu_mode &&
		qvk.num_swap_chain_images >= qvk.framegen_required_swap_chain_images &&
		vkpt_upscaler_frame_generation_prepare_present();
	/* A frame-slot fence proves the render submissions completed, but a WSI
	 * present wait can still own the previous mode's binary semaphore. On the
	 * one ordinary↔generated transition (menu, rate gate, or user toggle), wait
	 * for the queue to consume it before reusing presentation semaphores. A
	 * reset still records a paired real-scene present to seed FI/OF history, so
	 * it likewise needs one drain before acquiring that pair. */
#ifdef VKPT_UNIVERSAL_SCALERS
	if (usvkFrameGenTransitionNeedsQuiescence(
		framegen_present_was_active, qvk.framegen_present_active) ||
		(qvk.framegen_present_active &&
		 vkpt_upscaler_frame_generation_reset_pending())) {
		_VK(vkQueueWaitIdle(qvk.queue_graphics));
	}
#endif
	if (!cvar_flt_frame_generation || cvar_flt_frame_generation->integer == 0)
		vkpt_upscaler_frame_generation_publish_status(false, "off");
	else if (temporal_debug_requested)
		vkpt_upscaler_frame_generation_publish_status(false,
			"suspended: temporal input debug view active");
	else if (qvk.frame_menu_mode)
		vkpt_upscaler_frame_generation_publish_status(false,
			"paused/menu frame: analytical frame generation suspended");
	else if (!framegen_window_active)
		vkpt_upscaler_frame_generation_publish_status(false,
			"suspended: window inactive");
	else if (qvk.num_swap_chain_images < qvk.framegen_required_swap_chain_images)
		vkpt_upscaler_frame_generation_publish_status(false,
			"fallback: surface did not provide minImageCount+2 swapchain images");
	else if (!qvk.framegen_present_active && !vkpt_upscaler_frame_generation_is_ready())
		vkpt_upscaler_frame_generation_publish_status(false,
			"fallback: upscaler/frame-generation temporal contract unavailable");
	qvk.framegen_generated_frame_ready = false;
#ifdef VKPT_UNIVERSAL_SCALERS
	qvk.framegen_acquired_pair = (UsVkFrameGenAcquiredPair) { 0 };
	if (qvk.framegen_present_active) {
		/* The shared callback helper preserves the first acquired image for a
		 * one-image fallback if WSI cannot immediately reserve the real target. */
		UsVkFrameGenAcquiredPair pair;
		VkResult res_swapchain = usvkFrameGenAcquirePair(
			acquire_framegen_swapchain_image, NULL,
			qvk.semaphores[qvk.current_frame_index][0].image_available,
			qvk.framegen_image_available[qvk.current_frame_index],
			qvk.num_swap_chain_images, &pair);
		if (res_swapchain == VK_ERROR_OUT_OF_DATE_KHR || res_swapchain == VK_SUBOPTIMAL_KHR) {
			recreate_swapchain();
			goto retry;
		}
		if (res_swapchain != VK_SUCCESS || !pair.paired) {
			if (res_swapchain != VK_NOT_READY)
				Com_WPrintf("FSR3 FG: second swapchain acquisition failed; using real-frame fallback.\n");
			/* A callback returning the same index twice is a broken WSI contract,
			 * not a recoverable missing-second-image case: both images are already
			 * acquired, so presenting only the first would strand the second. */
			if (pair.realImageAcquired) {
				Com_EPrintf("FSR3 FG: swapchain returned an invalid acquired image pair.\n");
				recreate_swapchain();
				goto retry;
			}
			if (!pair.generatedImageAcquired) {
				Com_EPrintf("Error %d in vkAcquireNextImageKHR\n", res_swapchain);
				return;
			}
			qvk.current_swap_chain_image_index = pair.generatedImageIndex;
			qvk.framegen_present_active = false;
			vkpt_upscaler_frame_generation_publish_status(false,
				"fallback: no second swapchain image available");
		} else {
			qvk.framegen_acquired_pair = pair;
			qvk.current_swap_chain_image_index = pair.realImageIndex;
		}
	} else
#else
	qvk.framegen_present_active = false;
#endif
	{
		VkResult res_swapchain = acquire_framegen_swapchain_image(NULL,
			qvk.semaphores[qvk.current_frame_index][0].image_available,
			&qvk.current_swap_chain_image_index);
		if (res_swapchain == VK_ERROR_OUT_OF_DATE_KHR || res_swapchain == VK_SUBOPTIMAL_KHR) {
			recreate_swapchain();
			goto retry;
		}
		if (res_swapchain != VK_SUCCESS) {
			Com_EPrintf("Error %d in vkAcquireNextImageKHR\n", res_swapchain);
			return;
		}
	}

	if (qvk.wait_for_idle_frames) {
		vkDeviceWaitIdle(qvk.device);
		qvk.wait_for_idle_frames--;
	}

	vkResetFences(qvk.device, 1, qvk.fences_frame_sync + qvk.current_frame_index);

	vkpt_reset_command_buffers(&qvk.cmd_buffers_graphics);
	vkpt_reset_command_buffers(&qvk.cmd_buffers_transfer);

	// Process the profiler queries - always enabled to support DRS
	{
		VkCommandBuffer reset_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		_VK(vkpt_profiler_next_frame(reset_cmd_buf));

		vkpt_submit_command_buffer_simple(reset_cmd_buf, qvk.queue_graphics, true);
	}

	vkpt_textures_destroy_unused();
	vkpt_textures_end_registration();
	vkpt_textures_update_descriptor_set();

	vkpt_vertex_buffer_upload_models();
	vkpt_draw_clear_stretch_pics();

	SCR_SetHudAlpha(1.f);
}

static void
ensure_acquired_swapchain_image_initialized(VkCommandBuffer cmd_buf, uint32_t image_index)
{
	if (qvk.swap_chain_image_initialized[image_index])
		return;
	/* A newly created image is transitioned only after acquisition. */
	IMAGE_BARRIER_STAGES(cmd_buf,
		VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		.image = qvk.swap_chain_images[image_index],
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0, .levelCount = 1,
			.baseArrayLayer = 0, .layerCount = 1
		},
		.srcAccessMask = 0, .dstAccessMask = 0,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
	);
	qvk.swap_chain_image_initialized[image_index] = true;
}

static VkResult
present_swapchain_image(uint32_t image_index, VkSemaphore render_finished)
{
	VkPresentInfoKHR present_info = {
		.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
		.waitSemaphoreCount = 1,
		.pWaitSemaphores = &render_finished,
		.swapchainCount = 1,
		.pSwapchains = &qvk.swap_chain,
		.pImageIndices = &image_index,
	};
#ifdef VKPT_DEVICE_GROUPS
	uint32_t present_device_mask = 1;
	VkDeviceGroupPresentInfoKHR group_present_info = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_INFO_KHR,
		.swapchainCount = 1,
		.pDeviceMasks = &present_device_mask,
		.mode = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR,
	};
	if (qvk.device_count > 1)
		present_info.pNext = &group_present_info;
#endif
	return vkQueuePresentKHR(qvk.queue_graphics, &present_info);
}

/* Console screenshots run after R_EndFrame_RTX has presented the renderer's
 * current swapchain image.  Do not transition that stale image: WSI owns it
 * until it is acquired again.  Instead acquire a local image for the copy and
 * release it with a local presentation semaphore. */
static VkResult
acquire_screenshot_swapchain_image(VkSemaphore image_available,
	uint32_t *image_index)
{
#ifdef VKPT_DEVICE_GROUPS
	VkAcquireNextImageInfoKHR acquire_info = {
		.sType = VK_STRUCTURE_TYPE_ACQUIRE_NEXT_IMAGE_INFO_KHR,
		.swapchain = qvk.swap_chain,
		.timeout = ~((uint64_t)0),
		.semaphore = image_available,
		.fence = VK_NULL_HANDLE,
		.deviceMask = (1 << qvk.device_count) - 1,
	};
	return vkAcquireNextImage2KHR(qvk.device, &acquire_info, image_index);
#else
	return vkAcquireNextImageKHR(qvk.device, qvk.swap_chain, ~((uint64_t)0),
		image_available, VK_NULL_HANDLE, image_index);
#endif
}

static VkResult
submit_screenshot_swapchain_copy(VkCommandBuffer cmd_buf,
	VkSemaphore image_available, VkSemaphore copy_finished, uint32_t image_index)
{
	/* The optional first-use initialization barrier occurs before the transfer
	 * copy, so the acquire must make the image available from the start of the
	 * command buffer rather than only at the transfer stage. */
	VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
	uint32_t device_index = 0;
	vkpt_submit_command_buffer(cmd_buf, qvk.queue_graphics, 1,
		1, &image_available, &wait_stage, &device_index,
		1, &copy_finished, &device_index, VK_NULL_HANDLE);
	return present_swapchain_image(image_index, copy_finished);
}

void
R_EndFrame_RTX(void)
{
	LOG_FUNC();
	bool framegen_generated_presented = false;
	bool framegen_alpha_ui_composited = false;
	bool temporal_debug_active = false;
#ifdef VKPT_UNIVERSAL_SCALERS
	UsVkFrameGenPresentPlan framegen_present_plan = { 0 };
#endif
	unsigned int temporal_debug_image = VKPT_IMG_CLEAR;
	VkImageView temporal_debug_image_view = VK_NULL_HANDLE;
	VkExtent2D temporal_debug_extent = { 0, 0 };
	VkptTemporalDebugView temporal_debug_view = VKPT_TEMPORAL_DEBUG_OFF;

	if (!qvk.swap_chain)
	{
		vkpt_draw_clear_stretch_pics();
		return;
	}

	if(cvar_profiler->integer)
		draw_profiler(cvar_flt_enable->integer != 0);
	if(cvar_tm_debug->integer)
		vkpt_tone_mapping_draw_debug();
	if (frame_ready && cvar_flt_temporal_debug_view &&
		cvar_flt_temporal_debug_view->integer != VKPT_TEMPORAL_DEBUG_OFF) {
		temporal_debug_active = vkpt_temporal_debug_select(
			&temporal_debug_image, &temporal_debug_extent,
			&temporal_debug_view, NULL, 0);
		if (temporal_debug_active)
			temporal_debug_image_view = qvk.images_views[temporal_debug_image];
		else
			temporal_debug_active = vkpt_upscaler_debug_select(
				&temporal_debug_image_view, &temporal_debug_extent,
				&temporal_debug_view, NULL, 0);
	}

#ifdef VKPT_UNIVERSAL_SCALERS
	if (qvk.framegen_present_active) {
		uint32_t fg_multiplier = (cvar_flt_frame_generation_multiplier && cvar_flt_frame_generation_multiplier->integer >= 2)
			? (uint32_t)Q_clip(cvar_flt_frame_generation_multiplier->integer, 2, USVK_FRAMEGEN_MAX_SLOTS)
			: 2u;
		/* The portable plan deliberately retains the acquired WSI semaphore with
		 * each slot. It also substitutes the real scene on an FI reset/rejection
		 * without ever abandoning the acquired generated image. */
		if (fg_multiplier > 2) {
			uint32_t acquired_indices[2] = {
				qvk.framegen_acquired_pair.generatedImageIndex,
				qvk.framegen_acquired_pair.realImageIndex
			};
			VkSemaphore acquired_semaphores[2] = {
				qvk.framegen_acquired_pair.generatedAvailableSemaphore,
				qvk.framegen_acquired_pair.realAvailableSemaphore
			};
			UsVkFrameGenMultiPresentPlan multi_present_plan;
			if (!usvkFrameGenBuildMultiPresentPlan(
				fg_multiplier, acquired_indices, acquired_semaphores, 2,
				qvk.framegen_generated_frame_ready, !qvk.framegen_generated_frame_ready,
				&multi_present_plan)) {
				Com_EPrintf("FSR3 FG: invalid acquired-image multi presentation plan.\n");
				recreate_swapchain();
				return;
			}
			framegen_present_plan.slotCount = 2;
			framegen_present_plan.slots[0] = multi_present_plan.slots[0];
			framegen_present_plan.slots[1] = multi_present_plan.slots[multi_present_plan.slotCount - 1];
		} else {
			if (!usvkFrameGenBuildPresentPlan(&qvk.framegen_acquired_pair,
				qvk.framegen_generated_frame_ready, !qvk.framegen_generated_frame_ready,
				&framegen_present_plan) || framegen_present_plan.slotCount != 2u) {
				Com_EPrintf("FSR3 FG: invalid acquired-image presentation plan.\n");
				recreate_swapchain();
				return;
			}
		}
		const uint32_t generated_index = framegen_present_plan.slots[0].imageIndex;
		const uint32_t real_index = framegen_present_plan.slots[1].imageIndex;
		const bool alpha_ui_ready = vkpt_draw_prepare_alpha_ui_texture() == VK_SUCCESS;
		if (!alpha_ui_ready) {
			Com_WPrintf("FSR3 FG: alpha UI target unavailable; using direct UI replay.\n");
		}
		VkCommandBuffer generated_cmd = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);
		/* render-finished semaphores are owned by swapchain image *and* GPU.
		 * The generated present is submitted only on GPU 0, but indexing by just
		 * the image aliases another GPU's semaphore on a device-group build and
		 * permits an illegal re-signal while its presentation is still pending. */
		VkSemaphore generated_signal = qvk.swap_chain_render_finished[
			usvkFrameGenRenderFinishedSemaphoreIndex(
				generated_index, 0, qvk.device_count)];
		VkSemaphore generated_wait = qvk.semaphores[qvk.current_frame_index][0].image_available;
		VkPipelineStageFlags generated_wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
		uint32_t device_index = 0;

		qvk.current_swap_chain_image_index = generated_index;
		ensure_acquired_swapchain_image_initialized(generated_cmd, generated_index);
		/* Render UI once into an alpha texture. Both presentation images sample
		 * it below, which makes the temporal contract usable by non-replayable UI
		 * and capture clients as well as Q2RTX's current stretch-pic queue. */
		if (alpha_ui_ready &&
			vkpt_draw_submit_stretch_pics_to_alpha_texture(generated_cmd) == VK_SUCCESS) {
			VkptTemporalImage alpha_ui_texture;
			if (vkpt_draw_get_alpha_ui_texture(&alpha_ui_texture)) {
				vkpt_temporal_set_separate_ui_texture(&alpha_ui_texture);
				framegen_alpha_ui_composited = true;
			}
		}
		if (frame_ready) {
			vkpt_final_blit_with_descriptor_slot(generated_cmd,
				framegen_present_plan.slots[0].useInterpolatedScene
					? VKPT_IMG_FSR_FRAMEGEN_OUTPUT : VKPT_IMG_TAA_OUTPUT,
				qvk.extent_taa_output, false,
				vkpt_refdef.fd && (vkpt_refdef.fd->rdflags & RDF_UNDERWATER) &&
				cvar_pt_waterwarp->integer, 1, framegen_alpha_ui_composited);
		}
		if (framegen_alpha_ui_composited) {
			/* The uploaded frame-slot buffer remains in use until the real submission
			 * completes. Clearing only the CPU queue prevents a second direct replay. */
			vkpt_draw_clear_stretch_pics();
		} else {
			/* Graceful fallback: preserve the proven direct replay path if alpha UI
			 * preparation or recording failed. */
			vkpt_draw_submit_stretch_pics_ex(generated_cmd, true);
		}
		vkpt_submit_command_buffer(generated_cmd, qvk.queue_graphics, 1,
			1, &generated_wait, &generated_wait_stage, &device_index,
			1, &generated_signal, &device_index, VK_NULL_HANDLE);
		VkResult generated_present = present_swapchain_image(generated_index, generated_signal);
		framegen_generated_presented = generated_present == VK_SUCCESS ||
			generated_present == VK_SUBOPTIMAL_KHR;
		if (generated_present == VK_ERROR_OUT_OF_DATE_KHR || generated_present == VK_SUBOPTIMAL_KHR)
			qvk.wait_for_idle_frames = MAX_FRAMES_IN_FLIGHT * 2;
		/* The generated submission is ordered before the real submission on the
		 * same graphics/present queue.  They use separate final-blit descriptors
		 * and the replayed UI is uploaded only once, so the ordinary real-frame
		 * fence (waited at the next R_BeginFrame_RTX) covers every resource used by
		 * both commands.  Do not serialize the two presents with a CPU fence here:
		 * that defeats analytical frame generation's intended cadence. */
		qvk.current_swap_chain_image_index = real_index;
	}
#endif

	VkCommandBuffer cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);
	ensure_acquired_swapchain_image_initialized(cmd_buf, qvk.current_swap_chain_image_index);

	if (frame_ready)
	{
		bool waterwarp = (vkpt_refdef.fd->rdflags & RDF_UNDERWATER) && cvar_pt_waterwarp->integer;
		if (temporal_debug_active)
		{
			vkpt_temporal_debug_blit_view(cmd_buf, temporal_debug_image_view,
				temporal_debug_extent, temporal_debug_view);
		}
		else if (vkpt_upscaler_is_enabled() && !qvk.frame_menu_mode)
		{
			vkpt_final_blit_with_descriptor_slot(cmd_buf, VKPT_IMG_TAA_OUTPUT,
				qvk.extent_unscaled, false, waterwarp, 0,
				framegen_alpha_ui_composited);
		}
		else if (qvk.effective_aa_mode == AA_MODE_UPSCALE)
		{
			vkpt_final_blit_with_descriptor_slot(cmd_buf, VKPT_IMG_TAA_OUTPUT,
				qvk.extent_taa_output, false, waterwarp, 0,
				framegen_alpha_ui_composited);
		}
		else
		{
			VkExtent2D extent_unscaled_half;
			extent_unscaled_half.width = qvk.extent_unscaled.width / 2;
			extent_unscaled_half.height = qvk.extent_unscaled.height / 2;

			if (extents_equal(qvk.extent_render, qvk.extent_unscaled) ||
				(extents_equal(qvk.extent_render, extent_unscaled_half) && drs_effective_scale == 0)) // don't do nearest filter 2x upscale with DRS enabled
				vkpt_final_blit_with_descriptor_slot(cmd_buf, VKPT_IMG_TAA_OUTPUT,
					qvk.extent_taa_output, false, waterwarp, 0,
					framegen_alpha_ui_composited);
			else
				vkpt_final_blit_with_descriptor_slot(cmd_buf, VKPT_IMG_TAA_OUTPUT,
					qvk.extent_taa_output, true, waterwarp, 0,
					framegen_alpha_ui_composited);
		}

		frame_ready = false;
		vkpt_temporal_mark_scene_presented();
	}

	vkpt_temporal_begin_ui_composition();
	vkpt_draw_submit_stretch_pics(cmd_buf);
	vkpt_temporal_end_ui_composition();

	vkpt_video_recorder_record_frame(cmd_buf, qvk.swap_chain_images[qvk.current_swap_chain_image_index], qvk.extent_unscaled);

	VkSemaphore wait_semaphores[] = {
#ifdef VKPT_UNIVERSAL_SCALERS
		qvk.framegen_present_active
			? framegen_present_plan.slots[1].imageAvailableSemaphore
			:
#endif
			  qvk.semaphores[qvk.current_frame_index][0].image_available
	};
	VkPipelineStageFlags wait_stages[] = { VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT };
	uint32_t wait_device_indices[] = { 0 };

	VkSemaphore signal_semaphores[VKPT_MAX_GPUS];
	uint32_t signal_device_indices[VKPT_MAX_GPUS];
	for (int gpu = 0; gpu < qvk.device_count; gpu++)
	{
#ifdef VKPT_UNIVERSAL_SCALERS
		signal_semaphores[gpu] = qvk.swap_chain_render_finished[
			usvkFrameGenRenderFinishedSemaphoreIndex(
				qvk.current_swap_chain_image_index, gpu, qvk.device_count)];
#else
		signal_semaphores[gpu] = qvk.swap_chain_render_finished[
			(size_t)qvk.current_swap_chain_image_index * (size_t)qvk.device_count + (size_t)gpu];
#endif
		signal_device_indices[gpu] = gpu;
	}
	vkpt_submit_command_buffer(
		cmd_buf,
		qvk.queue_graphics,
		(1 << qvk.device_count) - 1,
		LENGTH(wait_semaphores), wait_semaphores, wait_stages, wait_device_indices,
		qvk.device_count, signal_semaphores, signal_device_indices,
		qvk.fences_frame_sync[qvk.current_frame_index]);


#ifdef VKPT_IMAGE_DUMPS
	if (cvar_dump_image->integer) {
		_VK(vkQueueWaitIdle(qvk.queue_graphics));

		VkImageSubresource subresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.arrayLayer = 0,
			.mipLevel = 0
		};

		VkSubresourceLayout subresource_layout;
		vkGetImageSubresourceLayout(qvk.device, qvk.dump_image, &subresource, &subresource_layout);

		void *data;
		_VK(vkMapMemory(qvk.device, qvk.dump_image_memory, 0, qvk.dump_image_memory_size, 0, &data));
		save_to_pfm_file("color_buffer", qvk.frame_counter, IMG_WIDTH, IMG_HEIGHT, (char *)data, subresource_layout.rowPitch, 0);
		vkUnmapMemory(qvk.device, qvk.dump_image_memory);

		Cvar_SetInteger(cvar_dump_image, 0, FROM_CODE);
	}
#endif

	VkResult res_present = present_swapchain_image(
		qvk.current_swap_chain_image_index, signal_semaphores[0]);
	/* A two-image present pair is not by itself evidence of an interpolated
	 * frame: when Prepare/Dispatch rejects a temporal input, the presenter
	 * deliberately puts the real scene on both acquired images.  Only publish
	 * the doubled cadence after the generated output was actually recorded. */
	if (framegen_generated_presented && qvk.framegen_generated_frame_ready &&
		(res_present == VK_SUCCESS || res_present == VK_SUBOPTIMAL_KHR)) {
		/* This is the first point at which "active" means that an actual
		 * interpolated frame and its following real frame both reached WSI. */
		vkpt_upscaler_frame_generation_publish_status(true,
			"FSR3 3.1.6 FI/OF frame generation active (FIFO pacing)");
	} else if (qvk.framegen_present_active && qvk.framegen_generated_frame_ready) {
		vkpt_upscaler_frame_generation_publish_status(false,
			"fallback: generated or real present was rejected");
	}
	vkpt_temporal_end_frame(
		res_present == VK_SUCCESS || res_present == VK_SUBOPTIMAL_KHR);
	if(res_present == VK_ERROR_OUT_OF_DATE_KHR || res_present == VK_SUBOPTIMAL_KHR) {
		recreate_swapchain();
	}
	qvk.frame_counter++;
}

void
R_ModeChanged_RTX(int width, int height, int flags)
{
	Com_DPrintf("mode changed %d %d\n", width, height);

	r_config.width  = width;
	r_config.height = height;
	r_config.flags  = flags;

	qvk.wait_for_idle_frames = MAX_FRAMES_IN_FLIGHT * 2;
}

static void
vkpt_show_pvs(void)
{
	if (!vkpt_refdef.fd)
		return;

	if (vkpt_refdef.fd->feedback.lookatcluster < 0)
	{
		memset(cluster_debug_mask, 0, sizeof(cluster_debug_mask));
		cluster_debug_index = -1;
		return;
	}

	BSP_ClusterVis(bsp_world_model, cluster_debug_mask, vkpt_refdef.fd->feedback.lookatcluster, DVIS_PVS);
	cluster_debug_index = vkpt_refdef.fd->feedback.lookatcluster;
}

static float halton(int base, int index) {
	float f = 1.f;
	float r = 0.f;
	int i = index;

	while (i > 0)
	{
		f = f / base;
		r = r + f * (i % base);
		i = i / base;
	}
	return r;
};

// Autocompletion support for ray_tracing_api cvar
static void ray_tracing_api_g(genctx_t *ctx)
{
	Prompt_AddMatch(ctx, "auto");
	Prompt_AddMatch(ctx, "query");
	Prompt_AddMatch(ctx, "pipeline");
}

/* called when the library is loaded */
ref_type_t
R_Init_RTX(bool total)
{
	registration_sequence = 1;

	if (!vid.init(GAPI_VULKAN)) {
		Com_Error(ERR_FATAL, "VID_Init failed\n");
		return REF_TYPE_NONE;
	}

    extern SDL_Window *get_sdl_window(void);
    qvk.window = get_sdl_window();

	cvar_profiler = Cvar_Get("profiler", "0", 0);
	cvar_profiler_samples = Cvar_Get("profiler_samples", "60", CVAR_ARCHIVE);
	cvar_profiler_scale = Cvar_Get("profiler_scale", "1", CVAR_ARCHIVE);
	cvar_vsync = Cvar_Get("vid_vsync", "0", CVAR_ARCHIVE);
	cvar_vsync->changed = NULL; // in case the GL renderer has set it
	cvar_hdr = Cvar_Get("vid_hdr", "0", CVAR_ARCHIVE);
	cvar_pt_caustics = Cvar_Get("pt_caustics", "1", CVAR_ARCHIVE);
	cvar_pt_enable_nodraw = Cvar_Get("pt_enable_nodraw", "0", 0);
	/* Synthesize materials for surfaces with LIGHT flag.
	 * 0: disabled
	 * 1: enabled for "custom" materials (not in materials.csv)
	 * 2: enabled for all materials w/o an emissive texture */
	cvar_pt_enable_surface_lights = Cvar_Get("pt_enable_surface_lights", "1", CVAR_FILES);
	/* LIGHT flag synthesis for "warp" surfaces (water, slime),
	 * separately controlled for aesthetic reasons
	 * 0: disabled
	 * 1: hack up a material that emits light but doesn't render with an emissive texture
	 * 2: "full" synthesis (incl emissive texture) */
	cvar_pt_enable_surface_lights_warp = Cvar_Get("pt_enable_surface_lights_warp", "0", CVAR_FILES);
	/* How to choose emissive texture for LIGHT flag synthesis:
	 * 0: Just use diffuse texture
	 * 1: Use (diffuse) pixels above a certain relative brightness for emissive texture */
	cvar_pt_surface_lights_fake_emissive_algo = Cvar_Get("pt_surface_lights_fake_emissive_algo", "1", CVAR_FILES);

	// Threshold for pixel values used when constructing a fake emissive image.
	cvar_pt_surface_lights_threshold = Cvar_Get("pt_surface_lights_threshold", "215", CVAR_FILES);

	// Multiplier for texinfo radiance field to convert radiance to emissive factors
	cvar_pt_bsp_radiance_scale = Cvar_Get("pt_bsp_radiance_scale", "0.001", CVAR_FILES);

	// Controls which sky surfaces become poly-lights.
	// 0 -> only the SKY surfaces in clusters listed in sky_clusters.txt
	// 1 -> also surfaces with both SKY and LIGHT flags set
	// 2 -> also surfaces with SKY, LIGHT, and NODRAW flags set become invisible portal lights
	// Nonzero settings should only be used for custom maps where sky surfaces are marked properly for Q2RTX.
	cvar_pt_bsp_sky_lights = Cvar_Get("pt_bsp_sky_lights", "0", 0);

	// 0 -> disabled, regular pause; 1 -> enabled; 2 -> enabled, hide GUI
	cvar_pt_accumulation_rendering = Cvar_Get("pt_accumulation_rendering", "1", CVAR_ARCHIVE);

	// number of frames to accumulate with linear weights in accumulation rendering modes
	cvar_pt_accumulation_rendering_framenum = Cvar_Get("pt_accumulation_rendering_framenum", "500", 0);

	// 0 -> perspective, 1 -> cylindrical
	cvar_pt_projection = Cvar_Get("pt_projection", "0", CVAR_ARCHIVE);

	// depth of field control:
	// 0 -> disabled
	// 1 -> enabled only in the reference mode
	// 2 -> enabled in the reference and no-denoiser modes
	// 3 -> always enabled (where are my glasses?)
	cvar_pt_dof = Cvar_Get("pt_dof", "1", CVAR_ARCHIVE);

	// freecam mode toggle
	cvar_pt_freecam = Cvar_Get("pt_freecam", "1", CVAR_ARCHIVE);

	// texture filtering mode for non-UI elements:
	// 0 -> linear magnification, anisotropic minification
	// 1 -> nearest magnification, anisotropic minification
	// 2 -> nearest magnification and minification, no mipmaps (noisy)
	cvar_pt_nearest = Cvar_Get("pt_nearest", "0", CVAR_ARCHIVE);
	cvar_pt_nearest->changed = pt_nearest_changed;

	// texture filtering mode for UI elements, follows
	// the gl_bilerp_ cvars, except for `cvar_pt_bilerp_pics` which
	// is only on/off, since vk has no scrap
	cvar_pt_bilerp_chars = Cvar_Get("pt_bilerp_chars", "0", CVAR_ARCHIVE);
	cvar_pt_bilerp_pics = Cvar_Get("pt_bilerp_pics", "0", CVAR_ARCHIVE);
	cvar_pt_bilerp_chars->changed = cvar_pt_bilerp_pics->changed = pt_nearest_changed;

	// waterwarp effect
	cvar_pt_waterwarp = Cvar_Get("pt_waterwarp", "0", CVAR_ARCHIVE);

#ifdef VKPT_DEVICE_GROUPS
	cvar_sli = Cvar_Get("sli", "1", CVAR_REFRESH | CVAR_ARCHIVE);
#endif

#ifdef VKPT_IMAGE_DUMPS
	cvar_dump_image = Cvar_Get("dump_image", "0", 0);
#endif

	scr_viewsize = Cvar_Get("viewsize", "100", CVAR_ARCHIVE);
	scr_viewsize->changed = viewsize_changed;

	// enables or disables full screen blending effects
	cvar_tm_blend_enable = Cvar_Get("tm_blend_enable", "1", CVAR_ARCHIVE);

	drs_init();
	vkpt_upscaler_init_cvars();

	// Minimum NVIDIA driver version - this is a cvar in case something changes in the future,
	// and the current test no longer works.
	cvar_min_driver_version_nvidia = Cvar_Get("min_driver_version_nvidia", "460.82", 0);

	// Minimum AMD driver version
	cvar_min_driver_version_amd = Cvar_Get("min_driver_version_amd", "21.1.1", 0);

	// Selects which RT API to use:
	//  auto     - automatic selection based on the GPU
	//  query    - prefer KHR_ray_query
	//  pipeline - prefer KHR_ray_tracing_pipeline
	cvar_ray_tracing_api = Cvar_Get("ray_tracing_api", "auto", CVAR_REFRESH | CVAR_ARCHIVE);
	cvar_ray_tracing_api->generator = &ray_tracing_api_g;

	// When nonzero, the Vulkan validation layer is requested
	cvar_vk_validation = Cvar_Get("vk_validation", "0", CVAR_REFRESH | CVAR_ARCHIVE);

#if USE_DEBUG
	// Testing: force a colored shell on all entities
	cvar_pt_test_shell = Cvar_Get("pt_test_shell", "0", CVAR_CHEAT);
#endif

	InitialiseSkyCVars();

	MAT_Init();

#define UBO_CVAR_DO(name, default_value) cvar_##name = Cvar_Get(#name, #default_value, 0);
	UBO_CVAR_LIST
#undef UBO_CVAR_LIST

	cvar_flt_temporal_hf->changed = temporal_cvar_changed;
	cvar_flt_temporal_lf->changed = temporal_cvar_changed;
	cvar_flt_temporal_spec->changed = temporal_cvar_changed;
	cvar_flt_enable->changed = temporal_cvar_changed;
	if (cvar_flt_upscaler)
		cvar_flt_upscaler->changed = temporal_cvar_changed;
	if (cvar_flt_upscaler_quality)
		cvar_flt_upscaler_quality->changed = temporal_cvar_changed;
	if (cvar_flt_upscaler_sharpness)
		cvar_flt_upscaler_sharpness->changed = temporal_cvar_changed;
	if (cvar_flt_upscaler_reactive_mask)
		cvar_flt_upscaler_reactive_mask->changed = temporal_cvar_changed;
	if (cvar_flt_frame_generation)
		cvar_flt_frame_generation->changed = temporal_cvar_changed;
	if (cvar_flt_frame_generation_multiplier)
		cvar_flt_frame_generation_multiplier->changed = temporal_cvar_changed;
	if (cvar_flt_frame_generation_min_rendered_fps)
		cvar_flt_frame_generation_min_rendered_fps->changed = temporal_cvar_changed;

	cvar_pt_dof->changed = accumulation_cvar_changed;
	cvar_pt_aperture->changed = accumulation_cvar_changed;
	cvar_pt_aperture_type->changed = accumulation_cvar_changed;
	cvar_pt_aperture_angle->changed = accumulation_cvar_changed;
	cvar_pt_focus->changed = accumulation_cvar_changed;
	cvar_pt_freecam->changed = accumulation_cvar_changed;
	cvar_pt_projection->changed = projection_cvar_changed;

	cvar_pt_num_bounce_rays->flags |= CVAR_ARCHIVE;

	cvar_ui_hdr_nits = Cvar_Get("ui_hdr_nits", "300", 0);

	qvk.draw_width  = r_config.width;
	qvk.draw_height = r_config.height;

	IMG_Init();
	IMG_GetPalette();
	MOD_Init();
	
	if(!init_vulkan()) {
		Com_Error(ERR_FATAL, "Couldn't initialize Vulkan.\n");
		return REF_TYPE_NONE;
	}

	_VK(create_command_pool_and_fences());
	_VK(create_swapchain());

	vkpt_load_shader_modules();

	_VK(vkpt_initialize_all(VKPT_INIT_DEFAULT));
	_VK(vkpt_initialize_all(VKPT_INIT_RELOAD_SHADER));
	_VK(vkpt_initialize_all(VKPT_INIT_SWAPCHAIN_RECREATE));

	Cmd_AddCommand("reload_shader", (xcommand_t)&vkpt_reload_shader);
	Cmd_AddCommand("reload_textures", (xcommand_t)&vkpt_reload_textures);
	Cmd_AddCommand("show_pvs", (xcommand_t)&vkpt_show_pvs);
	Cmd_AddCommand("next_sun", (xcommand_t)&vkpt_next_sun_preset);
	Cmd_AddCommand("upscaler_diagnostics", (xcommand_t)&vkpt_upscaler_print_diagnostics);
	Cmd_AddCommand("fsr_diagnostics", (xcommand_t)&vkpt_upscaler_print_diagnostics);
	Cmd_AddCommand("temporal_test_camera_cut", (xcommand_t)&vkpt_temporal_test_camera_cut);

	vkpt_fog_init();
	vkpt_cameras_init();
	vkpt_video_recorder_init();
	vkpt_video_recorder_query_capabilities(qvk.physical_device);

	for (int i = 0; i < 256; i++) {
		qvk.sintab[i] = sinf(i * (2 * M_PI / 255));
	}

	for (int i = 0; i < NUM_TAA_SAMPLES; i++)
	{
		taa_samples[i][0] = halton(2, i + 1) - 0.5f;
		taa_samples[i][1] = halton(3, i + 1) - 0.5f;
	}

	return REF_TYPE_VKPT;
}

/* called before the library is unloaded */
void
R_Shutdown_RTX(bool total)
{
	vkpt_video_recorder_shutdown();
	vkpt_freecam_reset();

	vkDeviceWaitIdle(qvk.device);

	// Persist current DRS scale
	if (drs_current_scale != 0)
		Cvar_SetInteger(cvar_drs_last_scale, drs_current_scale, FROM_CODE);

	Cmd_RemoveCommand("reload_shader");
	Cmd_RemoveCommand("reload_textures");
	Cmd_RemoveCommand("show_pvs");
	Cmd_RemoveCommand("next_sun");
	Cmd_RemoveCommand("fsr_diagnostics");
	Cmd_RemoveCommand("temporal_test_camera_cut");

	if (vkpt_refdef.bsp_mesh_world_loaded)
	{
		vkpt_vertex_buffer_cleanup_bsp_mesh(&vkpt_refdef.bsp_mesh_world);
		bsp_mesh_destroy(&vkpt_refdef.bsp_mesh_world);
	}

	vkpt_fog_shutdown();
	vkpt_cameras_shutdown();
	MAT_Shutdown();
	IMG_FreeAll();
	vkpt_textures_destroy_unused();

	_VK(vkpt_destroy_all(VKPT_INIT_DEFAULT));
	vkpt_destroy_shader_modules();

	if(destroy_vulkan()) {
		Com_EPrintf("destroy_vulkan failed\n");
	}

	IMG_Shutdown();
	MOD_Shutdown(); // todo: currently leaks memory, need to clear submeshes
	vid.shutdown();
}

// for screenshots
void
IMG_ReadPixels_RTX(screenshot_t *s)
{
	if (qvk.surf_format.format != VK_FORMAT_B8G8R8A8_SRGB &&
		qvk.surf_format.format != VK_FORMAT_R8G8B8A8_SRGB)
	{
		Com_EPrintf("IMG_ReadPixels: unsupported swap chain format (%d)!\n", qvk.surf_format.format);
		return;
	}

	VkSemaphoreCreateInfo semaphore_info = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
	};
	VkSemaphore image_available = VK_NULL_HANDLE;
	VkSemaphore copy_finished = VK_NULL_HANDLE;
	VkResult result = vkCreateSemaphore(qvk.device, &semaphore_info, NULL,
		&image_available);
	if (result == VK_SUCCESS)
		result = vkCreateSemaphore(qvk.device, &semaphore_info, NULL,
			&copy_finished);
	if (result != VK_SUCCESS) {
		Com_EPrintf("IMG_ReadPixels: could not create screenshot semaphores (%d)!\n", result);
		if (image_available != VK_NULL_HANDLE)
			vkDestroySemaphore(qvk.device, image_available, NULL);
		return;
	}

	uint32_t swap_chain_image_index;
	result = acquire_screenshot_swapchain_image(image_available,
		&swap_chain_image_index);
	if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
		Com_EPrintf("IMG_ReadPixels: could not acquire a swapchain image (%d)!\n", result);
		vkDestroySemaphore(qvk.device, copy_finished, NULL);
		vkDestroySemaphore(qvk.device, image_available, NULL);
		return;
	}
	bool acquire_suboptimal = result == VK_SUBOPTIMAL_KHR;

	VkCommandBuffer cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);
	ensure_acquired_swapchain_image_initialized(cmd_buf, swap_chain_image_index);

	/* A console screenshot cannot transition the image just presented by
	 * R_EndFrame_RTX: WSI owns it until a later acquire.  The old safe-acquire
	 * path consequently copied an arbitrary newly acquired image, which made
	 * temporal-debug screenshots black whenever that image had not previously
	 * been rendered.  For a debug request, reproduce the selected diagnostic
	 * blit into this locally acquired image before copying it. This preserves
	 * WSI ownership while making the capture deterministic. */
	/* R_EndFrame_RTX clears frame_ready after presenting, but the temporal
	 * contract still owns the completed frame's diagnostic resources until the
	 * next render begins. Let the selector validate that persisted contract. */
	if ((cvar_flt_temporal_debug_view &&
		cvar_flt_temporal_debug_view->integer != VKPT_TEMPORAL_DEBUG_OFF) ||
		(cvar_flt_frame_generation_debug_capture &&
		 cvar_flt_frame_generation_debug_capture->integer != 0)) {
		bool debug_active;
		unsigned int debug_image = VKPT_IMG_CLEAR;
		VkImageView debug_image_view = VK_NULL_HANDLE;
		VkExtent2D debug_extent = { 0, 0 };
		VkptTemporalDebugView debug_view = VKPT_TEMPORAL_DEBUG_OFF;
		uint32_t rendered_image_index = qvk.current_swap_chain_image_index;

		if (cvar_flt_frame_generation_debug_capture &&
			cvar_flt_frame_generation_debug_capture->integer != 0) {
			/* Do not use flt_temporal_debug_view here: that cvar correctly
			 * suspends FI and recreates the presentation state. This capture-only
			 * selector leaves the live generated/real pair untouched. Value 1
			 * captures the FI target; value 2 captures its display-linear source
			 * for a direct black-output comparison. */
			const unsigned int capture_image =
				cvar_flt_frame_generation_debug_capture->integer == 2
					? VKPT_IMG_TAA_OUTPUT : VKPT_IMG_FSR_FRAMEGEN_OUTPUT;
			debug_image_view = qvk.images_views[capture_image];
			debug_extent = qvk.extent_unscaled;
			debug_view = VKPT_TEMPORAL_DEBUG_FRAMEGEN_OUTPUT;
			debug_active = debug_image_view && debug_extent.width &&
				debug_extent.height && cvar_flt_frame_generation_active &&
				cvar_flt_frame_generation_active->integer != 0;
		} else {
			debug_active = vkpt_temporal_debug_select(&debug_image, &debug_extent,
				&debug_view, NULL, 0);
			if (debug_active)
				debug_image_view = qvk.images_views[debug_image];
			else
				debug_active = vkpt_upscaler_debug_select(&debug_image_view, &debug_extent,
					&debug_view, NULL, 0);
		}
		if (debug_active) {
			qvk.current_swap_chain_image_index = swap_chain_image_index;
			vkpt_temporal_debug_blit_for_screenshot(cmd_buf, debug_image_view,
				debug_extent, debug_view);
			qvk.current_swap_chain_image_index = rendered_image_index;
		}
	}

	VkImage swap_chain_image = qvk.swap_chain_images[swap_chain_image_index];

	VkImageSubresourceRange subresource_range = {
		.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.baseMipLevel = 0,
		.levelCount = 1,
		.baseArrayLayer = 0,
		.layerCount = 1
	};
		
	IMAGE_BARRIER(cmd_buf,
		.image = swap_chain_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = 0,
		.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
	);

	IMAGE_BARRIER_STAGES(cmd_buf,
		VK_PIPELINE_STAGE_HOST_BIT,
		VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		.image = qvk.screenshot_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_HOST_READ_BIT,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_GENERAL,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
	);

	VkImageCopy img_copy_region = {
		.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.extent = { qvk.extent_unscaled.width, qvk.extent_unscaled.height, 1 }
	};

	vkCmdCopyImage(cmd_buf,
		swap_chain_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		qvk.screenshot_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		1, &img_copy_region);

	IMAGE_BARRIER(cmd_buf,
		.image = swap_chain_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
		.dstAccessMask = 0,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
	);

	IMAGE_BARRIER_STAGES(cmd_buf,
		VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		VK_PIPELINE_STAGE_HOST_BIT,
		.image = qvk.screenshot_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_GENERAL
	);

	VkResult present_result = submit_screenshot_swapchain_copy(cmd_buf,
		image_available, copy_finished, swap_chain_image_index);
	vkpt_wait_idle(qvk.queue_graphics, &qvk.cmd_buffers_graphics);
	vkDestroySemaphore(qvk.device, copy_finished, NULL);
	vkDestroySemaphore(qvk.device, image_available, NULL);
	if (acquire_suboptimal || present_result == VK_ERROR_OUT_OF_DATE_KHR ||
		present_result == VK_SUBOPTIMAL_KHR)
		qvk.wait_for_idle_frames = MAX_FRAMES_IN_FLIGHT * 2;
	else if (present_result != VK_SUCCESS)
		Com_EPrintf("IMG_ReadPixels: could not present screenshot image (%d)!\n", present_result);

	VkImageSubresource subresource = {
		.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.arrayLayer = 0,
		.mipLevel = 0
	};

	VkSubresourceLayout subresource_layout;
	vkGetImageSubresourceLayout(qvk.device, qvk.screenshot_image, &subresource, &subresource_layout);

	void *device_data;
	_VK(vkMapMemory(qvk.device, qvk.screenshot_image_memory, 0, qvk.screenshot_image_memory_size, 0, &device_data));
	
	int pitch = qvk.extent_unscaled.width * 3;
	s->pixels = FS_AllocTempMem(pitch * qvk.extent_unscaled.height);

	for (int row = 0; row < qvk.extent_unscaled.height; row++)
	{
		byte* src_row = (byte*)device_data + subresource_layout.rowPitch * row;
		byte* dst_row = s->pixels + pitch * (qvk.extent_unscaled.height - row - 1);

		if (qvk.surf_format.format == VK_FORMAT_B8G8R8A8_SRGB)
		{
			for (int col = 0; col < qvk.extent_unscaled.width; col++)
			{
				dst_row[0] = src_row[2];
				dst_row[1] = src_row[1];
				dst_row[2] = src_row[0];

				src_row += 4;
				dst_row += 3;
			}
		}
		else // must be VK_FORMAT_R8G8B8A8_SRGB then
		{
			for (int col = 0; col < qvk.extent_unscaled.width; col++)
			{
				dst_row[0] = src_row[0];
				dst_row[1] = src_row[1];
				dst_row[2] = src_row[2];

				src_row += 4;
				dst_row += 3;
			}
		}
	}

	vkUnmapMemory(qvk.device, qvk.screenshot_image_memory);

	s->width = qvk.extent_unscaled.width;
	s->height = qvk.extent_unscaled.height;
	s->rowbytes = pitch;
}

void
IMG_ReadPixelsHDR_RTX(screenshot_t *s)
{
	if (qvk.surf_format.format != VK_FORMAT_R16G16B16A16_SFLOAT)
	{
		Com_EPrintf("IMG_ReadPixelsHDR: unsupported swap chain format (%d)!\n", qvk.surf_format.format);
		return;
	}

	VkSemaphoreCreateInfo semaphore_info = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
	};
	VkSemaphore image_available = VK_NULL_HANDLE;
	VkSemaphore copy_finished = VK_NULL_HANDLE;
	VkResult result = vkCreateSemaphore(qvk.device, &semaphore_info, NULL,
		&image_available);
	if (result == VK_SUCCESS)
		result = vkCreateSemaphore(qvk.device, &semaphore_info, NULL,
			&copy_finished);
	if (result != VK_SUCCESS) {
		Com_EPrintf("IMG_ReadPixelsHDR: could not create screenshot semaphores (%d)!\n", result);
		if (image_available != VK_NULL_HANDLE)
			vkDestroySemaphore(qvk.device, image_available, NULL);
		return;
	}

	uint32_t swap_chain_image_index;
	result = acquire_screenshot_swapchain_image(image_available,
		&swap_chain_image_index);
	if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
		Com_EPrintf("IMG_ReadPixelsHDR: could not acquire a swapchain image (%d)!\n", result);
		vkDestroySemaphore(qvk.device, copy_finished, NULL);
		vkDestroySemaphore(qvk.device, image_available, NULL);
		return;
	}
	bool acquire_suboptimal = result == VK_SUBOPTIMAL_KHR;

	VkCommandBuffer cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);
	ensure_acquired_swapchain_image_initialized(cmd_buf, swap_chain_image_index);

	VkImage swap_chain_image = qvk.swap_chain_images[swap_chain_image_index];

	VkImageSubresourceRange subresource_range = {
		.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.baseMipLevel = 0,
		.levelCount = 1,
		.baseArrayLayer = 0,
		.layerCount = 1
	};
		
	IMAGE_BARRIER(cmd_buf,
		.image = swap_chain_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = 0,
		.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
	);

	/* Host-read access is only valid at the HOST pipeline stage. The generic
	 * IMAGE_BARRIER helper expands to ALL_COMMANDS on both sides, which Vulkan
	 * validation rejects for HDR screenshot readback. Match the established SDR
	 * capture ownership transition explicitly. */
	IMAGE_BARRIER_STAGES(cmd_buf,
		VK_PIPELINE_STAGE_HOST_BIT,
		VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		.image = qvk.screenshot_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_HOST_READ_BIT,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_GENERAL,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
	);

	VkImageCopy img_copy_region = {
		.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.extent = { qvk.extent_unscaled.width, qvk.extent_unscaled.height, 1 }
	};

	vkCmdCopyImage(cmd_buf,
		swap_chain_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		qvk.screenshot_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		1, &img_copy_region);

	IMAGE_BARRIER(cmd_buf,
		.image = swap_chain_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
		.dstAccessMask = 0,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
	);

	IMAGE_BARRIER_STAGES(cmd_buf,
		VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		VK_PIPELINE_STAGE_HOST_BIT,
		.image = qvk.screenshot_image,
		.subresourceRange = subresource_range,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_HOST_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_GENERAL
	);

	VkResult present_result = submit_screenshot_swapchain_copy(cmd_buf,
		image_available, copy_finished, swap_chain_image_index);
	vkpt_wait_idle(qvk.queue_graphics, &qvk.cmd_buffers_graphics);
	vkDestroySemaphore(qvk.device, copy_finished, NULL);
	vkDestroySemaphore(qvk.device, image_available, NULL);
	if (acquire_suboptimal || present_result == VK_ERROR_OUT_OF_DATE_KHR ||
		present_result == VK_SUBOPTIMAL_KHR)
		qvk.wait_for_idle_frames = MAX_FRAMES_IN_FLIGHT * 2;
	else if (present_result != VK_SUCCESS)
		Com_EPrintf("IMG_ReadPixelsHDR: could not present screenshot image (%d)!\n", present_result);

	VkImageSubresource subresource = {
		.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.arrayLayer = 0,
		.mipLevel = 0
	};

	VkSubresourceLayout subresource_layout;
	vkGetImageSubresourceLayout(qvk.device, qvk.screenshot_image, &subresource, &subresource_layout);

	void *device_data;
	_VK(vkMapMemory(qvk.device, qvk.screenshot_image_memory, 0, qvk.screenshot_image_memory_size, 0, &device_data));
	
	int pitch = qvk.extent_unscaled.width * 3;
	s->pixels = FS_AllocTempMem(pitch * qvk.extent_unscaled.height * sizeof(float));

	for (int row = 0; row < qvk.extent_unscaled.height; row++)
	{
		uint16_t* src_row = (uint16_t*)((byte*)device_data + subresource_layout.rowPitch * row);
		float* dst_row = (float*)s->pixels + pitch * (qvk.extent_unscaled.height - row - 1);

		for (int col = 0; col < qvk.extent_unscaled.width; col++)
		{
			dst_row[0] = halfToFloat(src_row[0]);
			dst_row[1] = halfToFloat(src_row[1]);
			dst_row[2] = halfToFloat(src_row[2]);

			src_row += 4;
			dst_row += 3;
		}
	}

	vkUnmapMemory(qvk.device, qvk.screenshot_image_memory);

	s->width = qvk.extent_unscaled.width;
	s->height = qvk.extent_unscaled.height;
	s->rowbytes = pitch * sizeof(float);
}

void
R_SetSky_RTX(const char *name, float rotate, int autorotate, const vec3_t axis)
{
	int     i;
	char    pathname[MAX_QPATH];
	// 3dstudio environment map names
	const char *suf[6] = { "ft", "bk", "up", "dn", "rt", "lf" };

	byte *data = NULL;

	sky_rotation = rotate;
	sky_autorotate = autorotate;
	VectorNormalize2(axis, sky_axis);

	int avg_color[3] = { 0 };
	int w_prev, h_prev;
	for (i = 0; i < 6; i++) {
		Q_concat(pathname, sizeof(pathname), "env/", name, suf[i], ".tga");
		FS_NormalizePath(pathname);
		image_t *img = IMG_Find(pathname, IT_SKY, IF_NONE);

		if(img == R_NOTEXTURE) {
			if(data) {
				Z_Free(data);
			}
			data = Z_Malloc(6 * sizeof(uint32_t));
			for(int j = 0; j < 6; j++)
				((uint32_t *)data)[j] = 0xff00ffffu;
			w_prev = h_prev = 1;
			break;
		}

		size_t s = img->upload_width * img->upload_height * 4;
		if(!data) {
			data = Z_Malloc(s * 6);
			w_prev = img->upload_width;
			h_prev = img->upload_height;
		}

		memcpy(data + s * i, img->pix_data, s);

		for (int p = 0; p < img->upload_width * img->upload_height; p++)
		{
			uint32_t pix = *((uint32_t*)img->pix_data + p);
			avg_color[0] += pix & 0xff;
			avg_color[1] += (pix >> 8) & 0xff;
			avg_color[2] += (pix >> 16) & 0xff;
		}

		assert(w_prev == img->upload_width);
		assert(h_prev == img->upload_height);

		List_Remove(&img->entry);

		IMG_Unload(img);

		memset(img, 0, sizeof(*img));
	}

	float inv_num_pixels = 1.0f / (w_prev * h_prev * 6);

	VectorSet(avg_envmap_color,
		(float)avg_color[0] * inv_num_pixels / 255.f,
		(float)avg_color[1] * inv_num_pixels / 255.f,
		(float)avg_color[2] * inv_num_pixels / 255.f
	);

	vkpt_textures_upload_envmap(w_prev, h_prev, data);
	Z_Free(data);
}

void R_AddDecal_RTX(decal_t *d)
{ }

void
R_BeginRegistration_RTX(const char *name)
{
	registration_sequence++;
	LOG_FUNC();
	Com_Printf("loading %s\n", name);
	vkDeviceWaitIdle(qvk.device);

	vkpt_fog_reset();

	Com_AddConfigFile("maps/default.cfg", 0);
	Com_AddConfigFile(va("maps/%s.cfg", name), 0);

	if(vkpt_refdef.bsp_mesh_world_loaded) {
		vkpt_vertex_buffer_cleanup_bsp_mesh(&vkpt_refdef.bsp_mesh_world);
		bsp_mesh_destroy(&vkpt_refdef.bsp_mesh_world);
		vkpt_refdef.bsp_mesh_world_loaded = 0;
	}

	if(bsp_world_model) {
		BSP_Free(bsp_world_model);
		bsp_world_model = NULL;
	}

	char bsp_path[MAX_QPATH];
	Q_concat(bsp_path, sizeof(bsp_path), "maps/", name, ".bsp");
	bsp_t *bsp;
	int ret = BSP_Load(bsp_path, &bsp);
	if(!bsp) {
		Com_Error(ERR_DROP, "%s: couldn't load %s: %s", __func__, bsp_path, Q_ErrorString(ret));
	}
	if (!bsp->vis) {
		Hunk_Free(&bsp->hunk);
		Z_Free(bsp);
		Com_Error(ERR_DROP, "BSP not vis'd; this is required for Q2RTX.");
	}
	bsp_world_model = bsp;
	bsp_mesh_register_textures(bsp);
	bsp_mesh_create_from_bsp(&vkpt_refdef.bsp_mesh_world, bsp, name);
	vkpt_light_buffers_create(&vkpt_refdef.bsp_mesh_world);
	_VK(vkpt_vertex_buffer_upload_bsp_mesh(&vkpt_refdef.bsp_mesh_world));
	vkpt_refdef.bsp_mesh_world_loaded = 1;
	bsp = NULL;
	world_anim_frame = 0;

	Cvar_Set("sv_novis", vkpt_refdef.bsp_mesh_world.num_cameras > 0 ? "1" : "0");

	// register physical sky attributes based on map name lookup
	vkpt_physical_sky_beginRegistration();
	UpdatePhysicalSkyCVars();

	vkpt_physical_sky_latch_local_time();
	vkpt_bloom_reset();
	vkpt_tone_mapping_request_reset();
	vkpt_temporal_request_reset(VKPT_TEMPORAL_RESET_SCENE_CHANGED);
	vkpt_light_buffer_reset_counts();

	memset(cluster_debug_mask, 0, sizeof(cluster_debug_mask));
	cluster_debug_index = -1;

	drs_last_frame_world = false;
}

void
R_EndRegistration_RTX(void)
{
	LOG_FUNC();
	
	vkpt_physical_sky_endRegistration();

	IMG_FreeUnused();
	MOD_FreeUnused();
	MAT_FreeUnused();
}

VkCommandBuffer vkpt_begin_command_buffer(cmd_buf_group_t* group)
{
	if (group->used_this_frame == group->count_per_frame)
	{
		uint32_t new_count = max(4, group->count_per_frame * 2);
		VkCommandBuffer* new_buffers = Z_Mallocz(new_count * MAX_FRAMES_IN_FLIGHT * sizeof(VkCommandBuffer));

		for (int frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++)
		{
			if (group->count_per_frame > 0)
			{
				memcpy(new_buffers + new_count * frame, group->buffers + group->count_per_frame * frame, group->count_per_frame * sizeof(VkCommandBuffer));
			}

			VkCommandBufferAllocateInfo cmd_buf_alloc_info = {
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
				.commandPool = group->command_pool,
				.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
				.commandBufferCount = new_count - group->count_per_frame
			};

			_VK(vkAllocateCommandBuffers(qvk.device, &cmd_buf_alloc_info, new_buffers + new_count * frame + group->count_per_frame));
		}

#ifdef USE_DEBUG
		void** new_addrs = Z_Mallocz(new_count * MAX_FRAMES_IN_FLIGHT * sizeof(void*));

		if (group->count_per_frame > 0)
		{
			for (int frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++)
			{
				memcpy(new_addrs + new_count * frame, group->buffer_begin_addrs + group->count_per_frame * frame, group->count_per_frame * sizeof(void*));
			}
		}

		Z_Free(group->buffer_begin_addrs);
		group->buffer_begin_addrs = new_addrs;
#endif

		Z_Free(group->buffers);
		group->buffers = new_buffers;
		group->count_per_frame = new_count;
	}

	VkCommandBuffer cmd_buf = group->buffers[group->count_per_frame * qvk.current_frame_index + group->used_this_frame];

	VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		.pInheritanceInfo = NULL,
	};
	_VK(vkResetCommandBuffer(cmd_buf, 0));
	_VK(vkBeginCommandBuffer(cmd_buf, &begin_info));


#ifdef USE_DEBUG
	void** begin_addr = group->buffer_begin_addrs + group->count_per_frame * qvk.current_frame_index + group->used_this_frame;

#if (defined __GNUC__)
	*begin_addr = __builtin_return_address(0);
#elif (defined _MSC_VER)
	*begin_addr = _ReturnAddress();
#else
	*begin_addr = NULL;
#endif
#endif

	group->used_this_frame += 1;

	return cmd_buf;
}

void vkpt_free_command_buffers(cmd_buf_group_t* group)
{
	if (group->count_per_frame == 0)
		return;

	vkFreeCommandBuffers(qvk.device, group->command_pool, group->count_per_frame * MAX_FRAMES_IN_FLIGHT, group->buffers);

	Z_Freep((void**)&group->buffers);

#ifdef USE_DEBUG
	Z_Freep((void**)&group->buffer_begin_addrs);
#endif

	group->count_per_frame = 0;
	group->used_this_frame = 0;
}

void vkpt_reset_command_buffers(cmd_buf_group_t* group)
{
	group->used_this_frame = 0;

#if 0 // defined(USE_DEBUG)
	for (int i = 0; i < group->count_per_frame; i++)
	{
		void* addr = group->buffer_begin_addrs[group->count_per_frame * qvk.current_frame_index + i];
		//seth: this seems unrelated to the raytracing changes, but skip it until raytracing is working
		//assert(addr == 0);
	}
#endif
}

void vkpt_wait_idle(VkQueue queue, cmd_buf_group_t* group)
{
	vkQueueWaitIdle(queue);
	vkpt_reset_command_buffers(group);
}

void vkpt_submit_command_buffer(
	VkCommandBuffer cmd_buf,
	VkQueue queue,
	uint32_t execute_device_mask,
	int wait_semaphore_count,
	VkSemaphore* wait_semaphores,
	VkPipelineStageFlags* wait_stages,
	uint32_t* wait_device_indices,
	int signal_semaphore_count,
	VkSemaphore* signal_semaphores,
	uint32_t* signal_device_indices,
	VkFence fence)
{
	_VK(vkEndCommandBuffer(cmd_buf));

	VkSubmitInfo submit_info = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.waitSemaphoreCount = wait_semaphore_count,
		.pWaitSemaphores = wait_semaphores,
		.pWaitDstStageMask = wait_stages,
		.signalSemaphoreCount = signal_semaphore_count,
		.pSignalSemaphores = signal_semaphores,
		.commandBufferCount = 1,
		.pCommandBuffers = &cmd_buf,
	};

#ifdef VKPT_DEVICE_GROUPS
	VkDeviceGroupSubmitInfo device_group_submit_info = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO,
		.pNext = NULL,
		.waitSemaphoreCount = wait_semaphore_count,
		.pWaitSemaphoreDeviceIndices = wait_device_indices,
		.commandBufferCount = 1,
		.pCommandBufferDeviceMasks = &execute_device_mask,
		.signalSemaphoreCount = signal_semaphore_count,
		.pSignalSemaphoreDeviceIndices = signal_device_indices,
	};

	if (qvk.device_count > 1) {
		submit_info.pNext = &device_group_submit_info;
	}
#endif

	_VK(vkQueueSubmit(queue, 1, &submit_info, fence));

#ifdef USE_DEBUG
	cmd_buf_group_t* groups[] = { &qvk.cmd_buffers_graphics, &qvk.cmd_buffers_transfer };
	for (int ngroup = 0; ngroup < LENGTH(groups); ngroup++)
	{
		cmd_buf_group_t* group = groups[ngroup];
		for (int i = 0; i < MAX_FRAMES_IN_FLIGHT * group->count_per_frame; i++)
		{
			if (group->buffers[i] == cmd_buf)
			{
				group->buffer_begin_addrs[i] = NULL;
				return;
			}
		}
	}
#endif
}

void vkpt_submit_command_buffer_simple(
	VkCommandBuffer cmd_buf,
	VkQueue queue,
	bool all_gpus)
{
	vkpt_submit_command_buffer(cmd_buf, queue, all_gpus ? (1 << qvk.device_count) - 1 : 1, 0, NULL, NULL, NULL, 0, NULL, NULL, 0);
}

#if _WIN32
	#include <windows.h>
#else
	#include <stdio.h>
#endif

void debug_output(const char* format, ...)
{
	char buffer[2048];

	va_list args;
	va_start(args, format);
	vsnprintf(buffer, sizeof(buffer), format, args);
	va_end(args);

#if _WIN32
	OutputDebugStringA(buffer);
#else
	fprintf(stderr, "%s", buffer);
#endif
}

static bool R_IsHDR_RTX(void)
{
	return qvk.surf_is_hdr;
}

void R_RegisterFunctionsRTX()
{
	R_Init = R_Init_RTX;
	R_Shutdown = R_Shutdown_RTX;
	R_BeginRegistration = R_BeginRegistration_RTX;
	R_EndRegistration = R_EndRegistration_RTX;
	R_SetSky = R_SetSky_RTX;
	R_RenderFrame = R_RenderFrame_RTX;
	R_LightPoint = R_LightPoint_RTX;
	R_ClearColor = R_ClearColor_RTX;
	R_SetAlpha = R_SetAlpha_RTX;
	R_SetAlphaScale = R_SetAlphaScale_RTX;
	R_SetColor = R_SetColor_RTX;
	R_SetClipRect = R_SetClipRect_RTX;
	R_SetScale = R_SetScale_RTX;
	R_DrawChar = R_DrawChar_RTX;
	R_DrawString = R_DrawString_RTX;
	R_DrawPic = R_DrawPic_RTX;
	R_DrawStretchPic = R_DrawStretchPic_RTX;
	R_DrawStretchRaw = R_DrawStretchRaw_RTX;
	R_UpdateRawPic = R_UpdateRawPic_RTX;
	R_DiscardRawPic = R_DiscardRawPic_RTX;
	R_SupportsDebugLines = vkpt_debugdraw_supported;
	R_AddDebugText_ = vkpt_debugdraw_addtext;
	R_DrawKeepAspectPic = R_DrawKeepAspectPic_RTX;
	R_TileClear = R_TileClear_RTX;
	R_DrawFill8 = R_DrawFill8_RTX;
	R_DrawFill32 = R_DrawFill32_RTX;
	R_BeginFrame = R_BeginFrame_RTX;
	R_EndFrame = R_EndFrame_RTX;
	R_ModeChanged = R_ModeChanged_RTX;
	R_AddDecal = R_AddDecal_RTX;
	R_InterceptKey = R_InterceptKey_RTX;
	R_IsHDR = R_IsHDR_RTX;
	IMG_Load = IMG_Load_RTX;
	IMG_Unload = IMG_Unload_RTX;
	IMG_ReadPixels = IMG_ReadPixels_RTX;
	IMG_ReadPixelsHDR = IMG_ReadPixelsHDR_RTX;
	MOD_LoadMD2 = MOD_LoadMD2_RTX;
	MOD_LoadMD3 = MOD_LoadMD3_RTX;
	MOD_LoadIQM = MOD_LoadIQM_RTX;
	MOD_Reference = MOD_Reference_RTX;
}

// vim: shiftwidth=4 noexpandtab tabstop=4 cindent

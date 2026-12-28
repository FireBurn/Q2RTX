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
#include "refresh/refresh.h"
#include "client/client.h"
#include "refresh/images.h"

#include <assert.h>

#include "vkpt.h"
#include "shader/global_textures.h"

enum {
	STRETCH_PIC_SDR,
	STRETCH_PIC_HDR,
	STRETCH_PIC_NUM_PIPELINES
};

enum
{
	// Note: those values are ORed together to get the pipeline number
	FINAL_BLIT_FILTERED = 0x1,
	FINAL_BLIT_WARPED = 0x2,
	// ... resulting in 4 different combinations
	FINAL_BLIT_NUM_PIPELINES = 4
};

#define TEXNUM_WHITE (~0)
#define MAX_STRETCH_PICS (1<<14)
/* Generated frames and the real one are recorded from the same engine frame.
 * They need distinct writable final-blit descriptors while their command
 * buffers are in flight. */
#define FINAL_BLIT_SETS_PER_FRAME (VKPT_MAX_FRAMEGEN_SLOTS + 1)
#define FINAL_BLIT_DESCRIPTOR_SLOT_PRESENT 0
#define FINAL_BLIT_DESCRIPTOR_SLOT_SCREENSHOT VKPT_MAX_FRAMEGEN_SLOTS

static drawStatic_t draw = {
	.scale = 1.0f,
	.alpha_scale = 1.0f
};

static int num_stretch_pics = 0;
typedef struct {
	float x, y, w,   h;
	float s, t, w_s, h_t;
	uint32_t color, tex_handle;
} StretchPic_t;

// Not using global UBO b/c it's only filled when a world is drawn, but here we need it all the time
typedef struct {
	float hdr_color_scale;
	float tm_hdr_saturation_scale;
} StretchPic_UBO_t;

typedef struct {
	vec2_t input_dimensions;
	uint32_t temporal_debug_view;
	uint32_t composite_alpha_ui;
} FinalBlitPushConstants_t;

static clipRect_t clip_rect;
static bool clip_enable = false;

static StretchPic_t stretch_pic_queue[MAX_STRETCH_PICS];
static bool stretch_pic_queue_uploaded = false;

static VkPipelineLayout        pipeline_layout_stretch_pic;
static VkPipelineLayout        pipeline_layout_final_blit;
static VkRenderPass            render_pass_stretch_pic;
static VkRenderPass            render_pass_alpha_ui;
static VkPipeline              pipeline_stretch_pic[STRETCH_PIC_NUM_PIPELINES];
static VkPipeline              pipeline_stretch_pic_alpha_ui[STRETCH_PIC_NUM_PIPELINES];
static VkPipeline              pipeline_final_blit[FINAL_BLIT_NUM_PIPELINES];
static VkPipeline              pipeline_temporal_debug;
static VkFramebuffer*          framebuffer_stretch_pic = NULL;
static VkFramebuffer           framebuffer_alpha_ui[MAX_FRAMES_IN_FLIGHT];
static vkpt_lazy_image_t       alpha_ui_images[MAX_FRAMES_IN_FLIGHT];
static BufferResource_t        buf_stretch_pic_queue[MAX_FRAMES_IN_FLIGHT];
static BufferResource_t        buf_ubo[MAX_FRAMES_IN_FLIGHT];
static VkDescriptorSetLayout   desc_set_layout_sbo;
static VkDescriptorSetLayout   desc_set_layout_ubo;
static VkDescriptorSetLayout   desc_set_layout_final_blit;
static VkDescriptorPool        desc_pool_sbo;
static VkDescriptorPool        desc_pool_ubo;
static VkDescriptorPool        desc_pool_final_blit;
static VkDescriptorSet         desc_set_sbo[MAX_FRAMES_IN_FLIGHT];
static VkDescriptorSet         desc_set_ubo[MAX_FRAMES_IN_FLIGHT];
static VkDescriptorSet         desc_set_final_blit[
    MAX_FRAMES_IN_FLIGHT * FINAL_BLIT_SETS_PER_FRAME];

extern cvar_t* cvar_ui_hdr_nits;
extern cvar_t* cvar_tm_hdr_saturation_scale;

VkExtent2D
vkpt_draw_get_extent(void)
{
	return qvk.extent_unscaled;
}

static inline void enqueue_stretch_pic(
		float x, float y, float w, float h,
		float s1, float t1, float s2, float t2,
		uint32_t color, int tex_handle)
{
	if (draw.alpha_scale == 0.f)
		return;

	if(num_stretch_pics == MAX_STRETCH_PICS) {
		Com_EPrintf("Error: stretch pic queue full!\n");
		assert(0);
		return;
	}
	assert(tex_handle);
	StretchPic_t *sp = stretch_pic_queue + num_stretch_pics++;

	if (clip_enable)
	{
		if (x >= clip_rect.right || x + w <= clip_rect.left || y >= clip_rect.bottom || y + h <= clip_rect.top)
			return;

		if (x < clip_rect.left)
		{
			float dw = clip_rect.left - x;
			s1 += dw / w * (s2 - s1);
			w -= dw;
			x = clip_rect.left;

			if (w <= 0) return;
		}

		if (x + w > clip_rect.right)
		{
			float dw = (x + w) - clip_rect.right;
			s2 -= dw / w * (s2 - s1);
			w -= dw;

			if (w <= 0) return;
		}

		if (y < clip_rect.top)
		{
			float dh = clip_rect.top - y;
			t1 += dh / h * (t2 - t1);
			h -= dh;
			y = clip_rect.top;

			if (h <= 0) return;
		}

		if (y + h > clip_rect.bottom)
		{
			float dh = (y + h) - clip_rect.bottom;
			t2 -= dh / h * (t2 - t1);
			h -= dh;

			if (h <= 0) return;
		}
	}

	float width = r_config.width * draw.scale;
	float height = r_config.height * draw.scale;

	x = 2.0f * x / width - 1.0f;
	y = 2.0f * y / height - 1.0f;

	w = 2.0f * w / width;
	h = 2.0f * h / height;

	sp->x = x;
	sp->y = y;
	sp->w = w;
	sp->h = h;

	sp->s   = s1;
	sp->t   = t1;
	sp->w_s = s2 - s1;
	sp->h_t = t2 - t1;

	if (draw.alpha_scale < 1.f)
	{
		float alpha = (color >> 24) & 0xff;
		alpha *= draw.alpha_scale;
		alpha = max(0.f, min(255.f, alpha));
		color = (color & 0xffffff) | ((int)(alpha) << 24);
	}

	sp->color = color;
	sp->tex_handle = tex_handle;
	stretch_pic_queue_uploaded = false;
	if(tex_handle >= 0 && tex_handle < MAX_RIMAGES
	&& !r_images[tex_handle].registration_sequence) {
		sp->tex_handle = TEXNUM_WHITE;
	}
}

static void
create_render_pass(void)
{
	LOG_FUNC();
	VkAttachmentDescription color_attachment = {
		.format         = qvk.surf_format.format,
		.samples        = VK_SAMPLE_COUNT_1_BIT,
		.loadOp         = VK_ATTACHMENT_LOAD_OP_LOAD,
		//.loadOp         = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
		//.loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp        = VK_ATTACHMENT_STORE_OP_STORE,
		.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
		.initialLayout  = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
		.finalLayout    = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
	};

	VkAttachmentReference color_attachment_ref = {
		.attachment = 0, /* index in fragment shader */
		.layout     = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
	};

	VkSubpassDescription subpass = {
		.pipelineBindPoint    = VK_PIPELINE_BIND_POINT_GRAPHICS,
		.colorAttachmentCount = 1,
		.pColorAttachments    = &color_attachment_ref,
	};

	VkSubpassDependency dependencies[] = {
		{
			.srcSubpass    = VK_SUBPASS_EXTERNAL,
			.dstSubpass    = 0, /* index for own subpass */
			.srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.srcAccessMask = 0, /* XXX verify */
			.dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT
			               | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		},
	};

	VkRenderPassCreateInfo render_pass_info = {
		.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments    = &color_attachment,
		.subpassCount    = 1,
		.pSubpasses      = &subpass,
		.dependencyCount = LENGTH(dependencies),
		.pDependencies   = dependencies,
	};

	_VK(vkCreateRenderPass(qvk.device, &render_pass_info, NULL, &render_pass_stretch_pic));
	ATTACH_LABEL_VARIABLE(render_pass_stretch_pic, RENDER_PASS);

	/* Frame generation needs one reusable UI result, not two direct replays.
	 * Keep it linear RGBA16F, premultiply RGB in the blend state below, and
	 * leave it in GENERAL for the two subsequent final-blit samples. */
	color_attachment.format = VK_FORMAT_R16G16B16A16_SFLOAT;
	color_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	color_attachment.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
	color_attachment.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
	VkSubpassDependency alpha_ui_dependencies[] = {
		{
			.srcSubpass = VK_SUBPASS_EXTERNAL,
			.dstSubpass = 0,
			.srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		},
		{
			.srcSubpass = 0,
			.dstSubpass = VK_SUBPASS_EXTERNAL,
			.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
			.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		},
	};
	render_pass_info.pAttachments = &color_attachment;
	render_pass_info.pDependencies = alpha_ui_dependencies;
	render_pass_info.dependencyCount = LENGTH(alpha_ui_dependencies);
	_VK(vkCreateRenderPass(qvk.device, &render_pass_info, NULL,
		&render_pass_alpha_ui));
	ATTACH_LABEL_VARIABLE(render_pass_alpha_ui, RENDER_PASS);
}

VkResult
vkpt_draw_initialize(void)
{
	num_stretch_pics = 0;
	LOG_FUNC();
	for(int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
		_VK(buffer_create(buf_stretch_pic_queue + i, sizeof(StretchPic_t) * MAX_STRETCH_PICS, 
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
		buffer_attach_name(buf_stretch_pic_queue + i, va("stretch pic queue %d", i));

		_VK(buffer_create(buf_ubo + i, sizeof(StretchPic_UBO_t),
			VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
		buffer_attach_name(buf_stretch_pic_queue + i, va("stretch pic ubo %d", i));
	}

	VkDescriptorSetLayoutBinding layout_bindings[] = {
		{
			.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.binding         = 0,
			.stageFlags      = VK_SHADER_STAGE_VERTEX_BIT,
		},
	};

	VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = LENGTH(layout_bindings),
		.pBindings    = layout_bindings,
	};

	_VK(vkCreateDescriptorSetLayout(qvk.device, &layout_info, NULL, &desc_set_layout_sbo));
	ATTACH_LABEL_VARIABLE(desc_set_layout_sbo, DESCRIPTOR_SET_LAYOUT);

	VkDescriptorPoolSize pool_size = {
		.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = MAX_FRAMES_IN_FLIGHT,
	};

	VkDescriptorPoolCreateInfo pool_info = {
		.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.poolSizeCount = 1,
		.pPoolSizes    = &pool_size,
		.maxSets       = MAX_FRAMES_IN_FLIGHT,
	};

	_VK(vkCreateDescriptorPool(qvk.device, &pool_info, NULL, &desc_pool_sbo));
	ATTACH_LABEL_VARIABLE(desc_pool_sbo, DESCRIPTOR_POOL);

	VkDescriptorSetLayoutBinding layout_bindings_ubo[] = {
		{
			.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.binding         = 2,
			.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	VkDescriptorSetLayoutCreateInfo layout_info_ubo = {
		.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = LENGTH(layout_bindings_ubo),
		.pBindings    = layout_bindings_ubo,
	};

	_VK(vkCreateDescriptorSetLayout(qvk.device, &layout_info_ubo, NULL, &desc_set_layout_ubo));
	ATTACH_LABEL_VARIABLE(desc_set_layout_ubo, DESCRIPTOR_SET_LAYOUT);

	VkDescriptorPoolSize pool_size_ubo = {
		.type            = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = MAX_FRAMES_IN_FLIGHT,
	};

	VkDescriptorPoolCreateInfo pool_info_ubo = {
		.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.poolSizeCount = 1,
		.pPoolSizes    = &pool_size_ubo,
		.maxSets       = MAX_FRAMES_IN_FLIGHT,
	};

	_VK(vkCreateDescriptorPool(qvk.device, &pool_info_ubo, NULL, &desc_pool_ubo));
	ATTACH_LABEL_VARIABLE(desc_pool_ubo, DESCRIPTOR_POOL);

	VkDescriptorSetLayoutBinding layout_binding_final_blit[] = {
		{
			.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.binding         = 0,
			.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.binding         = 1,
			.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.binding         = 2,
			.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	VkDescriptorSetLayoutCreateInfo layout_info_final_blit = {
		.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = LENGTH(layout_binding_final_blit),
		.pBindings    = layout_binding_final_blit,
	};

	_VK(vkCreateDescriptorSetLayout(qvk.device, &layout_info_final_blit, NULL, &desc_set_layout_final_blit));
	ATTACH_LABEL_VARIABLE(desc_set_layout_final_blit, DESCRIPTOR_SET_LAYOUT);

	VkDescriptorPoolSize pool_size_final_blit[] = {
		{
			.type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = MAX_FRAMES_IN_FLIGHT * FINAL_BLIT_SETS_PER_FRAME,
		},
		{
			.type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = MAX_FRAMES_IN_FLIGHT * FINAL_BLIT_SETS_PER_FRAME,
		},
		{
			.type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = MAX_FRAMES_IN_FLIGHT * FINAL_BLIT_SETS_PER_FRAME,
		},
	};

	VkDescriptorPoolCreateInfo pool_info_final_blit = {
		.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.poolSizeCount = LENGTH(pool_size_final_blit),
		.pPoolSizes    = pool_size_final_blit,
		.maxSets       = MAX_FRAMES_IN_FLIGHT * FINAL_BLIT_SETS_PER_FRAME,
	};

	_VK(vkCreateDescriptorPool(qvk.device, &pool_info_final_blit, NULL, &desc_pool_final_blit));
	ATTACH_LABEL_VARIABLE(desc_pool_final_blit, DESCRIPTOR_POOL);

	VkDescriptorSetAllocateInfo descriptor_set_alloc_info = {
		.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool     = desc_pool_sbo,
		.descriptorSetCount = 1,
		.pSetLayouts        = &desc_set_layout_sbo,
	};

	VkDescriptorSetAllocateInfo descriptor_set_alloc_info_ubo = {
		.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool     = desc_pool_ubo,
		.descriptorSetCount = 1,
		.pSetLayouts        = &desc_set_layout_ubo,
	};

	VkDescriptorSetAllocateInfo descriptor_set_alloc_info_final_blit = {
		.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool     = desc_pool_final_blit,
		.descriptorSetCount = 1,
		.pSetLayouts        = &desc_set_layout_final_blit,
	};

	for(int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
		_VK(vkAllocateDescriptorSets(qvk.device, &descriptor_set_alloc_info, desc_set_sbo + i));
		BufferResource_t *sbo = buf_stretch_pic_queue + i;

		VkDescriptorBufferInfo buf_info = {
			.buffer = sbo->buffer,
			.offset = 0,
			.range  = sizeof(stretch_pic_queue),
		};

		VkWriteDescriptorSet output_buf_write = {
			.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet          = desc_set_sbo[i],
			.dstBinding      = 0,
			.dstArrayElement = 0,
			.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.pBufferInfo     = &buf_info,
		};

		vkUpdateDescriptorSets(qvk.device, 1, &output_buf_write, 0, NULL);

		_VK(vkAllocateDescriptorSets(qvk.device, &descriptor_set_alloc_info_ubo, desc_set_ubo + i));
		BufferResource_t *ubo = buf_ubo + i;

		VkDescriptorBufferInfo buf_info_ubo = {
			.buffer = ubo->buffer,
			.offset = 0,
			.range  = sizeof(StretchPic_UBO_t),
		};

		VkWriteDescriptorSet output_buf_write_ubo = {
			.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet          = desc_set_ubo[i],
			.dstBinding      = 2,
			.dstArrayElement = 0,
			.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.pBufferInfo     = &buf_info_ubo,
		};

		vkUpdateDescriptorSets(qvk.device, 1, &output_buf_write_ubo, 0, NULL);

		for (int slot = 0; slot < FINAL_BLIT_SETS_PER_FRAME; ++slot) {
			_VK(vkAllocateDescriptorSets(qvk.device,
				&descriptor_set_alloc_info_final_blit,
				desc_set_final_blit + i * FINAL_BLIT_SETS_PER_FRAME + slot));
		}
	}
	return VK_SUCCESS;
}

VkResult
vkpt_draw_destroy(void)
{
	LOG_FUNC();
	for(int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
		buffer_destroy(buf_stretch_pic_queue + i);
		buffer_destroy(buf_ubo + i);
	}
	vkDestroyDescriptorPool(qvk.device, desc_pool_sbo, NULL);
	vkDestroyDescriptorSetLayout(qvk.device, desc_set_layout_sbo, NULL);
	vkDestroyDescriptorPool(qvk.device, desc_pool_ubo, NULL);
	vkDestroyDescriptorSetLayout(qvk.device, desc_set_layout_ubo, NULL);
	vkDestroyDescriptorPool(qvk.device, desc_pool_final_blit, NULL);
	vkDestroyDescriptorSetLayout(qvk.device, desc_set_layout_final_blit, NULL);

	return VK_SUCCESS;
}

VkResult
vkpt_draw_destroy_pipelines(void)
{
	LOG_FUNC();
	for(int i = 0; i < STRETCH_PIC_NUM_PIPELINES; i++) {
		vkDestroyPipeline(qvk.device, pipeline_stretch_pic[i], NULL);
		vkDestroyPipeline(qvk.device, pipeline_stretch_pic_alpha_ui[i], NULL);
	}
	for(int i = 0; i < FINAL_BLIT_NUM_PIPELINES; i++) {
		vkDestroyPipeline(qvk.device, pipeline_final_blit[i], NULL);
	}
	vkDestroyPipeline(qvk.device, pipeline_temporal_debug, NULL);
	vkDestroyPipelineLayout(qvk.device, pipeline_layout_stretch_pic, NULL);
	vkDestroyPipelineLayout(qvk.device, pipeline_layout_final_blit, NULL);
	for(int i = 0; i < qvk.num_swap_chain_images; i++) {
		vkDestroyFramebuffer(qvk.device, framebuffer_stretch_pic[i], NULL);
	}
	free(framebuffer_stretch_pic);
	framebuffer_stretch_pic = NULL;
	for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		vkDestroyFramebuffer(qvk.device, framebuffer_alpha_ui[i], NULL);
		framebuffer_alpha_ui[i] = VK_NULL_HANDLE;
		vkpt_destroy_lazy_image(alpha_ui_images + i);
	}

	vkDestroyRenderPass(qvk.device, render_pass_stretch_pic, NULL);
	vkDestroyRenderPass(qvk.device, render_pass_alpha_ui, NULL);
	render_pass_stretch_pic = VK_NULL_HANDLE;
	render_pass_alpha_ui = VK_NULL_HANDLE;
	
	return VK_SUCCESS;
}

VkResult
vkpt_draw_create_pipelines(void)
{
	LOG_FUNC();

	create_render_pass();

	assert(desc_set_layout_sbo);
	VkDescriptorSetLayout desc_set_layouts[] = {
		desc_set_layout_sbo, qvk.desc_set_layout_textures, desc_set_layout_ubo
	};
	CREATE_PIPELINE_LAYOUT(qvk.device, &pipeline_layout_stretch_pic, 
		.setLayoutCount = LENGTH(desc_set_layouts),
		.pSetLayouts    = desc_set_layouts
	);

	VkPushConstantRange push_constant_range_final_blit = {
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset     = 0,
		.size       = sizeof(FinalBlitPushConstants_t)
	};

	VkDescriptorSetLayout desc_set_layouts_final_blit[] = {
		qvk.desc_set_layout_ubo, desc_set_layout_final_blit
	};
	CREATE_PIPELINE_LAYOUT(qvk.device, &pipeline_layout_final_blit,
		.setLayoutCount = LENGTH(desc_set_layouts_final_blit),
		.pSetLayouts = desc_set_layouts_final_blit,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_constant_range_final_blit
	);

	VkSpecializationMapEntry specEntries[] = {
		{ .constantID = 0, .offset = 0, .size = sizeof(uint32_t) }
	};

	// "HDR display" flag
	uint32_t spec_data[] = {
		0,
		1,
	};

	VkSpecializationInfo specInfo_SDR = {.mapEntryCount = 1, .pMapEntries = specEntries, .dataSize = sizeof(uint32_t), .pData = &spec_data[0]};
	VkSpecializationInfo specInfo_HDR = {.mapEntryCount = 1, .pMapEntries = specEntries, .dataSize = sizeof(uint32_t), .pData = &spec_data[1]};

	VkPipelineShaderStageCreateInfo shader_info_SDR[] = {
		SHADER_STAGE(QVK_MOD_STRETCH_PIC_VERT, VK_SHADER_STAGE_VERTEX_BIT),
		SHADER_STAGE_SPEC(QVK_MOD_STRETCH_PIC_FRAG, VK_SHADER_STAGE_FRAGMENT_BIT, &specInfo_SDR)
	};

	VkPipelineShaderStageCreateInfo shader_info_HDR[] = {
		SHADER_STAGE(QVK_MOD_STRETCH_PIC_VERT, VK_SHADER_STAGE_VERTEX_BIT),
		SHADER_STAGE_SPEC(QVK_MOD_STRETCH_PIC_FRAG, VK_SHADER_STAGE_FRAGMENT_BIT, &specInfo_HDR)
	};

	VkPipelineVertexInputStateCreateInfo vertex_input_info = {
		.sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount   = 0,
		.pVertexBindingDescriptions      = NULL,
		.vertexAttributeDescriptionCount = 0,
		.pVertexAttributeDescriptions    = NULL,
	};

	VkPipelineInputAssemblyStateCreateInfo input_assembly_info = {
		.sType                  = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology               = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
		.primitiveRestartEnable = VK_FALSE,
	};

	VkViewport viewport = {
		.x        = 0.0f,
		.y        = 0.0f,
		.width    = (float) vkpt_draw_get_extent().width,
		.height   = (float) vkpt_draw_get_extent().height,
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};

	VkRect2D scissor = {
		.offset = { 0, 0 },
		.extent = vkpt_draw_get_extent(),
	};

	VkPipelineViewportStateCreateInfo viewport_state = {
		.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.pViewports    = &viewport,
		.scissorCount  = 1,
		.pScissors     = &scissor,
	};

	VkPipelineRasterizationStateCreateInfo rasterizer_state = {
		.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable        = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE, /* skip rasterizer */
		.polygonMode             = VK_POLYGON_MODE_FILL,
		.lineWidth               = 1.0f,
		.cullMode                = VK_CULL_MODE_BACK_BIT,
		.frontFace               = VK_FRONT_FACE_CLOCKWISE,
		.depthBiasEnable         = VK_FALSE,
		.depthBiasConstantFactor = 0.0f,
		.depthBiasClamp          = 0.0f,
		.depthBiasSlopeFactor    = 0.0f,
	};

	VkPipelineMultisampleStateCreateInfo multisample_state = {
		.sType                 = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.sampleShadingEnable   = VK_FALSE,
		.rasterizationSamples  = VK_SAMPLE_COUNT_1_BIT,
		.minSampleShading      = 1.0f,
		.pSampleMask           = NULL,
		.alphaToCoverageEnable = VK_FALSE,
		.alphaToOneEnable      = VK_FALSE,
	};

	VkPipelineColorBlendAttachmentState color_blend_attachment = {
		.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT
			                 | VK_COLOR_COMPONENT_G_BIT
			                 | VK_COLOR_COMPONENT_B_BIT
			                 | VK_COLOR_COMPONENT_A_BIT,
		.blendEnable         = VK_TRUE,
		.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
		.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
		.colorBlendOp        = VK_BLEND_OP_ADD,
		.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
		.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
		.alphaBlendOp        = VK_BLEND_OP_ADD,
	};

	VkPipelineColorBlendStateCreateInfo color_blend_state = {
		.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.logicOpEnable   = VK_FALSE,
		.logicOp         = VK_LOGIC_OP_COPY,
		.attachmentCount = 1,
		.pAttachments    = &color_blend_attachment,
		.blendConstants  = { 0.0f, 0.0f, 0.0f, 0.0f },
	};

	VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount          = LENGTH(shader_info_SDR),

		.pVertexInputState   = &vertex_input_info,
		.pInputAssemblyState = &input_assembly_info,
		.pViewportState      = &viewport_state,
		.pRasterizationState = &rasterizer_state,
		.pMultisampleState   = &multisample_state,
		.pDepthStencilState  = NULL,
		.pColorBlendState    = &color_blend_state,
		.pDynamicState       = NULL,
		
		.layout              = pipeline_layout_stretch_pic,
		.renderPass          = render_pass_stretch_pic,
		.subpass             = 0,

		.basePipelineHandle  = VK_NULL_HANDLE,
		.basePipelineIndex   = -1,
	};

	pipeline_info.pStages = shader_info_SDR;
	_VK(vkCreateGraphicsPipelines(qvk.device, VK_NULL_HANDLE, 1, &pipeline_info, NULL, &pipeline_stretch_pic[STRETCH_PIC_SDR]));
	ATTACH_LABEL_VARIABLE(pipeline_stretch_pic[STRETCH_PIC_SDR], PIPELINE);

	pipeline_info.pStages = shader_info_HDR;
	_VK(vkCreateGraphicsPipelines(qvk.device, VK_NULL_HANDLE, 1, &pipeline_info, NULL, &pipeline_stretch_pic[STRETCH_PIC_HDR]));
	ATTACH_LABEL_VARIABLE(pipeline_stretch_pic[STRETCH_PIC_HDR], PIPELINE);

	/* Premultiplied RGB makes the subsequent compositor a single stable
	 * `ui.rgb + scene.rgb * (1 - ui.a)` operation. Unlike the swapchain path,
	 * alpha itself must retain source coverage rather than source-alpha squared. */
	color_blend_attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
	pipeline_info.renderPass = render_pass_alpha_ui;
	pipeline_info.pStages = shader_info_SDR;
	_VK(vkCreateGraphicsPipelines(qvk.device, VK_NULL_HANDLE, 1, &pipeline_info,
		NULL, &pipeline_stretch_pic_alpha_ui[STRETCH_PIC_SDR]));
	ATTACH_LABEL_VARIABLE(pipeline_stretch_pic_alpha_ui[STRETCH_PIC_SDR], PIPELINE);
	pipeline_info.pStages = shader_info_HDR;
	_VK(vkCreateGraphicsPipelines(qvk.device, VK_NULL_HANDLE, 1, &pipeline_info,
		NULL, &pipeline_stretch_pic_alpha_ui[STRETCH_PIC_HDR]));
	ATTACH_LABEL_VARIABLE(pipeline_stretch_pic_alpha_ui[STRETCH_PIC_HDR], PIPELINE);

	/* Final blit always writes opaque scene pixels; restore the conventional
	 * attachment state before creating it. */
	color_blend_attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
	pipeline_info.renderPass = render_pass_stretch_pic;


	VkSpecializationMapEntry final_blit_spec_entries[] = {
		{ .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
		{ .constantID = 1, .offset = 4, .size = sizeof(uint32_t) }
	};

	pipeline_info.layout = pipeline_layout_final_blit;
	for (int i = 0; i < FINAL_BLIT_NUM_PIPELINES; i++) {
		uint32_t final_blit_spec_data[2] = {(i & FINAL_BLIT_FILTERED) ? 1 : 0, (i & FINAL_BLIT_WARPED) ? 1 : 0};
		VkSpecializationInfo spec_info_final_blit = {.mapEntryCount = LENGTH(final_blit_spec_entries), .pMapEntries = final_blit_spec_entries, .dataSize = sizeof(uint32_t) * 2, .pData = final_blit_spec_data};

		VkPipelineShaderStageCreateInfo shader_info_final_blit[] = {
			SHADER_STAGE(QVK_MOD_FINAL_BLIT_VERT, VK_SHADER_STAGE_VERTEX_BIT),
			SHADER_STAGE_SPEC(QVK_MOD_FINAL_BLIT_FRAG, VK_SHADER_STAGE_FRAGMENT_BIT, &spec_info_final_blit)
		};

		pipeline_info.pStages = shader_info_final_blit;
		_VK(vkCreateGraphicsPipelines(qvk.device, VK_NULL_HANDLE, 1, &pipeline_info, NULL, &pipeline_final_blit[i]));
		ATTACH_LABEL_VARIABLE(pipeline_final_blit[i], PIPELINE);
	}

	VkPipelineShaderStageCreateInfo shader_info_temporal_debug[] = {
		SHADER_STAGE(QVK_MOD_FINAL_BLIT_VERT, VK_SHADER_STAGE_VERTEX_BIT),
		SHADER_STAGE(QVK_MOD_TEMPORAL_DEBUG_FRAG, VK_SHADER_STAGE_FRAGMENT_BIT)
	};
	pipeline_info.pStages = shader_info_temporal_debug;
	_VK(vkCreateGraphicsPipelines(qvk.device, VK_NULL_HANDLE, 1, &pipeline_info,
		NULL, &pipeline_temporal_debug));
	ATTACH_LABEL_VARIABLE(pipeline_temporal_debug, PIPELINE);

	framebuffer_stretch_pic = malloc(qvk.num_swap_chain_images * sizeof(*framebuffer_stretch_pic));
	for(int i = 0; i < qvk.num_swap_chain_images; i++) {
		VkImageView attachments[] = {
			qvk.swap_chain_image_views[i]
		};

		VkFramebufferCreateInfo fb_create_info = {
			.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
			.renderPass      = render_pass_stretch_pic,
			.attachmentCount = 1,
			.pAttachments    = attachments,
			.width           = vkpt_draw_get_extent().width,
			.height          = vkpt_draw_get_extent().height,
			.layers          = 1,
		};

		_VK(vkCreateFramebuffer(qvk.device, &fb_create_info, NULL, framebuffer_stretch_pic + i));
		ATTACH_LABEL_VARIABLE(framebuffer_stretch_pic[i], FRAMEBUFFER);
	}

	return VK_SUCCESS;
}

VkResult
vkpt_draw_clear_stretch_pics(void)
{
	num_stretch_pics = 0;
	stretch_pic_queue_uploaded = false;
	return VK_SUCCESS;
}

VkResult
vkpt_draw_submit_stretch_pics_ex(VkCommandBuffer cmd_buf, bool preserve_queue)
{
	if (num_stretch_pics == 0)
		return VK_SUCCESS;

	/* A generated and real present replay exactly the same queued UI. Upload
	 * once, then only record the second draw: host-writing the per-frame buffer
	 * while the generated submission reads it is a Vulkan data race. */
	if (!stretch_pic_queue_uploaded) {
		BufferResource_t *buf_spq = buf_stretch_pic_queue + qvk.current_frame_index;
		StretchPic_t *spq_dev = (StretchPic_t *) buffer_map(buf_spq);
		memcpy(spq_dev, stretch_pic_queue, sizeof(StretchPic_t) * num_stretch_pics);
		buffer_unmap(buf_spq);

		BufferResource_t *ubo_res = buf_ubo + qvk.current_frame_index;
		StretchPic_UBO_t *ubo = (StretchPic_UBO_t *) buffer_map(ubo_res);
		ubo->hdr_color_scale = cvar_ui_hdr_nits->value * 0.0125;
		ubo->tm_hdr_saturation_scale = cvar_tm_hdr_saturation_scale->value;
		buffer_unmap(ubo_res);
		stretch_pic_queue_uploaded = true;
	}

	VkRenderPassBeginInfo render_pass_info = {
		.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass        = render_pass_stretch_pic,
		.framebuffer       = framebuffer_stretch_pic[qvk.current_swap_chain_image_index],
		.renderArea.offset = { 0, 0 },
		.renderArea.extent = vkpt_draw_get_extent()
	};

	VkDescriptorSet desc_sets[] = {
		desc_set_sbo[qvk.current_frame_index],
		qvk_get_current_desc_set_textures(),
		desc_set_ubo[qvk.current_frame_index],
	};

	vkCmdBeginRenderPass(cmd_buf, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
			pipeline_layout_stretch_pic, 0, LENGTH(desc_sets), desc_sets, 0, 0);
	vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_stretch_pic[qvk.surf_is_hdr ? STRETCH_PIC_HDR : STRETCH_PIC_SDR]);
	vkCmdDraw(cmd_buf, 4, num_stretch_pics, 0, 0);
	vkCmdEndRenderPass(cmd_buf);

	if (!preserve_queue) {
		num_stretch_pics = 0;
		stretch_pic_queue_uploaded = false;
	}
	return VK_SUCCESS;
}

VkResult
vkpt_draw_submit_stretch_pics(VkCommandBuffer cmd_buf)
{
	return vkpt_draw_submit_stretch_pics_ex(cmd_buf, false);
}

VkResult
vkpt_draw_prepare_alpha_ui_texture(void)
{
	const uint32_t frame_index = qvk.current_frame_index;
	vkpt_lazy_image_t *alpha_ui = alpha_ui_images + frame_index;

	/* Most sessions never enable analytical FG. Allocate a slot's UI target
	 * only on its first generated/real pair; the ordinary frame fence ensures a
	 * reused slot is no longer sampled before this function is called again. */
	if (!alpha_ui->image) {
		VkResult result = vkpt_prepare_lazy_image(alpha_ui,
			(int)vkpt_draw_get_extent().width, (int)vkpt_draw_get_extent().height,
			VK_FORMAT_R16G16B16A16_SFLOAT, va("framegen alpha UI %u", frame_index));
		if (result != VK_SUCCESS)
			return result;
	}
	if (!framebuffer_alpha_ui[frame_index]) {
		VkImageView attachments[] = { alpha_ui->image_view };
		VkFramebufferCreateInfo alpha_ui_fb_info = {
			.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
			.renderPass = render_pass_alpha_ui,
			.attachmentCount = 1,
			.pAttachments = attachments,
			.width = vkpt_draw_get_extent().width,
			.height = vkpt_draw_get_extent().height,
			.layers = 1,
		};
		VkResult result = vkCreateFramebuffer(qvk.device, &alpha_ui_fb_info,
			NULL, framebuffer_alpha_ui + frame_index);
		if (result != VK_SUCCESS)
			return result;
		ATTACH_LABEL_VARIABLE(framebuffer_alpha_ui[frame_index], FRAMEBUFFER);
	}
	return VK_SUCCESS;
}

VkResult
vkpt_draw_submit_stretch_pics_to_alpha_texture(VkCommandBuffer cmd_buf)
{
	const uint32_t frame_index = qvk.current_frame_index;
	vkpt_lazy_image_t *alpha_ui = alpha_ui_images + frame_index;
	VkClearValue clear_value = { .color = {{0.0f, 0.0f, 0.0f, 0.0f}} };
	VkRenderPassBeginInfo render_pass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = render_pass_alpha_ui,
		.framebuffer = framebuffer_alpha_ui[frame_index],
		.renderArea.offset = { 0, 0 },
		.renderArea.extent = vkpt_draw_get_extent(),
		.clearValueCount = 1,
		.pClearValues = &clear_value,
	};

	if (!render_pass_alpha_ui || !framebuffer_alpha_ui[frame_index] ||
		!alpha_ui->image_view)
		return VK_ERROR_INITIALIZATION_FAILED;

	/* Use the existing per-slot upload buffer. This upload is deliberately
	 * performed once: both generated and real final blits sample the same UI. */
	if (num_stretch_pics && !stretch_pic_queue_uploaded) {
		BufferResource_t *buf_spq = buf_stretch_pic_queue + frame_index;
		StretchPic_t *spq_dev = (StretchPic_t *)buffer_map(buf_spq);
		memcpy(spq_dev, stretch_pic_queue, sizeof(StretchPic_t) * num_stretch_pics);
		buffer_unmap(buf_spq);

		BufferResource_t *ubo_res = buf_ubo + frame_index;
		StretchPic_UBO_t *ubo = (StretchPic_UBO_t *)buffer_map(ubo_res);
		ubo->hdr_color_scale = cvar_ui_hdr_nits->value * 0.0125;
		ubo->tm_hdr_saturation_scale = cvar_tm_hdr_saturation_scale->value;
		buffer_unmap(ubo_res);
		stretch_pic_queue_uploaded = true;
	}

	VkDescriptorSet desc_sets[] = {
		desc_set_sbo[frame_index], qvk_get_current_desc_set_textures(),
		desc_set_ubo[frame_index],
	};
	vkCmdBeginRenderPass(cmd_buf, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);
	if (num_stretch_pics) {
		vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
			pipeline_layout_stretch_pic, 0, LENGTH(desc_sets), desc_sets, 0, 0);
		vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
			pipeline_stretch_pic_alpha_ui[qvk.surf_is_hdr ?
				STRETCH_PIC_HDR : STRETCH_PIC_SDR]);
		vkCmdDraw(cmd_buf, 4, num_stretch_pics, 0, 0);
	}
	vkCmdEndRenderPass(cmd_buf);
	return VK_SUCCESS;
}

bool
vkpt_draw_get_alpha_ui_texture(VkptTemporalImage *out_image)
{
	const vkpt_lazy_image_t *ui_image = alpha_ui_images + qvk.current_frame_index;

	if (!out_image || !ui_image->image || !ui_image->image_view)
		return false;
	memset(out_image, 0, sizeof(*out_image));
	out_image->struct_size = sizeof(*out_image);
	out_image->flags = VKPT_TEMPORAL_RESOURCE_VALID |
		VKPT_TEMPORAL_RESOURCE_LINEAR | VKPT_TEMPORAL_RESOURCE_ALPHA_METADATA;
	out_image->image = ui_image->image;
	out_image->view = ui_image->image_view;
	out_image->format = VK_FORMAT_R16G16B16A16_SFLOAT;
	out_image->layout = VK_IMAGE_LAYOUT_GENERAL;
	out_image->allocation_extent = vkpt_draw_get_extent();
	out_image->valid_extent = vkpt_draw_get_extent();
	out_image->producer_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	out_image->producer_access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	out_image->usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_SAMPLED_BIT;
	out_image->queue_family_index = (uint32_t)qvk.queue_idx_graphics;
	out_image->value_scale = 1.0f;
	return true;
}

VkResult
vkpt_final_blit_with_descriptor_slot(VkCommandBuffer cmd_buf,
	unsigned int image_index, VkExtent2D extent, bool filtered, bool warped,
	unsigned int descriptor_slot, bool composite_alpha_ui)
{
	assert(descriptor_slot < FINAL_BLIT_SETS_PER_FRAME);
	VkDescriptorSet final_blit_set = desc_set_final_blit[
		qvk.current_frame_index * FINAL_BLIT_SETS_PER_FRAME + descriptor_slot];
	VkDescriptorImageInfo img_info_input = {
		.imageLayout = VK_IMAGE_LAYOUT_GENERAL,
		.imageView   = qvk.images_views[image_index],
		.sampler     = qvk.tex_sampler,
	};
	VkImageView debug_lines_view = vpkt_debugdraw_imageview();
	if (!debug_lines_view)
		debug_lines_view = qvk.images_views[VKPT_IMG_CLEAR];
	VkDescriptorImageInfo img_info_debug_lines = {
		.imageLayout = VK_IMAGE_LAYOUT_GENERAL,
		.imageView   = debug_lines_view,
		.sampler     = qvk.tex_sampler_nearest,
	};
	const vkpt_lazy_image_t *alpha_ui = alpha_ui_images + qvk.current_frame_index;
	VkDescriptorImageInfo img_info_alpha_ui = {
		.imageLayout = VK_IMAGE_LAYOUT_GENERAL,
		.imageView = composite_alpha_ui && alpha_ui->image_view
			? alpha_ui->image_view : qvk.images_views[VKPT_IMG_CLEAR],
		.sampler = qvk.tex_sampler,
	};
	VkWriteDescriptorSet elem_images[] = {
		{
			.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet          = final_blit_set,
			.dstBinding      = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo      = &img_info_input,
		},
		{
			.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet          = final_blit_set,
			.dstBinding      = 1,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo      = &img_info_debug_lines,
		},
		{
			.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet          = final_blit_set,
			.dstBinding      = 2,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo      = &img_info_alpha_ui,
		},
	};

	vkUpdateDescriptorSets(qvk.device, LENGTH(elem_images), elem_images, 0, NULL);

	VkRenderPassBeginInfo render_pass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = render_pass_stretch_pic,
		.framebuffer = framebuffer_stretch_pic[qvk.current_swap_chain_image_index],
		.renderArea.offset = { 0, 0 },
		.renderArea.extent = vkpt_draw_get_extent()
	};

	VkDescriptorSet desc_sets[] = {
		qvk.desc_set_ubo,
		final_blit_set
	};

	FinalBlitPushConstants_t push_constants = {
		.input_dimensions = {extent.width, extent.height},
		.temporal_debug_view = VKPT_TEMPORAL_DEBUG_OFF,
		.composite_alpha_ui = composite_alpha_ui ? 1u : 0u,
	};

	vkCmdBeginRenderPass(cmd_buf, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
		pipeline_layout_final_blit, 0, LENGTH(desc_sets), desc_sets, 0, 0);
	int pipeline_idx = (filtered ? FINAL_BLIT_FILTERED : 0) | (warped ? FINAL_BLIT_WARPED : 0);
	vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_final_blit[pipeline_idx]);
	vkCmdPushConstants(cmd_buf, pipeline_layout_final_blit,
		VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push_constants), &push_constants);
	vkCmdDraw(cmd_buf, 4, 1, 0, 0);
	vkCmdEndRenderPass(cmd_buf);

	return VK_SUCCESS;
}

static VkResult
vkpt_temporal_debug_blit_view_to_slot(VkCommandBuffer cmd_buf,
	VkImageView image_view, VkExtent2D extent, VkptTemporalDebugView view,
	unsigned int descriptor_slot)
{
	if (descriptor_slot >= FINAL_BLIT_SETS_PER_FRAME)
		return VK_ERROR_INITIALIZATION_FAILED;
	VkDescriptorSet final_blit_set = desc_set_final_blit[
		qvk.current_frame_index * FINAL_BLIT_SETS_PER_FRAME + descriptor_slot];
	VkDescriptorImageInfo img_info_input = {
		.imageLayout = VK_IMAGE_LAYOUT_GENERAL,
		.imageView = image_view,
		.sampler = qvk.tex_sampler,
	};
	VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = final_blit_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &img_info_input,
	};
	VkRenderPassBeginInfo render_pass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = render_pass_stretch_pic,
		.framebuffer = framebuffer_stretch_pic[qvk.current_swap_chain_image_index],
		.renderArea.offset = { 0, 0 },
		.renderArea.extent = vkpt_draw_get_extent(),
	};
	VkDescriptorSet desc_sets[] = { qvk.desc_set_ubo, final_blit_set };
	FinalBlitPushConstants_t push_constants = {
		.input_dimensions = { extent.width, extent.height },
		.temporal_debug_view = (uint32_t)view,
	};

	if (!image_view || view <= VKPT_TEMPORAL_DEBUG_OFF ||
		view > VKPT_TEMPORAL_DEBUG_FRAMEGEN_OUTPUT)
		return VK_ERROR_INITIALIZATION_FAILED;
	vkUpdateDescriptorSets(qvk.device, 1, &write, 0, NULL);
	/* The private FSR4 diagnostic views are produced by the immediately
	 * preceding compute graph and have no Q2RTX global-image transition. A
	 * conservative memory dependency keeps this presentation-only path valid
	 * for both those resources and the ordinary ray/compute temporal inputs. */
	VkMemoryBarrier debug_read_barrier = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
	};
	vkCmdPipelineBarrier(cmd_buf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &debug_read_barrier,
		0, NULL, 0, NULL);
	vkCmdBeginRenderPass(cmd_buf, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
		pipeline_layout_final_blit, 0, LENGTH(desc_sets), desc_sets, 0, 0);
	vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
		pipeline_temporal_debug);
	vkCmdPushConstants(cmd_buf, pipeline_layout_final_blit,
		VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push_constants), &push_constants);
	vkCmdDraw(cmd_buf, 4, 1, 0, 0);
	vkCmdEndRenderPass(cmd_buf);
	return VK_SUCCESS;
}

VkResult
vkpt_temporal_debug_blit_view(VkCommandBuffer cmd_buf, VkImageView image_view,
	VkExtent2D extent, VkptTemporalDebugView view)
{
	return vkpt_temporal_debug_blit_view_to_slot(cmd_buf, image_view, extent,
		view, FINAL_BLIT_DESCRIPTOR_SLOT_PRESENT);
}

VkResult
vkpt_temporal_debug_blit_for_screenshot(VkCommandBuffer cmd_buf,
	VkImageView image_view, VkExtent2D extent, VkptTemporalDebugView view)
{
	return vkpt_temporal_debug_blit_view_to_slot(cmd_buf, image_view, extent,
		view, FINAL_BLIT_DESCRIPTOR_SLOT_SCREENSHOT);
}

VkResult
vkpt_temporal_debug_blit(VkCommandBuffer cmd_buf, unsigned int image_index,
	VkExtent2D extent, VkptTemporalDebugView view)
{
	return vkpt_temporal_debug_blit_view(cmd_buf, qvk.images_views[image_index],
		extent, view);
}

VkResult
vkpt_final_blit(VkCommandBuffer cmd_buf, unsigned int image_index,
	VkExtent2D extent, bool filtered, bool warped)
{
	return vkpt_final_blit_with_descriptor_slot(cmd_buf, image_index, extent,
		filtered, warped, 0, false);
}

void R_SetClipRect_RTX(const clipRect_t *clip) 
{ 
	if (clip)
	{
		clip_enable = true;
		clip_rect = *clip;
	}
	else
	{
		clip_enable = false;
	}
}

void
R_ClearColor_RTX(void)
{
	draw.colors[0].u32 = U32_WHITE;
	draw.colors[1].u32 = U32_WHITE;
}

void
R_SetAlpha_RTX(float alpha)
{
    alpha = powf(fabsf(alpha), 0.4545f); // un-sRGB the alpha
	draw.colors[0].u8[3] = draw.colors[1].u8[3] = alpha * 255;
}

void
R_SetAlphaScale_RTX(float alpha)
{
	draw.alpha_scale = alpha;
}

void
R_SetColor_RTX(uint32_t color)
{
	draw.colors[0].u32   = color;
	draw.colors[1].u8[3] = draw.colors[0].u8[3];
}

void
R_LightPoint_RTX(const vec3_t origin, vec3_t light)
{
	VectorSet(light, 1, 1, 1);
}

void
R_SetScale_RTX(float scale)
{
	draw.scale = scale;
}

void
R_DrawStretchPic_RTX(int x, int y, int w, int h, qhandle_t pic)
{
	enqueue_stretch_pic(
		x,    y,    w,    h,
		0.0f, 0.0f, 1.0f, 1.0f,
		draw.colors[0].u32, pic);
}

void
R_DrawPic_RTX(int x, int y, qhandle_t pic)
{
	image_t *image = IMG_ForHandle(pic);
	R_DrawStretchPic(x, y, image->width, image->height, pic);
}

void
R_DrawStretchRaw_RTX(int x, int y, int w, int h)
{
	if(!qvk.raw_image)
		return;
	R_DrawStretchPic(x, y, w, h, qvk.raw_image - r_images);
}

void
R_UpdateRawPic_RTX(int pic_w, int pic_h, const uint32_t *pic)
{
	if(qvk.raw_image)
		R_UnregisterImage(qvk.raw_image - r_images);

	size_t raw_size = pic_w * pic_h * 4;
	byte *raw_data = Z_Malloc(raw_size);
	memcpy(raw_data, pic, raw_size);
	static int raw_id;
	qvk.raw_image = r_images + R_RegisterRawImage(va("**raw[%d]**", raw_id++), pic_w, pic_h, raw_data, IT_SPRITE, IF_SRGB);
}

void
R_DiscardRawPic_RTX(void)
{
	if(qvk.raw_image) {
		R_UnregisterImage(qvk.raw_image - r_images);
		qvk.raw_image = NULL;
	}
}

void R_DrawKeepAspectPic_RTX(int x, int y, int w, int h, qhandle_t pic)
{
    image_t *image = IMG_ForHandle(pic);

    if (image->flags & IF_SCRAP) {
        R_DrawStretchPic_RTX(x, y, w, h, pic);
        return;
    }

    float scale_w = w;
    float scale_h = h * image->aspect;
    float scale = max(scale_w, scale_h);

    float s = (1.0f - scale_w / scale) * 0.5f;
    float t = (1.0f - scale_h / scale) * 0.5f;

    enqueue_stretch_pic(x, y, w, h, s, t, 1.0f - s, 1.0f - t, draw.colors[0].u32, pic);
}

#define DIV64 (1.0f / 64.0f)

void
R_TileClear_RTX(int x, int y, int w, int h, qhandle_t pic)
{
	enqueue_stretch_pic(x, y, w, h,
		x * DIV64, y * DIV64, (x + w) * DIV64, (y + h) * DIV64,
		U32_WHITE, pic);
}

void
R_DrawFill8_RTX(int x, int y, int w, int h, int c)
{
	if(!w || !h)
		return;
	enqueue_stretch_pic(x, y, w, h, 0.0f, 0.0f, 1.0f, 1.0f,
		d_8to24table[c & 0xff], TEXNUM_WHITE);
}

void
R_DrawFill32_RTX(int x, int y, int w, int h, uint32_t color)
{
	if(!w || !h)
		return;
	enqueue_stretch_pic(x, y, w, h, 0.0f, 0.0f, 1.0f, 1.0f,
		color, TEXNUM_WHITE);
}

static inline void
draw_char(int x, int y, int flags, int c, qhandle_t font)
{
	if ((c & 127) == 32) {
		return;
	}

	if (flags & UI_ALTCOLOR) {
		c |= 0x80;
	}
	if (flags & UI_XORCOLOR) {
		c ^= 0x80;
	}

	float s = (c & 15) * 0.0625f;
	float t = (c >> 4) * 0.0625f;

	float eps = 1e-5f; /* fixes some ugly artifacts */

	enqueue_stretch_pic(x, y, CHAR_WIDTH, CHAR_HEIGHT,
		s + eps, t + eps, s + 0.0625f - eps, t + 0.0625f - eps,
		draw.colors[c >> 7].u32, font);
}

void
R_DrawChar_RTX(int x, int y, int flags, int c, qhandle_t font)
{
	draw_char(x, y, flags, c & 255, font);
}

int
R_DrawString_RTX(int x, int y, int flags, size_t maxlen, const char *s, qhandle_t font)
{
	while(maxlen-- && *s) {
		byte c = *s++;
		draw_char(x, y, flags, c, font);
		x += CHAR_WIDTH;
	}

	return x;
}

// vim: shiftwidth=4 noexpandtab tabstop=4 cindent

# SPDX-License-Identifier: MIT
# Verifies key scripts and headers documented in README.md and INTEGRATION_GUIDE.md
# exist inside the standalone UniversalScalers-Vulkan tree.

if(NOT DEFINED MODULE_DIR)
    message(FATAL_ERROR "MODULE_DIR is required")
endif()

set(REQUIRED_FILES
    "README.md"
    "INTEGRATION_GUIDE.md"
    "NOTICE.md"
    "CMakeLists.txt"
    "tools/extract_fsr412_vk.py"
    "tools/dlssnr/extract_model.sh"
    "tools/dlssnr/compile_dlssnr_shaders.py"
    "include/ffx_vk_all_scalers.h"
    "include/ffx_vk_dlss_nr.h"
    "include/ffx_vk_unified_sr.h"
    "include/ffx_vk_scaler_catalog.h"
    "include/ffx_vk_memory_utils.h"
    "include/ffx_vk_sgsr2.h"
    "include/ffx_vk_nis.h"
)

foreach(rel ${REQUIRED_FILES})
    if(NOT EXISTS "${MODULE_DIR}/${rel}")
        message(FATAL_ERROR "Documented standalone file missing from module tree: ${rel}")
    endif()
endforeach()

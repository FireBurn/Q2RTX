# SPDX-License-Identifier: MIT
# Verifies every public C/C++ header in include/ compiles cleanly on its own
# under strict C11 (for .h) and C++17 (for .h and .hpp), catching missing
# standard headers like <stdbool.h> or <stdint.h> even on newer compilers.

if(NOT DEFINED INCLUDE_DIR)
    message(FATAL_ERROR "INCLUDE_DIR is required")
endif()
if(NOT DEFINED C_COMPILER AND NOT DEFINED CXX_COMPILER)
    message(FATAL_ERROR "At least one compiler is required")
endif()

file(GLOB PUBLIC_C_HEADERS "${INCLUDE_DIR}/ffx_vk_*.h")
file(GLOB PUBLIC_CPP_HEADERS "${INCLUDE_DIR}/ffx_vk_*.hpp")

set(WORK_DIR "${CMAKE_CURRENT_BINARY_DIR}/header_check_tmp")
file(MAKE_DIRECTORY "${WORK_DIR}")

foreach(hdr ${PUBLIC_C_HEADERS})
    get_filename_component(name "${hdr}" NAME)
    if(C_COMPILER)
        set(src "${WORK_DIR}/check_${name}.c")
        set(obj "${WORK_DIR}/check_${name}.c.o")
        string(REGEX REPLACE "[^A-Za-z0-9_]" "_" sym "${name}")
        file(WRITE "${src}" "#include \"${name}\"\nint ffx_header_check_${sym}(void) { return 0; }\n")
        set(flags -std=c11 -c "${src}" -o "${obj}" -I "${INCLUDE_DIR}")
        if(VULKAN_INCLUDE_DIR)
            list(APPEND flags -I "${VULKAN_INCLUDE_DIR}")
        endif()
        if(NOT MSVC)
            list(APPEND flags -Wall -Wextra -Werror)
        endif()
        execute_process(
            COMMAND "${C_COMPILER}" ${flags}
            RESULT_VARIABLE rc
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
        )
        if(NOT rc EQUAL 0)
            message(FATAL_ERROR "C11 standalone header check failed for ${name}:\n${out}\n${err}")
        endif()
    endif()
    if(CXX_COMPILER)
        string(REGEX REPLACE "[^A-Za-z0-9_]" "_" sym "${name}")
        set(src "${WORK_DIR}/check_${name}.cpp")
        set(obj "${WORK_DIR}/check_${name}.cpp.o")
        file(WRITE "${src}" "#include \"${name}\"\nint ffx_header_check_${sym}() { return 0; }\n")
        set(flags -std=c++17 -c "${src}" -o "${obj}" -I "${INCLUDE_DIR}")
        if(VULKAN_INCLUDE_DIR)
            list(APPEND flags -I "${VULKAN_INCLUDE_DIR}")
        endif()
        if(NOT MSVC)
            list(APPEND flags -Wall -Wextra -Werror)
        endif()
        execute_process(
            COMMAND "${CXX_COMPILER}" ${flags}
            RESULT_VARIABLE rc
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
        )
        if(NOT rc EQUAL 0)
            message(FATAL_ERROR "C++17 standalone header check failed for ${name}:\n${out}\n${err}")
        endif()
    endif()
endforeach()

foreach(hdr ${PUBLIC_CPP_HEADERS})
    get_filename_component(name "${hdr}" NAME)
    if(CXX_COMPILER)
        string(REGEX REPLACE "[^A-Za-z0-9_]" "_" sym "${name}")
        set(src "${WORK_DIR}/check_${name}.cpp")
        set(obj "${WORK_DIR}/check_${name}.cpp.o")
        file(WRITE "${src}" "#include \"${name}\"\nint ffx_header_check_${sym}() { return 0; }\n")
        set(flags -std=c++17 -c "${src}" -o "${obj}" -I "${INCLUDE_DIR}")
        if(VULKAN_INCLUDE_DIR)
            list(APPEND flags -I "${VULKAN_INCLUDE_DIR}")
        endif()
        if(NOT MSVC)
            list(APPEND flags -Wall -Wextra -Werror)
        endif()
        execute_process(
            COMMAND "${CXX_COMPILER}" ${flags}
            RESULT_VARIABLE rc
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
        )
        if(NOT rc EQUAL 0)
            message(FATAL_ERROR "C++17 standalone header check failed for ${name}:\n${out}\n${err}")
        endif()
    endif()
endforeach()

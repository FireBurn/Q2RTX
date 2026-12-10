# Third-party notices and distribution boundary

`LICENSE.txt` applies to the original portability layer, public headers,
examples, tests, and documentation in this project.

The `upstream/ffx-1.1.4/` and `upstream/ffx-2.3.0/` trees contain the pinned
FidelityFX SDK source subsets used to build FSR3 upscaling, Optical Flow, and
Frame Interpolation. Retain the copyright and MIT notices embedded in those
files. The complete SDK 1.1.4 MIT license is preserved at
`upstream/ffx-1.1.4/sdk/LICENSE.txt`; `UPSTREAM.md` records the exact SDK
revisions, source hashes, and the per-file license rule used for the SDK 2.3
subset.

This project does not vendor proprietary model binary weights, signed AMD DLLs,
or NVIDIA/Intel runtime libraries into the redistributable source tree.
Extraction tools (`tools/extract_fsr412_vk.py`, `tools/ffx_dxil/pack_dlss_model.py`,
`tools/ffx_dxil/pack_xess_model.py`) operate offline and produce local uncommitted
model/shader packages. All compute shaders (`shaders/dlss/`, `shaders/xess/`,
`shaders/fsr3/`, `shaders/sgsr2/`, `shaders/nis/`) and contracts provided in this
repository are clean-room or permissively licensed open-source implementations.

## Qualcomm Snapdragon Game Super Resolution 2 (SGSR 2) — BSD-3-Clause

The SGSR 2 compute implementation (`shaders/sgsr2/`, `include/ffx_vk_sgsr2.h`,
`src/ffx_vk_sgsr2.c`) derives from Qualcomm Innovation Center, Inc.'s SGSR 2:

Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.

## NVIDIA Image Scaling SDK v1.0.3 (NIS) — MIT

The NIS compute implementation (`shaders/nis/`, `include/ffx_vk_nis.h`,
`src/ffx_vk_nis.c`) derives from NVIDIA Image Scaling SDK v1.0.3:

Copyright(c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: MIT

## DLSS 5 Neural Rendering Compute Adaptation (`DLSSNR-AMD`) — MIT

The card-agnostic DLSS 5 Neural Rendering compute shaders (`shaders/dlssnr/`),
runtime/graph core (`src/dlssnr/`), and offline model extraction tools
(`tools/dlssnr/`) adapt work from `mochizuki0323/DLSSNR-AMD`
(`https://gitlab.com/mochizuki0323/DLSSNR-AMD`, commit
`94190508acf079c8aa330c7bd2d778fdc0ca24b9`):

Copyright (c) 2026 mochizuki0323
SPDX-License-Identifier: MIT

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Note: All adapted DLSS 5 Neural Rendering code originates exclusively from the
MIT-licensed `mochizuki0323/DLSSNR-AMD` repository and clean-room Wave32
software-MMA / bridge additions. No proprietary NVIDIA DLLs or `.bin` weights
are redistributed in this repository; users extract weights locally from their
own `nvngx_dlssnr.dll` via `tools/dlssnr/`.

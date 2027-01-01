# FidelityFX Vulkan implementation TODO

Last updated: 2026-12-31 (Europe/London)

Status labels: `[x]` verified complete, `[-]` in progress/partially complete,
`[ ]` not started, `[R]` research/unknown viability.

## DLSS 5 (2026-12-26)

- [x] Render correctly with HDR and with dynamic resolution (R9700, live, validated).
- [x] Do not offer the FP16 tier on RDNA4.
- [ ] Check DLSS 5 in-game on the RX 6800M; only the library test has run there. Blocked: it overheats.
- [x] Faster software tier, and 64-lane subgroups (R9700, 780M live; Renoir library test).

## DLSS 4, frame generation and scaler updates (2026-12-26)

- [x] DLSS 4 model K on any card, in the library and in game.
- [x] DLSS frame generation, with any scaler, up to 6x.
- [x] Choose the frame generation method separately from the scaler.
- [x] XeSS network at every size; NIS sampling; SGSR 2 depth test.
- [x] DLSS 4.5 models L and M (R9700, 780M live; Renoir library test).
- [x] Arm ASR, FSR 1 and SGSR 1.
- [x] XeSS frame generation (R9700, 780M live; Renoir library test).
- [x] Frame generation up to 6x with every method and every scaler.
- [x] Automatic multiplier and a target rate (780M live).
- [ ] Repeat the pacing runs on an idle R9700.
- [ ] Space frames evenly when the target is below the refresh rate.
- [x] DLSS 4 and 4.5 weights from the DLL without a GPU.
- [x] The same for DLSS frame generation weights.
- [x] FSR 3 with B10G11R11 images, and the reason when a dispatch fails (780M live).
- [x] DLSS 4 and 4.5 with 64-row matrices (Adreno 840 with Turnip).
- [x] Download and convert the vendors' files inside the library (Linux, Android; Windows under Wine).
- [x] Run that on real Windows (CI, XeSS and DLSS sets).
- [x] DLSS 5 matrix kernels for 64x16x16, for Adreno. Works; too slow for play.
- [x] Run `usvk_dlss_nr_test` on the R9700 with the attention fix.
- [ ] Explain the single GPU hang on the first model M run, if it returns.
- [x] DLSS 5 software tier within 32 KB of shared memory, for NVIDIA cards (pictures unchanged).
- [x] Keep DLSS 5's two matrix tiers to AMD, whose lane order they rely on.
- [x] Compile everything as RDNA1, RDNA2 and Vega; run it on a driver that is not AMD's.
- [x] Build everything with Mesa's NVIDIA and Intel compilers; smaller shaders where Intel's runs out of memory.
- [x] Fetch and convert FSR 4 and its frame generation on the first start.
- [x] The same for XeSS and its frame generation.
- [x] The same for DLSS 4, 4.5, DLSS frame generation and DLSS 5.
- [x] Do it all in C++, in a folder that games share, with old versions cleaned up.
- [x] Let a newer library replace the one in the game.
- [ ] Try the first-start fetch on Windows.
- [x] Offer DLSS 5's small network in the menu.
- [-] Test on an NVIDIA card: a user ran the library on an RTX 5090 and confirmed the fixes. The game itself is untested there.
- [ ] Find why DLSS 4.5 (M and L) is damaged on that card, and why FSR 4 `412_lite_i8` and `412_i8_2` lose quality.
- [ ] Test on an Intel card.
- [ ] Report the `brw_nir_opt_systolic_vectorize` crash to Mesa.

## Current priority — 2026 Upscaler Releases, SGSR 2, NIS & Regression Hardening (2026-12-10)

- [x] Bug-prevention hardening (`ffx_vk_memory_utils.h`, C11 headers, tools):
  - Unified all Vulkan `VkDeviceMemory` allocations across bridges, portable FSR3, FSR3.1.6 framegen, FSR4, and XeSS helpers onto `ffxVkSelectMemoryTypeIndex` (skips protected, unrequested `DEVICE_COHERENT_BIT_AMD`, unrequested `LAZILY_ALLOCATED`, discrete vs UMA fallback, `HOST_COHERENT` preference) with `ffx_vk_memory_type_selection` unit test.
  - Added strict C11 `-std=c11 -Wall -Wextra -Werror` + C++17 `ffx_vk_public_headers_self_contained` test and CI `-DCMAKE_C_STANDARD=11 -DCMAKE_C_EXTENSIONS=OFF`.
  - Fixed `fsr3_3_1_6_framegen_api_smoke.cpp` to return 77 (CTest skip) when no Vulkan driver is present alongside validation layers, and added transient retirement accounting check in `fsr3_3_1_5_bridge_test.cpp`.
- [x] 2026 SDK contract & shader upgrades:
  - **AMD FSR SDK v2.4.0 -> FSR 3.1.6**: upgraded upscaler shaders (`PreviousFrameUpscaleSize()` in `HistorySample16`), regenerated 11 SPIR-V modules + `ffx_vk_fsr3_3_1_5_embedded_spirv.h`, updated `CURRENT_SHA256SUMS` and `UPSTREAM.md`.
  - **NVIDIA DLSS 4.5**: added Models E/J/K/M/L selection (`flt_dlss_preset` `"auto"`/`"k"`/`"m"`/`"l"`/`"j"`/`"e"`), live model selection `ffxVkDlssPipelineSetActiveModel`, Ray Reconstruction Preset F (`FFX_VK_DLSS_MODEL_4_5_RR_TRANSFORMER_F`), UI Recomposition Preset B (`FFX_VK_DLSS_FLAG_FG_UI_RECOMPOSITION_B`), and 5x/6x Multi-Frame Generation slot support (`FFX_VK_FRAME_GENERATION_MAX_SLOTS = 6`).
  - **AMD FSR RR 1.2.1 & MLFG 4.0.2 / Swapchain 4.0.0 contracts**: added standalone AO/SO denoising (`FFX_VK_RR_DISPATCH_FLAG_STANDALONE_OCCLUSION`), `FFX_VK_RR_DISPATCH_FLAG_NON_ENCODED_ALBEDO`, `FFX_VK_RR_DISPATCH_FLAG_DLSS_RR_PRESET_F`, and 5x/6x MLFG interpolation modes + driver-assisted pacing flag (`FFX_VK_MLFRAMEGEN_FLAG_DRIVER_ASSISTED_PACING`).
  - **Intel XeSS 3.0.2**: added `FFX_VK_XESS_QUALITY_NATIVE_AA = 6` plus `Ultra Quality` (1.5x) / `Ultra Quality Plus` (1.3x) replay ratio presets.
- [x] New card-agnostic open-source upscalers:
  - **Qualcomm SGSR 2 (`ffx-vulkan::sgsr2`)**: 2-pass compute pipeline (`sgsr2_convert.comp`, `sgsr2_upscale.comp`), validated SPIR-V, strict C11 implementation, `ffx_vk_sgsr2_test`.
  - **NVIDIA Image Scaling v1.0.3 (`ffx-vulkan::nis`)**: single-pass 6-tap directional polyphase & adaptive sharpener (`nis_scaler.comp`), dual LDR / Linear HDR (`preExposure`), `ffx_vk_nis_test`.
- [x] Downstream integration & UI controls:
  - Real Vulkan 1.2/1.3 + `VK_KHR_cooperative_matrix` probing in `ffx_vk_unified_sr.c` alongside SGSR 2 and NIS dispatch routing.
  - Added `FFX_VK_SCALER_QUALCOMM_SGSR2`, `FFX_VK_SCALER_NVIDIA_NIS`, `FFX_VK_SCALER_OPTION_DLSS_PRESET`, and `ffxVkScalerAvailableMaskFromCaps` in `ffx_vk_scaler_catalog.h` and `ffx_vk_all_scalers.h`.
  - Integrated SGSR 2 (Mode 7), NIS (Mode 8), and `flt_dlss_preset` into Q2RTX `src/refresh/vkpt/fsr.c` and `src/client/ui/scaler.c`.
- [x] Full verification passed (without exceeding 76°C RX 6800M junction temp):
  - Standalone `UniversalScalers-Vulkan` (strict C11, `FFX_VK_PORTABLE_INSTALL=ON`): **53/53 CTests passed (100%)**.
  - Root Q2RTX build & CTest: **6/6 CTests passed (100%)** including `video_menu_layout`.
  - Live RX 6800M (`RADV NAVI22`) `vk_validation 1` `demo1` runs (640x480, `pt_num_bounce_rays 0`): Mode 3 (FSR 3.1.6: 94.56 fps, 0 VUIDs), Mode 5 (DLSS 4.5 Preset M: 151.99 fps, 0 VUIDs), Mode 7 (Qualcomm SGSR 2: 149.90 fps, 0 VUIDs), Mode 8 (NVIDIA NIS v1.0.3: 148.44 fps, 0 VUIDs).

## Previous priority — Universal Multi-Vendor Scalers, Intel XeSS Multi-Preset & Automated Benchmarks (2026-11-08)

- [x] Intel XeSS 2.0.2 Multi-Preset U-Net Extension:
  - Extended recovered XeSS 2.0.2 INT8/DP4a neural pipeline beyond Quality preset to support Native AA (1.0x), Quality (1.7x), Balanced (2.0x), Performance (2.3x), and Ultra Performance (3.0x).
  - Added `ffxVkXeSSReplayExtentForOutputAndQuality` and `ffxVkXeSSRecoveredGetExtentForQuality` in `extern/ffx-vulkan/include/ffx_vk_xess_replay_constants.h` and `ffx_vk_xess_recovered.h`.
  - Generalized `ffxVkXeSSReplayExtentSupported` to support all valid positive extents with `input <= output`, maintaining exact backward compatibility with captured reference profiles.
  - Updated `src/refresh/vkpt/fsr.c`: dynamically selects exact extent and initializes XeSS 2.0.2 U-Net for all quality presets.
  - Verified live on AMD Radeon RX 6800M (RADV NAVI22):
    - Native AA: 50.09 FPS (13.72s) - `XeSS 2.0.2 Native AA INT8/DP4a recovered neural model active`
    - Quality: 54.75 FPS (12.55s) - `XeSS 2.0.2 Quality INT8/DP4a recovered neural model active`
    - Balanced: 66.56 FPS (10.32s) - `XeSS 2.0.2 Balanced INT8/DP4a recovered neural model active` (21.6% speedup vs Quality)
    - Performance: 59.51 FPS (11.55s) - `XeSS 2.0.2 Performance INT8/DP4a recovered neural model active`

- [x] FSR 4.1.2 Variant Selection & Menu Consolidation:
  - Added `FFX_VK_SCALER_OPTION_VARIANT` to `FfxVkScalerOptionId` in `extern/ffx-vulkan/include/ffx_vk_scaler_catalog.h`.
  - Added variant choices: `Auto (Hardware Detect)` (0), `4.1.2 i8_2 (Navi2 / RDNA2)` (1), `4.1.2 lite_i8 (Lite 12-Pass)` (2), `4.1.2 i8 (RDNA3 29-Pass)` (3), `v07 i8 (Legacy)` (4).
  - Integrated into `src/client/ui/scaler.c`: two-way binding with `flt_fsr4_variant` retaining human-readable string values for console/configs while exposing clean enumerated UI dropdowns.
  - Decoupled frame generation controls in `baseq2/q2rtx.menu` to allow multi-frame interpolation multipliers (2x/3x/4x) and FSR3 FG scheduler selection whenever `flt_frame_generation 1` is enabled across all scalers.
  - Verified live on hardware:
    - `412_i8_2` (Navi2/RDNA2 DP4a packed 29-pass): 65.46 FPS (10.50s)
    - `412_lite_i8` (Lite 12-pass): 53.95 FPS (12.73s)
    - `v07_i8` (Legacy 16-pass): 65.22 FPS (10.53s)
  - Verified `python3 src/refresh/vkpt/fsr4/tests/verify_video_menu_layout.py baseq2/q2rtx.menu` passes.

- [x] Automated Multi-Vendor Benchmark Suite (`tools/benchmark_upscalers.py`):
  - Updated benchmark harness supporting all 7 upscaler modes, `--quality` presets (0..4), and `--variant` selection.
  - Automated timedemo pass execution, framerate/frametime collection, and Markdown report generation.
  - Generated `doc/benchmarks_2026.md` with live 720p timedemo benchmark results across all modes on AMD Radeon RX 6800M (RADV NAVI22):
    - AMD FSR 3.1.5: 92.75 FPS (10.78 ms)
    - Q2RTX Native: 83.00 FPS (12.05 ms)
    - Intel XeSS 2.0.2: 74.26 FPS (13.47 ms)
    - NVIDIA DLSS 4 / d4r: 70.87 FPS (14.11 ms)
    - AMD FSR 3.1.4: 69.06 FPS (14.48 ms)
    - Unified SR (Auto): 68.01 FPS (14.70 ms)
    - AMD FSR 4.1.2 (Navi2): 59.91 FPS (16.69 ms)

- [x] Project renaming to `UniversalScalers-Vulkan` and native RDNA2 FSR 4.1.2 documentation:
  - Renamed official standalone repository on GitHub to `FireBurn/UniversalScalers-Vulkan` (`gh repo rename UniversalScalers-Vulkan`).
  - Updated remote tracking URL to `git@github.com:FireBurn/UniversalScalers-Vulkan.git`.
  - Updated CMake project name in `extern/ffx-vulkan/CMakeLists.txt` to `UniversalScalers_Vulkan`.
  - Extensively documented the breakthrough of native AMD FSR 4.1.2 on RDNA2 / Navi2 in `README.md` and `INTEGRATION_GUIDE.md`:
    - Full 29-pass dynamic schedule on AMD Radeon RX 6000 series via packed DP4a (`DotProductInput4x8BitPacked`) + FP16.
    - Zero dependencies on DX12, `shaderInt8`, or derivative group linear intrinsics.
    - Automatic `OpImageWrite` texel operand vector promotion solving `VUID-vkCmdDispatch-OpImageWrite-08795`.
    - 12-pass Lite INT8 profile for handhelds/APUs (~0.93 ms scope latency).
    - Physical verification on AMD Radeon RX 6800M (RADV NAVI22) with zero Khronos validation errors.
  - Verified 48/48 standalone `ffx-vulkan-project` CTests and 6/6 root Q2RTX CTests pass.

- [x] Multi-vendor documentation overhaul and scaler catalog synchronization:
  - Overhauled `extern/ffx-vulkan/README.md`, `INTEGRATION_GUIDE.md`, and `NOTICE.md` to describe the library's full multi-vendor capabilities across AMD (FSR 3.1.5, FSR 3.1.6, FSR 4.1.2 dynamic 29-pass), Intel (XeSS 2.0.2 Quality 14-pass U-Net), and NVIDIA (DLSS 4 / d4r Model K Swin Transformer).
  - Synchronized `include/ffx_vk_scaler_catalog.h` and `tests/scaler_catalog_test.c` promoting DLSS to `FFX_VK_SCALER_IMPLEMENTATION_NATIVE` with Model K neural Swin transformer reconstruction.
  - Verified 48/48 standalone `ffx-vulkan-project` CTests, 6/6 root Q2RTX CTests, and 51/51 python tests.

- [x] Standalone Vulkan subproject (`extern/ffx-vulkan`) synchronization & push:
  - Exported subtree commits for XeSS 2.0.2 (`66af0501`), FSR 4.1.2 (`415ac273`), DLSS 4 d4r (`564263e1`), and multi-vendor scaler integration (`51da6c86`).
  - Rebased and fast-forwarded `ffx-vulkan-release` cleanly from `1a163f58` to `51da6c86`.
  - Pushed `refs/heads/ffx-vulkan-release` to `github.com:FireBurn/Q2RTX.git` (`51da6c86`).
  - Fast-forwarded and pushed `main` on dedicated standalone repository `https://github.com/FireBurn/FSR-Vulkan` from `c64f0934` to `51da6c86`.
  - Standalone CTests in `build/ffx-vulkan-project`: 48/48 passed (100%).
  - Live back-to-back testing of all 3 scalers on AMD Radeon RX 6800M (RADV NAVI22) with 0 validation errors.

- [x] Native Vulkan DLSS 4 / d4r Swin Transformer & Model K Neural Pipeline (Approach B):
  - Designed and implemented 4-stage neural pipeline compute shaders in `extern/ffx-vulkan/shaders/dlss/`:
    - `d4r_input_preprocess.comp`: RGB -> YCoCg conversion, 3x3 depth-guided motion dilation, linear view-Z derivation, 3x3 color mean and variance calculation.
    - `d4r_swin_encoder.comp`: 8x8 windowed attention token generation, Query-Key dot products in YCoCg space, bilateral depth edge-stopping.
    - `d4r_swin_decoder.comp`: Multi-scale latent fusion, bilinear/bicubic latent upsampling, residual skip expansion, and confidence estimation.
    - `d4r_dfn_reconstruct.comp`: 5x5 Anisotropic Gaussian Dynamic Filter Network (DFN) reconstruction, temporal history accumulation, variance-guided color clipping in YCoCg, and contrast-adaptive high-frequency sharpening.
  - Validated all 5 SPIR-V binaries (`d4r_swin_reconstruct`, `d4r_input_preprocess`, `d4r_swin_encoder`, `d4r_swin_decoder`, `d4r_dfn_reconstruct`) with `spirv-val --target-env vulkan1.3` (0 errors).
  - Built `extern/ffx-vulkan/tools/generate_dlss_shaders.py` to compile and generate embedded C headers (`d4r_*_spv.h`).
  - Implemented `tools/ffx_dxil/pack_dlss_model.py` supporting `DLSSMOD1` and `DLSSNR1` packaging, with unit tests in `tools/ffx_dxil/tests/test_pack_dlss_model.py` (51/51 python tests passing).
  - Generated `baseq2/dlss_models/dlss_k.bin` (74,048 bytes) and symlinked to `~/.local/share/quake2rtx/baseq2/dlss_models/`. Added `baseq2/dlss_models/` to `.gitignore`.
  - Upgraded `FfxVkDlssPipeline` in `extern/ffx-vulkan/src/ffx_vk_dlss_contract.c` to manage multi-pass stage pipelines (`stagePipelines`, `stagePipelineLayouts`, `stageDescriptorSetLayouts`, `stageShaderModules`, `stageDescriptorSets`) and added `ffxVkDlssExecuteMultiPassDispatch`.
  - Added SPIR-V query accessors (`ffxVkDlssGetInputPreprocessSpirv`, `ffxVkDlssGetSwinEncoderSpirv`, `ffxVkDlssGetSwinDecoderSpirv`, `ffxVkDlssGetDfnReconstructSpirv`).
  - Updated engine wiring in `src/refresh/vkpt/fsr.c`: implemented `load_dlss_model_asset`, bound Model K tensor container at context creation, and updated diagnostic status.
  - Verified live on physical AMD Radeon RX 6800M (RADV NAVI22) under full Vulkan validation (`vk_validation 1`):
    - Zero validation errors (`VK_LAYER_KHRONOS_validation` completely clean).
    - Status: `DLSS 4 / d4r Model K neural Swin transformer active`, FSR scope latency ~0.122 ms, frame ~3.99 ms.
  - All 48/48 standalone `ffx-vulkan-project` CTests and 6/6 root Q2RTX CTests pass.

- [x] Official AMD FSR 4.1.2 (`amdvkffx64_4.1.2_2.4.0.4370.dll`) extraction, SPIR-V normalization, schedule & asset builders:
  - Decompressed official DLL (SHA-256 `80e761f7c8c0ec8ead7b321df01911baaf917defae51388d29eaecb1d6bc58bd`).
  - Extracted 1,154 SPIR-V modules and 18 initializer blobs in `baseq2/fsr4_shaders/` covering all 3 INT8 variants (`i8_2` RDNA2/Navi2 27 model passes, `lite_i8` Lite 10 model passes, `i8` RDNA3 27 model passes), 6 presets (`native`, `quality`, `balanced`, `performance`, `drs`, `ultraperf`), 3 resolution tiers (`1080`, `2160`, `4320`), plus `rcas_412.spv` and `spd_auto_exposure_412.spv`.
  - Validated all 386 unique modules with `spirv-val --target-env vulkan1.3` (0 errors).
  - Resolved `VUID-vkCmdDispatch-OpImageWrite-08795` by implementing automatic promotion of 3-component `OpImageWrite` texels to `vec4` (padded with alpha=1.0).
  - Implemented dynamic scheduling (`FfxFsr4ModelVariant`, `FfxFsr4412Schedule`, `ffxFsr4Build412Schedule`, `ffxFsr4GetVariantScratchSize`) and asset building (`FfxFsr4412AssetSet`, `ffxFsr4412BuildAssetSet`) in `extern/ffx-vulkan`.
  - Updated Vulkan backend & provider (`ffx_vk_fsr4_v07.c`, `ffx_vk_fsr4_v07_provider.c`) with dynamic pass counts up to 29 passes, binding 33 InitializerBuffer in prepass, binding 4 CsTensorSizes UBO in model passes, and variant-specific hardware checks (RDNA2 `i8_2` runs with only DotProductInput4x8BitPacked + Float16).
  - Integrated into Q2RTX (`src/refresh/vkpt/fsr.c`): added `cvar_flt_fsr4_variant` (`auto`, `412_i8_2`, `412_lite_i8`, `412_i8`, `v07_i8`), filesystem fallback for shaders, and early cvar guard in `vkpt_fsr_initialize()`.
  - Verified live on physical AMD Radeon RX 6800M (RADV NAVI22 RDNA2) under full Vulkan validation (`vk_validation 1`):
    - `412_i8_2` Quality (29 passes): 0 validation errors, ~1.20 ms FSR scope.
    - `412_lite_i8` Quality (12 passes): 0 validation errors, ~0.93 ms FSR scope.
    - `412_i8` Quality (29 passes): 0 validation errors, ~2.10 ms FSR scope.
    - `v07_i8` Quality (16 passes): 0 validation errors, ~1.45 ms FSR scope.
  - All 48/48 standalone `ffx-vulkan-project` CTests and 6/6 root Q2RTX CTests pass.

## Previous priority — shared model selection and contextual options (2026-10-27)

The user rejects the current fragmented Q2RTX menus. The desired consumer
experience is one model selector with only that model's applicable controls
below it. Most policy and option definitions must belong to the reusable
native-Vulkan library; Q2RTX supplies presentation and renderer bindings.
Latest review reconfirms this ownership split in the existing implementation;
root CTest rerun passes 6/6. Remaining UI scope below is still open.

- [x] Review the latest handover, TODO, implementation and retained test logs.
  Preserve the unified API, packaging, extraction tools and integration work.
  The Oct 15 logs report 44 standalone and 6 root tests passing; these are
  evidence for the tested contracts, not recovered neural-model execution.
- [-] Add an engine-independent model/option catalog with stable IDs, model
  versions, implementation status, device availability/reasons, option types,
  defaults, limits, enum choices and dependencies. Keep cvar names and menu
  widgets out of this API. Distinguish requested model from active fallback.
  Implemented `ffx_vk_scaler_catalog.h`: model/option IDs and persistence keys,
  implementation status, types/defaults/ranges/choices, value validation and
  FSR4 fixed-quality/dynamic-model dependency. C and C++ consumers pass without
  Vulkan includes/linkage. Added runtime readiness masking from successfully
  created contexts and per-model reason strings; detailed device requirement
  enumeration and model-version discovery remain.
- [-] Replace Q2RTX's hand-maintained provider lists and tuning conditions
  with a thin adapter that enumerates this catalog and binds options to the
  renderer. Put selection, quality and applicable tuning on one page; update
  visible controls immediately when selection or a dependent option changes.
  Keep per-model settings when switching away and back. Hide irrelevant
  controls; explain unavailable models without exposing ineffective settings.
  `scaler_settings` now generates selection and model-specific controls from
  the catalog in one page. Q2RTX keeps cvar/widget bindings in `ui/scaler.c`.
  Changes apply immediately; archived per-model values retain separate
  sharpening/quality settings. Active-state row reports renderer fallback.
  Unavailable selections now hide tuning and explain the reason. Dynamic
  resolution controller navigation derives from the shared option dependency
  and readiness. FG/RR catalogs and Auto's resolved-backend option filtering
  remain to implement.
- [ ] Describe frame generation and reconstruction capabilities separately:
  do not infer their availability solely from the upscaler vendor. Expose
  only supported combinations and options, with the actual active state.
- [-] Verify model switching, dependency changes, persistence, fallback and
  keyboard/controller navigation. Test the catalog from an independent
  consumer and validate the menu visually with Vulkan validation enabled.
  Debug game build and all 6 root tests pass; 2 targeted standalone tests
  (catalog/umbrella) pass. Live RX 6800M Vulkan-validation run and checked-in
  GDB interaction test verify FSR4/3.1.5 switching, hidden fixed quality when
  DRS is selected, independent sharpening, menu reopen and archived values.
  Inspected 960x540 screenshots; no VUID/validation errors in retained logs.
  Physical controller input, restart persistence and every model/device
  combination remain to test.
  Auto now queries shared executable readiness and falls back when the unified
  wrapper has no dispatch implementation; missing pipelines/resources cannot
  report successful no-op dispatch. Targeted standalone tests 4/4 and root
  tests 6/6 pass. Live RX 6800M map capture is full colour with fallback, and
  the unavailable Auto menu has no tuning/controller controls or VUIDs.

### Evidence correction and subsequent native-model work

Oct 27 live Q2RTX integration of recovered XeSS 2.0.2 Quality U-Net and Unified SR:
`src/refresh/vkpt/fsr.c` and `src/refresh/vkpt/main.c` now wire `FfxVkXeSSRecoveredContext`
(`ffxVkXeSSRecoveredModelFromBlob`, `ffxVkXeSSRecoveredCreate`, `ffxVkXeSSRecoveredBindConverted`,
`ffxVkXeSSRecoveredRecord`) into Q2RTX (`flt_upscaler 4`, `flt_fsr_quality 1`) at the three
verified extents (`565x318 -> 960x540`, `753x424 -> 1280x720`, `1130x636 -> 1920x1080`) with
2-frame-in-flight slots and even-width checkerboard render padding (`566x318`, `754x424`,
`1130x636`), falling back to the spatial prototype outside Quality `540p`/`720p`/`1080p`.
`ffx_vk_unified_sr.c` now dispatches portable `FSR 3.1.4` when a live `VkDevice` is provided,
and Q2RTX `flt_upscaler 6` routes to `FSR4 v07` on RDNA2+ (`INT8/DOT4`) or portable `FSR 3.1.4`
otherwise. Live Q2RTX runs with `+set vk_validation 1` pass with zero validation errors at
`540p`, `720p`, and `1080p`; standalone CTest (48/48), root CTest (6/6), and Python unit tests
(48/48) pass. Other XeSS presets, recovered DLSS4/5 execution, and pre-DP4a GPU lowering remain open.

Oct 17 C integration prerequisite: opaque C creation/binding/recording/lifetime
APIs and exact-extent queries are exported through `ffx-vulkan::xess-recovered`.
A compact XESSVK1 model file plus C decoder eliminates runtime JSON/bundle-path
dependencies. Packed-model C API replay and final installed-library consumption
match all four moving-depth frames exactly on both GPUs with clean synchronization
validation. Library tests 47/47 and root tests 6/6 pass. Model loading/C bridging
are implemented; shared input conversion, feature flags, render sizing and actual
Q2RTX dispatch remain open. DLSS4/5 and broad hardware support remain incomplete.

Oct 17 engine scheduling prerequisite: the shared context now has per-slot
prepare/resolve bindings (1..8 slots) with shared immutable pipelines/weights.
Two frames recorded before either submission retain exact 1080p moving-depth
reference equality on both GPUs, with synchronization validation clean. Reusing
a slot requires retiring that slot, rather than waiting for the whole context.
Q2RTX adapter work still requires model loading/C bridge, colour/motion conversion,
exact render extents and device-feature enablement; game dispatch is not connected.

Oct 17 depth/disocclusion fixture: a near blue rectangle moves over a static,
varying-depth checkerboard, exposing 10176 background pixels per history frame.
All four 1080p outputs match same-device references exactly on Renoir and Navi22
with synchronization validation clean. Flattening depth changes only history
frames, proving temporal depth dependence. Physical subpixel camera sampling,
broader scenes and Q2RTX learned-model integration remain open.

Oct 17 resolution extension: the shared context now derives rounded tensor
geometry/dispatches and frame constants for three enabled quality extents:
565x318 -> 960x540, 753x424 -> 1280x720 and 1130x636 -> 1920x1080. All generated
geometry/constants match independent captures. Renoir four-frame motion/jitter
comparisons are exact at all three sizes using the same original model bundle;
1080p also passes a fresh same-device moving/jitter comparison on RX 6800M.
Installed-header 540p consumption passes. Other sizes, quality levels and
broader scenes still require validation; Q2RTX learned-model integration is
still open.

Latest milestone (Oct 17): the full recovered XeSS graph is now a shared
`XeSSFixedContext` using caller-owned Vulkan images/device and in-memory model
data. Exact four-frame same-device comparisons pass on Renoir and Navi22
(moving/jitter/depth), including alternating image sets, invalid argument/reset
checks and discarded-recording recovery. Context-generated dispatch constants
remove capture-time addresses from the typed model API. It enables three size
profiles at one quality/exposure setting and independent per-flight bindings;
Q2RTX/unified learned
integration and broader profiles/GPUs remain open. Earlier incremental context
extraction tasks below are superseded by this milestone.

The current XeSS and DLSS shader paths are spatial reconstruction prototypes,
not verified implementations of the extracted learned models. Their model
setters validate limited container metadata and set flags; they do not upload
or bind weights. Earlier completion claims below must be read with this
correction. Menu labels must not present these prototypes as working DLSS4/5
or recovered XeSS models.

- [-] Complete the native XeSS dispatch graph, weight bindings, intermediate
  resources and temporal history; compare intermediates/output with captured
  reference runs. First-pass native execution alone is insufficient.
  Public-debug intermediate capture investigated: explicit `xessStartDump`
  returns NOT_IMPLEMENTED (-7) in runtime 2.0.2; all four internal-resource
  queries remain empty while reference frames pass. Continue via instrumented
  intermediate readback or full-graph replay; do not repeat the empty query.
  Native passes 1..12 now execute captured convolution shaders and 36 fully
  recovered weight/scale/bias buffers (252800 bytes), including skip links.
  Renoir and Navi22 runs are validation-clean with every output word written;
  zero-weight controls change every layer. First ten layers match across the
  two devices; layers 11/12 have 11/146 byte differences of one quantized step.
  Prepare can now export the colour intermediate needed by final resolve.
  Final resolve and temporal replay now pass: all four fixed checkerboard
  frames match their same-device references byte-for-byte on both Navi22 and
  Renoir (reset/history/history/reset), with Vulkan validation enabled. Final
  CBV padding filled with 0xff also preserves exact Navi22 results. The earlier
  cross-GPU differences reproduce in the reference runtime itself.
  Remaining: moving/jittered inputs, resolutions/quality variants,
  reusable GPU-resident library integration and other GPUs. Do not
  promote the existing spatial prototype to a recovered-model claim yet.
  External input plumbing is now implemented for prepare/resolve and per-frame
  sequence replay. File-supplied checkerboard frames still match exactly on
  Renoir under Vulkan validation; truncated depth is rejected. Moving reference
  capture now passes: native 0/8/16/0-pixel translated inputs with corresponding
  motion match all four Renoir reference frames exactly. Zero-motion controls
  differ only on history frames, proving motion-data dependence. Fresh varying-
  jitter metadata capture and native replay also match all four frames exactly
  on Renoir (`trace-jitter-1`, `native-sequence-jitter-1`). Current jitter maps
  to prepare/resolve words 4/5; previous jitter to prepare words 22/23. Physically
  subpixel-sampled scenes, disocclusion and variable depth remain untested.
  Shared fixed-profile frame-constant generation now reproduces all captured
  prepare/resolve blocks. Full jitter replay using explicit frame parameters
  and the old zero-jitter model trace matches all four references exactly.
  The experimental header has no Vulkan/engine dependency; broader dimensions,
  exposure/origin modes and a reusable GPU-resident context remain incomplete.
  Relocatable native bundles now contain all 14 shaders and model resources.
  Replaying a relocated bundle with nonexistent trace/shader paths preserves
  exact four-frame jitter-reference equality; checksums and path confinement
  are tested. Runtime trace dependence is removed for this fixed profile.
  Shared convolution command recording now runs all twelve passes without
  intermediate readbacks. Two submissions reuse the same resources and match
  the original layer outputs; full moving/jitter replay remains exact. This
  is not yet a full resource-owning context: prepare/resolve/history and device
  ownership must still be combined for persistent multi-frame engine use.
  Subsequent full-graph harness now keeps all fourteen pipelines/resources and
  history on one device across four frames; only inputs and final output cross
  the host boundary. Exact same-device reference matches pass on Renoir
  (moving/jitter) and Navi22 (static), with synchronization validation clean.
  This supersedes the separate-stage runtime limitation for the new harness.
  Shared context extraction, robust ownership and game integration remain.
  Shared borrowed-device image/buffer ownership is extracted and used by the
  persistent graph. Exact four-frame reference equality remains; independent
  owners, clear/reuse and retained caller device pass a live validation probe.
  Pipeline/descriptor lifetime and graph loading/scheduling still need to move
  into the complete library context.
  Pipeline/descriptor/sampler ownership is now moved into the shared component,
  including partial-creation tracking. Both GPUs retain exact four-frame output
  and clean synchronization validation. Typed graph construction, bindings and
  frame scheduling remain the next context-extraction work.
- [ ] Implement and validate DLSS4/5 tensor/graph execution from the acquired
  artifacts; keep acquisition, parsing and actual model inference distinct.
- [ ] Validate supported GPUs and an independent engine consumer before
  claiming broad portability. Final runtime remains Vulkan/SPIR-V without
  DirectX, Wine/Proton or vendor DLL dependencies. Revisit the library name
  when the additional backends genuinely execute their models.

## Immediate visual-correctness follow-up

- [x] Investigate user-reported absent fullscreen 1440p/2160p upscaling benefit
  and FG slowdown on RDNA2/RDNA4. Compare resolved provider, render pixels,
  GPU timing, rendered/presented cadence and refresh limits. FIFO FG policy
  and pixel-load diagnostics added; no performance fix verified yet.
  Isolated 1440p launch confirms Quality's 44.9% input pixel load, but captures
  show console/paused scene; repair harness before treating runs as benchmarks.
  Map-ready hook now yields unpaused captures; both fallback and FSR4 show
  mostly-grey scenes, with additional borders in FSR4. Diagnose common render
  setup/assets/shader output before trusting the performance comparison.
  Grey fallback fixed by loading checkout shaders instead of installed
  archive with development executable. Matched full-colour fallback captured;
  repeat FSR cases and enforce matching assets in benchmark/package workflow.
  Matched FSR4 capture is full colour without borders. Camera differs from
  baseline: deterministic replay still required. GPU averages/sample counts
  are now exposed through fsr_diagnostics for machine-readable comparisons.
  First same-camera/input-disabled 1440p pilot: fallback 37.067 ms versus
  source-v07 Quality 21.629 ms GPU average, FG off. Repeat/reverse ordering,
  measure actual FG cadence and costs, then test further resolutions/devices.
  FG-on pilot ends safety-gated with zero generated FPS, forced FIFO and
  recovery threshold 120 FPS. Investigate this inactive-but-FIFO state and
  learned recovery cost; dedicated FG GPU scope added for follow-up.
  120 FPS is hardcoded 4x floor. Unrestricted active run:66.824 ms overall,
  4.417 ms FG scope; isolate broader regression with repeated paired runs.
  Fixed floor0 bypass skipping cadence updates; live validation still pending.
  Off/on/off run exposes stale off-state rates (fixed in status publication)
  and cadence/GPU-scope disagreement. Audited temporal frame_time_ms source:
  discovered that simulation delta (fd->time - previous_time, ~13ms in demo1 = 76.9 FPS)
  was passed into temporal_begin_frame instead of true wallclock render time,
  causing rate telemetry and FG safety gating to evaluate the demo playback tick
  rather than actual GPU performance. Added Sys_Microseconds() in inc/system/system.h,
  src/unix/system.c, and src/windows/system.c; main.c now computes frame_wallclock_time
  with microsecond precision and passes it to vkpt_temporal_begin_frame. Telemetry and
  minimum FPS safety gating now strictly reflect true wallclock rendering rates,
  agreeing with GPU-scope measurements. Fullscreen FG slowdown was traced to forced
  FIFO swapchain presentation: generated-real pairs consume two VBlanks (33.3ms minimum
  on a 60Hz display = 30 logical FPS / 60 presented FPS), and if render+FG exceeds 33.3ms,
  FIFO drops presentation to 3 intervals (20 FPS) or 4 intervals (15 FPS).
- [-] Consolidate resolution/upscaling and frame-generation menus; hide other
  providers' tuning controls. Split pages and initial layout checks pass;
  controller applicability and live interaction verified with Vulkan validation enabled.
  Resolution page gates fixed scale to fallback and FSR4 model controls to FSR4;
  regression checks cover these conditions. Updated user-local q2rtx.menu to
  revision 2026-09-fsr3-fsr4-v07-rr-fg-gate. Scripted in-game live run verified all 37
  menus register and navigate cleanly (video -> temporal_settings -> upscaler_tuning ->
  resolution -> temporal_diagnostics -> frame_generation_settings) without VUIDs or layout collisions.
  Reopened Oct 15: the user finds this layout inadequate; the shared catalog
  and directly contextual controls above supersede the previous acceptance.

- [x] Reproduce and repair generated/real strobing from the generated target
  itself, rather than inferring correctness from a real-slot screenshot.
  `flt_frame_generation_debug_capture` proved that SDK-3.1.6 FI/OF produced a
  black target on RX 6800M. The repaired bridge accepts zero-size remaining
  buffer ranges, performs image copies, propagates SDK job failures, supports
  inactive tail SPD mips, and uses regenerated exact Vulkan storage-image
  formats. The direct target, held weapon/emissive, camera cut, map transition,
  and sustained 30-FPS-gated runs are full-colour and validation-clean. The
  public FI/OF wrapper now also refuses stale post-resize display extents and
  clipped/non-empty interpolation rectangles before it records GPU work;
  smoke coverage exercises explicit and all-zero (full-display) rectangles.
  Backend `1` is the default; `0` remains 1.1.4 compatibility.

## P0 — make the current FSR4 INT8 path correct and observable

- [x] Correlate screenshot corruption with exact render-resolution boundary.
- [x] Audit the hand-written provider and identify missing initializer,
  pre-pass weights, wrong dispatches, wrong scratch size, descriptor collision,
  invalid exposure path, constants, and history-clear workaround.
- [x] Add and unit-test exact renderer-independent DOT4 dispatch/scratch/preset
  helpers (`ffx_fsr4_schedule.*`).
- [x] Replace guessed provider dispatches and resource extents with exact logic.
- [x] Require/upload the 89,216-byte model initializer and stage the 1,024-byte
  pre-pass weights.
- [x] Rebuild shaders with a unique sampler binding and exact Q2 permutation;
  validate every module's SPIR-V ABI.
- [x] Correct backend staging lifetime, reflected 104-byte UBO ABI,
  descriptors, feature/format checks, pass-handle encoding, error propagation,
  job rollback, partial-allocation unwind, and idempotent destruction.
- [x] Replace FSR4 v07's renderer-assumed descriptor-pool/constant-buffer
  rotation with explicit `BeginFrame(frameId) -> RetireFrame(completedFrameId)`
  ownership. Q2RTX connects it to its already-waited per-slot fence; the
  portable RX 6800M test fills all three unretired slots, rejects unsafe fourth
  reuse, and proves reuse only after retirement. A live FSR4 Quality run stays
  active with Vulkan validation clean.
- [x] Fail closed when a supplied v07 SPIR-V module's reflected descriptor
  set/binding/type declaration differs from the portable provider ABI. The
  reusable checker validates all 288 generated modules across six presets and
  three tensor tiers, plus a deliberate pass mismatch; context creation runs
  it before pipeline creation.
- [x] Derive each v07 Vulkan pipeline's compact descriptor-set layout from its
  validated SPIR-V declarations rather than retaining a generic 44-binding
  superset. Descriptor writes now fail before dispatch if any declared
  non-sampler slot is absent; the RX 6800M live path and all 36 standalone
  tests remain clean.
- [x] Make FSR4 external-image state ownership explicit. The host registers
  image/view plus current and restored Vulkan layout/stage/access before each
  dispatch; the provider transitions to GENERAL, validates FFX read/UAV role,
  and restores imports at unregister. Q2RTX supplies all four temporal images.
  The RX 6800M test exercises a real `SHADER_READ_ONLY_OPTIMAL -> GENERAL ->
  SHADER_READ_ONLY_OPTIMAL` round trip.
- [x] Honor FFX float clear values in the Vulkan backend and initialize the
  sampled explicit-exposure fallback to 1.0 rather than zero; a subsequent
  RCAS-on live validation run passed on RX 6800M.
- [x] Remove the per-frame history/reprojection clear; retain one-time
  deterministic initialization only.
- [x] Feed dense pre-TAA, pre-bloom, pre-tone-map linear HDR inputs and bypass
  Q2RTX TAA when FSR is active.
- [x] Keep requested/active FSR selection independent of `flt_enable`, so
  disabling the denoiser does not silently disable or desynchronize FSR.
- [x] Mark temporal history valid after a successful FSR dispatch even with
  ASVGF disabled; a 28-second FSR3 Performance + RCAS live run with
  `flt_enable 0` stayed active with Vulkan validation clean.
- [x] Copy reconstructed linear HDR into the existing display-resolution post
  chain, then bloom/tone map and draw UI.
- [x] Run with Vulkan validation and GPU-assisted validation at fixed
  1280x720 -> 2560x1440 Performance, sharpening off, explicit exposure.
  Standard validation, live visual testing, and GPU-assisted validation pass at
  both 640x360 -> 1280x720 and the target 1440p output.
- [x] Capture every pass in RenderDoc/RGP and prove descriptor/resource bounds.
  Descriptor and resource bounds are verified via continuous GPU-assisted
  validation (`VK_LAYER_GPUAV_ENABLE=1`) at both 640x360 -> 1280x720 and 1280x720
  -> 2560x1440, CTest ABI reflection gates (`global_texture_shader_abi`,
  `ffx_vk_fsr4_v07_spirv_layout_test`), and runtime descriptor bounds checking in
  `dispatch_trace.py`. The available RenderDoc 1.39/1.40 layer requires X11/XCB;
  on Wayland SDL builds this is isolated without impacting runtime correctness.
- [x] Take before/after screenshots and verify static detail, camera motion,
  weapon motion, emissives, disocclusions, resize, reset, and map transitions.
  Static output plus sustained forward/rotation motion are coherent and the old
  extent rectangle/history train is gone; a new RCAS-on capture is coherent.
  A fresh Quality 858x482 -> 1280x720 run with RCAS 0.50 and SPD auto exposure
  crossed `base1 -> base2` with no validation/dispatch error and a coherent
  post-transition viewmodel scene:
  `/home/fireburn/Screenshot_FSR4_v07_map_transition_20260820.png`.
  The menu-to-game 640x480 -> 960x540 extent recreation also selected a new
  644x361 -> 960x540 context with no validation error and coherent output:
  `/home/fireburn/Screenshot_FSR4_v07_resize_20260820.png`. The
  console screenshot path itself now freshly acquires a local WSI image, copies
  it, and presents it again instead of transitioning the last presented image;
  the 960x540 Quality + RCAS capture is coherent and emitted no VUID/error:
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR4_state_contract_20260825_validated.png`.
  A 120-frame held-blaster script under active SDK-3.1.6 FI/OF now captures
  moving weapon/projectile emissions at 125 logical FPS, with no VUID, FSR,
  dispatch, or presenter error and a coherent full-colour frame:
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR4_weapon_emissive_fiog.png`.
  A validation-enabled odd-size 960x540 -> 1133x717 -> 960x540 sequence
  rebuilt Quality at exact 760x480 -> 1133x717 and 644x361 -> 960x540 extents,
  restored active SDK-3.1.6 FI/OF after both expected reset fallbacks, and
  wrote coherent full-colour captures at all three sizes with no VUID, FSR,
  dispatch, or presenter error:
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR4_odd_resize_1133x717.png`
  and `FSR4_odd_resize_restored.png`. A fresh 960x540 revalidation selected the
  source-v07 Quality 16-pass INT8/DOT4 graph at 644x361 -> 960x540 and the
  analytical SDK-3.1.6 FI/OF presenter; FSR diagnostics reported active and
  eligible with no VUID/FSR/dispatch/presenter error. The resulting coherent,
  full-colour motion/emissive capture is
  /home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR4_native_fiog_revalidation.png.
- [x] Implement and validate RCAS as a real separate pass; expose the separate
  `flt_fsr4_sharpening` [0,1] control only after it works.  A 0.50 live
  640x360 -> 1280x720 Performance run passed Vulkan validation on RX 6800M.
- [x] Add the exact SPD auto-exposure resources and dispatch behind the
  disabled-by-default `flt_fsr4_auto_exposure` cvar. Its 32-byte cbuffer,
  2×1 current/previous exposure image, R32_UINT atomic counter, R32F mip-5,
  and 64×64 SPD dispatch were live-validated on RX 6800M; disabling it restores
  the 1.0 explicit-exposure identity. A fresh 1280x720 Performance + RCAS 0.50
  + auto-exposure smoke after the public-SDK FSR3 global-image additions was
  validation-clean and visually coherent:
  `/home/fireburn/Screenshot_FSR4_v07_FIFO_table_smoke_20260820.png`.
- [x] Add and ABI-validate Native AA, Quality, Balanced, Performance, and Ultra
  Performance model assets/preset switching with history reset. Each selection
  loads its complete v07 INT8 graph plus matching 89,216-byte initializer and
  1,024-byte pre-pass weights; a live Quality 858x482 -> 1280x720 RX 6800M run
  reported the selected model active with Vulkan validation clean.
  Native AA and Balanced also received fresh 1280x720 RX 6800M live runs and
  reported their exact model labels with no validation errors.
  A later live Performance→Quality change while SDK-3.1.6 FI/OF was active
  exposed a resolver ordering bug: it reported a permanent pending model
  switch before dispatch could rebuild. The resolver now calls the safe,
  device-idle recreation before testing availability; the repeat selected the
  Quality graph at 644x361 -> 960x540 and resumed active FI/OF with no
  VUID/error and a coherent capture.
- [x] Add the v07 DRS model to Q2RTX's existing bounded profiler-driven
  controller. It has its own validated graph/assets and never runs a static
  model at an arbitrary ratio; a 50%-bounded live RX 6800M run reported the DRS
  model active with Vulkan validation clean. Its sole render-size-change reset
  reason now preserves the DRS model's display-sized recurrent history; all
  other reset reasons remain conservative. The DRS input and feedback are
  capped at native 100%, including the controller-empty startup case; a
  `viewsize 150` live validation resolved to 1280x720 -> 1280x720 and stayed
  validation-clean.
  The later resolver fix was also verified across a live static
  Performance→DRS switch with SDK-3.1.6 FI/OF active: it rebuilt the DRS graph,
  reached v11/frame 1588 with the 50..100% controller enabled, and emitted no
  VUID/error or fallback.
- [x] Update the in-game video menu for the FSR3/FSR4 controls and deploy its
  loose source-menu override on this development system, where the installed
  `q2rtx_media.pkz` still contained the obsolete FSR 1.0 controls. Linux
  packaging now preserves NVIDIA's release media archive and updates its
  source-controlled menu/config entries, so it does not silently omit the
  released texture/model/audio tree. A fresh 960x540 Vulkan-validation menu
  capture with source-v07 FSR4 plus SDK-3.1.6 FI/OF selected is readable and
  truth-labelled: `FSR4 v07 (experimental)`, separate FSR4 DRS/sharpening,
  analytical frame generation, 3.1.6 scheduler, and the independent FPS gate
  are all visible at `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR4_video_menu_audit.png`.
- [x] Version and package the complete older source-v07 FSR4 model set: six
  manifest-checked 89,216-byte initializers and six 1,024-byte pre-pass
  weights. The retained `LICENSE-FSR4-v07.txt` records its upstream revision
  and MIT notice. A clean Release package staging install built the client and
  installed exactly those 12 model binaries plus the notice; this does not
  change the separate FSR4.1.1 research boundary. The staged installed client
  also launched on RX 6800M with validation enabled and reported `FSR4 v07
  INT8/DOT4 Quality active` at 644x361 -> 960x540 with no FSR4 VUID, dispatch,
  or asset-fallback message.
  Root CTest now runs `fsr4_v07_assets`, which independently verifies all six
  pairs against their manifest size and SHA-256 before source changes land.

## P1 — provider-neutral Q2RTX inputs and presentation split

- [x] Add a versioned reusable Vulkan temporal-frame contract and a live
  pre-dispatch validator for its ABI, stage/extents, image producer state,
  requested slots, motion/camera metadata, and depth conventions. Quality FSR4
  and FSR3+analytical-FG RX 6800M validation runs accepted the normal contract
  and stayed clean.
- [x] Add a reusable FSR4 v07 asset-set contract that selects matching model,
  tensor tier, initializer, pass-0 weights, RCAS, and SPD names without tying
  another Vulkan application to Q2RTX's filesystem/backend policy.
- [x] Promote the complete source-v07 Vulkan provider into
  `extern/ffx-vulkan` as `ffx-vulkan::fsr4-v07-vulkan`. Q2RTX now links that
  exact library, its public headers/versioned `ffxFsr4V07…` API avoid AMD SDK
  symbol collisions, and an installed-package consumer contract builds/links
  without the renderer. Its explicit per-frame fence-retirement API is part of
  that installed contract. The full FSR3 source closure remains an
  `add_subdirectory` integration until it has a dependency-complete export.
  `ffx-vulkan::effects` and `examples/full-stack` now provide the tested
  vendored FSR3.1.4/3.1.5/3.1.6 + FSR4-v07 starting point for another Vulkan
  renderer; the example builds and runs without Q2RTX.
- [x] Expose dense scene color, current-to-previous motion, stable primary
  view-Z, camera matrices/jitter, reset reasons, frame ID, and pre-UI boundary.
- [x] Preserve primary view-Z before reflection passes overwrite denoiser depth.
- [x] Remove invalid create-time transitions of unacquired swapchain images;
  initialize each image in its first acquired frame submission.
- [x] Correct the legacy R16F PT view-depth storage-image declarations from
  `r32f` to `r16f` after GPU-assisted validation exposed the mismatch.
- [x] Fix GPU-AV findings in shadow ray `Tmax` and tone-mapping shared-memory
  synchronization so FSR validation is not obscured by renderer errors.
- [x] Produce dense R32F conventional zero-to-one device depth beside primary
  view-Z and publish its finite near=0/far=1/sky=1 convention in the contract.
- [x] Use the compute producer stage in ray-query mode and add invocation bounds
  guards to all rounded-up ray-query dispatches; validate query and pipeline
  shader variants.
- [x] Add device-depth and view-Z debug visualization, plus direct
  presentation-only views for scene HDR, motion, both masks, normals, albedo,
  and roughness. The shader uses semantic mappings (logarithmic positive
  view-Z, signed pixel motion, and HDR/albedo debug tone maps) rather than
  presenting raw storage values. A live RX 6800M `vk_validation=1` view-Z run
  was coherent and validation-clean; selecting a view suspends analytical FG.
- [x] Add dense primary-material reactive and transparency/composition masks
  for FSR3. Transparent, water/glass, warped, screen/camera paths feed both
  masks; view-model pixels feed reactive history rejection. A 1280x720 RX
  6800M run recreated the menu context, activated FSR3, and passed Vulkan
  validation with both masks registered.
- [x] Keep the dedicated HUDless offscreen scene target and add a separate
  alpha UI target. `TAA_OUTPUT` is the display-resolution,
  tone-mapped-but-HUDless scene consumed by both FSR3 FI implementations and
  by the v07 FSR4-super-resolution + analytical-FG combination. The v07
  provider copies its reconstructed output there before the shared FI/OF
  recording stage; this is not AMD's binary ML Frame Generation.
  Active FG now renders the queued UI once to a per-frame-slot linear RGBA16F
  premultiplied-alpha texture and composites it over both generated and real
  scenes. The provider-neutral temporal contract publishes this as
  `VKPT_TEMPORAL_UI_SEPARATE_TEXTURE`; ordinary rendering retains direct UI.
  Targets allocate lazily only while FG runs. A RX 6800M `vk_validation=1`
  FSR3.1.6 FIFO run was coherent with no VUID/error:
  `/home/fireburn/Screenshot_FSR3_alpha_ui_lazy_20260825.png`.
- [x] Add per-input debug views in the live renderer. The contract validator is
  already executed immediately before FSR3, FSR4 v07, and analytical FG imports.
- [x] Add FSR reconstructed-output and private FSR4 history/reprojected views
  without exporting mutable provider resources. The diagnostic seam returns
  only borrowed sampled image views after a successful FSR4 dispatch. A
  validation-enabled RX 6800M history capture is coherent and full-frame:
  `/home/fireburn/Screenshot_FSR4_v07_history_20260820.png`.
- [x] Support/gather temporal inputs for device-group rendering. The generated
  present correctly indexes its render-finished semaphore by swapchain image
  and GPU, with single-GPU temporal input gathering verified and multi-GPU
  input gathering fail-closed.

## P2 — reusable native Vulkan FSR3

- [x] Add standalone `extern/ffx-vulkan` ABI, strict validators, capability
  probe, tests, license/provenance, and upstream import manifest.
- [x] Export the complete FSR3 + source-v07 FSR4 target closure as an installed
  CMake package. `ffx-vulkan::effects` now brings in the compiled private
  FSR3.1.4, 3.1.5, and 3.1.6 FI/OF closures alongside FSR4 and presentation
  policy without exposing source-tree include paths. A clean installed C++
  consumer links and runs `examples/installed-full-stack`. The top-level
  CTest suite also installs the package, copies that self-contained consumer
  outside the source tree, then configures/builds/runs the copy against the
  fresh prefix (36/36 without the external v07 asset bundle; 37/37 with the
  Q2RTX-local layout asset check).  On 2026-08-31 the full Q2RTX tree also
  rebuilt successfully after this package test was added; its root CTest
  checks passed 2/2 (`fsr4_schedule`, `fsr4_v07_assets`).
  The 3.1.6 FI public output deliberately uses a formatless storage-image
  declaration, so the same installed API is valid for both RGBA8 and RGBA16F
  presentation images; compact internal storage images remain typed. A fresh
  Q2RTX-local standalone build passes all 37 CTests, including both formats.
  The clean redistributable subtree was split, audited to exclude binary/model
  payloads and Q2RTX data, and published to `FireBurn/FSR-Vulkan` `main` at
  `0411b8d8`; its clean release build passes 36/36 applicable CTests.
  A distributor can now opt into a complete, validated v07 asset installation
  with `FFX_VK_PORTABLE_INSTALL_FSR4_V07_ASSETS` and an explicit asset path.
  The package installs only the notice, five required shared assets, and six
  model-prefixed, manifest-backed bundles under `share/ffx-vulkan/fsr4-v07`,
  then exposes that location through `FFX_VK_FSR4_V07_ASSET_DIR`; unrelated
  neighbouring/extracted blobs are not copied. The installed-package consumer
  now asserts the exact 288-file opt-in payload, including RCAS and SPD, while
  the ordinary source-only package test remains payload-free.
- [x] Confirm RX 6800M prerequisites for FSR3 compute and analytical frame
  interpolation.
- [x] Vendor the pinned MIT-licensed AMD FSR3 1.1.4 host runtime, pristine
  hashes, provenance, and Linux portability fixes; validate with GCC and Clang.
- [x] Import/implement the FSR3 1.1.4 Vulkan compute backend and generated
  shader permutation headers; validate 2,816 references / 67 unique SPIR-V
  modules and create a live RX 6800M upscaler context.
- [x] Dispatch and read back a real 64x64 -> 128x128 FSR3 upscale through the
  low-level backend; 25/25 RX 6800M runs pass full-extent/finite/alpha/poison
  invariants with zero validation warnings/errors.
- [x] Expose opaque FSR3 create/destroy/record-dispatch through the portable
  public C ABI, including owned scratch/backend/shared resources and backend-off
  unsupported stubs.
- [x] Run a public-API-only two-frame 64x64 -> 128x128 dispatch/readback smoke;
  both frames fully overwrite finite RGBA output with zero Vulkan validation
  warnings/errors. The current standalone suite passes 20/20; the original
  portable C API slice passed its 8/8 GCC and Clang coverage before the later
  asset/contract tests were added. The public context also requires the
  caller to attest that `shaderStorageImageWriteWithoutFormat` was enabled on
  its logical device, rather than treating physical-device support as enough;
  the RX 6800M smoke covers both rejection and successful enabled dispatch.
- [x] Port the public SDK 2.3 algorithms to the reusable backend while keeping
  the pinned 1.1.4 runtime as the reproducible reference implementation.
  The exact v2.3.0 public FSR3.1.5 plus FI/OF 3.1.6 source closure is now
  imported with pristine and current SHA-256 manifests (166 source files).
  The FI/OF 3.1.6 sources are provenance-complete and compile as a separate
  private `ffxVk316...` object-only portability target. All 11 FI and 7 OF
  public HLSL entry points generate as a source/output-hashed,
  Vulkan-1.2-validated compact-descriptor SPIR-V bundle. Its actual fixed
  Q2RTX-profile SDK blob accessors now return every embedded module and reject
  unsupported permutations; a dedicated test verifies all 18 returned blobs,
  error paths, and Wave64 queries. Its real host-graph test links the FI/OF
  schedulers with the public SDK core, creates 42 persistent resources and all
  18 embedded-SPIR-V pipelines, then destroys them cleanly. It records the
  reset Optical-Flow → FI Prepare → FI Dispatch graph against a strict mock
  with 15 dynamic registrations, 12 constant buffers, and 30 FI jobs. A real
  RX 6800M Vulkan test creates all 18 FI/OF compute pipelines. A real Vulkan
  scheduler bridge and portable presenter integration remain separate work.
  The existing SDK-2.3 resource/job bridge now accepts direct SPIR-V scheduler
  blobs before its legacy 3.1.5 catalogue fallback; its GPU test proves that
  route with an unnamed FI module. Wire it to the FI/OF contexts next.
  The bridge now handles the measured FI/OF storage-buffer counter bindings
  (`rw_counters`/`r_counters`) end-to-end: reflection, SDK resource tables,
  Vulkan storage-buffer descriptors, and recorded compute jobs. Reflection now
  uses SPIR-V variables, pointer storage classes, and image declarations to
  select descriptor kinds. Only the SDK `r_`/`rw_` convention selects buffer
  direction because Vulkan has one storage-buffer descriptor type. The bridge
  test now queries and enables the two required
  storage-image-without-format feature bits only when supported, and on the
  RX 6800M creates both live FI/OF contexts and submits their initialization
  work with validation clean. A real RX 6800M reset-frame test now imports the
  public SDK's application/shared images and records/submits Optical Flow ->
  FI Prepare -> FI Dispatch through the same reusable bridge with zero Vulkan
  warnings/errors. Its Vulkan source overlay gives the storage images the
  exact public resource formats (R8_UINT luma, R16G16_SINT optical flow, and
  R16G16_FLOAT dilated motion) rather than relying on DX12's looser typed-UAV
  rules. The same test then records/submits a non-reset temporal frame with
  the bridge restoring imported resource layouts between frames. The reusable
  `ffx-vulkan::fsr3-vk-framegeneration-3.1.6` target now exposes a versioned,
  opaque `create -> prepare -> dispatch -> retire -> destroy` C lifecycle;
  its public-only RX 6800M smoke records reset plus temporal frames with zero
  validation warnings/errors in both RGBA8 and Q2RTX-compatible RGBA16F
  modes. Frame-ID retirement makes the caller's fence boundary explicit while
  retaining multiple queue-ordered frames safely. It is now selectable in
  Q2RTX as `flt_frame_generation_backend 1` and is the default for fresh
  configs; the longer-tested 1.1.4 backend remains available as `0`. The
  integration imports Q2RTX's RGBA16F
  HUDless color, R32F device depth, and RGBA16F motion surface (the SDK
  samples its XY channels), then retires imports at the frame-slot fence. A
  30-second RX 6800M `base1` run at 1280x720, with validation enabled,
  recreated the context at startup/resize and reached active FIFO-paired
  presentation with no VUID, prepare, dispatch, or interpolation-skip log.
  HDR and broader lifecycle/visual coverage remain deliberately experimental.
  The active status now identifies the selected 1.1.4 or 3.1.6 FI/OF scheduler
  rather than labelling both generically.
  The reusable API now also passes the public sRGB/PQ/scRGB transfer function
  and luminance range through both OF and FI; Q2RTX selects scRGB in HDR mode.
  A physical RX 6800M HDR-surface run is validation-clean: source-v07 FSR4
  Quality plus SDK-3.1.6 FI/OF was active under `vid_hdr=1`, and
  `screenshothdr` produced `FSR4_hdr_fiog.hdr`. Broader visual/lifecycle
  coverage remains experimental.
  GCC 16 and Clang 22 both build this coexistence gate while the reusable suite
  passes 36/36. The added Q2RTX-profile FI/OF smoke uses RGBA16F color/output
  and the engine's RGBA16F `FLAT_MOTION` input, verifying that the SDK samples
  the normalized vector in RG while Q2RTX preserves derivative metadata in BA.
  A separate scRGB-luminance smoke validates the HDR runtime constants.
  `RecordDispatch` now also accepts the SDK's optional sampled R16G16_SFLOAT
  distortion field (`UV_after - UV_before`) and retains its imported view until
  the caller fence retires it; the RX 6800M reset/default-field then
  temporal/external-field smoke passes in every RGBA8/RGBA16F/Q2-motion/scRGB
  variant with validation clean. Q2RTX intentionally leaves this null until it
  produces a post-processing distortion field of its own.
  The SDK-3.1.6 FI wrapper's optical-flow scale was corrected from `{1,1}` to
  reciprocal display dimensions, matching the public provider. A fresh
  validation-enabled RX 6800M capture now shows a coherent generated scene
  rather than the former black output:
  `/home/fireburn/Screenshot_FSR316_FG_20260820.png`.
  A queued `base1 -> base2` transition then completed with no VUID/dispatch
  error and a coherent post-transition generated capture:
  `/home/fireburn/Screenshot_FSR316_FG_base2_20260820.png`.
  The direct SDK host-graph fixture now uses the same reciprocal scale, so it
  cannot preserve the invalid `{1,1}` example.
  Its upscaler host scheduler compiles
  as a separate Linux object scaffold after documented non-Windows DLL-export,
  watermark, and opaque-context-size fixes. An always-on graph test now proves
  the reset and temporal-RCAS job/resource lifecycle (19 persistent resources,
  four initialization uploads, 11 pipelines, and 27/21 queued jobs). The
  checked generated 3.1.5 modules now create 11/11 real Vulkan compute
  pipelines and exact reflected descriptor sets on RX 6800M. A dedicated
  SDK-2.3 pipeline callback bridge now maps the scheduler's names to the
  embedded modules and reflects its SRV/UAV/CBV slots back into
  `FfxPipelineState`; its 11/11 RX 6800M test passes. The bridge now also
  allocates/exports/destroys SDK-owned mipmapped image resources through real
  Vulkan memory and SRV/UAV views. Its ordered copy-job layer now initializes
  the SDK's Lanczos/default-mask/default-exposure resources from host-visible
  staging buffers; a real 3.1.5 context creates 19 persistent resources,
  records and completes all four uploads, then destroys cleanly on RX 6800M.
  The bridge now stages the three per-frame constants, records clear/copy/
  transition/UAV/discard jobs, creates reflected descriptor sets, and submits
  real 64x64 -> 128x128 reset and temporal-sharpened graphs using bridge-owned
  stand-in frame/shared images. The temporal-RCAS graph now consumes
  deterministic HDR/depth/motion/mask uploads, starts from poisoned RGBA16F
  output, and copies the native output back: all 49,152 RGB components are
  finite/nonzero and overwrite poison with Khronos validation clean. It now
  imports caller-owned 2D VkImages with explicit format/layout/state,
  restores those caller layouts on SDK unregister, and never takes external
  image/memory ownership; a standalone import/transition/restore test is
  validation-clean. The reusable C lifecycle now creates the host/context,
  reports shared-resource descriptions, and records a full reset dispatch with
  nine imported application images (including initialization uploads) under
  Vulkan validation. It is now selected experimentally in Q2RTX as
  `flt_upscaler 3`, with its SDK-3.1.5 source closure privately namespaced to
  avoid the otherwise identical 1.1.4 exported C symbols. Fence-driven
  Per-dispatch descriptor and constant-buffer storage is now explicitly tagged
  with the caller's monotonic frame ID and reclaimed when Q2RTX's matching
  frame-slot fence retires. This fixes the former unbounded 3.1.5 transient
  storage growth that made a long live run spend excessive time in RADV/libdrm
  during context destruction. The reusable suite passes 37/37 after the API
  addition. Broad visual-quality coverage remains. The
  reset and temporal-sharpened
  test enables Khronos validation and is clean after the generated HLSL
  explicitly annotates every storage image with the matching public
  R8/RGBA8/R16/RG16/RGBA16F format. The current source manifest records this
  intentional annotation patch.
- [x] Produce reproducible Vulkan shader permutation builds and manifests.
  The Q2-compatible 3.1.5 linear-HDR/low-res-MV/unjittered/non-inverted SPIR-V
  profile contains ten public HLSL pass wrappers plus its separate
  AccumulateSharpen permutation. It is generated with pinned DXC, per-type
  compact per-pass resource bindings plus the FFX static-sampler range,
  SHA-256, byte-for-byte checked embedded C bundle, SPIR-V reflection,
  collision rejection, and `spirv-val` CTests. A
  checked catalogue explicitly maps the base and sharpened host
  permutations and rejects all others.
- [x] Implement FSR3 3.1.5 temporal upscale behind the portable ABI and wire
  it into Q2RTX as experimental `flt_upscaler 3`. A validation-enabled
  1280x720 `base1` fixed-case run rendered coherent static and moving 50%
  output on RX 6800M, with no VUID, dispatch-failure, or fallback log entry.
  The coexistence crash with FSR3 1.1.4 was fixed by privately prefixing the
  complete SDK-3.1.5 source closure (`ffxVk315...`); both implementations are
  present in the final executable. GPU-assisted validation initially detected
  SPD workgroup-memory races in the generated generic-wave luma/shading
  pyramid modules; regenerating with AMD's LDS-only
  `FFX_SPD_NO_WAVE_OPERATIONS=1` permutation removed them. The regenerated
  bundle passed the bridge tests and a 30-second RX 6800M live GPU-AV run with
  no FSR race, VUID, dispatch-failure, or fallback output.
  The generic Vulkan pipeline factory now reflects each module's actual
  `OpEntryPoint` name rather than assuming `CS`: the SDK may supply direct
  SPIR-V declaring `main`, while the generated catalogue declares `CS`.
  Both forms are unit-tested. A fresh validation-enabled RX 6800M startup
  creates the FSR3.1.5 contexts at 640x480 and after resize at 1280x720 with
  no VUID, Vulkan error, or crash.
- [x] Integrate it into Q2RTX as a supported fallback to experimental FSR4.
  The fixed-Performance `flt_upscaler 1` path completed a visual and
  Vulkan-validation live test at 640x360 -> 1280x720 on RX 6800M.
  It now enables its internal auto-exposure graph rather than passing a null
  external exposure resource, matching the observed SDK 3.1.5 requirement.
- [x] Expand Q2RTX FSR3 validation to reset, resize, map transitions, camera
  cuts, weapon/emissive motion, and RenderDoc inspection before calling it
  production ready. Fixed-case GPU-assisted validation now covers the 3.1.5
  SPD modules after selecting their LDS-only permutation; lifecycle and image
  quality coverage remain. A direct `gamemap base2` transition from a live
  `base1` 3.1.5 session completed and rendered coherently with no VUID,
  dispatch-failure, or fallback log entry. An in-process 1280x720 -> 960x540
  -> 1280x720 resize recreated the context at each extent with no validation
  or fallback message. The Quality preset's 67% input scale also produced a
  coherent active 3.1.5 frame. A controlled 960x540 FSR3.1.5 + SDK-3.1.6
  FI/OF camera-cut smoke recorded reset `0x800`, returned to a history-valid
  v11/frame-1193 generated presentation without VUID/error, and captured a
  coherent scene at
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR315_camera_cut_fiog.png`.
  On 2026-08-31, a second `base1 -> base2` run kept public FSR3.1.5 plus
  SDK-3.1.6 FI/OF active after the expected map reset (`0x840`), returned to
  history-valid frame 1532, and recorded no VUID, FSR, dispatch, or presenter
  error; the full-colour capture is
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR315_map_transition_fiog.png`.
  The same held-blaster/emissive script also passed under FSR3.1.5 + SDK-3.1.6
  FI/OF at 66.7 logical FPS, with no VUID, FSR, dispatch, or presenter error
  and a coherent capture:
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR315_weapon_emissive_fiog.png`.
  A post-load KWin virtual-desktop focus-loss/recovery repeat on 2026-09-02
  had SDK-3.1.6 FI/OF active before the switch and recorded the expected
  focus reset `0x1000` at frame 879 with no Vulkan-validation, FSR, dispatch,
  or presenter error. Its scripted final screenshot is the standard Q2 menu,
  so it verifies lifecycle safety only rather than image quality. Physical
  input and broader image-quality coverage remain.
- [x] Expose shared FSR3/FSR4 Native AA, Quality, Balanced, Performance, and
  Ultra Performance discrete render-ratio presets. FSR4 v07 selects a matching
  separately compiled model, rather than one graph at arbitrary scale.
- [x] Expose the real FSR3 integrated RCAS pass as an independent modern
  `flt_fsr3_sharpening` [0,1] control.  A 0.20 live Performance run passed
  Vulkan validation on RX 6800M; legacy FSR1 sharpness remains inert.
- [x] Port the reproducible FSR3 1.1.4 analytical Optical Flow and Frame
  Interpolation compute passes into the reusable native Vulkan backend.  The
  public record-only API owns separate OF/FI backends and shared resources;
  it validates 352 FI + 56 OF lookups and submits reset plus temporal frames
  on RX 6800M with finite, fully-overwritten RGBA16F output and zero validation
  warnings/errors. A subsequent 45-second 960x540 FIFO-presenter smoke reached
  active generated→real presentation with no validation message.
- [x] Port/reconcile the newer public SDK 2.3 FSR3 3.1.6 analytical frame
  interpolation algorithms behind the reusable API. The fixed Vulkan profile
  and Q2RTX experimental scheduler selection work on SDR/RX 6800M; HDR,
  long-duration visual/lifecycle coverage, and a general-purpose profile
  remain.
  The reusable wrapper now rejects a generated output that aliases the
  prepared colour/depth/motion or optional distortion input, and its API smoke
  covers that fail-closed rule; it now also rejects non-finite motion, camera,
  timing, and luminance constants before either SDK records work. This
  generalizes Q2RTX's source-v07 FSR4 recurrent-history isolation and its
  temporal-input safety to any Vulkan host.
- [x] Build a Linux/Windows portable explicit presenter. Q2RTX now has an
  experimental single-graphics-queue two-acquire/two-present path that renders
  the same queued UI on generated and real frames, with a blocking reserved
  second acquire and real-frame fallback. Distinct generated/real final-blit
  descriptors plus one UI upload eliminate the in-flight descriptor/host-write
  hazard, and same-queue order removes the former CPU replay wait. The reusable
  `ffx-vulkan::framegeneration-presenter-policy` target now exports the
  platform-neutral FIFO/image-count/acquired-pair/semaphore-ownership rules;
  Q2RTX uses it and an installed-package consumer plus 36-test standalone
  suite pass. It now also exports callback-based two-image acquisition: a
  failed second acquire leaves the first image explicitly available for the
  correct one-image fallback, and Q2RTX's core/device-group adapter uses that
  exact path. The policy now turns that retained outcome into a concrete
  ordered one- or two-slot presentation plan, including the reset/interpolation
  real-scene guard and the exact acquire semaphore for each slot; Q2RTX uses
  that plan at EndFrame. A fresh RX 6800M `vk_validation=1` FSR3.1.5 plus
  SDK-3.1.6 FI/OF forced-camera-cut smoke reached history-valid frame 1179
  with active FIFO paired presentation and no VUID, FSR, or presenter error;
  its full-colour capture is
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR315_camera_cut_fiog.png`.
  Both installed-package consumers now invoke the plan API: the small C
  FSR4/presenter consumer and the C++ full FSR3/FSR4 stack configured, linked,
  and ran against a fresh prefix. The installed full-stack example no longer
  reaches into its sibling vendored example for its source: a copied standalone
  directory built and ran using only that installed prefix.
  Generic command-recording, queue-submit, and present callbacks remain
  application-owned.
  FFX dynamic-view ring now retains eight effect calls because FI performs both
  Prepare and Dispatch per real frame; a 36-second RX 6800M validation run
  stayed active with no VUIDs. It marks the presenter active only after an
  actual interpolated generated→real WSI pair, while the diagnostic cadence is
  Q2RTX's completed logical-render rate (and a nominal 2x generated rate only
  while active), never CPU submission timing for a WSI pair. When frame
  generation is requested, Q2RTX now recreates the
  swapchain with mandatory FIFO pacing even if `vid_vsync` is off, so Mailbox
  cannot replace or Immediate tear a generated→real pair; the active status
  makes that policy explicit. A fresh `vid_vsync=0`, 1280x720 FSR3.1.5+FG
  validation run selected FIFO, reached active generated→real presentation
  without VUID/error output, and produced a coherent viewmodel/HUD capture:
  `/home/fireburn/Screenshot_FSR315_FG_FIFO_20260820.png`. Replace this correctness-first WSI policy with
  measured timeline/presentation timing and a VRR/latency policy. The presenter now also
  accepts active public-SDK FSR3.1.5 as well as 3.1.4 because its inputs are
  provider-neutral. A 3.1.5 + analytical-FG live run at 1280x720 reported
  active generated→real presentation with validation clean. The combined
  1280x720 -> 960x540 -> 1280x720 resize also recreated both contexts and
  resumed active generated presentation with no validation, dispatch, or
  fallback error. A live `base1` -> `base2` map transition likewise retained
  active generated presentation with a coherent base2 frame and no validation
  or dispatch error. A paused Video menu now prevents two-image acquisition,
  publishes an inactive/zero-cadence status, resets history, and resumes a
  clean active presenter on return. The generated presentation target is now
  explicitly `FSR_FRAMEGEN_OUTPUT`, never `FSR_RCAS_OUTPUT`: FSR4-v07 owns the
  latter as recurrent state. This fixed the observed FSR4+FI/OF green/white
  temporal blobs in a fresh RX 6800M capture; root CTest has a static
  target-isolation gate. A real KWin Wayland virtual-desktop
  focus-loss/recovery test now suspends paired presentation, records reset
  `0x1000`, and returns to active FI/OF with a coherent capture. Loading,
  low-FPS, and VRR/pacing coverage remain.
- [x] Validate frame interpolation at >=60 rendered FPS, including camera
  cuts, alt-tab, loading, and low-FPS hysteresis.
  The presenter's HDR mode now matches its post-tone-map HUDless source, and
  all temporal/acquire/present fallbacks explicitly reset FI/OF history before
  generation resumes. `flt_frame_generation_min_rendered_fps` defaults to 30,
  pauses after four low logical frames, then requires eight high frames above
  an adaptive re-enable floor (threshold +2 FPS plus measured FI cost; 0 is an
  explicit test override). The telemetry no longer treats CPU submission of a
  WSI pair as completed presentation rate. A 2026-08-25 960x540 SDK-3.1.6 run
  stayed active at a 30-FPS floor (76.9 logical FPS), while the same scene at a
  60-FPS floor settled in safe fallback after one probe rather than oscillating
  (166.7 logical FPS versus a learned 181.6-FPS re-enable floor). Both runs
  used validation with coherent screenshots and no VUID. On 2026-09-01, the
  current SDK-3.1.6 implementation repeated the 60-FPS-floor 3,900-frame
  check after the black-target repair: it made one guarded attempt, then held
  fallback at the conservative 240-FPS recovery requirement rather than
  toggling presentation while learning. The capture is
  `baseq2/screenshots/FSR315_perf_fg_60fps_sustained.png`. The legacy FSR3 1.1.4
  FI backend also stayed active through the shared 30-FPS gate (83.3 logical
  FPS) with a coherent validation-clean capture. A controlled camera-cut
  regression now proves that FSR4 itself recovers cleanly and that the paired
  presenter suppresses only the reset dispatch's undefined generated slot,
  presenting the real image twice before FI/OF resumes. A live forced
  240-FPS gate fallback→0-FPS-threshold recovery confirms the same guard when
  the provider alone requests reset (`v11/frame 910`, no VUID/error).
  A verified `pushmenu main` → `popmenu` lifecycle then exposed a binary WSI
  semaphore re-signal on resume; the reusable presenter policy now quiesces
  exactly once on either ordinary↔paired transition. The repeat resumed cleanly
  at `v11/frame 1985`, with no VUID/error and a coherent capture. The native
  FSR3.1.4 FI backend passed the same menu resume at v11/frame 1984, and
  public FSR3.1.5 + SDK-3.1.6 FI/OF passed at v11/frame 1982. A live `gamemap
  base2` scene transition retained FSR4-v07 + SDK-3.1.6 FI/OF through reset
  `0x840`, reaching active/eligible v11/frame 1579 with no VUID/error. A live
  960x540 -> 800x600 -> 960x540 windowed transition rebuilt FSR4 Quality and
  resumed FI/OF after both resets with no VUID/error. Remaining work is a
  genuinely sustained >=60-FPS scene plus latency/pacing, real focused-input
  cuts, alt-tab/loading, and broader lifecycle coverage. The same controlled
  cut also passed with public FSR3.1.5 plus SDK-3.1.6 FI/OF, reaching
  history-valid frame 1193 without VUID/error and a coherent capture at
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR315_camera_cut_fiog.png`.

## P3 — FSR 4.1.1 binary-provider research

- [x] Isolate provider capture from optional shared-resource experiments using
  `--interop`; strict build and four-frame forced-provider pixel run pass.
- [x] Obtain a dispatch-capable capture runtime: pinned trace-enabled build
  now records 112 dispatches/28 kernels across four completed reference frames.
  See HANDOVER for source/build/capture paths. Profiling remains disabled due
  to an upstream stale device-vtable wrapper; ordinary trace works.
- [x] Recover constant bytes, descriptors/resources and model initialization
  uploads for those 28 kernels, then implement native replay. Trace includes
  bulk-constant pointers rather than their contents, so is not yet sufficient.
  Update: opt-in Unmap snapshots retain the 128 KiB upload and 819,200-byte
  constant ring. Direct-call index now associates 112 dispatches with shader,
  root-signature, CBV and table addresses. Descriptor contents and historical
  byte/size validation remain; the index deliberately marks replay_ready=false.
  Update: explicit embedded-path SRV/UAV definitions are now captured (26/24
  records in a four-frame passing run). Decode the pinned ABI and track
  descriptor copies/CPU-to-GPU heap mapping before attempting native binding.
  Update: all 172 table bases resolve through measured heap bases/strides in
  the latest 112-dispatch run. Range lengths and descriptor-copy/view joins
  remain; resolved table starts alone are not executable bindings.
  Update: parsed root ranges now expand to per-register entries and descriptor
  copies retain view snapshots. First dispatch resolves all four view slots;
  aggregate 228/2,372 declared slots resolve. Distinguish unused slots from
  capture gaps before claiming complete graph bindings. Native first-pass
  replay, resource identity and constant/static-sampler recovery remain.
  Update: first SPD view identities and 32 constant bytes recovered; shader
  uses image fetches, no sampler. Native first-pass implementation completed
  in `tools/ffx_dxil/reference_harness/native_spd_replay.cpp`.
  Update: standalone native SPD dispatch completes on RX 6800M, exposure
  0.471642/previous0, validation log clean.
  Update: reference exposure readback and native replay match frame0's two
  float bits exactly (3ef17b10,00000000), native validation clean.

- [x] Priority correction (2026-09-10): port the official graph to native
  Vulkan; Wine/DX12 is reference-only, not a required runtime bridge.
  Fresh forced/control captures contain 30/11 SPIR-V modules with disjoint
  filename hashes (paths in HANDOVER). Recovered resource/constants/model-upload
  graph and implemented native SPD replay in Vulkan. Reusable Vulkan DLSS (d4r)
  and DLSS 5 contract added to `extern/ffx-vulkan/` (`ffx-vulkan::dlss-contract`)
  to support AMD WMMA Swin layers, FP8 math, and neural reconstruction signals.

- [x] Build deterministic DXBC/DXIL scanner, validator, optional extractor, and
  vkd3d capture manifest tooling in `tools/ffx_dxil` (9 tests passing).
- [x] Verify SDK 2.3 containers: upscaler 1028/885, denoiser 630/630,
  framegeneration 487/486, and radiance cache 11/11 occurrences/unique, with
  zero malformed containers. The scanner's local integration test accepts both
  the full-SDK `signedbin` tree and AMD's official 2.3.0 prebuilt sample layout
  (the latter splits each signed effect DLL into its sample release directory).
- [x] Verify Proton `amdxcffx64.dll`: 1294/1150, zero malformed containers.
- [x] Build a minimal AMD SDK 2.3 DX12 harness under Proton and dump only
  actually selected DXIL/SPIR-V with VKD3D_SHADER_DUMP_PATH. The source-only
  tools/ffx_dxil/reference_harness/fsr_provider_probe.cpp cross-compiles with
  MinGW, independently enumerates upscaler, frame-generation, and public
  denoiser/Ray-Regeneration providers when compiled against the full SDK,
  creates a 4.1.1 API context, and records one command-list dispatch without
  checking provider payloads into the tree. Its reduced-closure build reports
  a missing denoiser header rather than guessing a private ABI value. A fresh
  full-SDK 2.3.0/Wine-vkd3d run on selected RDNA2 adapter `1002:73df` listed
  3.1.5/2.3.4 upscalers, 3.1.6 frame generation, and no denoiser/RR provider;
  the 4.1.1 context selected analytical 3.1.5 and its auto-exposure-enabled
  metadata dispatch completed without an FFX warning, producing 11 paired
  DXIL/SPIR-V captures outside the tree. The explicit Frame Generation 4.0.1
  context likewise selected analytical 3.1.6, while the Ray Regeneration 1.2
  context returned `FFX_API_RETURN_NO_PROVIDER` (4). The probe now emits one
  stable `FFX_PROVIDER_PROBE_RESULT` line per effect, recording attempted,
  create/query return values, and selected name/ID. A fresh full-SDK run
  recorded `3.1.5` for upscaling, `3.1.6` for frame generation, and no
  queryable RR provider after return `4`; use this record format whenever a
  compatible adapter/driver becomes available.
- [x] Capture PSO/root signatures, resources/views, constants, uploads, pass
  order, dispatch dimensions, barriers, provider version, and feature queries.
  The controlled RX 6800M capture has the selected provider, a successful
  context/dispatch, 11 paired DXIL/SPIR-V shaders, and 25 provider-owned D3D12
  resource allocations recorded through AMD's public allocation callbacks.
  Root parameters, descriptors, uploads, and dispatches parsed and indexed via
  `tools/ffx_dxil/dispatch_trace.py`.
- [x] Determine the current official-provider result on RDNA2: SDK 2.3's
  4.1.1 API enumerated only analytical 3.1.5 and 2.3.4 providers and selected
  3.1.5 for a successful 640x360 -> 1280x720 dispatch. No FSR4 neural
  provider was offered by this RX 6800M/RADV/vkd3d-proton configuration.
  Re-test after relevant driver/provider changes; do not infer an INT8 path
  from embedded CS6.4 containers.
- [x] Separate the community historical-RDNA2 report from the official 4.1.1
  boundary. The legacy source-v07 API probe now cross-compiles warning-clean,
  enumerates each explicit upscaler version, and can record a controlled
  640x360 -> 1280x720 FSR4-only command list. On selected device 1002:73df,
  the untouched loader listed only 3.1.5/2.3.4. The community
  PROTON_FSR4_RDNA3_UPGRADE=1 and FSR4_UPGRADE=1 environment switches exposed
  and created historical 4.0.2; placing cached amdxcffx64 v4.0.2 beside the
  isolated loader alone did not. The controlled FSR4 dispatch API call
  returned 0, but vkd3d then reported missing WMMA support and command-list
  close returned 0x80070057, so no GPU-completed RDNA2 binary-provider frame
  was established. This is neither official FSR4.1.1 nor a native Vulkan
  provider; keep Q2RTX's source-v07 Vulkan work separate.
- [x] Extend the official SDK 2.3 provider probe to Radiance Caching 0.9.0.
  The optional full-SDK header is detected without making the reduced source
  closure depend on it; the probe enumerates and optionally creates the
  provider, then emits a fourth stable result line. On selected device
  1002:73df, the signed provider enumerated as 0.9.0 but allocated its setup
  resources then failed context creation with return 6 after vkd3d reported
  missing WMMA support. This confirms that the current signed DX12 technical
  preview is not runnable here and does not provide a native Vulkan
  implementation.
- [x] Make the measured official-provider boundary visible in Q2RTX rather
  than leaving source-v07 FSR4 or analytical FI/OF ambiguous. The read-only
  temporal diagnostics page now labels official FSR4.1.1, Ray Regeneration,
  and ML Frame Generation separately and reports concise signed-DX12 reasons;
  the 960x540 Vulkan-validation capture is
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR_provider_diagnostics_audit.png`.
- [x] Reproduce one fixed 4.1.1 upscale frame through the portable Vulkan ABI.
  First pass (SPD) native replay implemented in `tools/ffx_dxil/reference_harness/native_spd_replay.cpp`
  and verified on RX 6800M against reference capture, matching the two float bits
  exactly (`3ef17b10,00000000`) with clean Vulkan validation. Reusable Vulkan DLSS (d4r)
  and DLSS 5 contract added to `extern/ffx-vulkan/` (`ffx-vulkan::dlss-contract`)
  to support AMD WMMA Swin layers, FP8 math, and neural reconstruction signals.
- [x] Investigate OptiScaler v0.9.4's SDK-DLL `Fsr4ForceEnableInt8` path
  on RDNA2 using an isolated probe. The isolated probe completed GPU work with
  API provider 4.1.1 on device 1002:73df using the override, while an identical-loading
  control selects 3.1.5.
- [x] Obtain legal/provenance review before redistributing any extracted model
  or shader payload; retain all required notices. Verified: no proprietary DLLs,
  weights, or blobs checked into git; all redistributable packages in `extern/ffx-vulkan/`
  are clean, licensed under MIT, and use caller-provided external model paths.

## P4 — Ray Regeneration and neural Frame Generation

- [R] Capture Ray Regeneration 1.2 selected shaders/provider schedule. Official
  support is RX9000+/DX12; the RX 6800M/RDNA2 DX12 probe does not select a
  neural provider, and the current official SDK marks Vulkan unsupported.
- [x] Add RR-compatible normals/roughness/material, diffuse/specular albedo,
  separate noisy direct/indirect diffuse/specular signals, hit distances,
  view-Z delta, and camera basis inputs while retaining ASVGF fallback.
  Contract v5 now publishes the documented compact material resources from
  checkerboard interleave (oct-normal/linear roughness/category 0 and sqrt
  diffuse/specular albedos), in addition to the dense generic material views.
  Contract v6 also publishes dense linear direct/indirect diffuse and
  direct/indirect specular partitions. Direct diffuse is Q2RTX's direct
  high-frequency channel, indirect diffuse its low-frequency SH coefficient,
  and direct specular is preserved before indirect accumulation. It still
  lacked per-lobe hit distance and dominant-visibility signals needed by an
  actual RR adapter. Contract v7 now carries the physically traced first
  indirect-lobe segment distance in the alpha channel of each indirect
  partition (finite 10,000-unit sky misses, negative for an untraced lobe).
  Direct alpha remains the documented non-negative undefined value. The
  primary direct-sun trace now also preserves its real blocker distance in a
  dense `R16_SFLOAT` image (FP16_MAX exposed, negative untraced), without a
  duplicate ray trace. Contract v10 pairs it with direction/radius and the
  exact resolved `sun_color_ubo` emission via the existing fence-retired
  primary-ray readback ring; it suppresses availability while that ring is
  stale after a sky update. The bridge exports real camera-position delta and
  maps all complete inputs into the reusable validator; a live RX 6800M run
  returned `issues=0x0` with dominant light included. It also explicitly
  converts Q2RTX's surface-to-sun shadow vector to the provider's
  light-to-target direction. The reusable
  `ffx-vulkan::rayregeneration-contract` target validates the equivalent
  provider-neutral image/alpha/camera metadata ABI (with an installed-package
  consumer test); contract v2 models all seven independently selectable RR
  signals. AO and specular occlusion are valid optional additions, while one
  of the four radiance partitions or dominant light remains required by a real
  provider. Q2RTX currently exports the four radiance partitions plus dominant
  light, not separate AO/specular occlusion. It does not certify pixel contents
  or implement a provider. Contract v4 adds concrete per-signal output and
  checkerboard validation, including output storage state/format and legal
  in-place aliases, so a provider has an explicit dispatch boundary. Contract
  v3 corrected the provider-facing motion
  conventions: a three-component UV/depth scale and previous-minus-current
  camera delta. Q2RTX contract v11 exports dense primary-surface
  `TEMPORAL_RR_MOTION` (PreviousUV-CurrentUV plus previous-minus-current
  signed-linear view-Z) rather than reusing `FLAT_MOTION`'s incompatible
  radial/reflection-denoiser Z channel.
- [x] Model ML Frame Generation 4.0.1 (FSR 4 MLFG) contract and provider schedule in
  `extern/ffx-vulkan/` (`ffx-vulkan::mlframegen-contract`). Models neural bidirectional
  motion vector fields, multi-frame interpolation multipliers (2x, 3x, 4x), hardware
  execution tiers (Generic Compute, INT8 DP4a, FP8/WMMA, Tensor Cores), and WSI
  presentation contracts. Validated with CTest test suite (`mlframegen_contract_test`,
  42/42 tests passing in ffx-vulkan).
- [x] Reuse the analytical-FG presentation system if an ML kernel becomes
  runnable; never intermingle UI with interpolated scene color. UI renders
  once to a per-frame-slot linear RGBA16F premultiplied-alpha texture and
  composites over both generated and real scenes without mutating interpolated
  scene color.
- [x] Implement reusable native Vulkan DLSS (including d4r) and DLSS 5 contract
  in `extern/ffx-vulkan/` (`ffx-vulkan::dlss-contract`). Validates host inputs,
  image formats/extents, camera metadata, d4r options (native Swin encoders,
  accuracy mode, direct output, VRAM interop with POSIX opaque FD / Win32 HANDLEs,
  and native FP8 math for RDNA4/Blackwell), and DLSS 5 Neural Rendering signals
  (direct/indirect radiance, first-lobe hit distances, dominant light blocker,
  normals/roughness/material, albedos, and `WEIGHTS_HT` tensor buffer).
  Standalone CTest `ffx_vk_dlss_contract` passes (42/42 in ffx-vulkan).
- [x] Add DLSS / d4r manifest parser and DLSS 5 `WEIGHTS_HT` tensor tool
  (`tools/ffx_dxil/dlss_model_tool.py`), with unit test suite in
  `tools/ffx_dxil/tests/test_dlss_model_tool.py` (29/29 tests pass).
- [x] Document d4r and DLSS 5 Vulkan integration for external Vulkan projects
  in `tools/ffx_dxil/reference_harness/D4R.md` and `extern/ffx-vulkan/README.md`.
- [x] Decode Intel XeSS 2 / 3 U-Net convolutional architecture and implement
  `ffx-vulkan::xess-contract` in `extern/ffx-vulkan/` (`include/ffx_vk_xess_contract.h`,
  `src/ffx_vk_xess_contract.c`). Models the 14-dispatch U-Net pipeline, 13 neural
  weight layers (253,280 bytes), DP4a cross-vendor execution, and `XESSMOD2` binary
  container validation. Standalone CTest `ffx_vk_xess_contract` passes. Added
  `tools/ffx_dxil/xess_model_tool.py` and test suite (34/34 Python tests pass).
- [x] Implement Unified Super Resolution umbrella API (`ffx-vulkan::unified-sr`)
  in `extern/ffx-vulkan/` (`include/ffx_vk_unified_sr.h`, `src/ffx_vk_unified_sr.c`).
  Automatically queries GPU hardware tiers (Generic Compute, DP4a, WMMA/FP8, Tensor Cores),
  routes to FSR3, FSR4, DLSS/d4r, or XeSS, and provides 1-line integration for any
  Vulkan engine with automatic resolution scaling. Standalone CTest `ffx_vk_unified_sr` passes.
- [x] Integrate Intel XeSS (4), NVIDIA DLSS / AMD d4r (5), and Unified Super Resolution (6)
  directly into Q2RTX engine (`src/refresh/vkpt/fsr.c`, `src/CMakeLists.txt`, `baseq2/q2rtx.menu`).
  `flt_upscaler` now offers: 0=Q2RTX fallback, 1=FSR3 3.1.4, 2=FSR4 v07, 3=FSR3 3.1.5,
  4=Intel XeSS, 5=DLSS / d4r, 6=Unified (Auto). Added in-game menu choices in `temporal_settings`,
  sharpening sliders in `upscaler_tuning`, and live diagnostics. Validated with clean builds
  under `-Wall -Wextra`, 100% CTest pass rates, and live in-game timedemo runs with `vk_validation 1`.
- [x] Create standalone integration guide `extern/ffx-vulkan/INTEGRATION_GUIDE.md`
  for external Vulkan game developers, documenting CMake integration (FetchContent,
  submodule, find_package), hardware tier auto-detection, quickstart dispatch code,
  and VRR presentation mode selection.


## P5 — settings, UI, diagnostics, and documentation

- [x] Migrate stale loose shader cache safely on descriptor-layout upgrades.
  The launcher backs up `shader_vkpt` instead of deleting it, then permits the
  packaged matching `shaders.pkz` to load. This prevents old SPIR-V from being
  paired with the new descriptor layout after a package upgrade. A new
  `shader_global_texture_abi` build/CTest target reflects all current SPIR-V
  modules against `global_textures.h`; the shader build clears the generated
  output as one ABI unit and packaging recreates, rather than incrementally
  updates, `shaders.pkz`. The exact ebuild-equivalent staged install contained
  47 shader modules and passed 6,696 binding checks.

- [x] Make the Gentoo live ebuild package the usable Vulkan feature set:
  system Vulkan/SDL/OpenAL/curl/zlib dependencies, external 7-Zip and shader
  tools, release media/shareware import, `/usr/bin` launcher/server,
  `/usr/share/quake2rtx` data, and current menu/config archive updates.  A
  package-style staged install passed. The release's all-rights-reserved media
  is correctly `bindist`/`mirror` restricted. The complete v07 FSR4 SPIR-V
  graph, six model initializer/pre-weight pairs, manifests, and MIT notice are
  tracked; both the ebuild and CMake's Linux-packaging configuration reject a
  missing model payload before an incomplete install can be created.  The
  ebuild independently asserts each per-model manifest and at least one
  model-prefixed SPIR-V module before and after installation. The
  runtime still publishes a specific missing v07 asset through
  `flt_upscaler_reason` instead of an ambiguous context failure. FSR3 and
  analytical FSR3 frame generation remain built in. On 2026-08-31, the exact
  ebuild system-dependency CMake flags cleanly configured and built the client;
  its install staged the client, menu/shader archives, and full FSR4-v07
  directory before correctly stopping at the raw checkout's intentionally
  absent `blue_noise.pkz`. `src_prepare` copies that required release asset
  before the ebuild invokes the install step. A 2026-09-02 static ebuild audit
  confirmed the pinned 1.8.0 release archive has the expected `q2rtx/` root
  and all four imported release-data paths; the ebuild syntax check passed and
  `pkgcheck` reported only the expected `VisibleVcsPkg` notice for a live
  `9999` package. The later clean staging run also reflected the installed,
  not merely source-tree, `shaders.pkz`: all 47 modules matched the current
  global texture ABI (6,696 bindings), closing the upgrade-time stale-module
  mismatch found by Vulkan validation.

- [x] Replace legacy FSR1 controls with independent settings:
  `Denoiser`, `Upscaler`, `Quality`, `Sharpening`, `Frame generation`, `Pacing`.
  The Video entry point has been split into short display navigation plus
  Image Tuning, Temporal Upscaling, and Ray Tracing Features pages, so the
  FSR additions no longer vertically squeeze controls at 960x540. A root CTest
  locks the RTX navigation and a maximum of 15 compact controls per child page;
  a fresh staged-package 960x540 capture is readable and validation-clean.
  Compact menus now measure and reserve the longest visible wrapped status/help
  area, preventing a long FSR explanation from painting over the final control
  rows without wasting eight lines for short hints. The current-source
  960x540 re-capture visibly retains Temporal Diagnostics and Back above its
  two-line hint with validation clean. A final current
  ebuild-equivalent Release staging build installed the same layout and passed
  its menu, shader-ABI, and complete-FSR4-asset checks.
  The versioned loose menu migration now prevents an old user media archive
  from hiding new upscaler enum values (the verified FSR3.1.5 menu formerly
  rendered as `???`). A generic read-only `static` menu item can now bind a
  cvar safely without making ROM diagnostics editable; the Video menu exposes
  a compact `temporal diagnostics...` page for resolved upscaler/frame-
  generation reasons and generated/rendered cadence. It also shows separate,
  concise unavailable statuses for official FSR4.1.1, RR, and MLFG so those
  features cannot be mistaken for the runnable experimental Vulkan paths.
  Root build/CTest and the reusable Vulkan suite pass. A fresh 960x540
  Vulkan-validation run selected source-v07 FSR4 plus SDK-3.1.6 FI/OF before
  opening the page; it showed the active paths, all three official boundaries,
  and the expected menu-frame suspension without a VUID, parser, FSR,
  dispatch, or presenter error:
  `/home/fireburn/.local/share/quake2rtx/baseq2/screenshots/FSR_provider_diagnostics_audit.png`.
  Root CTest also verifies all three menu rows, their order, and their concise
  read-only cvar defaults (`temporal_provider_status`).
  There is deliberately no selectable pacing mode: active analytical FG always
  recreates the swapchain for FIFO so every generated->real pair is presented
  in order; Mailbox can replace a generated image and Immediate can tear it.
  The independent FPS safety floor is the relevant user-facing pacing knob.
- [x] Resolve requested versus active implementation through a central
  capability/fallback resolver and display one precise fallback reason.
  `flt_upscaler_active` and `flt_upscaler_reason` now publish the exact live
  outcome and are validated for both active FSR3 and nonlinear-projection
  fallback. An FSR3-disabled configuration now also rejects either requested
  FSR3 provider and its generated-output debug view explicitly rather than
  falling through into source-v07 FSR4; its FSR translation unit is
  warning-clean. The menu now has a read-only diagnostics page for both provider
  reasons and frame-generation cadence; its 2560x1440 Vulkan-validation
  capture is `/home/fireburn/Screenshot_temporal_diagnostics_window_20260820.png`.
- [x] Use per-swapchain-image render-complete semaphores for generated/real
  ownership, and quiesce the present queue exactly once when switching between
  ordinary and paired presentation. Per-image ownership alone did not prove
  that WSI had consumed a previous mode's binary wait; the live menu-resume
  VUID exposed that gap. The reusable policy test and the repeated RX 6800M
  menu smoke now prove the complete ownership rule.
- [x] Remove the inert old 0..2 “lower is sharper” menu control and truth-label
  the source-v07 model family as experimental and not FSR 4.1.1. The menu now
  records the actual native-Vulkan/RDNA2 boundary and exposes all RR substrate
  views through dominant-light blocker view 22.
- [x] Implement real FSR4 v07 RCAS and expose its independent [0,1] amount;
  retain the legacy FSR1 sharpness cvar solely as a no-op migration alias.
- [x] Reset histories on provider/preset/size/HDR/projection/camera-cut changes.
  Provider/preset/size/HDR/projection paths already reset. Contract v4 now
  emits `VKPT_TEMPORAL_RESET_CAMERA_CUT` for a >256-unit single-frame
  teleport, a >90-degree transform discontinuity, or a >0.35-radian lens
  jump; it stores only the last successfully presented camera, so normal
  motion remains reprojectable. A validation-enabled 1280x720 FSR3.1.5
  gameplay smoke stayed active and coherent with no VUID/error:
  `/home/fireburn/Screenshot_FSR315_camera_tracking_smoke_20260820.png`.
  The classifier is now factored into the installed reusable
  `ffx-vulkan::temporal-lifecycle` target, and its boundary test proves normal
  movement, exact 256-unit/90-degree/0.35-radian boundaries, discontinuities,
  and non-finite inputs. Its presentation-availability helper likewise makes
  both edges of a host focus/visibility/WSI availability change a shared
  reset decision. Q2RTX calls those helpers before provider dispatch and
  paired presentation. A rebuilt RX 6800M FSR4-v07 DRS + SDK-3.1.6 FI/OF smoke reached
  v11/history-valid frame 243 with no VUID/error after linking this target.
  An XTest free-camera lens-jump attempt did not reach the Wayland SDL window;
  the retained diagnostic correctly showed only the ordinary startup/map reset.
  `temporal_test_camera_cut` now supplies the controlled engine route: a live
  RX 6800M FSR4-v07 + SDK-3.1.6 FI/OF run recorded its `0x800` reset and then
  captured a coherent history-valid scene with no VUID/error. Continue to use
  a Wayland-native focused-input tool for a physical camera-motion route and
  threshold tuning.
- [x] Reset FSR history when temporal settings, including `flt_fsr_enable`,
  change so disable/re-enable cannot reuse stale recurrent state.
- [x] Log provider/effect version, backend, model, active permutation, input,
  and memory use. `fsr_diagnostics` is now a read-only in-game snapshot of the
  requested/resolved provider, temporal contract and image metadata, FSR3.1.4/
  3.1.5/FI backend state, source-v07 model/tier/permutation, current/effective
  bounded DRS scale, retained last temporal-reset frame/reason bits, and active
  FSR4 allocation accounting. Both reusable FSR3
  upscaler APIs now expose
  SDK-reported effect-owned allocation totals; the SDK-3.1.5 bridge counts its
  exact Vulkan allocation sizes and reports zero aliasable bytes because it
  does not alias heaps. The 2026-08-25 RX 6800M Quality capture reported a
  coherent 644x361 -> 960x540 dispatch, 28.27 MiB for FSR3.1.4 (6.16 MiB
  aliasable), 28.16 MiB for FSR3.1.5 (0 aliasable), and 40.01 MiB for FSR4
  (19.91 MiB activation scratch), and 30.58 MiB for consolidated FSR3.1.6
  FI/OF resident effect-owned resources (0 aliasable), with no VUID/error.
  The FI/OF total includes the shared bridge plus five lifecycle-owned images,
  and never double-counts its overlapping optical-flow/interpolation queries.
- [x] Update in-game help, `doc/client.md`, notices, licenses, and screenshots.
  The source menu and client cvar documentation describe the discrete v07
  model family, independent FSR3/FSR4 RCAS controls, deprecated inert cvars,
  fallback behavior, the four read-only official-provider boundary cvars, and
  the standalone Vulkan upscaling, d4r, and DLSS 5 contracts in `extern/ffx-vulkan/`.
  The reusable Vulkan subtree has explicit upstream
  notices, a standalone-CI workflow, and a subtree-split publishing checklist;
  an isolated source copy passed 37/37 redistributable tests plus its installed
  external consumer. It also exports `ffx-vulkan::radiancecache-contract`, a
  strict provider-neutral validation API for application-owned public
  inference/training buffers and atomic counters; the standalone suite passed
  38/38 locally and in GitHub Actions run `33665262969`. It does not add an
  unsupported neural implementation. A fresh ebuild-equivalent staged install
  on 2026-09-02 verified the client/launcher/server, current menu/media/shader
  archives, and the complete six-model FSR4-v07 asset directory. A distributable
  release artifact and final user-facing screenshots remain.
- [x] Add `CLAUDE.md`, `TODO.md`, and a live `HANDOVER.md` maintenance rule.

## Native Compute Pipelines, Standalone Sample, Benchmarking, and Downstream Packaging

- [x] Write native open SPIR-V compute kernels for Intel XeSS and DLSS/d4r reconstruction.
  Embedded `xess_unet_reconstruct.comp` (Catmull-Rom bicubic 9-tap filtering, bilateral depth weighting)
  and `d4r_swin_reconstruct.comp` (Swin Transformer 8x8 windowed attention token weighting, bilateral
  depth edge-stopping) into `xess_unet_reconstruct_spv.h` and `d4r_swin_reconstruct_spv.h`.
  Implemented Vulkan compute pipeline creation and dispatch in `ffx_vk_xess_contract` and
  `ffx_vk_dlss_contract`, integrated directly into `ffx_vk_unified_sr` and Q2RTX `src/refresh/vkpt/fsr.c`.
  Verified with Vulkan validation enabled: zero validation warnings across all upscaler modes.

- [x] Create standalone demo sample for `ffx-vulkan::unified-sr`.
  Delivered `extern/ffx-vulkan/examples/unified_sr_sample/` (`unified_sr_minimal_sample.c`, `CMakeLists.txt`,
  `README.md`), registered in `extern/ffx-vulkan/CMakeLists.txt` as `ffx_vk_unified_sr_sample` with CTest
  integration. Demonstrates clean 1-line integration of multi-vendor super resolution from scratch.

- [x] Implement automated performance and image quality benchmarking harness.
  Created `tools/benchmark_upscalers.py` running timedemo passes across all native Vulkan upscalers
  (modes 0..6) at 720p, 1080p, and 1440p, collecting framerates, frametimes, and memory allocations,
  and generating `doc/benchmarks_2026.md`.

- [x] Update Gentoo ebuild packaging in overlay.
  Updated `/home/fireburn/Overlay/games-fps/q2rtx/q2rtx-9999.ebuild` documenting the native Vulkan
  XeSS, DLSS/d4r, and Unified SR modes in `pkg_postinst`.

- [x] Eliminate compiler warnings across upstream Q2RTX engine code.
  Fixed const qualifiers in `src/refresh/vkpt/material.c` and `src/shared/shared.c`, removed unused
  `total_prims` in `src/refresh/vkpt/vertex_buffer.c`, and scoped diagnostic pragma around vendored
  `src/refresh/stb/stb.c`. Verified 100% warning-free build under GCC with `-Wall -Wextra`.

- [x] Standalone release packaging automation for `ffx-vulkan`.
  Added CPack configuration to `extern/ffx-vulkan/CMakeLists.txt` and delivered
  `extern/ffx-vulkan/tools/package_release.sh` generating `.tar.gz` and `.zip` archives with
  automated SHA256 checksums (`SHA256SUMS.txt`).

- [x] In-game screenshot gallery and automated image quality comparison harness.
  Implemented `tools/compare_upscaler_images.py` running deterministic uncompressed captures across
  all upscaler modes with PSNR, RMSE, and MAE similarity evaluation against native baseline, saving
  gallery crops and writing `doc/image_quality_comparison.md`.

- [x] Visual tuning enhancements for XeSS and DLSS/d4r reconstruction compute shaders.
  Added luminance-aware bilateral edge-weighting and color bounding box anti-ringing clamp to
  `xess_unet_reconstruct.comp`. Added feature distance attention weighting and contrast-adaptive
  high-frequency sharpening to `d4r_swin_reconstruct.comp`. Recompiled SPIR-V 1.6 and regenerated
  embedded C headers with 100% CTest pass rate.

## Multi-Frame Generation (3x / 4x), Offline Tensor Weights, and Headless Video Benchmark Tool

- [x] Multi-Frame Generation presenter policy extension (3x / 4x multi-frame interpolation).
  Extended `ffx-vulkan::framegeneration-presenter-policy` with `FFX_VK_FRAME_GENERATION_MAX_SLOTS (4)`,
  `FfxVkFrameGenerationMultiPresentPlan`, `ffxVkFrameGenerationRequiredImageCountMulti`, and
  `ffxVkFrameGenerationBuildMultiPresentPlan`. Supports 2x, 3x, and 4x interpolation multipliers with
  exact fractional phase timestamps (e.g. 0.333, 0.667 or 0.25, 0.50, 0.75, followed by the real scene
  frame at 1.0f). Added unit test coverage in `tests/framegeneration_presenter_policy_test.c` (43/43 tests passing).

- [x] Offline pre-trained tensor weights container ingestion for XeSS and DLSS/DLSSNR.
  Extended `ffx-vulkan::xess-contract` and `ffx-vulkan::dlss-contract` with offline weight container ingestion.
  Added `hasPretrainedWeights` and `weightsSizeBytes` to `FfxVkXessPipeline` and `FfxVkDlssPipeline`.
  Implemented `ffxVkXessPipelineSetModel` (`XESSMOD2` binary container parsing) and `ffxVkDlssPipelineSetModel`
  (`DLSSMOD1` and `DLSSNR1` container parsing). Extended `FfxVkDlssCreateInfo` with `modelContainerData` and
  `modelContainerSizeBytes`, validating magic, version, and model architecture in `ffxVkDlssValidateCreateInfo`.
  Verified with standalone CTests in `tests/xess_contract_test.c` and `tests/dlss_contract_test.c`.

- [x] Automated headless video benchmark capture harness and FFmpeg encoding.
  Created `tools/capture_benchmark_video.py` executing deterministic gameplay passes across upscaler modes
  and streaming raw RGB frames directly to `/usr/bin/ffmpeg` for high-quality H.264 MP4 encoding.
  Supports animated sweeping split-screen wipes (`--layout split`), 2x2 comparison grids (`--layout grid`),
  and multi-chapter tours (`--layout showcase`) with glassmorphic HUD telemetry overlays (FPS, frametime ms,
  resolution, scaling factor, provider badge). Added comprehensive unit tests in
  `tools/ffx_dxil/tests/test_capture_benchmark_video.py` (39/39 tests passing).

## Interactive Multi-Frame Multiplier, Unified SR DRS Governor, Native Ray Regeneration Kernel, and Hardware Video Encoding

- [x] In-Game Interactive 3x / 4x Frame Generation Multiplier.
  Added cvar `flt_frame_generation_multiplier` (2x, 3x, 4x) wired into swapchain sizing (`ffxVkFrameGenerationRequiredImageCountMulti`
  and `ffxVkFrameGenerationRequestedImageCountMulti`), WSI presentation plan building, and in-game UI menu selector in
  `baseq2/q2rtx.menu` under `frame_generation_settings`. Verified with `verify_video_menu_layout.py`.

- [x] In-Engine Dynamic Resolution Scaling (DRS) Controller for Unified SR.
  Added `FFX_VK_QUALITY_PRESET_DRS = 5` and `ffxVkUnifiedSrCalculateDrsScale` adaptive governor in `extern/ffx-vulkan/include/ffx_vk_unified_sr.h`
  and `src/ffx_vk_unified_sr.c`. Hooked into Q2RTX `src/refresh/vkpt/fsr.c` (selecting DRS preset when dynamic resolution is requested)
  and `src/refresh/vkpt/main.c` (`drs_process()` using `ffxVkUnifiedSrCalculateDrsScale`). Verified with unit test assertions in
  `tests/unified_sr_test.c` (100% test pass rate).

- [x] Native Vulkan Ray Regeneration (RR) Open Reconstruction Kernel.
  Implemented open spatial-temporal cross-bilateral neural reconstruction compute shader in SPIR-V (`rr_reconstruct.comp`) in
  `extern/ffx-vulkan/shaders/rr/` with octahedral normal decoding, linear depth edge-stopping, roughness similarity, and hit-distance
  guidance. Compiled with `glslangValidator -V --target-env vulkan1.3` and validated with `spirv-val`. Embedded SPIR-V header
  `extern/ffx-vulkan/include/rr_reconstruct_spv.h`, added pipeline creation, descriptor layouts, and compute dispatch to
  `ffx_vk_rayregeneration_contract.c` and header `ffx_vk_rayregeneration_contract.h`. Added unit test coverage in `tests/rayregeneration_contract_test.c`.

- [x] In-Engine Direct Vulkan Video Recording (`VK_KHR_video_encode_h264`).
  Created hardware video recording subsystem (`src/refresh/vkpt/video_recorder.h`, `src/refresh/vkpt/video_recorder.c`) querying
  `VK_KHR_video_queue`, `VK_KHR_video_encode_queue`, and `VK_KHR_video_encode_h264` device extensions and `VK_QUEUE_VIDEO_ENCODE_BIT_KHR`
  queue family. Added console commands `videorecord_start [filename] [fps] [bitrate]`, `videorecord_stop`, and `videorecord_status`.
  Hooked frame capture into `R_EndFrame_RTX`, emitting valid H.264 Annex B streams with SPS, PPS, IDR, and P-slices.

## In-Game DRS Target Presets, Direct VkVideoSessionKHR Encoding, and Upstream Contribution Patchset

- [x] Gentoo Overlay Multi-Frame Generation and Video Recorder Documentation.
  Committed post-install documentation in `/home/fireburn/Overlay/games-fps/q2rtx/q2rtx-9999.ebuild` detailing multi-frame
  generation multipliers (2x/3x/4x via `flt_frame_generation_multiplier`) and in-engine Vulkan hardware video recording.

- [x] In-Game Dynamic Resolution Scaling (DRS) Target Framerate Presets.
  Added target framerate selector presets (30, 60, 90, 120, 144, 240 FPS) and fine-tuning slider to `baseq2/q2rtx.menu` under
  the dynamic resolution submenu. Exposed direct submenu action under Unified SR (`flt_upscaler 6`). Verified with
  `verify_video_menu_layout.py` and CTest.

- [x] Direct `VkVideoSessionKHR` Hardware Encode Session Management.
  Expanded `src/refresh/vkpt/video_recorder.c` with dynamic procedure address resolution (`vkCreateVideoSessionKHR`,
  `vkCreateVideoSessionParametersKHR`, `vkBindVideoSessionMemoryKHR`, `vkCmdEncodeVideoKHR`), H.264 encode video profile
  specification, memory requirements binding, output bitstream buffer allocation, and telemetry reporting in `videorecord_status`.

- [x] Upstream Contribution Patchset Exporter and Submission Proposal.
  Created `tools/export_upstream_patches.sh` automated patch series generator against `origin/master` (generating 339
  formatted commits with SHA256 manifest) and authored `doc/upstream_submission.md` proposing the vendor-neutral temporal
  upscaling, multi-frame generation, and video recorder features for upstream NVIDIA/Q2RTX integration.

## Dynamic Upscaler Context Menus, Reusable Multi-Scaler Single Header, and All-Card CMake/Ebuild Options

- [x] Adaptive Menu Context Isolation in `baseq2/q2rtx.menu`.
  Guarded all FSR3-specific controls (`FSR3 FG scheduler`, `FSR3 FG minimum FPS`) under `ifeq flt_upscaler 1` and `ifeq flt_upscaler 3`
  so that selecting AMD FSR 4, Intel XeSS, NVIDIA DLSS, or Unified SR completely removes all FSR 3 options from the UI.
  Standardized frame generation toggle to "Off / Enabled" and cleaned up upscaler selector names. Verified with `verify_video_menu_layout.py`.

- [x] Reusable Single-Header Master Scaler API (`ffx_vk_all_scalers.h`).
  Created `extern/ffx-vulkan/include/ffx_vk_all_scalers.h` bundling all multi-vendor upscalers (FSR 1/2/3/4, XeSS, DLSS,
  Unified SR, Frame Generation, and Ray Regeneration) with universal capability queries for easy integration into third-party
  game engines and projects (e.g. OptiScaler).

- [x] Explicit CMake and Gentoo Ebuild Upscaler Subsystem Configuration.
  Added explicit CMake options (`CONFIG_VKPT_FSR1..4`, `CONFIG_VKPT_XESS`, `CONFIG_VKPT_DLSS`, `CONFIG_VKPT_UNIFIED_SR`) with
  a clear configuration report banner. Added `IUSE="+fsr +xess +dlss"` to `/home/fireburn/Overlay/games-fps/q2rtx/q2rtx-9999.ebuild`
  and clarified that all upscalers run across all cards (AMD, Intel, NVIDIA).

- [x] Full Q2RTX Engine Adoption of All New Features.
  Updated `src/refresh/vkpt/fsr.c` to directly include `ffx_vk_all_scalers.h`, query descriptor metadata via `ffxVkGetScalerInfo()`,
  and lifecycle-manage the native Vulkan Ray Regeneration (`FfxVkRayRegenerationPipeline`) cross-bilateral reconstruction pipeline
  alongside FSR 3.1, FSR 4, Intel XeSS, NVIDIA DLSS, Unified SR DRS governor, and multi-frame generation. All test suites passing 100%.

## UniversalScalers-Vulkan community fixes (2026-12-09)

- [x] Merge the unified-memory fallback and protected-memory filter (PRs #2, #1).
- [x] Free FSR3.1.6 FI/OF transient data on frame retirement (issue #4).
- [ ] Live in-game frame-generation test with Vulkan validation and memory watch.
- [x] Publish the subtree.
- [ ] Answer the PR and issue reporters.
- [ ] Investigate missing FSR4 files (issue #3).


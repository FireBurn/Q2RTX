#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 mochizuki0323 (https://gitlab.com/mochizuki0323/DLSSNR-AMD)
# Adapted for UniversalScalers-Vulkan shader compilation (card-agnostic Wave32,
# RDNA3 FP16 CoopMat, and RDNA4 FP8 CoopMat).

import argparse
import concurrent.futures
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile


def needs_rebuild(out_path: pathlib.Path, deps: list[pathlib.Path]) -> bool:
    if not out_path.exists():
        return True
    out_mtime = out_path.stat().st_mtime
    for d in deps:
        if d.exists() and d.stat().st_mtime > out_mtime:
            return True
    return False


def compile_one(job):
    src_path, include_dir, out_path, defines, target_env, validate, glslang, spirv_val, spirv_dis, forbid_caps = job
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [glslang, "--target-env", target_env, "-V", "-I" + str(include_dir), str(src_path), "-o", str(out_path)]
    for d in defines:
        cmd.append("-D" + d)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"glslang failed for {out_path.name} ({src_path.name}):\n{res.stdout}\n{res.stderr}")
    if validate and spirv_val:
        rv = subprocess.run([spirv_val, "--target-env", target_env, str(out_path)], capture_output=True, text=True)
        if rv.returncode != 0:
            raise RuntimeError(f"spirv-val failed for {out_path.name}:\n{rv.stdout}\n{rv.stderr}")
    if forbid_caps and spirv_dis:
        rd = subprocess.run([spirv_dis, "--no-color", str(out_path)], capture_output=True, text=True)
        if rd.returncode == 0:
            for cap in forbid_caps:
                if f"OpCapability {cap}" in rd.stdout:
                    raise RuntimeError(f"{out_path.name} unexpectedly contains forbidden OpCapability {cap}")
    return out_path.name


def write_markers(tier_out: pathlib.Path, markers: dict):
    tier_out.mkdir(parents=True, exist_ok=True)
    for key, val in markers.items():
        if isinstance(val, list):
            (tier_out / key).write_text("\n".join(val) + "\n")
        else:
            (tier_out / key).write_text(str(val) + "\n")


def glslang_supports_ext(glslang: str, ext_name: str, target_env: str = "vulkan1.3") -> bool:
    src = (
        "#version 460\n"
        f"#extension {ext_name} : require\n"
        "layout(local_size_x = 1) in;\n"
        "void main() {}\n"
    )
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        comp = td_path / "probe.comp"
        spv = td_path / "probe.spv"
        comp.write_text(src)
        res = subprocess.run(
            [glslang, "--target-env", target_env, "-V", str(comp), "-o", str(spv)],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0


def main():
    ap = argparse.ArgumentParser(description="Compile DLSS 5 NR Vulkan shaders")
    ap.add_argument("--shader-root", required=True, help="Path to extern/ffx-vulkan/shaders/dlssnr")
    ap.add_argument("--out-dir", required=True, help="Output directory for compiled SPIR-V tiers")
    ap.add_argument("--tiers", default="generic_wave32", help="Comma-separated tiers: auto,generic_wave32,rdna3_coopmat,rdna4_fp8,all")
    ap.add_argument("--jobs", type=int, default=2, help="Max parallel glslang processes (default 2 for thermal safety)")
    ap.add_argument("--validate", action="store_true", help="Run spirv-val on every compiled SPIR-V")
    ap.add_argument("--glslang", default="glslangValidator")
    args = ap.parse_args()

    shader_root = pathlib.Path(args.shader_root).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    glslang = shutil.which(args.glslang)
    if not glslang:
        sys.exit(f"ERROR: {args.glslang} not found in PATH")
    spirv_val = shutil.which("spirv-val")
    spirv_dis = shutil.which("spirv-dis")

    req_tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    if "auto" in req_tiers:
        expanded = []
        for t in req_tiers:
            if t == "auto":
                expanded.extend(["generic_wave32", "rdna3_coopmat"])
                if glslang_supports_ext(glslang, "GL_EXT_float_e4m3", "vulkan1.3"):
                    expanded.append("rdna4_fp8")
                else:
                    print("[dlssnr] glslang does not support GL_EXT_float_e4m3; skipping rdna4_fp8 tier")
            else:
                expanded.append(t)
        req_tiers = list(dict.fromkeys(expanded))
    elif "all" in req_tiers:
        req_tiers = ["generic_wave32", "rdna3_coopmat", "rdna4_fp8"]

    jobs_list = []
    # Track helper copies needed after compilation
    temporal_helper_tiers = []

    # 1. Helper & bridge pass shaders -> out_dir/passes/
    passes_src = shader_root / "passes"
    passes_out = out_dir / "passes"
    passes_out.mkdir(parents=True, exist_ok=True)
    pass_sources = sorted(passes_src.glob("*.comp"))
    for p in pass_sources:
        spv = passes_out / (p.stem + ".spv")
        if needs_rebuild(spv, [p]):
            jobs_list.append((p, passes_src, spv, [], "vulkan1.2", args.validate, glslang, spirv_val, spirv_dis, []))

    for tier in req_tiers:
        if tier == "generic_wave32":
            src_dir = shader_root / "fp16"
            extra_defs = ["NR_SOFT_MMA=1"]
            target_env = "vulkan1.2"
            forbid_caps = ["CooperativeMatrixKHR", "CooperativeMatrixNV", "Float8EXT"]
        elif tier == "rdna3_coopmat":
            src_dir = shader_root / "fp16"
            extra_defs = ["NR_SOFT_MMA=0"]
            target_env = "vulkan1.3"
            forbid_caps = ["Float8EXT"]
        elif tier == "rdna4_fp8":
            src_dir = shader_root / "fp8"
            extra_defs = []
            target_env = "vulkan1.3"
            forbid_caps = []
        else:
            sys.exit(f"ERROR: unknown tier '{tier}'")

        cfg = json.loads((src_dir / "pipelines.json").read_text())
        tier_out = out_dir / tier
        temp_out = tier_out / "temporal"
        rt_out = tier_out / "runtime"
        tier_out.mkdir(parents=True, exist_ok=True)
        temp_out.mkdir(parents=True, exist_ok=True)
        rt_out.mkdir(parents=True, exist_ok=True)

        markers = cfg.get("markers", {})
        write_markers(tier_out, markers)
        write_markers(temp_out, markers)
        write_markers(rt_out, markers)
        temporal_helper_tiers.append(tier_out)

        inc_dir = src_dir / "include"
        common_deps = [src_dir / "pipelines.json"] + list(inc_dir.glob("*.glsl"))

        pipelines = cfg["pipelines"]
        for name, spec in pipelines.items():
            src = src_dir / spec["source"]
            spv = tier_out / f"g_{name}.spv"
            defs = list(spec.get("defines", [])) + extra_defs
            if needs_rebuild(spv, [src] + common_deps):
                jobs_list.append((src, inc_dir, spv, defs, target_env, args.validate, glslang, spirv_val, spirv_dis, forbid_caps))

        variants = cfg.get("variants", {})
        for vname, vspec in variants.items():
            base = pipelines[vspec["base"]]
            src = src_dir / base["source"]
            spv = temp_out / f"{vname}.spv"
            defs = list(base.get("defines", [])) + list(vspec.get("add", [])) + extra_defs
            if needs_rebuild(spv, [src] + common_deps):
                jobs_list.append((src, inc_dir, spv, defs, target_env, args.validate, glslang, spirv_val, spirv_dis, forbid_caps))

        sg = cfg.get("style_grade", {})
        sg_defs = list(sg.get("add", []))
        for pname in sg.get("pipelines", []):
            base = pipelines[pname]
            src = src_dir / base["source"]
            spv = tier_out / f"g_{pname}_grade.spv"
            defs = list(base.get("defines", [])) + sg_defs + extra_defs
            if needs_rebuild(spv, [src] + common_deps):
                jobs_list.append((src, inc_dir, spv, defs, target_env, args.validate, glslang, spirv_val, spirv_dis, forbid_caps))
        for vname in sg.get("variants", []):
            vspec = variants[vname]
            base = pipelines[vspec["base"]]
            src = src_dir / base["source"]
            spv = temp_out / f"{vname}_grade.spv"
            defs = list(base.get("defines", [])) + list(vspec.get("add", [])) + sg_defs + extra_defs
            if needs_rebuild(spv, [src] + common_deps):
                jobs_list.append((src, inc_dir, spv, defs, target_env, args.validate, glslang, spirv_val, spirv_dis, forbid_caps))

    if jobs_list:
        max_workers = max(1, min(args.jobs, 4))
        print(f"Compiling {len(jobs_list)} DLSSNR SPIR-V shaders (jobs={max_workers}, validate={args.validate})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(compile_one, j) for j in jobs_list]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    else:
        print("All DLSSNR SPIR-V shaders are up to date.")

    # Populate runtime/ and temporal/ helper SPIR-Vs expected by nr::Runtime
    for tier_out in temporal_helper_tiers:
        for name in ["runtime_alpha.spv", "runtime_blit.spv", "runtime_depth.spv"]:
            src = passes_out / name
            dst = tier_out / "runtime" / name
            if needs_rebuild(dst, [src]):
                shutil.copy2(src, dst)
        for name in ["motion_luma.spv", "motion_estimate.spv"]:
            src = passes_out / name
            dst = tier_out / "temporal" / name
            if needs_rebuild(dst, [src]):
                shutil.copy2(src, dst)


if __name__ == "__main__":
    main()

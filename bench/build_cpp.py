#!/usr/bin/env python3
"""Compile cpp/omp_rollout.cpp into both CLI binary and shared library."""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "cpp" / "omp_rollout.cpp"
OUT = ROOT / "build" / "omp_rollout"
OUT_LIB = ROOT / "build" / "libomp_rollout.so"


def find_compiler() -> str | None:
    """Return the first usable C++ compiler on PATH or in user micromamba."""
    candidates = [
        os.environ.get("CXX", ""),
        "g++",
        "clang++",
        "x86_64-conda-linux-gnu-g++",
        str(pathlib.Path.home() / "mamba" / "hpc" / "bin" / "x86_64-conda-linux-gnu-g++"),
    ]
    for cand in candidates:
        if not cand:
            continue
        found = shutil.which(cand)
        if found:
            return found
        if pathlib.Path(cand).is_file():
            return cand
    return None


def find_mujoco_paths() -> tuple[pathlib.Path, pathlib.Path, pathlib.Path] | None:
    """Locate mujoco package directory, include dir, and shared library."""
    try:
        import mujoco  # noqa: PLC0415
    except ImportError:
        return None

    mj_dir = pathlib.Path(mujoco.__file__).resolve().parent
    inc_dir = mj_dir / "include"
    libs = sorted(mj_dir.glob("libmujoco.so*"))
    if not libs:
        libs = sorted(mj_dir.glob("libmujoco*.dylib"))
    if not (inc_dir / "mujoco" / "mujoco.h").is_file() or not libs:
        return None
    return mj_dir, inc_dir, libs[0]


def _common_flags(cxx: str, mj_dir: pathlib.Path, inc_dir: pathlib.Path, lib_path: pathlib.Path) -> list[str]:
    rpaths = [str(mj_dir)]
    cxx_lib_dir = pathlib.Path(cxx).resolve().parent.parent / "lib"
    if cxx_lib_dir.is_dir():
        rpaths.append(str(cxx_lib_dir))
    flags = [
        cxx, "-O3", "-std=c++17", "-fopenmp",
        f"-I{inc_dir}", str(SRC), f"-L{mj_dir}", f"-l:{lib_path.name}",
    ]
    for rp in rpaths:
        flags.append(f"-Wl,-rpath,{rp}")
    return flags


def build(force: bool = False) -> pathlib.Path | None:
    """Compile the C++ OpenMP CLI binary and shared library."""
    cli_fresh = OUT.is_file() and OUT.stat().st_mtime >= SRC.stat().st_mtime
    lib_fresh = OUT_LIB.is_file() and OUT_LIB.stat().st_mtime >= SRC.stat().st_mtime
    if cli_fresh and lib_fresh and not force:
        return OUT

    cxx = find_compiler()
    mj_paths = find_mujoco_paths()
    if cxx is None or mj_paths is None:
        return None

    mj_dir, inc_dir, lib_path = mj_paths
    OUT.parent.mkdir(parents=True, exist_ok=True)
    base_cmd = _common_flags(cxx, mj_dir, inc_dir, lib_path)

    if not cli_fresh or force:
        subprocess.run([*base_cmd, "-o", str(OUT)], check=True)
    if not lib_fresh or force:
        subprocess.run([*base_cmd, "-DBUILD_SHARED_LIB", "-shared", "-fPIC", "-o", str(OUT_LIB)], check=True)
    return OUT


def main() -> int:
    force = "--force" in sys.argv[1:]
    out = build(force=force)
    if out is None:
        print("Skipped C++ build: compiler or mujoco C headers/lib not found.", file=sys.stderr)
        return 1
    print(f"Built {OUT} and {OUT_LIB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

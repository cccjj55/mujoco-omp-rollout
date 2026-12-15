"""Drop-in Python wrapper around the C++17 + OpenMP MuJoCo rollout pool."""
from __future__ import annotations

import ctypes
import os
import pathlib
import tempfile

import numpy as np

from bench.build_cpp import OUT_LIB, build as build_cpp


def _load_lib() -> ctypes.CDLL:
    if not OUT_LIB.is_file():
        build_cpp()
    if not OUT_LIB.is_file():
        raise RuntimeError(f"Could not build or locate {OUT_LIB}")

    lib = ctypes.CDLL(str(OUT_LIB))
    lib.mj_omp_pool_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.mj_omp_pool_create.restype = ctypes.c_void_p

    lib.mj_omp_pool_nq.argtypes = [ctypes.c_void_p]
    lib.mj_omp_pool_nq.restype = ctypes.c_int

    lib.mj_omp_pool_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mj_omp_pool_step.restype = ctypes.c_int

    lib.mj_omp_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.mj_omp_pool_destroy.restype = None
    return lib


class RolloutPool:
    """Thread-local mjData rollout pool bypassing Python FFI and GIL overhead."""

    def __init__(self, xml_path_or_str: str | os.PathLike[str], n_threads: int = 4) -> None:
        self._lib = _load_lib()
        self._tmp_path: pathlib.Path | None = None
        text_or_path = str(xml_path_or_str)
        if "<mujoco" in text_or_path:
            fd, tmp = tempfile.mkstemp(suffix=".xml", prefix="mj_omp_")
            os.close(fd)
            self._tmp_path = pathlib.Path(tmp)
            self._tmp_path.write_text(text_or_path, encoding="utf-8")
            xml_path = str(self._tmp_path)
        else:
            xml_path = text_or_path

        self._handle = self._lib.mj_omp_pool_create(xml_path.encode("utf-8"), int(n_threads))
        if not self._handle:
            self.close()
            raise RuntimeError(f"Failed to load MuJoCo XML: {xml_path}")
        self.nq = int(self._lib.mj_omp_pool_nq(self._handle))

    def step(
        self, n_envs: int, n_steps: int, qpos0: np.ndarray | None = None
    ) -> tuple[np.ndarray, float]:
        """Reset all n_envs, step each n_steps, and return (final_qpos, elapsed_s)."""
        if not self._handle:
            raise RuntimeError("RolloutPool is closed")

        qpos_in_ptr = ctypes.POINTER(ctypes.c_double)()
        if qpos0 is not None:
            arr0 = np.ascontiguousarray(qpos0, dtype=np.float64)
            if arr0.shape != (n_envs, self.nq):
                raise ValueError(f"qpos0 must have shape {(n_envs, self.nq)}, got {arr0.shape}")
            if not np.isfinite(arr0).all():
                raise ValueError("qpos0 must contain only finite values")
            qpos_in_ptr = arr0.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        out = np.empty((n_envs, self.nq), dtype=np.float64)
        elapsed = ctypes.c_double(0.0)
        rc = self._lib.mj_omp_pool_step(
            self._handle,
            int(n_envs),
            int(n_steps),
            qpos_in_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(elapsed),
        )
        if rc != 0:
            raise RuntimeError(f"mj_omp_pool_step failed with code {rc}")
        return out, float(elapsed.value)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.mj_omp_pool_destroy(self._handle)
            self._handle = None
        if getattr(self, "_tmp_path", None) and self._tmp_path.is_file():
            self._tmp_path.unlink(missing_ok=True)
            self._tmp_path = None

    def __enter__(self) -> RolloutPool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

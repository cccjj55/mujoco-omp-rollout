#!/usr/bin/env python3
"""How many MuJoCo environments can N cores actually drive?

Compares six execution modes over identical physics and verifies final-state
checksum invariance against the serial baseline before reporting throughput:
  serial      1 process, pre-built MjModel/MjData reused across tasks
  threads     ThreadPoolExecutor with thread-local MjModel/MjData (isolates GIL)
  proc_cold   ProcessPoolExecutor re-parsing XML per task (v1 baseline)
  proc_reuse  ProcessPoolExecutor keeping MjModel/MjData alive in workers (v2)
  mj_rollout  mujoco.rollout.rollout C++ threadpool (records full trajectory)
  cpp_openmp  C++17 + OpenMP threadpool over per-thread mjData (v3, zero Python/IPC)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import mujoco
import mujoco.rollout
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.build_cpp import build as build_cpp  # noqa: E402

QPOS0 = 0.25


def _chain_xml(bodies: int) -> str:
    chain = "".join(
        f'<body pos="0 0 {-0.1 * i}"><joint type="hinge" axis="0 1 0"/>'
        f'<geom type="capsule" fromto="0 0 -0.1 0 0 0" size="0.02"/></body>'
        for i in range(bodies)
    )
    return (
        '<mujoco><option timestep="0.002"/><worldbody>'
        f'<body pos="0 0 1">{chain}</body></worldbody></mujoco>'
    )


MODELS = {
    "1body": _chain_xml(1),
    "12body": _chain_xml(12),
}

_PROC_MODEL: mujoco.MjModel | None = None
_PROC_DATA: mujoco.MjData | None = None
_THREAD_LOCAL = threading.local()


def _step_reused(model: mujoco.MjModel, data: mujoco.MjData, steps: int) -> float:
    mujoco.mj_resetData(model, data)
    if model.nq > 0:
        data.qpos[0] = QPOS0
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return float(np.sum(data.qpos))


def _run_cold(xml: str, steps: int) -> float:
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return _step_reused(model, data, steps)


def _init_proc_worker(xml: str) -> None:
    global _PROC_MODEL, _PROC_DATA
    _PROC_MODEL = mujoco.MjModel.from_xml_string(xml)
    _PROC_DATA = mujoco.MjData(_PROC_MODEL)


def _run_proc_reused(steps: int) -> float:
    assert _PROC_MODEL is not None and _PROC_DATA is not None
    return _step_reused(_PROC_MODEL, _PROC_DATA, steps)


def _run_thread_reused(xml: str, steps: int) -> float:
    if getattr(_THREAD_LOCAL, "xml", None) != xml:
        _THREAD_LOCAL.xml = xml
        _THREAD_LOCAL.model = mujoco.MjModel.from_xml_string(xml)
        _THREAD_LOCAL.data = mujoco.MjData(_THREAD_LOCAL.model)
    return _step_reused(_THREAD_LOCAL.model, _THREAD_LOCAL.data, steps)


def _summarize(samples: list[float]) -> tuple[float, float, float]:
    best = min(samples)
    median = statistics.median(samples)
    spread_pct = (median - best) / best * 100.0 if best > 0 else 0.0
    return best, median, spread_pct


def _bench_serial(xml: str, tasks: int, steps: int, reps: int) -> tuple[float, float, float, float]:
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    _step_reused(model, data, steps)
    samples = []
    chk = 0.0
    for _ in range(reps):
        t0 = time.perf_counter()
        chk = sum(_step_reused(model, data, steps) for _ in range(tasks))
        samples.append(time.perf_counter() - t0)
    return (*_summarize(samples), chk)


def _bench_threads(
    xml: str, tasks: int, steps: int, workers: int, reps: int
) -> tuple[float, float, float, float]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda _: _run_thread_reused(xml, min(steps, 10)), range(workers)))
        samples = []
        chk = 0.0
        for _ in range(reps):
            t0 = time.perf_counter()
            chk = sum(pool.map(lambda _: _run_thread_reused(xml, steps), range(tasks)))
            samples.append(time.perf_counter() - t0)
    return (*_summarize(samples), chk)


def _bench_proc_cold(
    xml: str, tasks: int, steps: int, workers: int, reps: int
) -> tuple[float, float, float, float]:
    samples = []
    chk = 0.0
    for _ in range(reps):
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chk = sum(pool.map(_run_cold, [xml] * tasks, [steps] * tasks))
        samples.append(time.perf_counter() - t0)
    return (*_summarize(samples), chk)


def _bench_proc_reuse(
    xml: str, tasks: int, steps: int, workers: int, reps: int
) -> tuple[float, float, float, float]:
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_proc_worker, initargs=(xml,)
    ) as pool:
        list(pool.map(_run_proc_reused, [min(steps, 10)] * workers))
        samples = []
        chk = 0.0
        for _ in range(reps):
            t0 = time.perf_counter()
            chk = sum(pool.map(_run_proc_reused, [steps] * tasks))
            samples.append(time.perf_counter() - t0)
    return (*_summarize(samples), chk)


def _bench_mj_rollout(
    xml: str, tasks: int, steps: int, workers: int, reps: int
) -> tuple[float, float, float, float]:
    model = mujoco.MjModel.from_xml_string(xml)
    ref_data = mujoco.MjData(model)
    mujoco.mj_resetData(model, ref_data)
    if model.nq > 0:
        ref_data.qpos[0] = QPOS0
    nstate = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    s0 = np.zeros(nstate, dtype=np.float64)
    mujoco.mj_getState(model, ref_data, s0, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    init_states = np.tile(s0, (tasks, 1))
    state_buf = np.empty((tasks, steps, nstate), dtype=np.float64)
    datas = [mujoco.MjData(model) for _ in range(workers)]

    model_list = [model] * tasks
    try:
        mujoco.rollout.rollout(
            model_list, datas, init_states, nstep=steps, state=state_buf,
            skip_checks=True, persistent_pool=True,
        )
        samples = []
        chk = 0.0
        for _ in range(reps):
            t0 = time.perf_counter()
            mujoco.rollout.rollout(
                model_list, datas, init_states, nstep=steps, state=state_buf,
                skip_checks=True, persistent_pool=True,
            )
            samples.append(time.perf_counter() - t0)
        chk = float(np.sum(state_buf[:, -1, 1:1 + model.nq]))
    finally:
        mujoco.rollout.shutdown_persistent_pool()
    return (*_summarize(samples), chk)


def _bench_cpp_openmp(
    cpp_bin: pathlib.Path, xml_path: str, tasks: int, steps: int, workers: int, reps: int
) -> tuple[float, float, float, float]:
    out = subprocess.check_output(
        [str(cpp_bin), xml_path, str(tasks), str(steps), str(workers), str(reps), str(QPOS0)],
        text=True,
    ).strip()
    data = json.loads(out)
    return float(data["best_s"]), float(data["median_s"]), float(data["spread_pct"]), float(data["checksum"])


def fingerprint() -> dict:
    cpu = platform.processor() or platform.machine()
    return {
        "platform": f"{platform.system()} {platform.release()}",
        "cpu": cpu,
        "cores": os.cpu_count(),
        "mujoco": mujoco.__version__,
        "python": platform.python_version(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tasks", type=int, default=48)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--require-cpp", action="store_true")
    ap.add_argument("--skip-cold", action="store_true")
    args = ap.parse_args()

    cpp_bin = build_cpp()
    if cpp_bin is None and args.require_cpp:
        print("Error: --require-cpp set, but C++ OpenMP build failed.", file=sys.stderr)
        return 2

    tasks = 12 if args.quick else args.tasks
    if args.quick:
        sweep = [("1body", 400), ("12body", 400)]
        worker_list = [2, 4]
        reps = 1
    else:
        sweep = [("1body", 200), ("1body", 4000), ("12body", 200), ("12body", 4000)]
        worker_list = [1, 2, 4, 6, 12]
        reps = args.reps

    fp = fingerprint()
    print(f"# {fp['platform']} · {fp['cores']} logical CPUs · mujoco {fp['mujoco']} · py {fp['python']}")
    print(f"# tasks={tasks}, reps={reps}, cpp_openmp={'yes' if cpp_bin else 'no'}")

    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        xml_paths = {}
        for name, xml in MODELS.items():
            p = pathlib.Path(tmpdir) / f"{name}.xml"
            p.write_text(xml, encoding="utf-8")
            xml_paths[name] = str(p)

        for model_name, steps in sweep:
            xml = MODELS[model_name]
            env_steps = tasks * steps
            base, med, spr, ref_chk = _bench_serial(xml, tasks, steps, reps)
            rows.append(
                dict(
                    model=model_name, steps_per_task=steps, mode="serial", workers=1,
                    best_s=round(base, 6), median_s=round(med, 6), spread_pct=round(spr, 2),
                    speedup=1.0, env_steps_per_s=round(env_steps / base),
                    checksum=round(ref_chk, 6),
                )
            )
            print(f"\n--- {model_name}, {steps} steps/task ({env_steps} steps) --- serial {base * 1e3:7.2f} ms ({env_steps / base:,.0f}/s)")

            def record(mode: str, workers: int, res: tuple[float, float, float, float]) -> None:
                best_s, med_s, spr_pct, chk = res
                if (not np.isfinite([chk, ref_chk]).all()
                        or abs(chk - ref_chk) > 1e-3 * max(1.0, abs(ref_chk))):
                    raise RuntimeError(
                        f"Checksum mismatch for {model_name} {mode} w={workers}: got {chk}, expected {ref_chk}"
                    )
                speedup = base / best_s
                throughput = env_steps / best_s
                rows.append(
                    dict(
                        model=model_name, steps_per_task=steps, mode=mode, workers=workers,
                        best_s=round(best_s, 6), median_s=round(med_s, 6), spread_pct=round(spr_pct, 2),
                        speedup=round(speedup, 3), env_steps_per_s=round(throughput),
                        checksum=round(chk, 6),
                    )
                )
                print(
                    f"  {mode:<10} w={workers:<2}  {best_s * 1e3:7.2f} ms  x{speedup:5.2f}  "
                    f"{throughput:10,.0f}/s  spread={spr_pct:4.1f}%"
                )

            for w in worker_list:
                if w == 1:
                    if cpp_bin is not None:
                        record("cpp_openmp", w, _bench_cpp_openmp(cpp_bin, xml_paths[model_name], tasks, steps, w, reps))
                    continue

                record("threads", w, _bench_threads(xml, tasks, steps, w, reps))
                if not args.skip_cold and (args.quick or w in (4, 12)):
                    record("proc_cold", w, _bench_proc_cold(xml, tasks, steps, w, reps))
                record("proc_reuse", w, _bench_proc_reuse(xml, tasks, steps, w, reps))
                record("mj_rollout", w, _bench_mj_rollout(xml, tasks, steps, w, reps))
                if cpp_bin is not None:
                    record("cpp_openmp", w, _bench_cpp_openmp(cpp_bin, xml_paths[model_name], tasks, steps, w, reps))

    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        env_path = out_path.with_suffix(".env.txt")
        with env_path.open("w", encoding="utf-8") as fh:
            for key, value in fp.items():
                fh.write(f"{key}: {value}\n")
        print(f"\nwrote {out_path} and {env_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""How many MuJoCo environments can N cores actually drive?

Three execution modes over the same work:
  serial      one process, one model, all steps in a Python loop
  threads     ThreadPoolExecutor over environments
  processes   ProcessPoolExecutor over environments

The interesting quantity is not the peak speedup, it is the crossover: below some amount of
work per task, every form of parallelism loses to the plain loop.

Usage:
    python bench/parallel.py                 # full sweep, ~2 minutes
    python bench/parallel.py --quick         # small sweep for CI
    python bench/parallel.py --out results/parallel.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import mujoco

# Two models with very different cost per step: one free-falling body, and a 12-link chain.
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


def _run(xml: str, steps: int) -> int:
    """Worker body: build a model, step it. Returns the step count so the map() has a value."""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return steps


def _timed(mode: str, xml: str, tasks: int, steps: int, workers: int, reps: int) -> float:
    best = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        if mode == "serial":
            for _ in range(tasks):
                _run(xml, steps)
        elif mode == "threads":
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda _: _run(xml, steps), range(tasks)))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_run, [xml] * tasks, [steps] * tasks))
        best = min(best, time.perf_counter() - start)
    return best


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
    ap.add_argument("--tasks", type=int, default=12)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tasks = args.tasks
    if args.quick:
        sweep = [("1body", 400), ("12body", 400)]
        worker_list = [1, 2, 4]
        reps = 1
    else:
        sweep = [("1body", 200), ("1body", 4000), ("12body", 200), ("12body", 4000)]
        worker_list = [2, 4, 8, 12]
        reps = args.reps

    fp = fingerprint()
    print(f"# {fp['platform']} · {fp['cores']} cores · mujoco {fp['mujoco']} · py {fp['python']}")
    print(f"# {tasks} tasks per configuration, best of {reps}")

    rows = []
    for model_name, steps in sweep:
        xml = MODELS[model_name]
        base = _timed("serial", xml, tasks, steps, 1, reps)
        env_steps = tasks * steps
        rows.append(
            dict(model=model_name, steps_per_task=steps, mode="serial", workers=1,
                 seconds=round(base, 6), speedup=1.0, env_steps_per_s=round(env_steps / base))
        )
        print(f"--- {model_name}, {steps} steps/task ---  serial {base * 1e3:8.1f} ms")
        for workers in worker_list:
            for mode in ("threads", "processes"):
                seconds = _timed(mode, xml, tasks, steps, workers, reps)
                speedup = base / seconds
                rows.append(
                    dict(model=model_name, steps_per_task=steps, mode=mode, workers=workers,
                         seconds=round(seconds, 6), speedup=round(speedup, 3),
                         env_steps_per_s=round(env_steps / seconds))
                )
                print(f"    {mode:<9} w={workers:<3} {seconds * 1e3:8.1f} ms  x{speedup:5.2f}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with open(args.out.replace(".csv", ".env.txt"), "w") as fh:
            for key, value in fp.items():
                fh.write(f"{key}: {value}\n")
        print(f"\nwrote {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

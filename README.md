# mujoco-omp-rollout

> **Why I built this:** Everyone repeats *"MuJoCo releases the GIL, so just throw threads at it."*
> When I actually tried `ThreadPoolExecutor` on a 12-thread laptop, throughput crashed **20× slower
> than single-threaded Python**. I wrote this repo to pin down where the time really goes—and
> packaged the C++17 + OpenMP pool as a minimal drop-in Python wrapper (`RolloutPool`).

![MuJoCo 12-Thread Parallelism: Python GIL vs Process Reuse vs C++ OpenMP](docs/parallel_scaling.svg)

## Drop-in `RolloutPool` (5 lines, zero GIL / zero IPC)

If you just want to roll out your own MuJoCo XML across OpenMP threads with per-thread `mjData*`:

```python
from mujoco_omp_rollout import RolloutPool

with RolloutPool("path/to/model.xml", n_threads=4) as pool:
    qpos_final, elapsed_s = pool.step(n_envs=48, n_steps=4000, qpos0=init_qpos)
```

`RolloutPool` compiles `cpp/omp_rollout.cpp` into a shared library against your active `pip install mujoco`
headers and shared lib, keeping one read-only `mjModel*` and thread-local `mjData*` buffers.

## Benchmark: 6 execution modes, same physics

Every mode starts from identical `qpos[0] = 0.25` and is checked for final-state `qpos` checksum
invariance against `serial` before reporting throughput:

| mode | what it does |
| --- | --- |
| `serial` | 1 process, pre-built `MjModel`/`MjData` reused across tasks (Python loop baseline) |
| `threads` | `ThreadPoolExecutor` with thread-local pre-built `MjModel`/`MjData` (isolates GIL) |
| `proc_cold` | `ProcessPoolExecutor` re-parsing XML & allocating `MjData` per task |
| `proc_reuse` | `ProcessPoolExecutor` keeping `MjModel`/`MjData` alive inside persistent workers |
| `mj_rollout` | MuJoCo's official multi-threaded C++ `mujoco.rollout.rollout` (records full trajectory) |
| `cpp_openmp` | Custom C++17 + OpenMP threadpool over per-thread `mjData*` (zero Python/IPC) |

### Results (`i7-14650HX`, 6 physical cores / 12 threads, WSL2, MuJoCo 4.0.1, gcc 16.2.0)

48 tasks per configuration, best of 5 timed runs after an untimed warmup.

**Small work per task (200 steps/task · 9,600 env-steps) — overhead regime**

| model | py `serial` | `threads` w=12 | `proc_cold` w=12 | `proc_reuse` w=12 | `mj_rollout` w=12 | `cpp_openmp` w=4 | `cpp_openmp` w=12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1body` | 10.50 ms (914k/s) | 188.97 ms (**0.06×**) | 25.45 ms (0.41×) | 6.93 ms (1.52×) | 1.74 ms (6.02×) | **1.08 ms (9.76× · 8.93M/s)** | 7.97 ms (1.32×) |
| `12body` | 64.10 ms (150k/s) | 196.74 ms (**0.33×**) | 35.95 ms (1.78×) | 13.46 ms (4.76×) | 11.08 ms (5.79×) | 16.25 ms (3.95×) | **10.42 ms (6.15× · 921k/s)** |

**Large work per task (4,000 steps/task · 192,000 env-steps) — compute regime**

| model | py `serial` | `cpp_openmp` w=1 | `threads` w=4 | `threads` w=12 | `proc_cold` w=12 | `proc_reuse` w=12 | `mj_rollout` w=12 | `cpp_openmp` w=12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1body` | 198.41 ms (968k/s) | 76.23 ms (**2.60×**) | 2091.46 ms (0.09×) | 3739.95 ms (**0.05×**) | 58.22 ms (3.41×) | 35.33 ms (5.62×) | 29.80 ms (6.66×) | **17.86 ms (11.11× · 10.75M/s)** |
| `12body` | 1846.75 ms (104k/s) | 1675.47 ms (1.10×) | 598.30 ms (3.09×) | 4280.32 ms (**0.43×**) | 377.98 ms (4.89×) | 335.26 ms (5.51×) | **326.92 ms (5.65× · 587k/s)** | 339.00 ms (5.45× · 566k/s) |

## What actually surprised me

1. **Moving the loop into C++ gives 2.60× on `1body` with just ONE core.** 62% of single-body CPU time
   in Python was crossing the Python→C FFI boundary every step. On `12body`, each physics step is
   ~10× heavier, so Python wrapper overhead drops to ~10%.
2. **Thread pools fail even with zero XML parsing.** Every thread already owned its own pre-built
   `MjModel` and `MjData`. Yet `1body w=12` still cratered to **0.05×** because GIL acquire/release
   thrashing dwarfs a few microseconds of C math.
3. **Worker reuse recovers `3.41× → 5.62×`**, matching C++ OpenMP (`335 ms` vs `339 ms`) once tasks
   run long enough to amortize IPC (`12body, 4000 steps`).
4. **Why `cpp_openmp` beats `mujoco.rollout` on `1body` (`10.75M/s` vs `6.44M/s`), and why both cap at ~5.6× on `12body`.**
   `mujoco.rollout` writes the full `(48 × 4000 × nstate)` trajectory buffer to DRAM; `cpp_openmp` keeps
   `mjData` in cache and returns only final states. Meanwhile, `lscpu` shows **6 physical cores × 2 SMT**:
   heavy `12body` math saturates all 6 physical cores around `~5.5×–5.7×`.
5. **More OpenMP threads can still lose on tiny batches.** On `1body, 200 steps` (~1 ms total), `w=4`
   hits **1.08 ms (9.76×)** while `w=12` slows to **7.97 ms (1.32×)** from thread-barrier latency.

## Reproduce

```bash
pip install -r requirements.txt
python bench/build_cpp.py              # builds CLI + build/libomp_rollout.so
python -m pytest tests -v              # checks RolloutPool matches Python mj_step element-by-element
python bench/parallel.py --out results/parallel.csv
python scripts/plot_svg.py             # regenerates docs/parallel_scaling.svg
```

## Attribution & License

Architecture patterns studied from `google-deepmind/mujoco`, `google-deepmind/mujoco_mpc`, and
`sail-sg/envpool` are documented in [NOTICE.md](NOTICE.md). MIT License.

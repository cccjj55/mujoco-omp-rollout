# MuJoCo parallel rollouts with OpenMP

`RolloutPool` runs batches of MuJoCo simulations from Python using a C++17 stepping loop. On an i7-14650HX, 12 OpenMP workers ran 48 single-body trajectories of 4,000 steps each in **17.86 ms**, compared with 198.41 ms for the serial Python loop (11.11×, best of five runs).

[Python API](#python-api) · [Benchmark results](#throughput-benchmark) · [Reproduce the benchmark](#reproduce-the-benchmark) · [C++ implementation](cpp/omp_rollout.cpp)

## Return spring simulation

A simulated sorting lever has 600 ms to return within ±2° before the next item arrives. **11 of 13 release angles** met the tolerance. Releases at ±60° left residual angles of ±2.019°. This single check on a synthetic hinge model cannot establish sustained stability.

![Lever angle after 600 ms for 13 initial positions. Only the two extreme releases fall outside tolerance.](docs/return_spring.png)

The [example and MJCF model](bench/return_spring.py) use four workers to run all 13 initial positions in forward and reverse order. Reversing the batch checks whether the previous simulation affects the reused state. Both passes match serial `mj_step` within an absolute tolerance of `1e-12` rad for each final angle. The pool rejects nonfinite inputs.

[Per-angle results](docs/return_spring.csv) · [Pool tests](tests/test_pool.py)

Run on Linux or WSL2 with `g++` and OpenMP. The first pool call builds the shared library.

```bash
python -m pip install -r requirements.txt pytest
python -m bench.return_spring
python -m pytest tests -v
```

## Python API

Workers share a read-only `mjModel`. Each worker reuses its own `mjData` buffer. One call passes the full batch of initial positions and returns terminal positions. Use MuJoCo's official rollout API to retain intermediate states.

```python
from mujoco_omp_rollout import RolloutPool
from bench.return_spring import XML

with RolloutPool(XML, n_threads=4) as pool:
    qpos_final, elapsed_s = pool.step(n_envs=48, n_steps=4000)
```

The build links `cpp/omp_rollout.cpp` against the headers and shared library in the active MuJoCo Python installation.

## Throughput benchmark

The benchmark uses separate synthetic models with one and twelve bodies. All six modes start from `qpos[0] = 0.25`. The harness compares each final `qpos` checksum with the serial baseline using a tolerance of `1e-3 * max(1, abs(reference))`. The spring test above checks individual coordinates.

![CPU throughput across Python threads, processes, MuJoCo rollout and C++ OpenMP](docs/parallel_scaling.svg)

| Mode | Implementation |
| --- | --- |
| `serial` | 1 process, pre-built `MjModel`/`MjData` reused across tasks (Python loop baseline) |
| `threads` | `ThreadPoolExecutor` with thread-local pre-built `MjModel`/`MjData` (Python step loop) |
| `proc_cold` | `ProcessPoolExecutor` re-parsing XML & allocating `MjData` per task |
| `proc_reuse` | `ProcessPoolExecutor` keeping `MjModel`/`MjData` alive inside persistent workers |
| `mj_rollout` | MuJoCo's official multi-threaded C++ `mujoco.rollout.rollout` (records full trajectory) |
| `cpp_openmp` | Custom C++17 + OpenMP threadpool over per-thread `mjData*` (native loop) |

### Measurement conditions

Intel Core i7-14650HX, 12 visible threads, WSL2, MuJoCo 4.0.1 and GCC 16.2.0. Each configuration runs 48 tasks. Tables show the best of five timed runs after an untimed warmup. Ratios use the serial Python loop as the baseline. Throughput counts environment steps per second.

### 200 steps per task (9,600 environment steps)

| model | py `serial` | `threads` w=12 | `proc_cold` w=12 | `proc_reuse` w=12 | `mj_rollout` w=12 | `cpp_openmp` w=4 | `cpp_openmp` w=12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1body` | 10.50 ms (914k/s) | 188.97 ms (**0.06×**) | 25.45 ms (0.41×) | 6.93 ms (1.52×) | 1.74 ms (6.02×) | **1.08 ms (9.76× · 8.93M/s)** | 7.97 ms (1.32×) |
| `12body` | 64.10 ms (150k/s) | 196.74 ms (**0.33×**) | 35.95 ms (1.78×) | 13.46 ms (4.76×) | 11.08 ms (5.79×) | 16.25 ms (3.95×) | **10.42 ms (6.15× · 921k/s)** |

### 4,000 steps per task (192,000 environment steps)

| model | py `serial` | `cpp_openmp` w=1 | `threads` w=4 | `threads` w=12 | `proc_cold` w=12 | `proc_reuse` w=12 | `mj_rollout` w=12 | `cpp_openmp` w=12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1body` | 198.41 ms (968k/s) | 76.23 ms (**2.60×**) | 2091.46 ms (0.09×) | 3739.95 ms (**0.05×**) | 58.22 ms (3.41×) | 35.33 ms (5.62×) | 29.80 ms (6.66×) | **17.86 ms (11.11× · 10.75M/s)** |
| `12body` | 1846.75 ms (104k/s) | 1675.47 ms (1.10×) | 598.30 ms (3.09×) | 4280.32 ms (**0.43×**) | 377.98 ms (4.89×) | 335.26 ms (5.51×) | **326.92 ms (5.65× · 587k/s)** | 339.00 ms (5.45× · 566k/s) |

## Reading the measurements

- On the lightweight 4,000-step task, a single OpenMP worker took 76.23 ms versus 198.41 ms in Python. Moving the step loop into C++ reduced elapsed time by 62%. These timings do not isolate GIL costs.
- At 12 workers the same case took 17.86 ms using OpenMP and 29.80 ms using official rollout. The latter also records the full trajectory. At 12 bodies the official path led by 12 ms.
- For the 200-step single-body batch, four OpenMP workers took 1.08 ms versus 7.97 ms for twelve. Sweep worker counts at the target batch size before choosing a default.

## Reproduce the benchmark

```bash
python -m pip install -r requirements.txt pytest
python bench/build_cpp.py
python -m pytest tests -v
python bench/parallel.py --reps 5 --require-cpp --out results/parallel.csv
python scripts/plot_svg.py
```

The build produces the CLI and `build/libomp_rollout.so`. The [plot script](scripts/plot_svg.py) regenerates `docs/parallel_scaling.svg`.

## Attribution and license

See [NOTICE.md](NOTICE.md) for architectural references to `google-deepmind/mujoco`, `google-deepmind/mujoco_mpc` and `sail-sg/envpool`. MIT License.

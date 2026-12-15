# MuJoCo 并行仿真 · 13 个释放角，哪两组没能回到位？

假设分拣线上的弹簧拨杆每隔 600 ms 接到下一件物料。用简化的单关节模型检查此时拨杆是否回到 ±2° 内。**13 个初始角中有 11 个通过**，从 ±60° 释放时残余角为 ±2.019°。这是一个合成仿真案例，阈值由示例设定，只检查这一时刻的角度，无法据此判断后续是否持续稳定。

[运行示例与 MJCF](bench/return_spring.py) · [逐组结果](docs/return_spring.csv) · [C++ 工作线程](cpp/omp_rollout.cpp) · [Python 测试](tests/test_pool.py)

![13 个初始角在 600 ms 时的回位角。两端超出示例容差，另外 11 组在容差内。](docs/return_spring.png)

**我做了什么**　把逐步仿真移到 C++17 和 OpenMP。所有线程共用只读模型，每线程复用独立的 `mjData`，Python 一次传入整批初始姿态。这个例子里，4 个线程先正序、再逆序运行同一批任务，验证复用时各工况互不污染。两轮终点都逐项对照串行 `mj_step`，绝对容差 `1e-12` rad，非有限输入提前拒绝。

```bash
# Linux / WSL2，需 g++ 与 OpenMP
python -m pip install -r requirements.txt pytest
python -m bench.return_spring             # 首次调用自动编译，输出逐组 CSV
python -m pytest tests -v
```

## Six execution modes on separate synthetic workloads

The throughput sweep below uses 48 tasks on the 1-body and 12-body models. It measures a separate workload from the lever example. The pool returns terminal positions only. Choose the official rollout API when intermediate states are needed.

![MuJoCo 12-Thread Parallelism: Python GIL vs Process Reuse vs C++ OpenMP](docs/parallel_scaling.svg)

## Python API for `RolloutPool`

If you just want to roll out your own MuJoCo XML across OpenMP threads with per-thread `mjData*`:

```python
from mujoco_omp_rollout import RolloutPool

from bench.return_spring import XML

with RolloutPool(XML, n_threads=4) as pool:
    qpos_final, elapsed_s = pool.step(n_envs=48, n_steps=4000)
```

`RolloutPool` compiles `cpp/omp_rollout.cpp` into a shared library against your active `pip install mujoco`
headers and shared lib, keeping one read-only `mjModel*` and thread-local `mjData*` buffers.

## Benchmark: 6 execution modes, same physics

Every mode starts from identical `qpos[0] = 0.25` and is checked for final-state `qpos` checksum
against `serial` using a tolerance of `1e-3 * max(1, abs(reference))`. The separate tests above compare individual coordinates.

| mode | what it does |
| --- | --- |
| `serial` | 1 process, pre-built `MjModel`/`MjData` reused across tasks (Python loop baseline) |
| `threads` | `ThreadPoolExecutor` with thread-local pre-built `MjModel`/`MjData` (Python step loop) |
| `proc_cold` | `ProcessPoolExecutor` re-parsing XML & allocating `MjData` per task |
| `proc_reuse` | `ProcessPoolExecutor` keeping `MjModel`/`MjData` alive inside persistent workers |
| `mj_rollout` | MuJoCo's official multi-threaded C++ `mujoco.rollout.rollout` (records full trajectory) |
| `cpp_openmp` | Custom C++17 + OpenMP threadpool over per-thread `mjData*` (native loop) |

### Results (`i7-14650HX`, 12 visible threads, WSL2, MuJoCo 4.0.1, gcc 16.2.0)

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

## Reading the measurements

- On the lightweight 4,000-step task, a single OpenMP worker took 76.23 ms versus 198.41 ms in Python. Moving the step loop into C++ reduced elapsed time by 62%. These timings do not isolate GIL costs.
- At 12 workers the same case took 17.86 ms using OpenMP and 29.80 ms using official rollout. The latter also records the full trajectory. At 12 bodies the official path led by 12 ms.
- For the 200-step single-body batch, four OpenMP workers took 1.08 ms versus 7.97 ms for twelve. Sweep worker counts at the target batch size before choosing a default.

## Reproduce

```bash
pip install -r requirements.txt pytest
python bench/build_cpp.py              # builds CLI + build/libomp_rollout.so
python -m pytest tests -v              # checks RolloutPool matches Python mj_step element-by-element
python bench/parallel.py --out results/parallel.csv
python scripts/plot_svg.py             # regenerates docs/parallel_scaling.svg
```

## Attribution & License

Architecture patterns studied from `google-deepmind/mujoco`, `google-deepmind/mujoco_mpc`, and
`sail-sg/envpool` are documented in [NOTICE.md](NOTICE.md). MIT License.

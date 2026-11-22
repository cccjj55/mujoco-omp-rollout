# parallel-envs

Twelve hardware threads do not make MuJoCo twelve times faster. This repo measures where parallelism
pays, where the Python GIL collapses it, and what happens once you eliminate Python wrapper and
process-IPC overhead with **worker reuse**, **`mujoco.rollout`**, and a **C++17 + OpenMP** rollout loop.

![MuJoCo 12-Thread Parallelism: Python GIL vs Process Reuse vs C++ OpenMP](docs/parallel_scaling.svg)

Same physics (`qpos[0] = 0.25`, verified by final-state checksum invariance across every mode) over two
models — a 1-body pendulum and a 12-link chain — across six execution modes:

| mode | what it does |
| --- | --- |
| `serial` | 1 process, pre-built `MjModel`/`MjData` reused across tasks (Python loop baseline) |
| `threads` | `ThreadPoolExecutor` with thread-local pre-built `MjModel`/`MjData` (isolates GIL) |
| `proc_cold` | `ProcessPoolExecutor` re-parsing XML & allocating `MjData` per task (v1 baseline) |
| `proc_reuse` | `ProcessPoolExecutor` keeping `MjModel`/`MjData` alive inside persistent workers (v2) |
| `mj_rollout` | MuJoCo's official multi-threaded C++ `mujoco.rollout.rollout` (records full trajectory) |
| `cpp_openmp` | Custom C++17 + OpenMP threadpool over per-thread `mjData*` (v3, zero Python/IPC) |

## Results

Machine: WSL2 Ubuntu 24.04, `Intel Core i7-14650HX` (**6 physical cores / 12 logical CPUs** via SMT),
Python 3.12, MuJoCo 4.0.1, gcc 16.2.0 (`-O3 -std=c++17 -fopenmp`).
48 tasks per configuration, best of 5 timed runs after an untimed warmup (`spread` = `(median - best) / best`).

### 1. Small work per task (200 steps/task · 9,600 env-steps) — overhead regime

| model | py `serial` | `threads` w=12 | `proc_cold` w=12 | `proc_reuse` w=12 | `mj_rollout` w=12 | `cpp_openmp` w=4 | `cpp_openmp` w=12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1body` | 10.50 ms (914k/s) | 188.97 ms (**0.06×**) | 25.45 ms (0.41×) | 6.93 ms (1.52×) | 1.74 ms (6.02×) | **1.08 ms (9.76× · 8.93M/s)** | 7.97 ms (1.32×) |
| `12body` | 64.10 ms (150k/s) | 196.74 ms (**0.33×**) | 35.95 ms (1.78×) | 13.46 ms (4.76×) | 11.08 ms (5.79×) | 16.25 ms (3.95×) | **10.42 ms (6.15× · 921k/s)** |

### 2. Large work per task (4,000 steps/task · 192,000 env-steps) — compute regime

| model | py `serial` | `cpp_openmp` w=1 | `threads` w=4 | `threads` w=12 | `proc_cold` w=12 | `proc_reuse` w=12 | `mj_rollout` w=12 | `cpp_openmp` w=12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1body` | 198.41 ms (968k/s) | 76.23 ms (**2.60×**) | 2091.46 ms (0.09×) | 3739.95 ms (**0.05×**) | 58.22 ms (3.41×) | 35.33 ms (5.62×) | 29.80 ms (6.66×) | **17.86 ms (11.11× · 10.75M/s)** |
| `12body` | 1846.75 ms (104k/s) | 1675.47 ms (1.10×) | 598.30 ms (3.09×) | 4280.32 ms (**0.43×**) | 377.98 ms (4.89×) | 335.26 ms (5.51×) | **326.92 ms (5.65× · 587k/s)** | 339.00 ms (5.45× · 566k/s) |

## Five things this measures clearly

1. **Moving the loop into C++ alone gives 2.60× on `1body` before using a second core.**
   Compare `py serial` (198.41 ms) vs `cpp_openmp w=1` (76.23 ms): 62% of single-body CPU time in Python
   was Python FFI call overhead around `mj_step`. On `12body`, each physics step is ~10× heavier, so
   Python wrapper overhead shrinks to ~10% (`cpp_openmp w=1` is 1.10×).
2. **Thread pools fail even with zero XML parsing.**
   Every worker in `threads` pre-built its own `MjModel` and `MjData`. Yet `1body w=12` still collapsed
   to **0.05×** (20× slower than single-threaded Python) because the C call is too short to amortize
   GIL acquire/release thrashing across 12 threads. On `12body`, `threads` scales up to `w=4` (3.09×)
   before collapsing at `w=6` (1.13×) and `w=12` (0.43×).
3. **Worker reuse fixes the cold-start tax (`3.41× → 5.62×` on `1body`, `0.41× → 1.52×` on tiny tasks).**
   Keeping `MjModel`/`MjData` resident inside persistent workers removes per-task XML parsing and heap
   allocation. Once task duration exceeds IPC latency (`12body`, 4000 steps), `proc_reuse` matches
   C++ OpenMP (`335 ms` vs `339 ms`).
4. **Why `cpp_openmp` (`10.75M/s`) beats `mujoco.rollout` (`6.44M/s`) on `1body`, and why both cap at ~5.6× on `12body`.**
   `mujoco.rollout` stores every intermediate state `(48 × 4000 × nstate)` into a trajectory buffer;
   our OpenMP loop keeps `mjData` hot in L1/L2 cache and avoids DRAM trajectory writes. Meanwhile,
   `lscpu` shows the host exposes **6 physical cores × 2 SMT threads**: on heavy `12body` physics,
   4 workers already hit `3.69×` and 12 logical threads saturate the 6 physical cores at `~5.5×–5.7×`.
5. **OpenMP thread-team overhead has its own crossover.**
   For `1body, 200 steps` (9.6k steps total, ~1 ms), `cpp_openmp w=4` reaches **1.08 ms (9.76×)**
   whereas spreading 48 micro-tasks across 12 SMT threads (`w=12`) slows to **7.97 ms (1.32×, 0.4% spread)**.
   More threads help only when per-thread work dwarfs barrier latency.

## Reproduce

```bash
pip install -r requirements.txt
python bench/build_cpp.py              # compiles cpp/omp_rollout.cpp with -O3 -fopenmp
python bench/parallel.py --out results/parallel.csv
python scripts/plot_svg.py             # regenerates docs/parallel_scaling.svg
python bench/parallel.py --quick --require-cpp   # CI sanity + checksum check
```

Every run verifies that all parallel modes produce the identical `qpos` checksum as `serial`, and writes
a sibling `.env.txt` fingerprint alongside the CSV.

## Attribution & License

Design references for the thread-local `mjData` / C++ rollout loop (`google-deepmind/mujoco`,
`google-deepmind/mujoco_mpc`, `sail-sg/envpool`) are documented in [NOTICE.md](NOTICE.md). MIT License.

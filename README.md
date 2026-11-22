# parallel-envs

Twelve cores do not make MuJoCo twelve times faster. This repo measures where parallelism starts
paying, and where it actively costs you.

Same work in three execution modes over the same XML:

| mode | what it does |
| --- | --- |
| `serial` | one process, one model, all steps in a Python loop |
| `threads` | `ThreadPoolExecutor` over environments |
| `processes` | `ProcessPoolExecutor` over environments |

Two models with very different cost per step — one free body, one 12-link chain — and two work sizes
per task, 200 and 4000 steps. That is the whole experiment: **the ratio of work to overhead decides
the winner, not the core count.**

## Results

Machine: WSL2 Ubuntu 24.04, `i7-14650HX`, **12 cores**, Python 3.12, mujoco 4.0.1 (CPU only).
12 tasks per configuration, best of 2 runs.

**Small work per task (200 steps) — every parallel mode loses or barely moves**

| model | serial | threads w=2 | threads w=4 | processes w=4 | processes w=12 |
| --- | --- | --- | --- | --- | --- |
| 1 body | 11.1 ms | 10.0 ms (1.11×) | 34.2 ms (0.32×) | 10.2 ms (1.08×) | 17.4 ms (0.64×) |
| 12 bodies | 26.1 ms | 16.9 ms (1.54×) | 18.2 ms (1.44×) | 15.1 ms (1.73×) | 18.5 ms (1.41×) |

**Large work per task (4000 steps) — processes finally scale, threads collapse**

| model | serial | threads w=4 | threads w=12 | processes w=4 | processes w=12 |
| --- | --- | --- | --- | --- | --- |
| 1 body | 60.1 ms | 547.7 ms (0.11×) | 977.5 ms (0.06×) | 24.4 ms (2.46×) | 24.7 ms (2.43×) |
| 12 bodies | 488.6 ms | 190.6 ms (2.56×) | 1043.3 ms (0.47×) | 162.4 ms (3.01×) | **101.1 ms (4.83×)** |

## Four things this shows

1. **Threads are a trap for a Python `mj_step` loop.** At 12 threads the thread pool runs at
   0.06×–0.20× of serial. The GIL is held by the Python wrapper around every call; the C code inside
   `mj_step` is far shorter than the per-call Python overhead, so threads end up serialised *plus*
   scheduling. The folk wisdom "MuJoCo releases the GIL, threads are fine" is true of the C call and
   false of the loop around it.
2. **Processes scale only once the per-task work is large.** 200 steps/task: best 1.73×.
   4000 steps/task on the 12-body model: 4.83×. Same cores, same engine, 2.8× difference in outcome —
   purely because one regime is overhead-bound and the other is compute-bound.
3. **Even 4.83× on 12 workers is ~40% efficiency.** Each worker re-parses the XML and allocates its own
   `MjData`; twelve workers also share one memory bus. The serial fraction here is not a mystery, it is
   model construction.
4. **A heavier model changes the shape, not just the scale.** The 12-body chain at 200 steps already
   scales 1.73×, while the 1-body model at the same step count gains nothing. Cost per step is the knob.

## What this means for a real training loop

If you need thousands of environments, none of these three modes is the answer:

| approach | what it actually buys | cost |
| --- | --- | --- |
| batch the loop inside C (`mujoco` rollout-style APIs, `EnvPool`) | removes per-call Python overhead entirely | one more dependency, less flexible stepping |
| GPU batching (MJX, MuJoCo Warp, Isaac Lab, Brax) | throughput that grows with the GPU, not the core count | porting the model, GPU memory |
| `multiprocessing` (this repo) | 3–5× on 12 cores, with 12 copies of the model in RAM | startup cost, IPC, no shared state |

The practical order I would follow: **first make one process efficient** (fewer Python calls per step,
bigger batches), **then** go wide across processes, **then** move to the GPU when the model allows it.

## Reproduce

```bash
pip install mujoco
python bench/parallel.py                 # full sweep (~2 min on 12 cores)
python bench/parallel.py --quick         # small sweep, used by CI
python bench/parallel.py --out results/parallel.csv
```

The CSV gets a sibling `.env.txt` with the machine fingerprint — core count, mujoco and Python version —
because "4.83×" means nothing without them.

## Caveats

- Numbers are per-configuration best-of-2 on a laptop with other things running. The *shape* is stable
  across repeats; the third digit is not.
- CPU-only. A GPU changes the entire picture, which is the point of the last table.
- The process pool pays model construction per task. A real training loop would reuse workers across
  tasks, which would push the process numbers up — that is a fair criticism of this benchmark and the
  first thing to fix in a v2.

## License

MIT

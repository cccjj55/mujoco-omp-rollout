# Attribution and Design References

The C++ / Python batched rollout experiments in this repository were written from scratch
against the MuJoCo C API and Python bindings, studying architectural patterns from:

- **google-deepmind/mujoco** (`mujoco.rollout`): multi-threaded C++ rollout API with
  pre-allocated per-thread `mjData` buffers and a persistent thread pool.
- **google-deepmind/mujoco_mpc**: predictive rollout thread-pool pattern sharing one read-only
  `mjModel` across worker threads that each own an independent `mjData`.
- **sail-sg/envpool**: eliminating Python per-step FFI/GIL and multiprocessing IPC overhead by
  keeping the stepping loop inside C++.

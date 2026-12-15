"""Run from the repository root with python -m bench.return_spring."""
import csv
import sys

import mujoco
import numpy as np

from mujoco_omp_rollout import RolloutPool


XML = """
<mujoco model="return_spring">
  <option timestep="0.002"/>
  <worldbody>
    <body name="lever">
      <joint type="hinge" axis="0 0 1" stiffness="0.10" damping="0.008"/>
      <geom type="capsule" fromto="0 0 0 0.12 0 0" size="0.01" mass="0.2"/>
    </body>
  </worldbody>
</mujoco>
"""


def run():
    initial = np.deg2rad(np.linspace(-60, 60, 13)).reshape(-1, 1)
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    steps = 300
    reference = np.empty_like(initial)
    for idx, start in enumerate(initial):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = start
        for _ in range(steps):
            mujoco.mj_step(model, data)
        reference[idx] = data.qpos

    with RolloutPool(XML, n_threads=4) as pool:
        final, _ = pool.step(len(initial), steps, initial)
        reverse, _ = pool.step(len(initial), steps, initial[::-1])
    for actual in (final, reverse[::-1]):
        np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0, equal_nan=False)
    return np.rad2deg(initial[:, 0]), np.rad2deg(final[:, 0]), np.abs(final - reference)[:, 0]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["release_deg", "angle_at_600ms_deg", "abs_error_rad", "within_2deg_at_600ms"])
    for start, end, error in zip(*run()):
        writer.writerow([f"{start:.0f}", f"{end:.6f}", f"{error:.3e}", int(abs(end) <= 2)])

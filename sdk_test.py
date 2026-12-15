"""Close the MuJoCo loop through the SDK's C++ runner without ROS or hardware."""
import argparse
import csv
import json
from pathlib import Path
from subprocess import PIPE, Popen

import mujoco as mj
import numpy as np

from gait import read
from sim import FlatSim, cases, digest, metrics


class NativeSim(FlatSim):
    def advance(self, cmd, collect):
        m, d = self.model, self.d
        mj.mj_forward(m, d)
        rot = d.xmat[self.base].reshape(3, 3)
        values = np.concatenate([cmd / self.scale_cmd, d.qvel[3:6], rot.ravel(),
                                 d.qpos[self.q], d.qvel[self.v]])
        self.pipe.stdin.write(" ".join(map(str, values)) + "\n")
        self.pipe.stdin.flush()
        reply = self.pipe.stdout.readline()
        signals = np.fromstring(reply, sep=" ").reshape(-1, m.nu)
        kp, target, kd, speed, ff = signals
        if not np.isfinite(signals).all():
            raise ValueError("Invalid SDK targets")
        if collect:
            motion = [*(rot.T @ d.qvel[:3])[:2], d.qvel[5], self.slip()]
            pose = [*d.qpos[:2], np.arctan2(rot[1, 0], rot[0, 0]), d.qpos[2], rot[2, 2]]
        tau2 = np.zeros(m.nu)
        for _ in range(self.decimation):
            d.ctrl[:] = kp * (target - d.qpos[self.q]) + kd * (speed - d.qvel[self.v]) + ff
            mj.mj_step(m, d)
            if collect:
                tau2 += np.square(d.actuator_force)
        self.tick += 1
        if collect:
            return values, signals, motion, pose, tau2 / self.decimation


def test(a, cfg, spec):
    src, p = cfg["source"], cfg["protocol"]
    ref = json.loads((a.reference / "manifest.json").read_text())
    model = a.sdk / src["policy"]
    if digest(model) != ref["policy_sha256"] or cfg != ref["config"]:
        raise ValueError("Reference mismatch")
    sim = NativeSim(cfg, a.sdk / src["model"], model)
    sim.scale_cmd = np.asarray(spec["command"]["scale"])
    with (a.reference / "metrics.csv").open() as f:
        baseline = list(csv.DictReader(f))
    labels = dict(zip(p["axes"], cfg["study"]["labels"]))
    for (mu, axis, cmd), row in zip(cases(p, True), baseline, strict=True):
        if row["axis"] != axis or float(row["mu"]) != mu or float(row["command"]) != cmd.sum():
            raise ValueError("Case mismatch")
        with Popen([str(a.runner.resolve()), str(model)], stdin=PIPE, stdout=PIPE,
                   text=True) as sim.pipe:
            trajectory = sim.episode(mu, cmd)
            sim.pipe.stdin.close()
            if sim.pipe.wait():
                raise RuntimeError("Runner failed")
        result = metrics(trajectory, cfg)
        del result["action_change"]  # SDK returns PD targets, not raw actions
        delta = max(abs(result[k] - float(row[k])) for k in labels.values())
        print(axis, {k: round(result[k], 7) for k in labels.values()}, "max error", delta)
        if result["failed"] or delta > spec["comparison"]["speed_tolerance"]:
            raise ValueError("Review trajectory against the Python reference")
        yield dict(sha=digest(model), axis=axis, command=cmd.sum(), mu=mu,
                   max_speed_delta=delta, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "spec", "sdk", "runner", "reference", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    rows = list(test(args, read(args.config), read(args.spec)))
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

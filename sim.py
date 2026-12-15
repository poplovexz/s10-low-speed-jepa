"""Headless S10 flat-ground pilot. Uses SI commands directly at the policy input."""
import argparse
import csv
import hashlib
import json
import platform
import tomllib
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort


def steps(seconds, dt):
    count = round(seconds / dt)
    if count < 0 or not np.isclose(count * dt, seconds):
        raise ValueError(f"{seconds} is not an integer multiple of {dt}")
    return count


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(p, small):
    if small:
        yield p["nominal_mu"], "still", np.zeros(len(p["axes"]))
        for axis, name in enumerate(p["axes"]):
            yield p["nominal_mu"], name, np.eye(len(p["axes"]))[axis] * p["target"]
        return
    if set(p["train_mu"]) & set(p["test_mu"]):
        raise ValueError("Train and holdout friction must be disjoint")
    for mu in p["train_mu"] + p["test_mu"]:
        yield mu, "still", np.zeros(len(p["axes"]))
        for axis, name in enumerate(p["axes"]):
            for value in p["sweep"]:
                yield mu, name, np.eye(len(p["axes"]))[axis] * value


class FlatSim:
    def __init__(self, cfg, xml, policy):
        r, p = cfg["runner"], cfg["protocol"]
        self.r, self.p = r, p
        self.model = m = mj.MjModel.from_xml_path(str(xml))
        m.opt.timestep = r["sim_dt"]
        self.decimation = steps(r["policy_dt"], r["sim_dt"])
        self.base = m.body(r["base"]).id
        self.floor = m.geom(r["floor"]).id
        joints = [f"{leg}_{j}_joint" for leg in r["legs"] for j in r["limb"] + [r["wheel"]]]
        if joints != [m.actuator(i).name for i in range(m.nu)]:
            raise ValueError("Unexpected actuator order")
        self.q = np.array([m.joint(j).qposadr[0] for j in joints])
        self.v = np.array([m.joint(j).dofadr[0] for j in joints])
        self.wheel = np.array([j.endswith('_' + r["wheel"] + '_joint') for j in joints])
        self.wheel_ids = {m.joint(j).bodyid[0]: m.joint(j).id
                          for j, wheel in zip(joints, self.wheel) if wheel}
        self.perm = np.argsort(self.wheel, kind="stable")
        self.inv = np.argsort(self.perm)
        self.rest = np.asarray(r["nominal"]).ravel()
        self.kp, self.kd, self.scale = [np.tile(r[key], len(r["legs"]))
                                        for key in ("kp", "kd", "action_scale")]
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = p["threads"]
        self.net = ort.InferenceSession(str(policy), opt, providers=["CPUExecutionProvider"])
        x, = self.net.get_inputs()
        y, = self.net.get_outputs()
        self.obs_dim = 3 * len(p["axes"]) + 3 * m.nu
        if (x.name, y.name, x.shape, y.shape) != (r["input"], r["output"], [1, self.obs_dim], [1, m.nu]):
            raise ValueError(f"Unexpected ONNX signature {x.name} {x.shape} {y.name} {y.shape}")

    def reset(self, mu):
        m = self.model
        # Both ground and wheel friction enter the MuJoCo contact combination.
        colliders = np.isin(m.geom_bodyid, list(self.wheel_ids)) & (m.geom_contype != 0)
        colliders[self.floor] = True
        m.geom_friction[colliders, 0] = mu
        self.d = d = mj.MjData(m)
        d.qpos[self.q] = self.rest
        mj.mj_forward(m, d)
        self.prev = np.zeros(m.nu)
        self.tick = 0

    def slip(self):
        # Load-weighted lateral speed of the contacting wheel material on a fixed plane.
        m, d = self.model, self.d
        normal, total = 0., 0.
        force, jac = np.empty(6), np.empty((3, m.nv))
        for i, contact in enumerate(d.contact):
            if self.floor not in contact.geom:
                continue
            geom = contact.geom[1] if contact.geom[0] == self.floor else contact.geom[0]
            body = m.geom_bodyid[geom]
            if body not in self.wheel_ids:
                continue
            mj.mj_contactForce(m, d, i, force)
            axis = d.xaxis[self.wheel_ids[body], :2]
            mj.mj_jac(m, d, jac, None, contact.pos, body)
            lateral = (jac[:2] @ d.qvel) @ axis / max(np.linalg.norm(axis), np.finfo(float).eps)
            normal += force[0]
            total += force[0] * abs(lateral)
        return total / normal if normal else 0.

    def integrate(self):
        mj.mj_step(self.model, self.d)

    def advance(self, cmd, collect):
        d, m, r = self.d, self.model, self.r
        # Refresh kinematics at the start of the control period.
        mj.mj_forward(m, d)
        rotation = d.xmat[self.base].reshape(3, 3)
        q = d.qpos[self.q] - self.rest
        q[self.wheel] = 0
        states = [d.qvel[3:6] * r["omega_scale"], -rotation[2], cmd,
                  q[self.perm], d.qvel[self.v][self.perm] * r["speed_scale"], self.prev]
        obs = np.concatenate(states).astype(np.float32)
        if collect:
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
            vel = (rotation.T @ d.qvel[:3])[:2]
            motion = np.array([*vel, d.qvel[5], self.slip()])
            pose = np.array([*d.qpos[:2], yaw, d.qpos[2], rotation[2, 2]])
        action = self.net.run([r["output"]], {r["input"]: obs[None]})[0][0]
        if not np.all(np.isfinite(action)):
            raise ValueError("Non-finite action")
        self.prev = action
        ratio = min(self.tick / r["ramp_steps"], 1.)
        kp = self.kp * (r["start_kp_scale"] + (1 - r["start_kp_scale"]) * ratio)
        kd = self.kd * (r["ramp_kd_scale"] if self.tick < r["ramp_steps"] else 1.)
        goal = self.rest + action[self.inv] * self.scale * ratio
        vgoal = np.where(self.wheel, goal, 0.)
        torque_sq = np.zeros(m.nu)
        for _ in range(self.decimation):
            d.ctrl[:] = kp * (goal - d.qpos[self.q]) + kd * (vgoal - d.qvel[self.v])
            self.integrate()
            if collect:
                torque_sq += np.square(d.actuator_force)
        self.tick += 1
        if collect:
            return obs, action, motion, pose, torque_sq / self.decimation

    def episode(self, mu, cmd):
        self.reset(mu)
        p, dt = self.p, self.r["policy_dt"]
        zero = np.zeros_like(cmd)
        for _ in range(steps(p["warmup_s"], dt)):
            self.advance(zero, False)
        n, stop = (steps(p[k], dt) for k in ("command_s", "stop_s"))
        if self.tick < self.r["ramp_steps"] or not stop:
            raise ValueError("Warm-up must cover the ramp and stop must be nonempty")
        rows = [self.advance(cmd if t < n else zero, True) for t in range(n + stop + 1)]
        return [np.stack(v) for v in zip(*rows)]


def metrics(rows, cfg):
    p, dt = cfg["protocol"], cfg["runner"]["policy_dt"]
    start = steps(p["exclude_s"], dt)
    n = steps(p["command_s"], dt)
    obs, act, motion, pose, tau2 = rows
    vx, vy, wz, slip = motion[start:n].mean(0)
    angle = np.unwrap(pose[:, 2])
    c, s = np.cos(angle[0]), np.sin(angle[0])
    dx, dy = np.array([[c,s],[-s,c]]) @ (pose[n,:2] - pose[0,:2])
    failed = (pose[:,3].min() < p["min_height_m"] or
              pose[:,4].min() < np.cos(np.deg2rad(p["max_tilt_deg"])))
    if not all(np.isfinite(v).all() for v in rows):
        raise ValueError("Non-finite trajectory")
    return dict(vx=vx, vy=vy, wz=wz, slip=slip, dx=dx, dy=dy,
                yaw=angle[n]-angle[0], max_abs_yaw=np.abs(angle[:n+1]-angle[0]).max(),
                stop_drift=np.linalg.norm(pose[-1,:2]-pose[n,:2]),
                stop_yaw=angle[-1]-angle[n], torque_sq_s=tau2[:n].sum()*dt,
                action_change=np.square(np.diff(act[:n],axis=0)).mean(), failed=int(failed))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--root", type=Path, required=True, help="S10_sdk_deploy directory")
    arg.add_argument("--config", type=Path, required=True)
    arg.add_argument("--out", type=Path, required=True)
    arg.add_argument("--policy", type=Path, help="candidate ONNX")
    arg.add_argument("--small", action="store_true")
    a = arg.parse_args()
    cfg = tomllib.loads(a.config.read_text())
    src = cfg["source"]
    xml, policy = a.root/src["model"], a.policy or a.root/src["policy"]
    if not a.policy and digest(policy) != src["sha256"]:
        raise ValueError("Unexpected factory policy")
    sim = FlatSim(cfg, xml, policy)
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=cfg, policy_sha256=digest(policy), xml_sha256=digest(xml),
                    python=platform.python_version(), numpy=np.__version__, mujoco=mj.__version__,
                    ort=ort.__version__, small=a.small, script_sha256=digest(Path(__file__)))
    (a.out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    with (a.out/"metrics.csv").open("w",newline="") as f:
        for i,(mu,axis,cmd) in enumerate(cases(cfg["protocol"],a.small)):
            rows = sim.episode(mu,cmd)
            info = dict(id=i,mu=mu,axis=axis,command=cmd.sum(),**metrics(rows,cfg))
            if not i:
                writer = csv.DictWriter(f,fieldnames=list(info))
                writer.writeheader()
            writer.writerow(info)
            f.flush()
            np.savez_compressed(a.out/f"{i}.npz", obs=rows[0], action=rows[1], motion=rows[2],
                                pose=rows[3], tau2=rows[4], cmd=cmd)
            print(i,mu,axis,*[round(info[k],5) for k in ("command","vx","vy","wz","slip","failed")],flush=True)


if __name__ == "__main__":
    main()

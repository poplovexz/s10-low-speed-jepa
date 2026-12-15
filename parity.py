"""Check high command and saved episode action parity with the ONNX runtime."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from gait import read
from sim import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","config","study","gait","policy","data","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    a=parser.parse_args()
    cfg=read(a.config)
    p,r=cfg["protocol"],cfg["runner"]
    d=read(a.study)["compare"]
    threshold=read(a.gait)["design"]["blend_end"]
    orig=a.root/cfg["source"]["policy"]
    if digest(orig)!=cfg["source"]["sha256"]:
        raise ValueError("Factory hash mismatch")
    onnx.checker.check_model(str(a.policy),full_check=True)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=p["threads"]
    a0,a1=[ort.InferenceSession(str(f),opt,providers=["CPUExecutionProvider"]) for f in (orig,a.policy)]
    def infer(net,obs):
        return net.run([r["output"]],{r["input"]:obs[None]})[0][0]
    meta=json.loads((a.data/"manifest.json").read_text())
    if meta["policy_sha256"]!=digest(a.policy):
        raise ValueError("Saved trajectory is not from this policy")
    saved=sorted(a.data.glob("*.npz"))
    if not saved:
        raise ValueError("No saved data")
    err=[]
    for f in saved:
        with np.load(f) as item:
            err.extend(np.abs(infer(a1,x)-y).max() for x,y in zip(item["obs"],item["action"]))
    k=len(p["axes"])
    rng=np.random.default_rng(d["seed"])
    random_error=[]
    for _ in range(d["uniform_samples"]):
        x=rng.normal(size=a0.get_inputs()[0].shape[-1]).astype(np.float32)
        cmd=rng.uniform(-d["max_command"],d["max_command"],k)
        j=rng.integers(k)
        cmd[j]=rng.choice([-1,1])*rng.uniform(threshold,d["max_command"])
        x[2*k:3*k]=cmd
        random_error.append(np.abs(infer(a0,x)-infer(a1,x)).max())
    result=dict(policy=digest(a.policy),replayed=len(err),high_samples=len(random_error),
                replay_max=float(max(err)),high_max=float(max(random_error)))
    print(result)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    if max(err+random_error)>np.finfo(np.float32).eps:
        raise ValueError("Action mismatch")


if __name__=="__main__":
    main()

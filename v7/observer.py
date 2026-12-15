"""A compact bilinear readout of measured joint positions and velocity."""
import numpy as np
from gait import track as legacy_track


def features(x,channels):
    return np.concatenate([x,x*x,np.abs(x),*[x*x[...,i:i+1] for i in channels]],axis=-1)


def track(g,obs,vy,w,valid,hip,knee,front,spec):
    fit=spec["weights"]
    if not fit.get("interactions"):
        return legacy_track(g,obs,vy,w,valid,hip,knee,front,spec)
    x=g.channel(obs,fit['channels'])
    cross=[g.mul(x,g.channel(x,i)) for i in fit['interactions']]
    expanded=g.op("Concat",x,g.mul(x,x),g.op("Abs",x),*cross,axis=1)
    model=fit["positive"]
    pred=g.add(g.op("MatMul",expanded,np.asarray(model["weight"])[:,None]),model["bias"])
    offset=spec["memory_scale"]
    prev=g.op("MatMul",g.add(hip,g.mul(knee,0.5)),(front/(len(front)*offset))[:,None])
    carry=g.op("And",valid,g.op("Less",g.op("Abs",prev),spec["max_memory"]))
    prior=g.op("Where",carry,prev,0.)
    error=g.op("Sub",vy,pred)
    cap=spec["max_error"]
    raw=g.add(g.mul(prior,spec["decay"]),g.mul(spec["gain"],g.op("Clip",error,-cap,cap)))
    limit=g.op("Min",g.mul(g.op("Abs",vy),spec["relative"]),spec["max_shift"])
    if "minimum" in spec:
        limit=g.op("Max",limit,spec["minimum"])
    trim=g.op("Max",g.mul(-1.,limit),g.op("Min",raw,limit))
    enable=g.op("And",g.op("Less",g.op("Abs",w),spec["turn_deadband"]),
                g.op("Less",g.op("Abs",vy),spec["speed_limit"]))
    if "entry" in spec:
        # A speed readout fitted on lateral walking is not valid in the deeper
        # factory crouch. Re-enter from a neutral stride as the body rises.
        posture=g.op("MatMul",knee,(front/len(front))[:,None])
        enable=g.op("And",enable,g.op("Less",posture,spec["entry"]))
    correction=g.op("Where",enable,trim,0.)
    return correction,g.mul(front*offset,correction)

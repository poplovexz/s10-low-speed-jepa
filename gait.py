"""Single-file ONNX compiler for the wheel/leg gait and original policy blend."""
import argparse
import copy
import json
import math
from pathlib import Path
import tomllib

import numpy as np
import onnx
from onnx import helper as oh, numpy_helper as nh


class Graph:
    def __init__(self, model):
        self.m = model
        self.g = model.graph
        self.index = 0

    def name(self):
        self.index += 1
        return f"gait_{self.index}"

    def const(self, x):
        if isinstance(x,str):
            return x
        name = self.name()
        self.g.initializer.append(nh.from_array(np.asarray(x,dtype=np.float32),name))
        return name

    def op(self, kind, *inputs, **kwargs):
        out = self.name()
        self.g.node.append(oh.make_node(kind,[self.const(x) for x in inputs],[out],**kwargs))
        return out

    def add(self, x, *args):
        for y in args:
            x = self.op("Add",x,y)
        return x

    def mul(self, x, *args):
        for y in args:
            x = self.op("Mul",x,y)
        return x

    def clip(self,x):
        return self.op("Clip",x,0.,1.)

    def channel(self,x,i):
        name = self.name()
        self.g.initializer.append(nh.from_array(np.atleast_1d(i).astype(np.int64),name))
        return self.op("Gather",x,name,axis=1)


def estimate_velocity(g, obs, command, spec):
    fitted=spec["weights"]
    x=g.channel(obs,np.asarray(fitted["channels"]))
    feat=g.op("Concat",x,g.mul(x,x),g.op("Abs",x),axis=1)
    def estimate(sign):
        model=fitted[sign]
        return g.add(g.op("MatMul",feat,np.asarray(model["weight"])[:,None]),model["bias"])
    return g.op("Where",g.op("Greater",command,0.),estimate("positive"),estimate("negative"))


def track(g, obs, vy, w, valid, hip, knee, front, spec):
    # Recover an additive stride correction orthogonal to phase and heading.
    pred=estimate_velocity(g,obs,vy,spec)
    offset=spec["memory_scale"]
    prev=g.op("MatMul",g.add(hip,g.mul(knee,0.5)),(front/(len(front)*offset))[:,None])
    carry=g.op("And",valid,g.op("Less",g.op("Abs",prev),spec["max_memory"]))
    prior=g.op("Where",carry,prev,0.)
    error=g.op("Sub",vy,pred)
    rate=spec["max_error"]
    raw=g.add(g.mul(prior,spec["decay"]),g.mul(spec["gain"],g.op("Clip",error,-rate,rate)))
    limit=g.op("Min",g.mul(g.op("Abs",vy),spec["relative"]),spec["max_shift"])
    trim=g.op("Max",g.mul(-1.,limit),g.op("Min",raw,limit))
    enable=g.op("And",g.op("Less",g.op("Abs",w),spec["turn_deadband"]),
                g.op("Less",g.op("Abs",vy),spec["speed_limit"]))
    correction=g.op("Where",enable,trim,0.)
    return correction,g.mul(front*offset,correction)


def stabilize_turn(g,obs,vy,w,valid,hip,knee,front,spec):
    speed=estimate_velocity(g,obs,w,spec)
    offset=spec["memory_scale"]
    prev=g.op("MatMul",g.add(hip,g.mul(knee,0.5)),(front/(len(front)*offset))[:,None])
    carry=g.op("And",valid,g.op("Less",g.op("Abs",prev),spec["max_memory"]))
    prior=g.op("Where",carry,prev,spec["initial"])
    rate=spec["max_error"]
    raw=g.add(g.mul(prior,spec["decay"]),g.mul(-spec["gain"],g.op("Clip",speed,-rate,rate)))
    active=g.op("And",g.op("Less",g.op("Abs",vy),spec["deadband"]),
                g.op("Greater",g.op("Abs",w),spec["deadband"]))
    bound=spec["max_shift"]
    trim=g.op("Where",active,g.op("Clip",raw,-bound,bound),0.)
    return trim,g.mul(front*offset,trim)


def build(base, cfg, design, par, standalone=False):
    r = cfg["runner"]
    m = copy.deepcopy(base)
    g = Graph(m)
    obs = r["input"]
    if standalone:
        del g.g.node[:]
        del g.g.initializer[:]
    else:
        if g.g.node[-1].output[0]!=r["output"]:
            raise ValueError("Unsupported base network output")
        g.g.node[-1].output[0]="factory"
    n = len(r["legs"])
    axes = len(cfg["protocol"]["axes"])
    limb = len(r["limb"])
    a = np.array(design["front"])
    b = np.array(design["side"])
    diag = a*b
    vx,vy,w = (g.channel(obs,2*axes+i) for i in range(axes))
    omega = g.mul(g.channel(obs,axes-1),1/r["omega_scale"])
    roll = g.channel(obs,axes+1)
    pitch = g.channel(obs,axes)
    rest = np.asarray(r["nominal"])
    scale = r["action_scale"]
    # Recover the preceding targets using the SDK's own last_action feedback.
    first = g.g.input[0].type.tensor_type.shape.dim[1].dim_value - n*(limb+1)
    def prev(j):
        raw = g.channel(obs, first+np.arange(n)*limb+j)
        return g.add(g.mul(raw,scale[j]),rest[:,j])
    hip, knee = prev(r["limb"].index("hipy")),prev(r["limb"].index("knee"))
    # Diagonal knee extension and fore-aft foot arc form quadrature coordinates.
    sin_prev = g.op("MatMul",g.add(hip, g.mul(knee,0.5)),(diag/(n*par["arc"]))[:,None])
    cos_prev = g.op("MatMul",knee,(-diag*a/(n*par["lift"]))[:,None])
    mag = g.op("Sqrt",g.add(g.mul(sin_prev,sin_prev),g.mul(cos_prev,cos_prev),design["eps"]**2))
    valid = g.op("And",g.op("Greater",mag,design["phase_min"]),g.op("Less",mag,design["phase_max"]))
    u = g.op("Where",valid,g.op("Div",sin_prev,mag),math.sin(par["start"]))
    v = g.op("Where",valid,g.op("Div",cos_prev,mag),math.cos(par["start"]))
    angle = math.tau*r["policy_dt"]*par["rate"]
    sn = g.add(g.mul(u,math.cos(angle)),g.mul(v,math.sin(angle)))
    cs = g.add(g.mul(v,math.cos(angle)),g.mul(u,-math.sin(angle)))
    rise = g.clip(g.mul(g.add(g.op("Abs",vy), g.mul(g.op("Abs",w),design["half_length"])),
                        1/design["step_scale"]))
    if "slew" in par:
        prior=g.op("Where",valid,g.clip(mag),0.)
        down=par.get("release",par["slew"])
        rise=g.add(prior,g.op("Clip",g.op("Sub",rise,prior),-down,par["slew"]))
    extension = cs
    bend = g.add(par["knee"],g.mul(-diag*par["lift"],rise,extension),
                 g.mul(b*par["roll_balance"],roll),g.mul(a*par["pitch_balance"],pitch))
    leg_k = g.mul(a,bend)
    leg_h = g.add(g.mul(leg_k,-0.5),g.mul(diag*par["arc"],rise,sn))
    turn=w
    if "heading_gain" in par:
        # From projected gravity and body rates, compute the Euler yaw rate.
        gz=g.channel(obs,2*axes-1)
        wy=g.mul(g.channel(obs,axes-2),1/r["omega_scale"])
        den=g.op("Max",design["eps"],g.add(g.mul(roll,roll),g.mul(gz,gz)))
        rate=g.op("Div",g.mul(-1.,g.add(g.mul(roll,wy),g.mul(gz,omega))),den)
        # A small left/right fore-aft posture bias is perpendicular to the
        # diagonal arc, so last_action also gives the previous heading trim.
        bias=par["heading_bias"]
        prior=g.op("MatMul",g.add(hip,g.mul(knee,0.5)),(b/(n*bias))[:,None])
        engaged=g.op("And",g.op("Greater",g.op("Abs",vy),design["eps"]),
                     g.op("Less",g.op("Abs",w),design["eps"]))
        if "turn_gain" in par:
            turning=g.op("Greater",g.op("Abs",w),design["eps"])
            engaged=g.op("Or",engaged,turning)
            rate=g.op("Sub",rate,w)
        carry=g.op("And",valid,g.op("Less",g.op("Abs",prior),design["heading_range"]))
        drift=g.add(g.mul(g.op("Where",carry,prior,0.),par["retention"]),
                    g.mul(rate,r["policy_dt"]))
        bound=design["heading_bound"]
        heading=g.op("Where",engaged,g.op("Clip",drift,-bound,bound),0.)
        leg_h=g.add(leg_h,g.mul(b*bias,heading))
        limit=design["trim_limit"]
        gain=-par["heading_gain"]
        if "turn_gain" in par:
            gain=g.op("Where",turning,-par["turn_gain"],gain)
        turn=g.add(w,g.op("Clip",g.mul(heading,gain),-limit,limit))
        if "lateral_trim" in par:
            active=g.op("Less",g.op("Abs",w),design["eps"])
            adjustment=g.mul(g.op("Relu",vy),par["lateral_trim"])
            turn=g.add(turn,g.op("Where",active,adjustment,0.))
    stride_cmd=vy
    if "lateral_limit" in design:
        limit=design["lateral_limit"]
        stride_cmd=g.op("Clip",vy,-limit,limit)
    stride=par["stride"]
    if "right_stride" in par:
        stride=g.op("Where",g.op("Less",vy,0.),par["right_stride"],stride)
    if "roll_gain" in par:
        # Average roll over multiple stance changes. A bounded, symmetric
        # fore/hind trim carries this estimate without changing the SDK state.
        offset=par["lean_bias"]
        history=g.op("MatMul",g.add(hip,g.mul(knee,0.5)),(a/(n*offset))[:,None])
        side=g.op("Greater",vy,design["eps"])
        prev_tilt=g.op("Where",valid,history,0.)
        delta=g.op("Sub",roll,par["roll_ref"])
        smooth=g.add(prev_tilt,g.mul(par["smoothing"],g.op("Sub",delta,prev_tilt)))
        bound=design["lean_bound"]
        tilt=g.op("Where",side,g.op("Clip",smooth,-bound,bound),0.)
        leg_h=g.add(leg_h,g.mul(a*offset,tilt))
        stride=g.add(stride,g.mul(par["roll_gain"],tilt))
    step = g.add(g.mul(stride_cmd,stride),g.mul(turn,a*design["half_length"]*par["turn_stride"]))
    if "tracking" in design:
        if "roll_gain" in par:
            raise ValueError("One fore/hind memory channel is available")
        correction,memory=track(g,obs,vy,w,valid,hip,knee,a,design["tracking"])
        leg_h=g.add(leg_h,memory)
        step=g.add(step,correction)
    lead = g.add(g.mul(sn,math.cos(par["phase"])),g.mul(cs,math.sin(par["phase"])))
    if "slew" in par:
        step=g.mul(step,rise)
    feedback=omega
    if "feedback_limit" in design:
        limit=design["feedback_limit"]
        feedback=g.op("Clip",g.op("Sub",omega,turn),-limit,limit)
    leg_x = g.add(b*par["lean"]+par["shift"],g.mul(diag,lead,step),
                  g.mul(a*par["support"],rise,cs),g.mul(diag*par["balance"],rise,cs),
                  g.mul(a*par["yaw_balance"],feedback))
    if "rest_narrow" in par:
        leg_x=g.add(leg_x,g.mul(-b*par["rest_narrow"],g.op("Sub",1.,rise)))
    if "turn_tracking" in design:
        trim,memory=stabilize_turn(g,obs,vy,w,valid,hip,knee,a,design["turn_tracking"])
        leg_x=g.add(leg_x,g.mul(diag,rise,cs,trim))
        leg_h=g.add(leg_h,memory)
    if "unload" in par:
        # Hold back stance narrowing until each diagonal has released its load.
        hx=g.channel(obs,3*axes+np.arange(n)*limb+r["limb"].index("hipx"))
        lean=g.op("MatMul",g.add(hx,rest[:,0]),(b/n)[:,None])
        diff=g.op("Relu",g.op("Sub",par["lean"]-par["margin"],lean))
        gap=g.op("Min",diff,design["gap_limit"])
        leg_x=g.add(leg_x,g.mul(-b*par["unload"],gap),
                    g.mul(a*par["correction"],rise,cs,gap))
    rotation = g.add(g.mul(turn,par["wheel_turn"]+par["gyro"]),g.mul(omega,-par["gyro"]))
    if "memory" in par:
        speeds=g.channel(obs,first+limb*n+np.arange(n))
        projection=b*scale[-1]*design["radius"]/(n*design["wheel_y"])
        old=g.op("MatMul",speeds,projection[:,None])
        residual=g.add(old,g.mul(turn,-par["wheel_turn"]))
        bound=design["correction_limit"]
        rotation=g.add(rotation,g.mul(par["memory"],g.op("Clip",residual,-bound,bound)))
    speed = g.add(g.mul(vx,par["wheel_gain"]),g.mul(rotation,-b*design["wheel_y"]))
    if "wheel_trim" in par:
        speed=g.add(speed,g.mul(par["wheel_trim"],rise))
    wheel = g.mul(speed,-1/(design["radius"]*scale[-1]))
    leg_outputs = [g.mul(g.add(q,-rest[:,i]),1/scale[i]) for i,q in enumerate([leg_x,leg_h,leg_k])]
    ordered = g.channel(g.op("Concat",*leg_outputs,axis=1),np.arange(n*limb).reshape(limb,n).T.ravel())
    target = g.op("Concat",ordered,wheel,axis=1)
    if not standalone:
        cmd = g.op("Max",*[g.op("Abs",var) for var in [vx,vy,w]])
        t = g.clip(g.mul(g.add(cmd,-design["blend_begin"]),1/(design["blend_end"]-design["blend_begin"])))
        mix = g.mul(t,t,g.add(3.,g.mul(-2.,t)))
        if design.get("switch_gaits"):
            # Blending the two leg patterns can cancel diagonal stepping.
            lateral=g.op("Max",g.op("Abs",vy),g.op("Abs",w))
            route=g.op("Where",g.op("Less",cmd,design["blend_end"]),0.,1.)
            mix=g.op("Where",g.op("Greater",lateral,g.op("Abs",vx)),route,mix)
        if "tilt_guard_deg" in design:
            # Return authority to the original balance controller on tilt.
            lo,hi=[-math.cos(math.radians(x)) for x in design["tilt_guard_deg"]]
            gravity_z=g.channel(obs,2*axes-1)
            guard=g.clip(g.mul(g.add(gravity_z,-lo),1/(hi-lo)))
            mix=g.op("Max",mix,guard)
        if "entry_knee" in design:
            # While in the factory crouch, let the previous gait brake before
            # transferring support to the narrower low-speed stance.
            prev_knee=g.op("MatMul",knee,(a/n)[:,None])
            leg_vel=g.channel(obs,3*axes+n*(limb+1)+np.arange(n*limb))
            peak=g.op("ReduceMax",g.op("Abs",leg_vel),keepdims=1)
            spinning=g.op("Greater",peak,design["entry_qdot"]*r["speed_scale"])
            leaning=g.op("Greater",g.op("Abs",g.channel(obs,axes+1)),design["entry_roll"])
            busy=g.op("And",g.op("Greater",prev_knee,design["entry_knee"]),
                      g.op("Or",spinning,leaning))
            mix=g.op("Where",busy,1.,mix)
        target = g.add(g.mul(mix,"factory"),g.mul(g.add(1.,g.mul(-1.,mix)),target))
    g.g.node.append(oh.make_node("Identity",[target],[r["output"]]))
    onnx.checker.check_model(m)
    return m


def read(path):
    config=tomllib.loads(path.read_text())
    for name in ("tracking","turn_tracking"):
        tracking=config.get("design",{}).get(name)
        if tracking:
            tracking["weights"]=json.loads((path.parent/tracking["model"]).read_text())
    return config


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    for field in ("config","gait","root","out"):
        cmd.add_argument("--"+field, required=True,type=Path)
    args=cmd.parse_args()
    cfg, design = read(args.config),read(args.gait)
    model=onnx.load(args.root/cfg["source"]["policy"])
    onnx.save(build(model,cfg,design["design"],design["gait"]),args.out)

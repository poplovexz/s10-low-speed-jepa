"""V7 lateral trajectory, plus an optional bounded yaw rate integrator."""
import copy
import math
import numpy as np
import onnx
from onnx import helper as oh
from gait import Graph,stabilize_turn
from v7.observer import track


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
    if "clearance_gain" in par:
        # Increase lift with sustained positive stride demand, with no external sensor.
        lift_scale=par["clearance_gain"]
        if "travel_start" in par:
            # Reduce the compliance added for heavy loads as commanded speed
            # increases. At a long stride, excessive lift amplifies touchdown.
            span=par["travel_end"]-par["travel_start"]
            travel=g.clip(g.mul(g.add(vy,-par["travel_start"]),1/span))
            lift_scale=g.add(lift_scale,g.mul(travel,par["travel_lift"]-lift_scale))
        def clearance(value):
            gap=g.op("Relu",g.add(value,-par["clearance_from"]))
            return g.op("Min",par["clearance_cap"],g.mul(gap,lift_scale))
        offset=design["tracking"]["memory_scale"]
        old_trim=g.op("MatMul",g.add(hip,g.mul(knee,0.5)),(a/(n*offset))[:,None])
        old_amplitude=g.add(par["lift"],clearance(old_trim))
        cos_prev=g.op("Div",g.mul(cos_prev,par["lift"]),old_amplitude)
    mag = g.op("Sqrt",g.add(g.mul(sin_prev,sin_prev),g.mul(cos_prev,cos_prev),design["eps"]**2))
    valid = g.op("And",g.op("Greater",mag,design["phase_min"]),g.op("Less",mag,design["phase_max"]))
    u = g.op("Where",valid,g.op("Div",sin_prev,mag),math.sin(par["start"]))
    v = g.op("Where",valid,g.op("Div",cos_prev,mag),math.cos(par["start"]))
    angle = math.tau*r["policy_dt"]*par["rate"]
    sn = g.add(g.mul(u,math.cos(angle)),g.mul(v,math.sin(angle)))
    cs = g.add(g.mul(v,math.cos(angle)),g.mul(u,-math.sin(angle)))
    rise = g.clip(g.mul(g.add(g.op("Abs",vy), g.mul(g.op("Abs",w),design["half_length"])),
                        1/design["step_scale"]))
    if "crawl_min" in par:
        # Keep enough alternating support to move on high-friction surfaces.
        demand=g.clip(g.mul(g.op("Abs",vy),1./par["crawl_end"]))
        ramp_scale=g.add(par["crawl_min"],g.mul(demand,1.-par["crawl_min"]))
        rise=g.mul(rise,ramp_scale)
    if "slew" in par:
        prior=g.op("Where",valid,g.clip(mag),0.)
        down=par.get("release",par["slew"])
        rise=g.add(prior,g.op("Clip",g.op("Sub",rise,prior),-down,par["slew"]))
    extension = cs
    bend = g.add(par["knee"],g.mul(-diag*par["lift"],rise,extension),
                 g.mul(b*par["roll_balance"],roll),g.mul(a*par["pitch_balance"],pitch))
    if "travel_knee" in par:
        stiff=g.add(g.mul(par["travel_knee"],cs),g.mul(par["travel_lead"],sn))
        posture=g.add(par["travel_posture"],g.mul(-diag,stiff,rise))
        bend=g.add(bend,g.mul(travel,posture))
    if "knee_c2" in par:
        # Symmetric flexion during support exchange, orthogonal to phase recovery.
        c2=g.op("Sub",g.mul(cs,cs),g.mul(sn,sn))
        s2=g.mul(2.,sn,cs)
        c4=g.op("Sub",g.mul(c2,c2),g.mul(s2,s2))
        s4=g.mul(2.,c2,s2)
        flex=g.add(g.mul(par["knee_c2"],c2),g.mul(par["knee_s2"],s2),
                   g.mul(par["knee_c4"],c4),g.mul(par["knee_s4"],s4))
        bend=g.add(bend,g.mul(flex,rise))
    if "extension_rate" in par:
        # Slew-limit average extension, preserving the orthogonal phase coordinates.
        mean=g.op("MatMul",knee,(a/n)[:,None])
        next_mean=g.op("MatMul",bend,np.full((n,1),1./n))
        margin=g.add(g.op("Sub",mean,next_mean),-par["extension_rate"])
        bend=g.add(bend,g.op("Relu",margin))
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
        decay=par["retention"]
        if "turn" in design:
            decay=g.op("Where",turning,design["turn"]["retention"],decay)
        drift=g.add(g.mul(g.op("Where",carry,prior,0.),decay),
                    g.mul(rate,r["policy_dt"]))
        bound=design["heading_bound"]
        heading=g.op("Where",engaged,g.op("Clip",drift,-bound,bound),0.)
        leg_h=g.add(leg_h,g.mul(b*bias,heading))
        limit=design["trim_limit"]
        if "reserve" in design:
            # Increase turning authority only after a persistent direction error.
            start,end,boost=design["reserve"]
            weight=g.clip(g.mul(g.add(g.op("Abs",heading),-start),1./(end-start)))
            limit=g.add(limit,g.mul(weight,boost))
        gain=-par["heading_gain"]
        if "turn_gain" in par:
            gain=g.op("Where",turning,-par["turn_gain"],gain)
        if "turn" in design:
            limit=g.op("Where",turning,design["turn"]["trim_limit"],limit)
        turn=g.add(w,g.op("Min",limit,g.op("Max",g.mul(-1.,limit),g.mul(heading,gain))))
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
    if "travel_start" in par:
        stride=g.add(stride,g.mul(travel,par["travel_stride"]-par["stride"]))
    step = g.add(g.mul(stride_cmd,stride),g.mul(turn,a*design["half_length"]*par["turn_stride"]))
    if "tracking" in design:
        if "roll_gain" in par:
            raise ValueError("One fore/hind memory channel is available")
        correction,memory=track(g,obs,vy,w,valid,hip,knee,a,design["tracking"])
        leg_h=g.add(leg_h,memory)
        step=g.add(step,correction)
        if "clearance_gain" in par:
            boost=g.mul(-diag*a,rise,cs,clearance(correction))
            leg_k=g.add(leg_k,boost)
            leg_h=g.add(leg_h,g.mul(-0.5,boost))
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
    if "entry" in design:
        # Shape the initial support transfer, vanishing at rest and full height.
        coeff=design["entry"]
        span=g.mul(rise,g.op("Sub",1.,rise))
        curve=g.add(g.mul(a*coeff["cos"],cs),g.mul(a*coeff["sin"],sn),
                    g.mul(diag*coeff["cos_diag"],cs),g.mul(diag*coeff["sin_diag"],sn),
                    g.mul(a*coeff["tilt"],omega),b*coeff["width"],coeff["bias"])
        leg_x=g.add(leg_x,g.mul(span,curve))
    if "travel_knee" in par:
        shift=g.add(g.mul(a*par["travel_cos"],cs),g.mul(a*par["travel_sin"],sn),
                    b*par["travel_width"],g.mul(diag*par["travel_phase"],sn))
        leg_x=g.add(leg_x,g.mul(shift,travel,rise))
    if "rest_narrow" in par:
        leg_x=g.add(leg_x,g.mul(-b*par["rest_narrow"],g.op("Sub",1.,rise)))
    if "harmonic" in par:
        # Quadrature harmonics let each loaded foot move back with the ground.
        # Even modes are common to both diagonals. Odd modes have opposite phases.
        sin2=g.mul(2.,sn,cs)
        cos2=g.op("Sub",g.mul(cs,cs),g.mul(sn,sn))
        sin3=g.add(g.mul(sn,cos2),g.mul(cs,sin2))
        cos3=g.op("Sub",g.mul(cs,cos2),g.mul(sn,sin2))
        shape=g.add(g.mul(par["cos2"],cos2),g.mul(par["sin2"],sin2),
                    g.mul(diag*par["sin3"],sin3),g.mul(diag*par["cos3"],cos3),
                    g.mul(a*par["support_sin"],sn),g.mul(b*par["width_cos"],cos2),
                    g.mul(b*par["width_sin"],sin2),g.mul(a*par["front_cos"],cos2),
                    g.mul(a*par["front_sin"],sin2))
        growth=g.mul(rise,g.op("Sub",1.,rise))
        leg_x=g.add(leg_x,g.mul(shape,rise),g.mul(growth,b*par["ramp_width"]+par["ramp_bias"]))
    if "cos4" in par:
        cos4=g.op("Sub",g.mul(cos2,cos2),g.mul(sin2,sin2))
        sin4=g.mul(2.,cos2,sin2)
        ripple=g.add(g.mul(cos4,par["cos4"]+a*par["skew_cos"]),
                     g.mul(sin4,par["sin4"]+a*par["skew_sin"]),
                     g.mul(diag*par["extra_cos"],cs),g.mul(diag*par["extra_sin"],sn))
        leg_x=g.add(leg_x,g.mul(ripple,rise))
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
            if "turn" in design and "range" in design["turn"]:
                # Keep the turn trajectory through moderate in-place turns.
                low,high=design["turn"]["range"]
                cut=g.clip(g.mul(g.add(g.op("Abs",w),-low),1./(high-low)))
                trans=g.add(g.op("Abs",vx),g.op("Abs",vy))
                straight=g.clip(g.mul(trans,1./design["turn"]["moving"]))
                mix=g.op("Min",mix,g.op("Max",cut,straight))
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
            if "extension_rate" in par:
                busy=g.op("And",busy,g.op("Not",valid))
            mix=g.op("Where",busy,1.,mix)
        factory="factory"
        if "brake_gain" in par:
            # In the crouched gait retain the leg pattern, damp wheel differential.
            ids=np.arange(limb*n,(limb+1)*n)
            wheels=g.channel(factory,ids)
            diff=g.op("MatMul",wheels,(b/n)[:,None])
            bound=par["brake_limit"]
            bias=g.op("Clip",g.mul(omega,par["brake_gain"]),-bound,bound)
            delta=g.add(g.mul(-par["cancel"],diff),g.mul(-1.,bias),par["brake_bias"])
            enabled=g.op('And',busy,g.op('Less',gravity_z,lo))
            wheels=g.add(wheels,g.mul(b,g.op('Where',enabled,delta,0.)))
            legs=g.channel(factory,np.arange(limb*n))
            if "compliance" in par:
                q=g.channel(obs,3*axes+np.arange(n*limb))
                weights=np.tile(1/np.asarray(scale[:limb]),n)
                follow=g.mul(q,weights)
                adjustment=g.add(g.mul(g.op("Sub",follow,legs),par["compliance"]),
                                 g.mul(leg_vel,weights,par["damp"]/r["speed_scale"]))
                if "landing" in par:
                    # Yield symmetrically on a fast touchdown. Preserve the leg sweep.
                    rapid=g.op("Relu",g.add(g.mul(peak,1/r["speed_scale"]),-par["brake_quiet"]))
                    compression=g.op("Min",g.mul(rapid,par["landing"]),par["landing_bound"])
                    direction=np.zeros((n,limb))
                    direction[:,r["limb"].index("hipy")]=-a*0.5
                    direction[:,r["limb"].index("knee")]=a
                    adjustment=g.add(adjustment,g.mul(direction.ravel()*weights,compression))
                cap=par["brake_leg_limit"]
                legs=g.add(legs,g.op("Where",enabled,g.op("Clip",adjustment,-cap,cap),0.))
            factory=g.op("Concat",legs,wheels,axis=1)
        target = g.add(g.mul(mix,factory),g.mul(g.add(1.,g.mul(-1.,mix)),target))
    g.g.node.append(oh.make_node("Identity",[target],[r["output"]]))
    onnx.checker.check_model(m)
    return m

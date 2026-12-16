"""V9 candidate. Compile from V8 controls with a lateral handover and steering calibration."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import onnx
from gait import read
from v8.build import export
from v7.build import Block

def interpolate(g,x,knots,values):
    if not (len(knots)==len(values)>1 and np.all(np.diff(knots)>0)):
        raise ValueError('The handover map needs increasing inputs')
    y=values[0]
    for lo,hi,left,right in zip(knots,knots[1:],values,values[1:]):
        ratio=g.clip(g.mul(g.add(x,-lo),1./(hi-lo)))
        y=g.add(y,g.mul(ratio,right-left))
    return y

def landing(g,src,s,unit,steer,n):
    # Feed forward small tangent and steering components as roll builds.
    tilt=g.op('Abs',g.channel(src,n+1))
    lo,hi=np.sin(np.radians(s['range'])).tolist()
    t=g.clip(g.mul(g.add(tilt,-lo),1./(hi-lo)))
    t=g.mul(t,t,g.add(3.,g.mul(-2.,t)))
    along=np.roll(unit,-1)
    return g.mul(t,s['vx']*along+s['yaw']*steer)

def route(model,cfg,design,curve):
    r=cfg['runner']
    n=len(cfg['protocol']['axes'])
    src=r['input']
    nodes=list(model.graph.node)
    del model.graph.node[:]
    g=Block(model,'handover_')
    x,y,w=[g.channel(src,2*n+i) for i in range(n)]
    side=g.op('Abs',y)
    cross=g.add(g.op('Abs',x),g.mul(g.op('Abs',w),design['half_length']))
    dominant=g.op('Greater',side,g.mul(cross,curve['dominance']))
    dim=model.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    unit=np.zeros(dim)
    unit[2*n+1]=1.
    steer=np.zeros(dim)
    steer[2*n+2]=1.
    updated=src
    def select(test,left,right):
        return g.op('Where',test,left,right)
    def between(value,lo,hi):
        return g.op('And',g.op('Greater',value,lo),g.op('Less',value,hi))
    for direction,sign in [('positive',1.),('negative',-1.)]:
        if direction not in curve:
            continue
        mode=curve[direction]
        knots=mode['input']
        demands=mode['demand']
        if not np.all(np.diff(demands)>0) or knots[-1]!=demands[-1]:
            raise ValueError('The handover map must increase and end at unity')
        speed=g.mul(y,sign)
        target=interpolate(g,speed,knots,demands)
        active=between(speed,knots[0],knots[-1])
        if 'return' in mode:
            # Decode average knee angle from last_action to retain the crouched
            # gait during deceleration. Stop commands always bypass this path.
            joints=len(r['legs'])
            limb=len(r['limb'])
            knee=r['limb'].index('knee')
            start=dim-joints*(limb+1)
            previous=g.channel(src,start+limb*np.arange(joints)+knee)
            angles=g.add(g.mul(previous,r['action_scale'][knee]),np.asarray(r['nominal'])[:,knee])
            depth=g.op('MatMul',angles,(np.array(design['front'])/joints)[:,None])
            low,demand,threshold=mode['return']
            retain=g.op('And',g.op('Greater',depth,threshold),g.op('And',g.op('Greater',speed,low),
                       g.op('Not',g.op('Greater',speed,knots[0]))))
            change=interpolate(g,speed,[low,knots[0]],[demand,demands[0]])
            active=g.op('Or',active,retain)
            target=select(retain,change,target)
        change=g.mul(unit,g.op('Sub',g.mul(target,sign),y))
        if 'landing' in mode:
            change=g.add(change,landing(g,src,mode['landing'],unit,steer,n))
        if 'turn' in mode:
            adjust=interpolate(g,speed,knots,mode['turn'])
            change=g.add(change,g.mul(steer,adjust))
        updated=select(g.op('And',dominant,active),g.add(src,change),updated)
    for node in nodes:
        for i,value in enumerate(node.input):
            if value==src:
                node.input[i]=updated
        g.g.node.append(node)

def build(config,root,base,spec,variant,dest):
    if dest.exists():
        raise FileExistsError(dest)
    updates=json.loads((base/'params.json').read_text())
    settings=json.loads((base/'settings.json').read_text())
    gate=read(base/'mix.toml')['gate']
    if 'A' in variant:
        updates.update(spec['load'].get('params',{}))
        settings['effort'].update(spec['load'].get('support',{}))
    if 'B' in variant:
        updates.update(spec['travel']['params'])
        gate.update(spec['travel']['mix'])
    with TemporaryDirectory() as tmp:
        t=Path(tmp)
        (t/'settings.json').write_text(json.dumps(settings))
        (t/'params.json').write_text(json.dumps(updates))
        (t/'mix.toml').write_text('[gate]\n'+'\n'.join(f'{k}={v}' for k,v in gate.items()))
        inputs=argparse.Namespace(config=config,root=root,gait=base/'base.toml',options=base/'control.toml',
              settings=t/'settings.json',params=t/'params.json',mix=t/'mix.toml',cross=base/'steering.json',out=t/'base.onnx')
        export(inputs)
        net=onnx.load(inputs.out)
    if 'B' in variant:
        route(net,read(config),read(inputs.gait)['design'],spec['travel']['curve'])
    onnx.checker.check_model(net,full_check=True)
    onnx.save(net,dest)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('config','root','base','spec','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--variant',choices=['A','B','AB','baseline'],required=True)
    args=cli.parse_args()
    build(args.config,args.root,args.base,read(args.spec),args.variant,args.out)

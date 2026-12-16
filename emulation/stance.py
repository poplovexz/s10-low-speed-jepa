"""Screen a symmetric standing-width adjustment before altering a release candidate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import numpy as np
from onnx import helper
import onnx
from gait import read
from v7.build import Block
from v7.match import save
from sim import digest
from accept.robust import run
from emulation.cross import cases,paths


def make(plan, cfg, model, width, lean, dest):
    spec=read(Path(plan['profile']))['compliance']
    r=cfg['runner']
    d=len(cfg['protocol']['axes'])
    n=len(r['legs'])
    m=len(r['limb'])
    i=r['limb'].index(spec['joint'])
    obs,out=r['input'],r['output']
    net=onnx.load(model)
    g=Block(net,'stance_check_')
    before=g.name()
    assert net.graph.node[-1].output[0]==out
    net.graph.node[-1].output[0]=before
    def attenuate(x, limits):
        lo,hi=limits
        t=g.clip(g.mul(g.add(x,-lo),1./(hi-lo)))
        return g.op('Sub',1.,g.mul(t,t,g.add(3.,g.mul(-2.,t))))
    cmd=g.channel(obs,2*d+np.arange(d))
    magnitude=g.op('ReduceMax',g.op('Abs',cmd),keepdims=1)
    amount=g.mul(attenuate(magnitude,plan['command']),
                 attenuate(g.channel(obs,2*d-1),-np.cos(np.radians(spec['tilt']))))
    delta=np.zeros(n*(m+1))
    delta[np.arange(n)*m+i]=(np.array(spec['side'])*width+lean)/r['action_scale'][i]
    g.g.node.append(helper.make_node('Add',[before,g.mul(amount,delta)],[out]))
    onnx.checker.check_model(net,full_check=True)
    onnx.save(net,dest)
    return dest


def screen(args):
    plan=read(args.plan)
    study=read(Path(plan['study']))
    cfg=read(Path(study['config']))
    risk=read(Path(study['risk']))
    folder=args.out
    folder.mkdir(parents=True)
    weights=paths(study)
    design=[x for x in cases(study) if x['series']=='nominal']
    variants=[dict(path=weights['factory'],role='factory',width=0.,lean=0.)]
    for i,(width,lean) in enumerate(itertools.product(plan['bias'],plan['lean'])):
        path=weights['candidate']
        if width or lean:
            path=make(plan,cfg,path,width,lean,folder/(str(i)+'.onnx'))
        variants.append(dict(path=path,role='candidate',width=width,lean=lean))
    jobs=[]
    for v in variants:
        for x in design:
            row={k:u for k,u in x.items() if k not in ['series','exclude']}
            jobs.append((risk,cfg,row,v['role'],v['path']))
    with ProcessPoolExecutor(args.workers) as pool:
        data=list(pool.map(run,jobs))
    ref={r['axis']:r for r in data if r['policy']=='factory'}
    results=[]
    for (_,_,_,_,path),r in zip(jobs,data,strict=True):
        r.update(next(v for v in variants if v['path']==path))
        assert digest(path)==r['sha']
        if r['policy']=='factory':
            continue
        keys=[k for k in r if k.startswith('rms_')]
        baseline=ref[r['axis']]
        diff=np.array([r[k]-baseline[k] for k in keys])
        results.append(dict(path=path,sha=r['sha'],width=r['width'],lean=r['lean'],axis=r['axis'],
                            speed=r['actual'],peak=r['impact'],passing=r['passed'],
                            higher=sum(diff>0),largest=diff.max(),excess=np.maximum(diff,0).sum(),
                            total=r['torque_integral']))
    save(folder/'all.csv',data)
    save(folder/'scores.csv',results)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--plan',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    screen(cli.parse_args())

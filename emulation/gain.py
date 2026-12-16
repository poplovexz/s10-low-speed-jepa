"""Check a modest sideways feedforward gain against both light and heavy loads."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
import onnx
from gait import read
from v7.build import Block
from sim import digest
from emulation.cross import paths, presets
from accept.robust import jobs, run
from v7.match import save


def make(source,cfg,rules,gain,dest):
    if gain==1:
        return source
    net=onnx.load(source)
    obs=cfg['runner']['input']
    axes=cfg['protocol']['axes']
    d=len(axes)
    i=axes.index(rules['axis'])
    width=net.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    original=list(net.graph.node)
    del net.graph.node[:]
    g=Block(net,'side_boost_')
    def ramp(x,bounds):
        lo,hi=bounds
        t=g.clip(g.mul(g.add(x,-lo),1./(hi-lo)))
        return g.mul(t,t,g.add(3.,g.mul(-2.,t)))
    def fade(x,bounds):
        return g.op('Sub',1.,ramp(x,bounds))
    side=g.channel(obs,2*d+i)
    cross=g.channel(obs,2*d+np.delete(np.arange(d),i))
    level=g.channel(obs,2*d-1)
    band=rules['speed']
    gate=g.mul(ramp(side,band[:2]),fade(side,band[2:]),
               fade(g.op('ReduceMax',g.op('Abs',cross),keepdims=1),[0.,rules['cross']]),
               fade(level,-np.cos(np.radians(rules['tilt']))))
    adj=g.add(obs,g.mul(gate,side,(gain-1.)*np.eye(width)[2*d+i]))
    for node in original:
        for j,value in enumerate(node.input):
            if value==obs:
                node.input[j]=adj
        net.graph.node.append(node)
    onnx.checker.check_model(net,full_check=True)
    onnx.save(net,dest)
    return dest


def screen(args):
    plan=read(args.plan)
    study=read(Path(plan['study']))
    risk=read(Path(study['risk']))
    cfg=read(Path(study['config']))
    rule=read(Path(plan['activation']))['activation']
    source=paths(study)['candidate']
    axis=rule['axis']
    args.out.mkdir(parents=True)
    profiles=[p for p in presets(study) if p['axis']==axis and p['series'] not in study['additional_start']]
    tasks=[]
    gains={}
    for gain in plan['scales']:
        path=make(source,cfg,rule,gain,args.out/(str(gain)+'.onnx'))
        gains[digest(path)]=gain
        for profile in profiles:
            ref=plan['window'] if profile['series']!='nominal' else risk['reference']
            assert read(Path(ref))['short']['exclude']==profile['exclude']
            row={k:v for k,v in profile.items() if k not in ('exclude','series')}
            row['profile']=profile['series']
            tasks.append((risk|dict(reference=ref),cfg,row,'candidate',path))
        for t in jobs(risk,path,digest(source)):
            if t[3]=='candidate' and t[2]['axis']==axis and t[2]['profile'] in plan['long']:
                t[2]['profile']='long-'+t[2]['profile']
                tasks.append(t)
    with ProcessPoolExecutor(args.workers) as pool:
        save(args.out/'results.csv',(dict(gain=gains[row['sha']],**row) for row in pool.map(run,tasks)))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for opt in ('out','plan'):
        cli.add_argument('--'+opt,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    screen(cli.parse_args())

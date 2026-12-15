"""Matched, synthetic forward terrain, with no respawn and a post-course stop."""
import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import numpy as np
from gait import read
from sim import digest,steps
from v6.fast import Batch


def courses(cfg,study):
    s=study['course']
    for mu,speed in itertools.product(s['frictions'],s['speeds']):
        for typ in ('steps','ridges','stairs','grades'):
            for v in s[typ]:
                yield (mu,speed,typ,v)
    for mu,h in itertools.product(s['frictions'],study['slow']['ridges']):
        yield (mu,cfg['protocol']['target'],'slow',h)


def surface(source,dest,s,kind,v,mu):
    tree=ET.parse(source)
    floor=tree.find(".//geom[@type='plane']")
    friction=floor.get('friction').split()
    friction[0]=str(mu)
    x=s['start']
    def block(start,stop,height,angle=0.):
        # The upper face joins the next platform at the given endpoint.
        t=s['thickness']
        mid=(start+stop)/2
        length=(stop-start)/np.cos(angle)
        center=[mid+t*np.sin(angle)/2,0,height-t*np.cos(angle)/2]
        size=[length/2,s['width']/2,t/2]
        ET.SubElement(tree.find('worldbody'),'geom',type='box',friction=' '.join(friction),
                      size=' '.join(map(str,size)),pos=' '.join(map(str,center)),
                      euler=f'0 {-angle} 0')
        tree.write(dest)
    if kind=='steps':
        block(x,s['end'],v)
        return x
    if kind in ('ridges','slow'):
        end=x+s['ridge_length']
        block(x,end,v)
        return end
    if kind=='stairs':
        end=x+s['tread']
        block(x,end,v)
        block(end,s['end'],2*v)
        return end
    angle=np.radians(v)
    end=x+s['run']
    height=s['run']*np.tan(angle)
    block(x,end,height/2,angle)
    block(end,s['end'],height)
    return end


def run(job):
    a,cfg,study,case,policy=job
    mu,speed,kind,v=case
    s=study['course'].copy()
    if kind=='slow':
        s.update(study['slow'])
    src,p=cfg['source'],cfg['protocol']
    xml=a.root/src['model']
    with TemporaryDirectory() as t:
        path=Path(t)/xml.name
        edge=surface(xml,path,s,kind,v,mu)
        sim=Batch(cfg,path,policy)
    sim.setup(a.lib,study['contact']['load_n'])
    n=len(p['axes'])
    zero=np.zeros(n)
    sim.prepare(mu,[(p['warmup_s'],tuple(zero))])
    cmd=zero.copy()
    cmd[p['axes'].index('X')]=speed
    def travel(t,command):
        poses=[]
        for _ in range(steps(t,sim.r['policy_dt'])):
            sim.step(command)
            poses.append([*sim.d.qpos[:3],sim.d.xmat[sim.base,-1]])
        return np.array(poses)
    moving=travel(s['duration'],cmd)
    stopped=travel(p['stop_s'],zero)
    path=np.concatenate([moving,stopped])
    tilt=np.degrees(np.arccos(path[:,3].clip(-1.,1.))).max()
    z=path[:,2].min()
    failed=tilt>p['max_tilt_deg'] or z<p['min_height_m'] or not np.isfinite(path).all()
    threshold=edge+s['clearance']
    passed=not failed and min(moving[-1,0],stopped[:,0].min())>=threshold
    return dict(policy=str(policy),sha=digest(policy),terrain=kind,parameter=v,mu=mu,
                command=speed,seconds=s['duration'],required_x=threshold,x=moving[-1,0],
                stop_x=stopped[-1,0],tilt_deg=tilt,min_z=z,failed=int(failed),passed=int(passed))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('config','root','study','audit','lib','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--policies',type=Path,nargs='+',required=True)
    p.add_argument('--workers',type=int,required=True)
    a=p.parse_args()
    config=read(a.config)
    s=read(a.study)
    s['contact']=read(a.audit)['contact']
    jobs=((a,config,s,c,k) for c in courses(config,s) for k in a.policies)
    with a.out.open('x',newline='') as f,ProcessPoolExecutor(a.workers) as pool:
        for i,row in enumerate(pool.map(run,jobs)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)

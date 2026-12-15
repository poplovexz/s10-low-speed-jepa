"""Independent MuJoCo transfer. Not an Isaac Lab or physical validation."""
import argparse
import csv
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from gait import read
from sim import steps,digest
from v6.fast import Batch
from v7.reference import create


def inputs(a):
    study=read(a.study)
    src=study['source']
    files=[a.data/src[k] for k in ('maps','cases')]
    if [digest(f) for f in files]!=[src['map_hash'],src['case_hash']]:
        raise ValueError('Unexpected public terrain assets')
    return study,json.loads(files[1].read_text())['cases']


def init(a):
    global cfg,settings,course,bank,cases,options,simroot
    cfg,settings,options=read(a.config),read(a.spec),a
    study,cases=inputs(a)
    course=study['course']
    with np.load(a.data/study['source']['maps'],allow_pickle=False) as store:
        bank={k:store[k] for k in store.files}
    simroot=a.root/cfg['source']['model']


def model(case,policy):
    i=list(bank['terrains']).index(case['terrain'])
    j=list(bank['difficulties']).index(case['difficulty'])
    field=bank['height'][i*len(bank['difficulties'])+j].astype(float)
    width=bank['coordinate'][-1]
    floor_z=field.min()
    span=max(course['minimum_span'],field.max()-floor_z)
    tree=ET.parse(simroot)
    plane=tree.find(".//geom[@type='plane']")
    plane.attrib.pop("size")
    name=cfg['runner']['floor']
    plane.attrib.update(type="hfield",hfield=name,pos=f"0 0 {floor_z}")
    ET.SubElement(tree.find('asset'),'hfield',name=name,nrow=str(field.shape[0]),
                  ncol=str(field.shape[1]),size=f"{width} {width} {span} {course['thickness']}")
    with TemporaryDirectory() as folder:
        xml=Path(folder)/simroot.name
        tree.write(xml)
        sim=create(Batch,cfg,xml,policy,options.root,settings)
    sim.setup(options.lib,options.load)
    m=sim.model
    m.hfield_data[:]=((field-floor_z)/span).ravel()
    m.body_mass[sim.base]+=case['payload_kg']
    mj.mj_setConst(m,mj.MjData(m))
    return sim,field


def run(task):
    idx,policy=task
    case=cases[idx]
    sim,field=model(case,policy)
    p=sim.p
    dt=sim.r['policy_dt']
    cmd=np.asarray(case['command'],float)
    axis=int(np.argmax(abs(cmd)))
    turning=axis==p['axes'].index('Yaw')
    xy=np.eye(len(cmd))[axis,:2]
    mu=case['friction']
    sim.reset(mu)
    d=sim.d
    warm=steps(course['warm'],dt)
    total=steps(course['end'],dt)
    c=bank['coordinate']
    spacing=c[1]-c[0]
    zero=np.zeros_like(cmd)
    crossed=finished=failed=False
    threshold=np.cos(np.radians(p['max_tilt_deg']))
    progress=drift=angle=0.
    start=d.qpos[:2].copy()
    for i in range(total):
        if i==warm:
            start=d.qpos[:2].copy()
            a=d.xmat[sim.base]
            angle0=np.arctan2(a[3],a[0])
            forward=np.array([[np.cos(angle0),-np.sin(angle0)],[np.sin(angle0),np.cos(angle0)]])@xy
        sim.step(zero if i<warm else cmd)
        pos=d.qpos[:2]
        x,y=((pos-c[0])/spacing).round().astype(int)
        if not (0<=x<len(c) and 0<=y<len(c)):
            failed=True
            break
        if (d.xmat[sim.base,-1]<threshold or d.qpos[2]-field[y,x]<p['min_height_m']
            or not np.isfinite(d.qpos).all()):
            failed=True
            break
        if i<warm:
            continue
        delta=pos-start
        drift=max(drift,np.sqrt(delta@delta))
        if turning:
            a=d.xmat[sim.base]
            change=np.arctan2(a[3],a[0])-angle0
            angle=np.arctan2(np.sin(change),np.cos(change))
            finished=angle>=course['turn'] and drift<=course['drift']
            crossed=finished
        else:
            progress=max(progress,delta@forward)
            crossed=progress>=course['cross']
            finished=progress>=course['finish']
        if finished:
            break
    return dict(id=idx,policy=str(policy),sha=digest(policy),terrain=case['terrain'],
                level=case['level'],axis=p['axes'][axis],speed=cmd[axis],mu=mu,mass=case['payload_kg'],
                time=(i+1)*dt,advance=progress,drift=drift,yaw=angle,
                crossed=int(crossed),finished=int(finished),failed=int(failed))


def main(a):
    _,jobs=inputs(a)
    ids=a.ids if a.ids is not None else range(len(jobs))
    with a.out.open('x',newline='') as stream,ProcessPoolExecutor(a.workers,initializer=init,initargs=(a,)) as pool:
        for i,row in enumerate(pool.map(run,itertools.product(ids,a.policies))):
            if not i:
                writer=csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('config','root','data','lib','spec','study','out','audit'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--policies',type=Path,nargs='+',required=True)
    p.add_argument('--workers',type=int,required=True)
    p.add_argument('--ids',type=int,nargs='+')
    a=p.parse_args()
    a.load=read(a.audit)['contact']['load_n']
    main(a)

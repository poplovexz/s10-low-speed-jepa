"""Log load and sliding in each portion of the command."""
from pathlib import Path
import numpy as np
from contact_audit import Monitor
from gait import read
from sim import steps
import argparse

def inspect(a):
    cfg=read(a.config)
    s,p,r=cfg['source'],cfg['protocol'],cfg['runner']
    sim=Monitor(cfg,a.root/s["model"],a.policy)
    sim.begin=steps(p["warmup_s"],r["policy_dt"])
    sim.end=sim.begin+steps(p["command_s"],r["policy_dt"])
    sim.order={body:i for i,body in enumerate(sim.wheel_ids)}
    sim.series=[]
    cmd=np.zeros(len(p['axes']))
    cmd[p['axes'].index(a.axis)]=p['target']
    traj=sim.episode(p["nominal_mu"],cmd)
    load,weighted=np.array(sim.series).transpose(1,0,2)
    speed=np.divide(weighted,load,out=np.zeros_like(load),where=load>0)
    slide=speed*(load>=read(a.study)['contact']['load_n'])*r['sim_dt']
    times=np.arange(len(slide))*r['sim_dt']
    cuts=[0,*a.cuts,p['command_s']]
    for start,end in zip(cuts,cuts[1:]):
        sub=(times>=start)&(times<end)
        print(start,end,'slip mm',np.round(slide[sub].sum(0)*1000,2),'peak N',load[sub].max(0).round(1))
    block=sim.decimation
    for t in range(steps(a.detail[0],r['policy_dt']),steps(a.detail[1],r['policy_dt'])):
        win=slice(t*block,(t+1)*block)
        print(f'{t*r["policy_dt"]:.2f}',load[win].mean(0).round(0), (slide[win].sum(0)*1000).round(3),traj[2][t,:3].round(3))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ['root','config','policy','study']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--axis',required=True)
    cli.add_argument('--cuts',type=float,nargs='+',required=True)
    cli.add_argument('--detail',type=float,nargs=2,required=True)
    inspect(cli.parse_args())

"""Separate closed loops, using the SDK's float32 sensor and target semantics."""
import argparse
from pathlib import Path
from subprocess import Popen,PIPE
import mujoco as mj
import numpy as np
from gait import read
from sim import FlatSim,cases,metrics,digest
from v7.match import save


def gravity(rot):
    # Last column of -inverse(rot), retaining the 3x3 cofactor evaluation.
    a,b,c=np.cross(rot[:,1],rot[:,2])*rot[:,0]
    det=a+(b+c)
    return -np.cross(rot[0],rot[1])*(np.float32(1)/det)


class SinglePrecision(FlatSim):
    def signals(self,cmd,rot):
        state=self.d
        if self.pipe:
            values=np.concatenate([cmd/self.transmission,state.qvel[3:6],
                                   rot.ravel(),state.qpos[self.q],state.qvel[self.v]])
            self.pipe.stdin.write(' '.join(map(str,values))+'\n')
            self.pipe.stdin.flush()
            # sdk_runner prints max_digits10 for float. Parse that type first.
            return np.fromstring(self.pipe.stdout.readline(),sep=' ',dtype=np.float32).reshape(-1,len(self.q))
        r=self.r
        default=self.rest.astype(np.float32)
        joint=state.qpos[self.q].astype(np.float32)-default
        joint[self.wheel]=0
        dq=state.qvel[self.v].astype(np.float32)*np.float32(r['speed_scale'])
        omega=state.qvel[3:6].astype(np.float32)*np.float32(r['omega_scale'])
        scaled=(cmd/self.transmission).astype(np.float32)*self.transmission
        obs=np.concatenate((omega,gravity(rot.astype(np.float32)),scaled,joint[self.perm],
                            dq[self.perm],self.prev)).astype(np.float32)
        self.prev=self.net.run([r['output']],{r['input']:obs[None]})[0][0]
        ratio=np.float32(min(1.,self.tick/r['ramp_steps']))
        start=r['start_kp_scale']
        kp=self.kp.astype(np.float32)*np.float32(start+(1-start)*float(ratio))
        kd=self.kd.astype(np.float32)*np.float32(r['ramp_kd_scale'] if self.tick<r['ramp_steps'] else 1.)
        target=default+(self.prev[self.inv]*ratio)*self.scale.astype(np.float32)
        return np.array([kp,np.where(self.wheel,0.,target),kd,np.where(self.wheel,target,0.),np.zeros_like(kp)])

    def advance(self,cmd,collect):
        d,m=self.d,self.model
        mj.mj_forward(m,d)
        rot=d.xmat[self.base].reshape(3,3)
        raw=self.signals(cmd,rot)
        kp,target,kd,velocity,ff=raw.astype(float)
        if collect:
            motion=[*(rot.T@d.qvel[:3])[:2],d.qvel[5],self.slip()]
            pose=[*d.qpos[:2],np.arctan2(rot[1,0],rot[0,0]),d.qpos[2],rot[2,2]]
        sq=np.zeros(m.nu)
        for _ in range(self.decimation):
            d.ctrl[:]=kp*(target-d.qpos[self.q])+kd*(velocity-d.qvel[self.v])+ff
            mj.mj_step(m,d)
            if collect:
                sq+=np.square(d.actuator_force)
        self.tick+=1
        if collect:
            return cmd,raw,motion,pose,sq/self.decimation


def compare(a):
    config=read(a.config)
    source=config['source']
    model=a.sdk/source['policy']
    sim=SinglePrecision(config,a.sdk/source['model'],model)
    sim.transmission=np.array(read(a.spec)['command']['scale'])
    for mu,axis,cmd in cases(config['protocol'],True):
        sim.pipe=None
        ref=sim.episode(mu,cmd)
        with Popen([str(a.runner.resolve()),str(model)],stdin=PIPE,stdout=PIPE,text=True) as sim.pipe:
            sdk=sim.episode(mu,cmd)
            sim.pipe.stdin.close()
            if sim.pipe.wait():
                raise RuntimeError('SDK process failed')
        x,y=metrics(ref,config),metrics(sdk,config)
        delta=max(abs(x[k]-y[k]) for k in config['study']['labels'])
        print(axis,delta,flush=True)
        yield dict(sha=digest(model),axis=axis,command=cmd.sum(),mu=mu,
                   max_speed_delta=delta,failed=int(x['failed'] or y['failed']),
                   signal_delta=np.max(np.abs(ref[1]-sdk[1])),
                   **{label+'_'+k:v[k] for label,v in [('python',x),('sdk',y)]
                      for k in config['study']['labels']})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('config','spec','runner','sdk','out'):
        parser.add_argument('--'+k,required=True,type=Path)
    opts=parser.parse_args()
    save(opts.out,compare(opts))

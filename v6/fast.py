"""Batch physics and reuse identical initial states to speed up gated candidate search."""
import copy
import ctypes as c
import numpy as np
import mujoco as mj
from sim import FlatSim,steps

class Batch(FlatSim):
    def setup(self,lib,load):
        self.fun=c.CDLL(str(lib.resolve())).advance
        ptr=c.c_void_p
        self.fun.argtypes=[ptr,ptr,c.c_int,c.c_int,c.c_int,ptr,ptr,ptr,c.c_double,ptr,ptr]
        self.fun.restype=None
        self.load=load
        self.wheels=np.asarray([list(self.wheel_ids),list(self.wheel_ids.values())],np.int32)
        self.joints=np.asarray([self.q,self.v],np.int32)
        self.nw=len(self.wheel_ids)
        self.work=np.empty(4*self.model.nv+2*self.nw)
        self.cache={}

    def step(self,cmd,monitor=False):
        d,m,r=self.d,self.model,self.r
        mj.mj_forward(m,d)
        rot=d.xmat[self.base].reshape(3,3)
        q=d.qpos[self.q]-self.rest
        q[self.wheel]=0
        obs=np.concatenate([d.qvel[3:6]*r["omega_scale"],-rot[2],cmd,q[self.perm],
                            d.qvel[self.v][self.perm]*r["speed_scale"],self.prev]).astype(np.float32)
        if monitor:
            row=np.r_[(rot.T@d.qvel[:3])[:2],d.qvel[5],d.qpos[:3],
                      np.arctan2(rot[1,0],rot[0,0]),rot[2,2],d.qvel[3:5],np.arctan2(rot[2,1],rot[2,2])]
        self.prev=self.net.run([r["output"]],{r["input"]:obs[None]})[0][0]
        ramp=min(self.tick/r["ramp_steps"],1.)
        kp=self.kp*(r["start_kp_scale"]+(1-r["start_kp_scale"])*ramp)
        kd=self.kd*(r["ramp_kd_scale"] if self.tick<r["ramp_steps"] else 1.)
        goal=self.rest+self.prev[self.inv]*self.scale*ramp
        vec=np.concatenate([kp,kd,goal,np.where(self.wheel,goal,0.)])
        stats=np.zeros(self.nw*3+m.nu) if monitor else None
        self.fun(m._address,d._address,self.decimation,self.floor,self.nw,self.joints.ctypes.data,
                 self.wheels.ctypes.data,vec.ctypes.data,self.load,
                 stats.ctypes.data if monitor else None,self.work.ctypes.data)
        self.tick+=1
        if monitor:
            return row,stats

    def prepare(self,mu,sequence):
        key=(mu,tuple(sequence))
        if key not in self.cache:
            self.reset(mu)
            for t,values in sequence:
                cmd=np.asarray(values)
                for _ in range(steps(t,self.r["policy_dt"])):
                    self.step(cmd)
            self.cache[key]=(copy.copy(self.d),self.prev,self.tick)
        else:
            self.reset(mu)
            d,self.prev,self.tick=self.cache[key]
            self.d=copy.copy(d)

    def measure(self,cmd,duration,exclude):
        dt=self.r["policy_dt"]
        skip=steps(exclude,dt)
        data,stats=map(np.asarray,zip(*(self.step(cmd,True) for _ in range(steps(duration,dt)))))
        valid=data[skip:]
        yaw=np.unwrap(data[:,6])-data[0,6]
        n=self.nw
        slip=stats[:,:n].sum(0)
        drift=stats[skip:,:n].sum(0)/(duration-exclude)
        return dict(vx=valid[:,0].mean(),vy=valid[:,1].mean(),wz=valid[:,2].mean(),
                    sd=valid[:,1].std(),shake=valid[:,2].std(),peak=max(abs(yaw)),
                    yaw=yaw[-1],dx=data[-1,3]-data[0,3],dy=data[-1,4]-data[0,4],
                    tilt=np.arccos(data[:,7].min().clip(-1,1)),height=data[:,5].min(),
                    slide=slip.max(),avg=slip.mean(),early=stats[:skip,:n].sum(0).max(),
                    rate_max=drift.max(),rate_avg=drift.mean(),impact=stats[:,n:2*n].max(),
                    force_slip=stats[:,2*n:3*n].sum()/duration,
                    rms=np.sqrt(stats[:,3*n:].mean(0).max()),roll_rate=valid[:,8].std(),
                    pitch_rate=valid[:,9].std(),roll_angle=valid[:,10].std(),heave=valid[:,5].std())

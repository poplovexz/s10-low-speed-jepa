// Optional batched PD stepping for parameter search. Final audit uses unmodified sim.py.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" void advance(const mjModel* m,mjData* d,int count,int floor,int nw,
                        const int* index,const int* wheel,const double* target,
                        double threshold,double* stats,double* work) {
    double* previous=work;
    double* jac=previous+m->nv;
    double* forces=jac+3*m->nv;
    double* vel=forces+nw;
    const auto n=m->nu;
    for(int t=0;t<count;t++) {
        for(int j=0;j<n;j++) {
            d->ctrl[j] = target[j]*(target[2*n+j]-d->qpos[index[j]])+
                         target[n+j]*(target[3*n+j]-d->qvel[index[n+j]]);
        }
        if(stats) mju_copy(previous,d->qvel,m->nv);
        mj_step(m,d);
        if(!stats) continue;
        std::fill(forces,vel+nw,0.);
        for(int j=0;j<n;j++) stats[nw*3+j]+=d->actuator_force[j]*d->actuator_force[j]/count;
        for(int i=0;i<d->ncon;i++) {
            const mjContact& c=d->contact[i];
            int g=c.geom[0]==floor?c.geom[1]:c.geom[1]==floor?c.geom[0]:-1;
            if(g<0)continue;
            int body=m->geom_bodyid[g];
            for(int k=0;k<nw;k++) if(body==wheel[k]){
                mjtNum wrench[6];
                mj_contactForce(m,d,i,wrench);
                mj_jac(m,d,jac,nullptr,c.pos,body);
                const double* axis=d->xaxis+3*wheel[nw+k];
                double lateral=(mju_dot(jac,previous,m->nv)*axis[0]+
                                mju_dot(jac+m->nv,previous,m->nv)*axis[1])/
                               std::max(std::hypot(axis[0],axis[1]),mjMINVAL);
                forces[k]+=wrench[0];
                vel[k]+=wrench[0]*std::abs(lateral);
            }
        }
        for(int k=0;k<nw;k++){
            if(forces[k]>=threshold)stats[k]+=m->opt.timestep*vel[k]/forces[k];
            stats[nw+k]=std::max(stats[nw+k],forces[k]);
            stats[2*nw+k]+=vel[k]*m->opt.timestep;
        }
    }
}

"""Damp the last diagonal targets when a zero command follows a sidestep."""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import helper
from gait import read
from sim import digest
from v7.build import Block


def append(model,cfg,base,par):
    g=Block(model,'damping_')
    detect=par['detect']
    par=par['gains']
    r=cfg['runner']
    n=len(r['legs'])
    d=len(cfg['protocol']['axes'])
    m=len(r['limb'])
    size=n*(m+1)
    obs=r['input']
    dst=r['output']
    dim=model.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    before=model.graph.node[-1]
    if before.output[0]!=dst or not 0.<par['alpha']<=1.:
        raise ValueError('Invalid parent or smoothing coefficient')
    before.output[0]='motion91'
    design,p=base['design'],base['gait']
    a,b=(np.array(design[k]) for k in ('front','side'))
    nominal=np.array(r['nominal'])[:,:m]
    scale=np.array(r['action_scale'][:m])
    ids=dim-size+np.arange(n*m)
    old=g.channel(obs,ids)
    angles=g.add(g.mul(old,np.tile(scale,n)),nominal.ravel())
    def col(name):
        return g.channel(angles,np.arange(n)*m+r['limb'].index(name))
    def project(vec,axis):
        return g.op('MatMul',vec,(axis/n)[:,None])
    cmd=g.channel(obs,2*d+np.arange(d))
    still=g.op('Less',g.op('ReduceMax',g.op('Abs',cmd),keepdims=1),design['eps'])
    # Both diagonals share a knee trajectory. Reject asymmetric crouch and
    # unrelated gait targets, including the ordinary stationary pose.
    knee=col('knee')
    depth=project(knee,a)
    width=project(col('hipx'),b)
    mismatch=g.add(knee,g.channel(knee,np.arange(n)[::-1]))
    err=g.op('ReduceMax',g.op('Abs',mismatch),keepdims=1)
    lo,hi=p['knee']+detect['lower_margin'],detect['upper']
    if not p['knee']<lo<hi:
        raise ValueError('Rest must exit the smoothing range')
    active=still
    for op,x,bound in [('Greater',depth,lo),('Less',depth,hi),('Greater',width,detect['width']),
                       ('Less',err,detect['symmetry'])]:
        active=g.op('And',active,g.op(op,x,bound))
    hx=b*(p['lean']-p['rest_narrow'])+p['shift']
    goal={'hipx':hx,'knee':a*p['knee'],'hipy':-a*p['knee']/2}
    rest=np.column_stack([goal[name] for name in r['limb']])
    target=((rest-nominal)/scale).ravel()
    j=r['limb'].index('hipx')
    ids=np.arange(n)*m+j
    current=g.add(g.channel(obs,3*d+ids),nominal[:,j])
    v=g.mul(g.channel(obs,3*d+size+ids),1./r['speed_scale'])
    rate=g.mul(g.channel(obs,cfg['protocol']['axes'].index('Yaw')),1./r['omega_scale'])
    mean=np.ones(n)
    follow=g.op('Sub',current,col('hipx'))
    common=g.add(g.mul(par['lateral'],project(v,mean)),g.mul(par['follow'],project(follow,mean)),
                 g.mul(par['roll'],g.channel(obs,d+1)))
    turn=g.add(g.mul(par['twist'],project(v,a)),g.mul(par['yaw'],rate))
    change=g.add(common,g.mul(a,turn),g.mul(par['cadence'],v))
    cap=detect['cap']
    shift=g.op('Clip',change,-cap,cap)
    weights=np.zeros((n,n*m))
    weights[np.arange(n),ids]=1./scale[j]
    alpha=np.full(n*m,par['knee'])
    alpha[ids]=par['alpha']
    if np.any(alpha<=0) or np.any(alpha>1):
        raise ValueError('Invalid interpolation')
    corrected=g.add(target,g.op('MatMul',shift,weights))
    smooth=g.add(old,g.mul(alpha,g.op('Sub',corrected,old)))
    gain=par['gyro']*design['wheel_y']/(design['radius']*r['action_scale'][-1])
    limit=detect['wheel_cap']
    wheels=g.op('Clip',g.mul(rate,-gain*b),-limit,limit)
    stopped=g.op('Concat',smooth,wheels,axis=1)
    model.graph.node.append(helper.make_node('Where',[active,stopped,'motion91'],[dst]))
    onnx.checker.check_model(model,full_check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('parent','config','base','control','out'):
        cli.add_argument('--'+key,required=True,type=Path)
    a=cli.parse_args()
    study=read(a.control)
    if digest(a.parent)!=study['parent_sha']:
        raise ValueError('Incorrect parent')
    model=onnx.load(a.parent)
    append(model,read(a.config),read(a.base),study)
    with a.out.open('xb') as stream:
        stream.write(model.SerializeToString())

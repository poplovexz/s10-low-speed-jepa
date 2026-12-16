"""Use a distinct knee extension to retain a selected stance until rest."""
import numpy as np


def enabled(g,src,cfg,parts,gate,leg,arc,heading):
    r=cfg['runner']
    p=parts.spec['gait']
    design=parts.spec['design']
    d,n,m=len(cfg['protocol']['axes']),len(r['legs']),len(r['limb'])
    front=np.asarray(design['front'])
    def project(x):
        return g.op('MatMul',x,(front/n)[:,None])
    knee=leg('knee')
    posture=project(knee)
    j=r['limb'].index('knee')
    actual=g.add(g.channel(src,3*d+np.arange(n)*m+j),np.asarray(r['nominal'])[:,j])
    def within(x,limit):
        return g.op('Less',g.op('Abs',x),limit)
    def every(first,*tests):
        for t in tests:
            first=g.op('And',first,t)
        return first
    def below(x,bound):
        return g.op('Less',x,bound)
    cmd=[g.channel(src,2*d+i) for i in range(d)]
    xy=cfg['protocol']['axes'].index('Y')
    demand=cmd[xy]
    cross=g.add(*(g.op('Abs',x) for j,x in enumerate(cmd) if j!=xy))
    # A loaded or unsteady start keeps the taller-step gait. Rejecting low
    # effort while moving is sticky, so the two phase estimators never mix.
    start=every(within(g.add(posture,-p['knee']),gate['rest_tolerance']),
                below(demand,gate['enter']),
                below(g.op('Sub',project(actual),posture),gate['support_error']))
    keep=every(below(posture,gate['depth']),below(demand,gate['release']))
    if 'trim' in gate:
        limit=gate['trim']*design['tracking']['memory_scale']
        keep=every(keep,within(project(arc),limit))
    still_ok=g.op('Or',start,keep)
    return every(still_ok,g.op('Greater',demand,design['eps']),below(cross,gate['cross']),
                 below(heading,gate['heading']),
                 below(g.channel(src,2*d-1),-np.cos(np.radians(gate['tilt']))))

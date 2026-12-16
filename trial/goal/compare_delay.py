from accept.robust import *
from collections import defaultdict

def runs(cfg,policies,key):
    for path in policies:
        for p,c,r,tag,model in jobs(cfg,path,key):
            if r['axis']!=cfg['paired']['yaw_axis'] or r['profile']!='mixed' or tag!='candidate':
                continue
            for delay in cfg['extended']['delay']:
                yield p,c,r|dict(delay=delay),tag,model
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--plan',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--policies',nargs='+',type=Path,required=True)
    cli.add_argument('--seed',type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    a=cli.parse_args()
    options=read(a.plan)
    with ProcessPoolExecutor(a.workers) as pool:
        save(a.out,pool.map(run,runs(options,a.policies,digest(a.seed))))
    for m in a.policies:
        data=[r for r in load(a.out) if r['sha']==digest(m)]
        for lag in options['extended']['delay']:
            sub=[a for a in data if int(a['delay'])==lag]
            err=np.abs([float(x['err']) for x in sub])
            print(m.name,lag,len(sub),sum(int(x['passed']) for x in sub),err.max(),err.mean(),round(np.mean([float(x['torque_integral']) for x in sub]),2))

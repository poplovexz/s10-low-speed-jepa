"""Replay all angular-velocity tests with each lag, keeping other variables fixed."""
from accept.robust import *
def list_tasks(plan,model):
    for p,c,r,tag,path in jobs(plan,model,digest(model)):
        if r['axis']!=plan['paired']['yaw_axis'] or r['profile']!='mixed' or tag!='candidate':
            continue
        for lag in plan['extended']['delay']:
            yield p,c,r|dict(delay=lag,initial_delay=r['delay']),tag,path
if __name__=='__main__':
    q=argparse.ArgumentParser()
    for name in ('model','plan','out'):
        q.add_argument('--'+name,type=Path,required=True)
    q.add_argument('--workers',type=int,required=True)
    a=q.parse_args()
    plan=read(a.plan)
    with ProcessPoolExecutor(a.workers) as pool:
        save(a.out,pool.map(run,list_tasks(plan,a.model)))
    data=load(a.out)
    for lag in plan['extended']['delay']:
        sub=[r for r in data if int(r['delay'])==lag]
        rates=np.array([float(r['actual']) for r in sub])
        residuals=np.array([float(r['err']) for r in sub])
        print(lag,len(sub),rates.min(),rates.max(),np.abs(residuals).mean(),sum(int(r['passed']) for r in sub))

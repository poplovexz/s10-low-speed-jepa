from accept.robust import *
from accept.build import compile_model

def scan(task,folder,paths,complete):
    risk=read(Path(task['risk']))
    orig=folder/'policy.onnx'
    ident=digest(orig)
    rows=load(Path(task['record']))
    if any(x['sha']!=ident for x in rows):
        raise ValueError('Unrelated reference')
    for lag in risk['extended']['delay']:
        sub=sorted([r for r in rows if int(r['delay'])==lag],key=lambda r:float(r['actual']))
        edges=task['grid']['edges']
        keep={int(r['id']) for r in (sub if complete else sub[:edges]+sub[-edges:])}
        for p,c,r,tag,path in jobs(risk,orig,ident):
            if r['axis']!=risk['paired']['yaw_axis'] or tag!='candidate' or r['id'] not in keep:
                continue
            for rate,variant in paths:
                yield p,c,r|dict(delay=lag,rate=rate),tag,variant

def main(opts):
    plan=read(opts.plan)
    source=Path(plan['folder'])
    cfg=read(source/'spec.toml')
    features=plan['grid']
    if not opts.full:opts.out.mkdir()
    paths=[]
    for weight in features['ratios']:
        if opts.keep and weight not in opts.keep:continue
        dest=opts.out/(str(weight)+'.onnx')
        tune=opts.out/(str(weight)+'.json')
        if not opts.full:
            params=json.loads(Path(plan['base']).read_text())
            params[features['key']]*=weight
            tune.write_text(json.dumps(params,indent=2))
            compile_model(cfg,{'Yaw':tune,'Y':source/'side.json'},dest)
        paths.append((weight,dest))
    tests=scan(plan,source,paths,opts.full)
    target=opts.out/('all.csv' if opts.full else 'edge.csv')
    with ProcessPoolExecutor(opts.workers) as pool:
        save(target,pool.map(run,tests))
    history=load(target)
    for weight,_ in paths:
        selected=[q for q in history if float(q['rate'])==weight]
        err=np.abs([float(q['err']) for q in selected])
        print(weight,len(selected),sum(int(q['passed']) for q in selected),err.max(),err.mean(),
              np.mean([float(q['torque_integral']) for q in selected]))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--plan',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    cli.add_argument('--keep',type=float,nargs='+')
    cli.add_argument('--full',action='store_true')
    main(cli.parse_args())

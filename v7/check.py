"""Additional checks for the post-build sample and unmodified peer programs."""
from v7.match import load,group,metrics


def require(ok,context):
    if not ok:
        raise ValueError(context)


def verify(folder,rules,sha,external):
    roles=rules['files']
    cur=roles['candidate']
    ref=roles['peer']
    variants={cur,ref,roles['history']}
    rows=load(folder/'locked.csv')
    seeds=group(rows,*rules['groups']['bench'])
    first=int(sha,16)
    n=rules['counts']['fresh']
    require(len(seeds)==n and {int(r['seed']) for r in rows}==set(range(first,first+n)),'post-build stream')
    for key,items in seeds.items():
        require(len(items)==len(variants) and {r['policy'] for r in items}==variants,key)
    results={r['policy']:r for r in metrics(rows)}
    require(results[cur]['failed']==results[cur]['nonpositive']==0,'fresh direction')
    for peer in variants-{cur}:
        for key in rules['review']['primary']:
            require(results[cur][key]<results[peer][key],(peer,key))
    def measured(label,n,models):
        data=load(folder/(label+'.csv'))
        by_model={k[0]:vals for k,vals in group(data,'policy').items()}
        require(set(by_model)==models and all(len(v)==n for v in by_model.values()),label)
        for r in by_model[cur]:
            require(r['sha']==sha,label+' hash')
        return by_model
    for test,count in [('peer81','count'),('joystick','profiles')]:
        models={cur,ref}
        if test=='peer81':
            models.add(roles['baseline'])
        data=measured(test,external[count],models)
        for values in data.values():
            require([r['name'] for r in values]==[r['name'] for r in data[cur]],test+' order')
        for r in data[cur]:
            require(r['fallen']==r['nan_detected']=='False',test+' stability')
    gates=[r for r in load(folder/'gates.csv') if r['policy']==cur and int(r['required'])]
    require(len(gates)==external['gates'] and all(r['sha']==sha and int(r['passed']) for r in gates),'gates')
    tests=measured('dynamic-summary',1,{cur,ref})
    for flag in ('startup_all6_smooth_pass','yaw_startup_kick_pass','overall_dynamic_pass'):
        require(tests[cur][0][flag]=='True',flag)
    for metric in ('settle_time_s','braking_dist_m','post_hold_drift_m'):
        require(float(tests[cur][0][metric])<float(tests[ref][0][metric]),metric)
    require(all(r['sha']==sha for r in rows if r['policy']==cur),'post-build hash')
    print('Post-build and external checks passed')

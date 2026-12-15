"""Retain low-impact braking alternatives from the MuJoCo search."""
import argparse
import csv
import json
import math
from pathlib import Path
from gait import read

def rank(a):
    study=read(a.rank)['rank']
    fit=read(a.study)
    groups={}
    with a.data.open() as f:
        for r in csv.DictReader(f):
            groups.setdefault((r['gen'],r['index']),[]).append(r)
    def peak(rows,k):
        return max(abs(float(x[k])) for x in rows)
    def cost(rows):
        return (math.degrees(peak(rows,'peak'))/study['peak_deg']+
                peak(rows,'impact')/study['impact']+peak(rows,'slide')*1000/study['slide_mm'])
    ok=[rows for rows in groups.values() if len(rows)==len(fit['study']['mu'])
        and peak(rows,'impact')<=study['max_force']]
    selected=[min(ok,key=cost),min(ok,key=lambda x:float(x[0]['score']))]
    for j,rows in enumerate(selected):
        print(j,rows[0]['score'],cost(rows))
        for file in a.params:
            params=json.loads(file.read_text())
            params.update({k:float(rows[0][k]) for k in fit['bounds']})
            dest=a.out/f'{file.stem}-{j}.json'
            dest.write_text(json.dumps(params,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','rank','study','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--params',nargs='+',required=True,type=Path)
    rank(p.parse_args())

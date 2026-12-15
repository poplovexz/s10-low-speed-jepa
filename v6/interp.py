"""Search a line between two gait parameter vectors as a roll/slip tradeoff."""
from pathlib import Path
import argparse
import json
from gait import read


def combine(x,y,w):
    if isinstance(x,dict):
        return {k:combine(x[k],y[k],w) for k in x}
    if isinstance(x,list):
        return [combine(a,b,w) for a,b in zip(x,y,strict=True)]
    return x if x==y else x*(1-w)+y*w


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for item in ('left','right','study','out'):
        cli.add_argument('--'+item,type=Path,required=True)
    a=cli.parse_args()
    s=read(a.study)['mix']
    x=json.loads(a.left.read_text())
    y=json.loads(a.right.read_text())
    y['cal_bias']=s['end_bias']
    for idx,w in enumerate(s['weights']):
        (a.out/f'blend-{idx}.json').write_text(json.dumps(combine(x,y,w),indent=2))

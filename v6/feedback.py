"""Calibrate several closed-loop limits on the same input feature bank."""
import argparse
import json
from pathlib import Path
import numpy as np
from fit_speed import parameters
from gait import read


def select(a):
    s=read(a.study)['fit']
    bank=read(a.bank)['bank']
    data=np.load(a.data)
    x=data['x'].astype(float)
    x=np.concatenate([x,x*x,np.abs(x)],axis=-1)
    for i,(alpha,limit,gain,bound,balance,gyro,trim) in enumerate(bank['models']):
        p=json.loads(a.params.read_text())
        w,b=parameters(x,data['y'],s|dict(instant=alpha))
        p['t_weights']['positive']=dict(weight=w.tolist(),bias=b)
        p.update(t_max_error=limit,t_gain=gain,t_max_shift=bound,t_relative=bank['relative'],
                 t_max_memory=bound+bank['memory_margin'],yaw_balance=balance,
                 gyro=gyro,lateral_trim=trim)
        with (a.dest/f'feedback-{i}.json').open('x') as f:
            json.dump(p,f,indent=2)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('study','data','bank','dest','params'):
        cli.add_argument('--'+k,required=True,type=Path)
    select(cli.parse_args())

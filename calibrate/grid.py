"""Build a recorded grid, inheriting default values from the original experiment."""
import argparse
from pathlib import Path
from gait import read
from v7.match import save
from calibrate.lateral import models

def grid(path,out):
    grid_spec=read(path)
    base=read(Path(grid_spec['study']))
    base['options'].update(grid_spec['options'])
    base['variants']=grid_spec['variants']
    out.mkdir()
    save(out/'variants.csv',models(base,out))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--plan',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    grid(args.plan,args.out)

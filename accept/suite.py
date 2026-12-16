"""Check script revisions and include the paired factory baseline."""
import argparse
from pathlib import Path
import subprocess
import sys

from gait import read
from sim import digest


def evaluate(args):
    schema=read(args.schema)['external']
    for key,name in (('suite','suite'),('dynamic','joystick')):
        script=args.folder/schema[key]
        if digest(script)!=schema[key+'_sha']:
            raise ValueError(f'Unexpected evaluation script {script.name}')
        prefix=args.out/name
        if prefix.with_suffix('.json').exists() or prefix.with_suffix('.md').exists():
            raise FileExistsError(prefix)
        command=[sys.executable,'-B',str(script),'--sdk-deploy-dir',str(args.sdk),
                 '--policy',str(args.model),'--workers',str(args.workers),
                 '--out-json',str(prefix.with_suffix('.json')),
                 '--out-md',str(prefix.with_suffix('.md'))]
        if key=="suite":
            command.extend(["--baseline",str(args.baseline)])
        if key=='dynamic':
            command.extend(['--label',args.model.parent.name])
        subprocess.run(command,check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('folder','sdk','schema','model','out','baseline'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    evaluate(cli.parse_args())

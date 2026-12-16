"""Sensitivity of independent starts to the phase offset, before blind testing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from gait import read
from v7.match import save
from accept.transfer import run
from calibrate.build import compile_model


def tests(options,folder):
    spec=read(Path(options['study']))
    sweep=read(Path(options['motion']))
    for j,ref in enumerate(options['reference']):
        spec['phase']['reference']=ref
        path=folder/(str(j)+'.onnx')
        with path.open('xb') as f:
            f.write(compile_model(spec).SerializeToString())
        for surface in options['surfaces']:
            for style in sweep['scenarios']['profiles']:
                yield ref,(sweep,path,spec['calibration']['axis'],style,surface)


def evaluate(job):
    ref,task=job
    return dict(reference=ref,**run(task))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--plan',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--workers',required=True,type=int)
    args=cli.parse_args()
    args.out.mkdir()
    with ProcessPoolExecutor(args.workers) as pool:
        save(args.out/'results.csv',pool.map(evaluate,tests(read(args.plan),args.out)))

"""Run third-party benchmarks from local pinned checkouts. Use an isolated environment."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from gait import read
from sim import digest
from v7.score import export


def verify(path,sha):
    if digest(path)!=sha:
        raise ValueError(f'Checksum mismatch on {path.name}')


def main(a):
    spec=read(a.spec)
    ext=read(a.peer)['external']
    source=read(a.config)['source']
    names=read(a.rules)['files']
    folder=a.project/ext['folder']
    source375=folder/ext['policy']
    package=a.sdk/source['package']
    factory=package/source['policy']
    verify(factory,source['sha256'])
    verify(source375,spec['peer']['sha'])
    for k in ('suite','dynamic'):
        verify(folder/ext[k],ext[k+'_sha'])
    def git(*args):
        return subprocess.check_output(['git','-C',str(a.cross),*args],text=True).strip()
    if git('rev-parse','HEAD')!=spec['cross']['ref'] or git('status','--porcelain'):
        raise ValueError('Expected clean 394 reference checkout')
    a.input=a.out/'peer'
    a.input.mkdir(exist_ok=False,parents=True)
    env=os.environ.copy()
    env.pop('PYTHONPATH',None)
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        env[k]=str(ext['threads'])
    def run375(kind,model,name,*args):
        params=[sys.executable,'-B',str(folder/ext[kind]),'--policy',str(model),
                '--sdk-deploy-dir',str(a.sdk),'--workers',str(a.workers),
                '--out-json',str(a.input/(name+'.json')),'--out-md',str(a.input/(name+'.md'))]
        subprocess.run([*params,*args],cwd=folder,env=env,check=True)
    run375('suite',factory,names['baseline'])
    for key,model in [('peer',source375),('candidate',a.policy)]:
        name=names[key]
        run375('suite',model,name,'--baseline',str(a.input/(names['baseline']+'.json')))
        run375('dynamic',model,name+'-joy','--label',name)
    export(a)
    with (a.out/'cross394.csv').open('x') as output:
        subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('cross.py').resolve()),
            '--settings',str(a.spec),'--sdk',str(package),'--policy',str(a.policy),
            '--workers',str(a.workers),'--threads',str(ext['threads']),'--modes',
            'factory','candidate','native','handoff'],cwd=a.cross,env=env,check=True,stdout=output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for opt in ('config','peer','rules','spec','out','policy','sdk','project','cross'):
        p.add_argument('--'+opt,required=True,type=Path)
    p.add_argument('--workers',type=int,required=True)
    args=p.parse_args()
    for key,value in vars(args).items():
        if isinstance(value,Path):
            setattr(args,key,value.resolve())
    main(args)

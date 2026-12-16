"""Local checks for exact graph rebuilds, paired data and empty physical records."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from sim import digest
from gait import read
from v7.match import load,save
from accept.paired import blank,audit
from accept.audit import paired


def check(folder,cfg):
    with TemporaryDirectory() as temp:
        root=Path(temp)
        subprocess.run(['bash','accept/build.sh',str(folder),str(root/'rebuilt.onnx')],check=True)
        evidence=folder/'results'/'screen.json'
        if not evidence.exists():
            return
        row=json.loads(evidence.read_text())
        if row['sha']!=digest(root/'rebuilt.onnx'):
            raise ValueError('Rebuild differs from report')
        blank(folder,cfg,root)
        target=root/'temperature.csv'
        audit(folder,cfg,target,root)
        assert not (root/'paired.csv').exists()
        empty=load(target)
        assert len(load(root/'missing.csv'))==len(empty)
        invalid=root/'invalid.csv'
        save(invalid,[dict(empty[0],status='complete')])
        try:
            audit(folder,cfg,invalid,root)
        except ValueError:
            pass
        else:
            raise AssertionError('Accepted a measurement without a trace')
        try:
            paired(empty,empty[:-1],['axis','joint','policy'])
        except ValueError:
            pass
        else:
            raise AssertionError('Accepted unpaired data')
    print('Verified',folder)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--config',type=Path,required=True)
    cli.add_argument('folders',nargs='+',type=Path)
    a=cli.parse_args()
    for item in a.folders:
        check(item,read(a.config))

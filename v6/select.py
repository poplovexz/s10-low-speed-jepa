"""Apply predefined feedback alternatives or transplant a braking blend."""
import argparse
from pathlib import Path
import json
from gait import read

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('study','params','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--brake',type=Path)
    a=p.parse_args()
    s=read(a.study)
    config=json.loads(a.params.read_text())
    if a.brake:
        values=json.loads(a.brake.read_text())
        transplant={k:values[k] for k in s['bounds']}
        a.out.write_text(json.dumps(config|transplant,indent=2))
    else:
        for name,variant in s['variants'].items():
            (a.out/f'{name}.json').write_text(json.dumps(config|variant,indent=2))

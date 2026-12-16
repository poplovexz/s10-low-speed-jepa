"""Use the existing crouched gait sooner when inclination grows."""
import json
from pathlib import Path
import onnx
from gait import read
from sim import digest
from v6.export import params
from v7.gait import build
from v91.build import append


def load(parts,config):
    cfg=parts.cfg
    parent=Path(config['base'])
    control=read(Path(config['control']))
    if digest(parent)!=control['parent_sha']:
        raise ValueError('Incorrect previous policy')
    if config.get('support'):
        from tempfile import TemporaryDirectory
        from v9.build import build as synthesize
        old=read(parent.with_name('control.toml'))
        old['load']['support'].update(control['support'])
        with TemporaryDirectory() as tmp:
            revised=Path(tmp)/parent.name
            synthesize(Path(config['experiment']),Path(config['assets']),Path(config['source']),old,'AB',revised)
            if digest(revised)!=control['support_sha']:
                raise ValueError('Invalid variant')
            model=onnx.load(revised)
    else:
        model=onnx.load(parent)
    design,gait=params(parts.spec,json.loads(Path(config['gait']).read_text()))
    for name in ('tracking','turn_tracking'):
        design.pop(name)
    design['tilt_guard_deg']=config['inclination']
    branch=build(parts.base,cfg,design,gait,standalone=True)
    append(model,branch,cfg,design,control['gate'])
    return model

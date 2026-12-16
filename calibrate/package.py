"""Attach an offline, source-rebuildable experiment to an immutable upstream archive."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from sim import digest
from gait import read


def payload(spec):
    files=set(Path(x) for x in spec['archive_files'])
    root=Path(spec['source'])
    for pattern in spec['patterns']:
        files.update(Path().glob(pattern))
    files.update(f for f in root.rglob('*') if f.is_file())
    for x in sorted(files):
        if '__pycache__' in x.parts or x.name in spec['ignore']:
            continue
        if x.is_absolute() or '..' in x.parts or not x.is_file() or x.is_symlink():
            raise ValueError(f'Unsafe path {x}')
        if not x.resolve().is_relative_to(Path.cwd()):
            raise ValueError(f'Outside project {x}')
        if x.suffix not in ('.py','.sh','.toml','.md','.npz','.onnx','.mp4','.png','.json','.csv'):
            raise ValueError(f'Unexpected file {x}')
        if x.suffix in ('.py','.sh') and len(x.read_bytes().splitlines())>spec['code_limit']:
            raise ValueError(f'Oversized source {x}')
        yield x


def pack(source,dest,plan):
    original=source.with_name(source.name+'.sha256').read_text().split()[0]
    if digest(source)!=original:
        raise ValueError('Upstream package changed')
    paths=list(payload(plan))
    entry=Path(plan['entry'])
    if not entry.exists():
        entry=Path(entry.name)
    sums=f'{digest(entry)}  {entry.name}\n' + ''.join(f'{digest(x)}  {x.as_posix()}\n' for x in paths)
    with ZipFile(source) as base,ZipFile(dest,mode='x',compression=ZIP_DEFLATED,
                                           compresslevel=plan['compression']) as out:
        new={str(x) for x in paths}|{plan['sums'],entry.name}
        if set(base.namelist()) & new:
            raise ValueError('Refusing to replace upstream files')
        out.write(entry,entry.name)
        for item in paths:
            out.write(item)
        out.writestr(plan['sums'],sums.encode())
        for file in base.namelist():
            out.writestr(file,base.read(file))
    with ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt archive')
    checksum=dest.with_name(dest.name+'.sha256')
    with checksum.open('x') as f:
        f.write(f'{digest(dest)}  {dest.name}\n')
    print(dest,checksum.read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('base','out','plan'):
        cli.add_argument('--'+k,type=Path,required=True)
    args=cli.parse_args()
    pack(args.base,args.out,read(args.plan))

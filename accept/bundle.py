"""Make a reviewable offline archive from a clean tracked base and named additions."""
import argparse
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import subprocess
from sim import digest


def listed(path):
    for row in path.read_text().splitlines():
        expected,relative=row.split(maxsplit=1)
        item=Path(relative)
        if item.is_absolute() or '..' in item.parts or digest(item)!=expected:
            raise ValueError('Baseline file failed integrity check')
        yield item


def sources(a):
    paths=set()
    for file in a.manifests:
        paths.add(file)
        paths.update(listed(file))
    for folder in a.folders:
        for item in folder.rglob('*'):
            if not item.is_file() or '__pycache__' in item.parts:
                continue
            paths.add(item)
    for item in a.include:
        paths.add(item)
    for entry in a.root.iterdir():
        if entry.is_file() and entry.suffix in {'.py','.toml','.sh','.md'}:
            paths.add(entry)
    if a.full:
        subprocess.run(['git','diff','--exit-code','--quiet','HEAD'],check=True)
        files=subprocess.check_output(['git','ls-files','-z']).decode().split('\0')
        paths.update(Path(x) for x in files if x)
    root=Path.cwd()
    for p in paths:
        if p.is_absolute() or '..' in p.parts or not p.resolve().is_relative_to(root):
            raise ValueError(f'Unexpected path {p}')
        if p.is_symlink() or not p.is_file() or p.suffix in {'.pyc','.so'}:
            raise ValueError(f'Unexpected source {p}')
        if p.suffix in {'.py','.cpp','.sh'} and len(p.read_bytes().splitlines())>a.limit:
            raise ValueError(f'Long source file {p}')
    return sorted(paths)


def pack(a):
    files=sources(a)
    catalog=''.join(f'{digest(x)}  {x.as_posix()}\n' for x in files)
    with ZipFile(a.out,'x',compression=ZIP_DEFLATED,compresslevel=a.compression) as archive:
        for item in files:
            archive.write(item)
        archive.writestr((a.root/'SHA256SUMS').as_posix(),catalog.encode())
    with ZipFile(a.out) as archive:
        invalid=archive.testzip()
        if invalid:
            raise ValueError(f'Invalid compressed file {invalid}')
    signature=a.out.with_name(a.out.name+'.sha256')
    with signature.open('x') as f:
        f.write(f'{digest(a.out)}  {a.out.name}\n')
    print(len(files),a.out,digest(a.out))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ['root','out']:
        cli.add_argument('--'+k,required=True,type=Path)
    for k in ['manifests','folders','include']:
        cli.add_argument('--'+k,nargs='+',type=Path,required=True)
    for k in ['limit','compression']:
        cli.add_argument('--'+k,required=True,type=int)
    cli.add_argument('--full',action='store_true')
    pack(cli.parse_args())

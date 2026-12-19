"""Install checksum-pinned FoldResponse artifacts, one resumable file at a time."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = 'syt2004/FoldResponse'
REVISION = '4696817489ed8f0dab0bd9fe76566daa4802539a'


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def target(key):
    name = PurePosixPath(key)
    if name.is_absolute() or '..' in name.parts or name.parts[0] not in ('outputs', 'bundles', 'third_party'):
        raise ValueError(f'Invalid artifact path {key!r}')
    p = ROOT / name
    if not p.resolve().is_relative_to(ROOT) or p.is_symlink():
        raise ValueError(f'Path leaves the release directory: {p}')
    return p


def install(file, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.samefile(file) or digest(dest) == digest(file):
            return
        raise FileExistsError(f'Preserving conflicting file {dest}. Use a fresh checkout.')
    try:
        os.link(file, dest)
    except OSError:
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            with file.open('rb') as src:
                shutil.copyfileobj(src, f, 2**20)
        try:
            os.link(f.name, dest)
        finally:
            Path(f.name).unlink()


def unpack(path):
    with tempfile.TemporaryDirectory(dir=ROOT) as directory, tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            if not member.isfile():
                raise ValueError(f'Invalid bundle member {member.name!r}')
            dest = target(member.name)
            tmp = Path(directory) / 'part'
            with archive.extractfile(member) as src, tmp.open('wb') as f:
                shutil.copyfileobj(src, f)
            install(tmp, dest)
            tmp.unlink()


def fetch(key, info, source):
    dest = target(key)
    if dest.exists():
        if dest.stat().st_size != info['size'] or digest(dest) != info['sha256']:
            raise FileExistsError(f'Preserving conflicting file {dest}. Use a fresh checkout.')
    else:
        if source:
            f = source / key
        else:
            from huggingface_hub import hf_hub_download
            for attempt in range(5):
                try:
                    f = Path(hf_hub_download(REPO, key, repo_type='dataset',
                             revision=REVISION, local_dir=ROOT / '.cache' / 'download'))
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2 ** (attempt + 1))
        if f.stat().st_size != info['size'] or digest(f) != info['sha256']:
            raise RuntimeError(f'Checksum mismatch on {key}')
        install(f, dest)
        if not source:
            f.unlink()
    if key.startswith('bundles/'):
        unpack(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('demo','train','comparison','all'), default='demo')
    parser.add_argument('--source', type=Path, help='Optional previously downloaded dataset directory')
    args = parser.parse_args()
    files = json.loads((ROOT / 'deploy/files.json').read_text())
    selected = [(k,v) for k,v in files.items() if args.profile == 'all' or args.profile in v['profiles']]
    if not selected:
        raise ValueError('Empty download profile')
    for i,(k,v) in enumerate(selected,1):
        print(f'[{i}/{len(selected)}] {k}', flush=True)
        fetch(k,v,args.source)
    if args.profile == 'all':
        policy = ROOT / 'outputs/fold_response_100k/policy'
        best = json.loads((policy / 'best.json').read_text())['winners']
        for name, winner in best.items():
            install(policy / winner['file'], policy / name)
        install(policy / 'step_0100000.pt', policy / 'latest.pt')
    if args.profile in ('train','all'):
        import h5py
        with h5py.File(ROOT/'outputs/datasets/pureland27_qualified69_v2/demonstrations.hdf5') as f:
            sizes = [len(f['data'][key]['goal_index']) for key in f['data']]
            if len(sizes)!=69 or sum(sizes)!=3387768 or len(f['mask/train'])!=66 or len(f['mask/valid'])!=3:
                raise ValueError('Invalid demonstration counts')
            print(f'Validated {len(sizes)} demonstrations and {sum(sizes):,} transitions')
    print('Verified all requested artifacts.')


if __name__ == '__main__':
    main()

"""Pack the download: python download/build.py <folder>. Makes MusicSheet.zip there.

It holds our own code and models only. The models of others are fetched on the visitor's computer by start.py.
The models learned from published violin sheets are not in this repository, so they must be in checkpoints/ first.
"""
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ['syllable_listener_20261225_v1', 'rhythm_network_r01_20261031_run3', 'rhythm_sense_20261227_v1', 'sheet_sense_20261227_v1']
STUDIO = 'scripts/melody_studio'


def contents():
    """(file, name in the zip) of everything that is packed."""
    wanted = [*(ROOT/'musicsheet').glob('*.py'), *(ROOT/STUDIO).glob('*.py'), *(ROOT/STUDIO/'share').iterdir(),
              *(ROOT/STUDIO/'workers').glob('*.py'), *(ROOT/'download'/name for name in ('requirements.txt', 'fetch_models.py', 'start.py'))]
    for name in CHECKPOINTS:
        if not (ROOT/'checkpoints'/name/'weights.npz').is_file():
            raise SystemExit(f'Missing model: checkpoints/{name}/weights.npz')
        wanted += [p for p in (ROOT/'checkpoints'/name).iterdir() if p.is_file()]
    wanted.remove(ROOT/STUDIO/'public_site.py')
    named = [(p, p.relative_to(ROOT).as_posix()) for p in wanted]
    return named+[(ROOT/'download'/name, name) for name in ('Start MusicSheet.cmd', 'Start MusicSheet.command', 'README.txt')]


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/'MusicSheet.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for path, name in contents():
            entry = zipfile.ZipInfo.from_file(path, 'MusicSheet/'+name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            if name.endswith('.command'):
                entry.external_attr = 0o100755 << 16
            z.writestr(entry, path.read_bytes())
    return target


if __name__ == '__main__':
    made = build(Path(sys.argv[1]))
    print(made, f'{made.stat().st_size/2**20:.1f} MB')

"""Starts MusicSheet on this computer: fetches the models the first time, then opens the upload page.

"Start MusicSheet.cmd" (Windows) and "Start MusicSheet.command" (Mac, Linux) run this after setting up Python.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'download'))


def graphics_card():
    """Whether the installed torch can use an NVIDIA card here."""
    import torch
    return torch.cuda.is_available()


def settings(cuda):
    """The environment for the page and all its steps, which share this one Python."""
    env = dict(os.environ, MUSICSHEET_BACKEND_ROOT=str(ROOT), PYTHONUTF8='1',
               **{f'MUSICSHEET_{kind}_PYTHON': sys.executable for kind in ('ACOUSTIC', 'RESEARCH', 'LYRICS')})
    if not cuda:
        env['MUSICSHEET_DEVICE'] = 'cpu'
    elif sys.platform == 'linux':           # Whisper looks here for the CUDA libraries that came with torch
        import nvidia
        found = [str(p) for base in nvidia.__path__ for p in Path(base).glob('*/lib')]
        env['LD_LIBRARY_PATH'] = os.pathsep.join([*found, os.environ.get('LD_LIBRARY_PATH', '')])
    return env


def add_ffmpeg():
    """Use the FFmpeg that came with the packages. Linux has its own."""
    if sys.platform == 'linux':
        raise SystemExit('Install FFmpeg first, for example with: sudo apt install ffmpeg')
    package = Path(importlib.util.find_spec('ffmpeg').origin).parent/'binaries'
    found = [p for p in package.rglob('ff*') if p.stem in ('ffmpeg', 'ffprobe') and p.suffix in ('', '.exe')]
    if len(found) != 2:
        raise SystemExit('FFmpeg is missing. Delete the "program" folder and start again.')
    for path in found:
        path.chmod(0o755)
    os.environ['PATH'] = str(found[0].parent)+os.pathsep+os.environ.get('PATH', '')


def main():
    import fetch_models
    if not (ROOT/'downloaded/ready').exists():
        free = shutil.disk_usage(ROOT).free/2**30
        print('First start: downloading the models, about 6 GB. This happens once.', flush=True)
        if free < 9:
            raise SystemExit(f'There are only {free:.0f} GB free on this disk. Make room for about 9 GB and start again.')
        fetch_models.main(ROOT)
        (ROOT/'downloaded/ready').touch()
    if not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
        add_ffmpeg()
    cuda = graphics_card()
    print('Using your NVIDIA graphics card. A song takes a few minutes.' if cuda else
          'No usable NVIDIA graphics card, so the processor does the work. A song can take 20 to 40 minutes.', flush=True)
    print('Keep this window open while you use MusicSheet. Close it to stop.', flush=True)
    return subprocess.run([sys.executable, str(ROOT/'scripts/melody_studio/share.py'), '--only-here', '--open'],
                          env=settings(cuda)).returncode


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass

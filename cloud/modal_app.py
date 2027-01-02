"""The public website on Modal: a small web server that is always reachable, and a graphics card paid by the second.

modal deploy cloud/modal_app.py          put it online (this is the public launch)
modal serve cloud/modal_app.py           the same under a temporary address, until Ctrl+C

By default the sheets are made without the models that were learned from published sheet music, because those are
private. MUSICSHEET_PRIVATE_MODELS=1 puts them on the server. See docs/website.md.
"""
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
ASSETS = '/opt/musicsheet'
# The card and the limits decide what this can cost. At most PER_DAY songs of at most MAX_SECONDS of card time each.
GPU = os.environ.get('MUSICSHEET_GPU', 'L4')
PER_DAY, PER_VISITOR, AT_ONCE, MAX_SECONDS = 40, 3, 2, 900
CHECKPOINTS = ['syllable_listener_20261225_v1', 'rhythm_network_r01_20261031_run3']
PRIVATE = ['rhythm_sense_20261227_v1', 'sheet_sense_20261227_v1']

if modal.is_local() and os.environ.get('MUSICSHEET_PRIVATE_MODELS') == '1':
    absent = [name for name in PRIVATE if not (HERE/'checkpoints'/name/'weights.npz').is_file()]
    if absent:
        raise SystemExit('Missing private models: '+', '.join(absent))
    CHECKPOINTS = CHECKPOINTS+PRIVATE


def with_code(image):
    image = image.add_local_dir(HERE/'musicsheet', '/app/musicsheet', ignore=['**/__pycache__'])
    image = image.add_local_dir(HERE/'scripts/melody_studio', '/app/scripts/melody_studio', ignore=['**/__pycache__'])
    for name in CHECKPOINTS:
        image = image.add_local_dir(HERE/'checkpoints'/name, f'/app/checkpoints/{name}')
    return image


PATHS = {'PYTHONPATH': '/app:/app/scripts/melody_studio'}
web = with_code(modal.Image.debian_slim('3.11').apt_install('ffmpeg')
                .pip_install('starlette==1.11.2', 'numpy==1.26.4', 'scipy>=1.13,<2').env(PATHS))
PACKAGES = '/usr/local/lib/python3.11/site-packages/nvidia'
card = with_code(modal.Image.debian_slim('3.11').apt_install('ffmpeg', 'git', 'fonts-nanum')
                 .pip_install_from_requirements(str(HERE/'download/requirements.txt'))
                 .add_local_file(HERE/'download/fetch_models.py', '/opt/fetch_models.py', copy=True)
                 .run_commands(f'python /opt/fetch_models.py {ASSETS}')
                 .env({**PATHS, 'MUSICSHEET_BACKEND_ROOT': ASSETS,
                       **{f'MUSICSHEET_{kind}_PYTHON': '/usr/local/bin/python' for kind in ('ACOUSTIC', 'RESEARCH', 'LYRICS')},
                       # Whisper looks for the CUDA libraries that came with torch.
                       'LD_LIBRARY_PATH': f'{PACKAGES}/cudnn/lib:{PACKAGES}/cublas/lib'}))

app = modal.App('musicsheet')
store = modal.Dict.from_name('musicsheet-songs', create_if_missing=True)


@app.function(image=card, gpu=GPU, cpu=4, memory=16384, timeout=MAX_SECONDS, max_containers=AT_ONCE, scaledown_window=30)
def transcribe(song):
    from public_site import write_sheet
    write_sheet(store, song)


@app.function(image=web, cpu=.25, memory=1024, max_containers=1, scaledown_window=120, timeout=600)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def site():
    from public_site import Songs, site
    return site(Songs(store, transcribe.spawn, PER_DAY, PER_VISITOR))


@app.function(image=web, schedule=modal.Period(hours=1))
def tidy():
    from public_site import forget
    forget(store)

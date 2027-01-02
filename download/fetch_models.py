"""Download the third-party code and models that a transcription needs, and check every file.

python download/fetch_models.py <folder>

The folder then serves as MUSICSHEET_BACKEND_ROOT. What is already there is kept, so an interrupted download goes on
where it stopped. Each model comes from its own authors or their usual mirror, under its own license: see docs/website.md.
"""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import urlopen
import zipfile

RVC = 'vendor/rvc-2.3.260718/RVC20260718Nvidia50x0'
ROSVOT = 'vendor/ROSVOT_20261117'
GAME = 'models/transcription/GAME_20261117_medium'
WORDS = 'models/transcription/lyrics_asr_cache'
SOUNDS = 'models/transcription/phonetic_xlsr_20261111'
CODE = {      # folder: repository, commit, the parts that are used
    RVC: ('RVC-Project/Retrieval-based-Voice-Conversion-WebUI', '8f2fdbf483955f924b4c87ab34919170d0b704ed',
          ('LICENSE', 'configs/', 'i18n/', 'infer/', 'tools/')),
    ROSVOT: ('RickyL-2000/ROSVOT', '3c8332bf43adae35f6e4d64971862f2f6139b310', ('LICENSE', 'modules/', 'utils/')),
}
FILES = {
    f'{RVC}/assets/uvr5_weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt':
        ('https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt',
         '5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa'),
    f'{RVC}/assets/rmvpe/rmvpe.pt':
        ('https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt',
         '6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193'),
}
GAME_ZIP = ('https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip',
            '5b7a21e64c6310efac399f5d12838fffa70565be162436b5a4a65f290721e7d8')
ROSVOT_ZIP = ('1JNtNT37KiLq9uFQqHk7JFs-3trxd3bRh', 'b6055e81315b93415c9bd7fc48e10a28a3da1bea960cab7385483bd7443ba852')


def check(path, expected):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        Path(path).unlink()
        raise ValueError(f'{Path(path).name} is damaged or is not the file this was tested with')


def patiently(download, *args, **options):
    """Download hosts turn busy addresses away for a while, and connections break."""
    for wait in (5, 30, 120, None):
        try:
            return download(*args, **options)
        except Exception as error:
            if wait is None:
                raise
            print(f'  {type(error).__name__}: {str(error)[:150]}. Trying again in {wait} seconds.', flush=True)
            time.sleep(wait)


def fetch(url, dest, expected=None):
    """One file, under its own name only once it is complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name+'.part')
    with urlopen(url, timeout=60) as source, part.open('wb') as out:
        size, done, told = int(source.headers.get('Content-Length') or 0), 0, 0
        for block in iter(lambda: source.read(1 << 20), b''):
            out.write(block)
            done += len(block)
            if size and done*10//size > told:
                told = done*10//size
                print(f'  {told*10}%', end='\r', flush=True)
    if expected:
        check(part, expected)
    part.replace(dest)


def unzip(archive, folder, parts=('',), skip=0):
    """Unpack the members that start with one of the parts, without their first `skip` folders."""
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            name = '/'.join(member.filename.split('/')[skip:])
            target = (folder/name).resolve()
            if not name or member.is_dir() or not name.startswith(parts) or not target.is_relative_to(folder.resolve()):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as source, target.open('wb') as out:
                shutil.copyfileobj(source, out)


def steps(root):
    """(name, size, function) of each thing to download. Each function is safe to repeat."""
    temp = Path(tempfile.mkdtemp(prefix='musicsheet'))
    def code():
        for folder, (repository, commit, parts) in CODE.items():
            fetch(f'https://github.com/{repository}/archive/{commit}.zip', temp/'code.zip')
            unzip(temp/'code.zip', root/folder, parts, skip=1)
    def game():
        fetch(GAME_ZIP[0], temp/'game.zip', GAME_ZIP[1])
        unzip(temp/'game.zip', root/GAME)
    def rosvot():
        import gdown
        gdown.download(id=ROSVOT_ZIP[0], output=str(temp/'rosvot.zip'), quiet=True)
        check(temp/'rosvot.zip', ROSVOT_ZIP[1])
        unzip(temp/'rosvot.zip', root/ROSVOT)
    def words():
        from faster_whisper import download_model
        download_model('large-v3', cache_dir=str(root/WORDS))
    def sounds():
        from huggingface_hub import snapshot_download
        snapshot_download('facebook/wav2vec2-xlsr-53-espeak-cv-ft', local_dir=root/SOUNDS,
                          allow_patterns=['*.json', 'pytorch_model.bin'])
    separation, pitch = FILES
    return [('program parts', '20 MB', code), ('voice separation model', '640 MB', lambda: fetch(FILES[separation][0], root/separation, FILES[separation][1])),
            ('pitch model', '180 MB', lambda: fetch(FILES[pitch][0], root/pitch, FILES[pitch][1])),
            ('note model', '180 MB', game), ('note start model', '580 MB', rosvot),
            ('word model', '3.1 GB', words), ('speech sound model', '1.3 GB', sounds)]


def main(root):
    done = root/'downloaded'
    done.mkdir(parents=True, exist_ok=True)
    for i, (name, size, step) in enumerate(todo := steps(root), 1):
        mark = done/name.replace(' ', '-')
        if not mark.exists():
            print(f'Downloading {i} of {len(todo)}: {name} ({size})', flush=True)
            patiently(step)
            mark.touch()


if __name__ == '__main__':
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    main(Path(sys.argv[1]).resolve())

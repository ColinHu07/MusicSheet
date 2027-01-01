"""Download the third-party code and models that a transcription needs, and check every file.

python cloud/fetch_models.py <folder>

The folder then serves as MUSICSHEET_BACKEND_ROOT. Each model has its own license: see docs/website.md.
"""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlretrieve

RVC = 'vendor/rvc-2.3.260718/RVC20260718Nvidia50x0'
ROSVOT = 'vendor/ROSVOT_20261117'
GAME = 'models/transcription/GAME_20261117_medium'
FILES = {
    f'{RVC}/assets/uvr5_weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt':
        ('https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt',
         '5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa'),
    f'{RVC}/assets/rmvpe/rmvpe.pt':
        ('https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt', '6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193'),
}
GAME_ZIP = ('https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip',
            '5b7a21e64c6310efac399f5d12838fffa70565be162436b5a4a65f290721e7d8')
ROSVOT_ZIP = ('1JNtNT37KiLq9uFQqHk7JFs-3trxd3bRh', 'b6055e81315b93415c9bd7fc48e10a28a3da1bea960cab7385483bd7443ba852')
PHONES = 'facebook/wav2vec2-xlsr-53-espeak-cv-ft'


def check(path, expected):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise SystemExit(f'{Path(path).name} is not the file this was tested with: {digest.hexdigest()}')


def checkout(url, commit, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for command in (['init', '-q'], ['fetch', '-q', '--depth', '1', url, commit], ['checkout', '-q', 'FETCH_HEAD']):
        subprocess.run(['git', *command], cwd=folder, check=True)
    shutil.rmtree(folder/'.git')


def unpack(archive, expected, folder):
    check(archive, expected)
    shutil.unpack_archive(archive, folder)


def main(root):
    checkout('https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI',
             '8f2fdbf483955f924b4c87ab34919170d0b704ed', root/RVC)
    checkout('https://github.com/RickyL-2000/ROSVOT', '3c8332bf43adae35f6e4d64971862f2f6139b310', root/ROSVOT)
    for name, (url, expected) in FILES.items():
        (root/name).parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(url, root/name)
        check(root/name, expected)
    with tempfile.TemporaryDirectory() as temp:
        game = Path(temp)/'game.zip'
        urlretrieve(GAME_ZIP[0], game)
        unpack(game, GAME_ZIP[1], root/GAME)
        import gdown
        rosvot = Path(temp)/'rosvot.zip'
        gdown.download(id=ROSVOT_ZIP[0], output=str(rosvot), quiet=True)
        unpack(rosvot, ROSVOT_ZIP[1], root/ROSVOT)
    from faster_whisper import download_model
    from huggingface_hub import snapshot_download
    download_model('large-v3', cache_dir=str(root/'models/transcription/lyrics_asr_cache'))
    snapshot_download(PHONES, local_dir=root/'models/transcription/phonetic_xlsr_20261111',
                      allow_patterns=['*.json', 'pytorch_model.bin'])


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())

"""Run the syllable-first transcription stack using its existing local runtimes."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from threading import Thread

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BACKEND = Path(os.environ.get("MUSICSHEET_BACKEND_ROOT", ROOT)).resolve()
SCRIPTS = Path(__file__).resolve().parent / "workers"
GPU = Path(os.environ.get("MUSICSHEET_ACOUSTIC_PYTHON", BACKEND / "vendor/rvc-2.3.260718/RVC20260718Nvidia50x0/runtime/python.exe"))
RESEARCH = Path(os.environ.get("MUSICSHEET_RESEARCH_PYTHON", BACKEND / ".venv-transcription-research-20261117/Scripts/python.exe"))
LYRICS = Path(os.environ.get("MUSICSHEET_LYRICS_PYTHON", BACKEND / ".venv-lyrics/Scripts/python.exe"))

def check_backend():
    for path in (SCRIPTS / "prepare.py", GPU, RESEARCH, LYRICS):
        if not path.is_file():
            raise ValueError(f"MP3 import needs the configured transcription backend. Set MUSICSHEET_BACKEND_ROOT (missing {path.name}).")



def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def room_for_two():
    """Whether graphics and main memory are free enough to run two models side by side, which they are not during most games."""
    try:
        free = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, check=True, timeout=20).stdout.split()
        if int(free[0]) < 6000:
            return False
        if os.name == 'nt':
            import ctypes
            class Memory(ctypes.Structure):
                _fields_ = [('size', ctypes.c_ulong), ('load', ctypes.c_ulong)]+[(n, ctypes.c_ulonglong) for n in
                    ('total', 'free', 'page_total', 'page_free', 'virtual_total', 'virtual_free', 'extended')]
            memory = Memory(size=ctypes.sizeof(Memory))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
            return memory.free > 4.5*2**30
        return True
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return False


def side_by_side(first, second):
    """Run two lists of steps at once. A step that fails, for example for lack of memory, is left for the caller to repeat."""
    def quietly(steps):
        for step in steps:
            try:
                step()
            except subprocess.CalledProcessError:
                return
    other = Thread(target=quietly, args=(second,))
    other.start()
    quietly(first)
    other.join()


def run_job(job, status):
    check_backend()
    work = ROOT / 'data/melody_studio' / job.name
    work.mkdir(parents=True, exist_ok=True)
    track = work / 'track'
    lang = read(job / 'info.json')['language']
    features = track / 'features'
    raw = job / 'prediction.json'
    # One subprocess at a time releases GPU memory between runtimes.
    def run(stage, python, script, *args):
        status(stage)
        with (job / 'pipeline.log').open('a', encoding='utf-8') as log:
            log.write('\n' + stage + '\n')
            log.flush()
            subprocess.run([str(python), str(script), *map(str, args)], cwd=BACKEND, check=True,
                           stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONUTF8='1', HF_HUB_OFFLINE='1'))
    run('Separating vocals and measuring pitch', GPU, SCRIPTS/'prepare.py',
        '--audio', job/'original.mp3', '--output-dir', work, '--id', 'track')
    duration = read(track/'audio_verification.json')['duration_s']
    # Keep a usable final analysis window even when duration is nearly a multiple of 22.
    count = max(1, round(duration/22))
    cuts = [i*duration/count for i in range(count+1)]
    clips = [dict(id=f'clip{i:04}', title='Melody', crop_start=a, crop_end=b,
                  audio_start=max(0,a-1.5), audio_end=min(duration,b+1.5),
                  mix=str(track/'audio/source.mp3'), vocals=str(track/'audio/vocals.wav'))
             for i,(a,b) in enumerate(zip(cuts,cuts[1:]))]
    write(work/'audio_manifest.json', clips)
    if (job/'lyrics.txt').is_file():
        (work/'lyrics/track').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(job/'lyrics.txt', work/'lyrics/track/pasted.txt')
    starts = lambda: run('Finding note starts with ROSVOT', RESEARCH, SCRIPTS/'rosvot.py', '--root', work, '--variants', 'vocals')
    heights = lambda: run('Measuring vocal notes with GAME', RESEARCH, __file__, 'game', work, lang)
    sounds = lambda: run('Listening for speech sounds', GPU, __file__, 'sounds', work, lang)
    words = lambda: run('Recognizing sung words', LYRICS, __file__, 'asr', work, lang)
    # The words need most of the graphics memory for themselves, because several parts of the song are read at once.
    words()
    if room_for_two():
        side_by_side([starts, heights], [sounds])
    # Every step leaves finished work alone, so this repeats only what is missing. A step that was cut short may have
    # left the first of its two files, which would make it look finished.
    for step, pairs in ((starts, [(work/'rosvot_vocals'/c['id'], 'predictions.json', 'features.npz') for c in clips]),
                        (heights, [(work/'game_medium_vocals'/c['id'], 'predictions.json', 'features.npz') for c in clips])):
        missing = [(folder, a) for folder, a, b in pairs if not (folder/b).is_file()]
        for folder, a in missing:
            (folder/a).unlink(missing_ok=True)
        if missing:
            step()
    run('Aligning syllables to the recording', GPU, __file__, 'phones', work, lang)
    used = work/'lyrics/track/sung_words.json'
    unfit = lambda: (job/'lyrics.txt').is_file() and used.is_file() and 'did not fit' in read(used).get('status', '')
    if unfit():
        # The song was read only once because of the pasted lyrics. They were no use, so make the usual readings now.
        run('Recognizing sung words again', LYRICS, __file__, 'more', work, lang)
        run('Aligning syllables to the recording', GPU, __file__, 'text', work, lang)
    for kind in ['rosvot_vocals','game_medium_vocals']:
        events = [n for clip in clips for n in read(work/kind/clip['id']/'predictions.json')['notes']]
        write(work/(kind+'.json'), dict(notes=events))
    run('Listening for syllables and their notes', RESEARCH, ROOT/'musicsheet/syllable_listener.py', '--work', work, '--out', raw)
    status('Engraving the editable score')
    from notation import arrange
    score = arrange(read(raw)['notes'], features, duration)
    if unfit():
        score['lyrics_note'] = 'The pasted lyrics did not match this recording, so the syllables are what the app heard.'
    return score


def stage(kind, work, lang):
    sys.path.insert(0, str(SCRIPTS))
    if kind == 'game':
        import game
        game.RUN = work
        sys.argv = [sys.argv[0], '--language-id', '1' if lang=='en' else '0']
        game.main()
    else:
        import words
        words.OUT = work/'lyrics'
        words.CACHED = work/'empty_cache'
        words.song_source = lambda _: work/'track/audio/vocals.wav'
        if lang == 'en':
            words.ENGLISH.add('track')
        dict(asr=words.asr_stage, sounds=words.sound_stage, phones=words.phone_stage, more=words.more_stage, text=words.text_stage)[kind](['track'])


if __name__ == '__main__':
    stage(sys.argv[1], Path(sys.argv[2]), sys.argv[3])

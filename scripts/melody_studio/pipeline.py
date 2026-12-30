"""Run the syllable-first transcription stack using its existing local runtimes."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from threading import Thread
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
from helper import Helper, serve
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


def room_for(graphics, memory):
    """Whether this many MiB of graphics memory and GiB of main memory are free. During most games they are not."""
    try:
        free = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, check=True, timeout=20).stdout.split()
        if int(free[0]) < graphics:
            return False
        if os.name == 'nt':
            import ctypes
            class Memory(ctypes.Structure):
                _fields_ = [('size', ctypes.c_ulong), ('load', ctypes.c_ulong)]+[(n, ctypes.c_ulonglong) for n in
                    ('total', 'free', 'page_total', 'page_free', 'virtual_total', 'virtual_free', 'extended')]
            state = Memory(size=ctypes.sizeof(Memory))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state))
            return state.free > memory*2**30
        return True
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return False


class Beside(Thread):
    """A step in the background. join() raises what the step raised."""

    def __init__(self, step):
        super().__init__(daemon=True)
        self.step, self.error = step, None
        self.start()

    def run(self):
        try:
            self.step()
        except Exception as error:
            self.error = error

    def join(self, timeout=None):
        super().join(timeout)
        if self.error:
            raise self.error


def run_job(job, status):
    check_backend()
    work = ROOT / 'data/melody_studio' / job.name
    work.mkdir(parents=True, exist_ok=True)
    track = work / 'track'
    lang = read(job / 'info.json')['language']
    features = track / 'features'
    raw = job / 'prediction.json'
    # A process per runtime releases its graphics memory when it ends.
    environment = dict(os.environ, PYTHONUTF8='1', HF_HUB_OFFLINE='1')
    def run(stage, python, script, *args):
        status(stage)
        with (job / 'pipeline.log').open('a', encoding='utf-8') as log:
            log.write('\n' + stage + '\n')
            log.flush()
            subprocess.run([str(python), str(script), *map(str, args)], cwd=BACKEND, check=True,
                           stdout=log, stderr=subprocess.STDOUT,
                           env=environment)
    run('Separating vocals and measuring pitch', GPU, __file__, 'voice', work, lang,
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
    helper = None
    def step(stage, kind, script, *args, quiet=False):
        """One of the three steps that share a process. If that process fails, the step gets one of its own."""
        nonlocal helper
        if not quiet:
            status(stage)
        try:
            if helper is None:
                with (job / 'pipeline.log').open('a', encoding='utf-8') as log:
                    helper = Helper([str(RESEARCH), str(__file__), 'serve'], log, cwd=BACKEND, env=environment)
            helper.ask(kind, *args)
        except (OSError, subprocess.CalledProcessError):
            if helper:
                helper.close()
            helper = None
            # A step that was cut short may have left the first of its two files, which would make it look finished.
            for name in ('rosvot_vocals', 'game_medium_vocals'):
                for clip in clips:
                    if not (work/name/clip['id']/'features.npz').is_file():
                        (work/name/clip['id']/'predictions.json').unlink(missing_ok=True)
            run(stage, RESEARCH, *script)
    starts = lambda quiet=False: step('Finding note starts with ROSVOT', 'rosvot',
        [SCRIPTS/'rosvot.py', '--root', work, '--variants', 'vocals'], work, quiet=quiet)
    phones = lambda: run('Aligning syllables to the recording', GPU, __file__, 'phones', work, lang)
    try:
        loaded = work/'lyrics/speech_model_loaded'
        words = Beside(lambda: run('Recognizing sung words', LYRICS, __file__, 'asr', work, lang))
        while words.is_alive() and not loaded.exists():
            time.sleep(.2)
        # The speech model takes most memory while it loads, and later about 2.5 GB more on the card than it does now.
        early = words.is_alive() and room_for(4200, 2.5)
        if early:
            starts(quiet=True)
        words.join()
        if not early:
            starts()
        # Lining up the syllables needs only the processor once the speech sounds are there.
        aligning = Beside(phones) if (work/'lyrics/track/phonetics.npz').is_file() else None
        step('Measuring vocal notes with GAME', 'game', [__file__, 'game', work, lang], work, lang)
        aligning.join() if aligning else phones()
        used = work/'lyrics/track/sung_words.json'
        unfit = lambda: (job/'lyrics.txt').is_file() and used.is_file() and 'did not fit' in read(used).get('status', '')
        if unfit():
            # The song was read only once because of the pasted lyrics. They were no use, so make the usual readings now.
            run('Recognizing sung words again', LYRICS, __file__, 'more', work, lang)
            run('Aligning syllables to the recording', GPU, __file__, 'text', work, lang)
        for kind in ['rosvot_vocals','game_medium_vocals']:
            events = [n for clip in clips for n in read(work/kind/clip['id']/'predictions.json')['notes']]
            write(work/(kind+'.json'), dict(notes=events))
        step('Listening for syllables and their notes', 'listen',
             [ROOT/'musicsheet/syllable_listener.py', '--work', work, '--out', raw], work, raw)
    finally:
        if helper:
            helper.close()
    status('Engraving the editable score')
    from notation import arrange
    score = arrange(read(raw)['notes'], features, duration)
    if unfit():
        score['lyrics_note'] = 'The pasted lyrics did not match this recording, so the syllables are what the app heard.'
    return score


def note_steps():
    """The steps that share the research runtime."""
    import numpy  # noqa: F401  before rosvot.py limits its threads, which would slow the listener down
    import rosvot
    def game_step(work, lang):
        import game
        game.RUN = Path(work)
        sys.argv = [sys.argv[0], '--language-id', '1' if lang == 'en' else '0']
        game.main()
        free()
    def rosvot_step(work):
        sys.argv = [sys.argv[0], '--root', work, '--variants', 'vocals']
        rosvot.main()
        free()
    def listen_step(work, out):
        from musicsheet import syllable_listener
        sys.argv = [sys.argv[0], '--work', work, '--out', out]
        syllable_listener.main()
    return dict(rosvot=rosvot_step, game=game_step, listen=listen_step)


def free():
    """Give back the graphics memory of the last step."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def stage(kind, work, lang, *rest):
    sys.path.insert(0, str(SCRIPTS))
    if kind == 'game':
        import game
        game.RUN = work
        sys.argv = [sys.argv[0], '--language-id', '1' if lang=='en' else '0']
        game.main()
        return
    import words
    words.OUT = work/'lyrics'
    words.CACHED = work/'empty_cache'
    words.song_source = lambda _: work/'track/audio/vocals.wav'
    if lang == 'en':
        words.ENGLISH.add('track')
    if kind == 'voice':
        import prepare
        sys.argv = [sys.argv[0], *rest]
        prepare.main()
        try:
            # The speech sounds need the same libraries, which take longer to load than the listening itself.
            free()
            words.sound_stage(['track'])
        except Exception as error:              # the alignment step then listens by itself
            print('Speech sounds left for later:', error, flush=True)
        return
    dict(asr=words.asr_stage, phones=words.phone_stage, more=words.more_stage, text=words.text_stage)[kind](['track'])


if __name__ == '__main__':
    if sys.argv[1] == 'serve':
        sys.path.insert(0, str(SCRIPTS))
        serve(note_steps())
    else:
        stage(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:])

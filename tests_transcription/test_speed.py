import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/melody_studio'), str(ROOT/'scripts/melody_studio/workers')]
import pipeline
import words
from helper import Helper
from together import Together


def row(window, ratio=1.5, logprob=-.3):
    return dict(window_start_s=window, start=window+1., end=window+2., compression_ratio=ratio, avg_logprob=logprob, words=[])


def test_only_poor_windows_are_read_again():
    first = [row(0), row(24, ratio=3.), row(72), row(72, logprob=-1.4), row(96)]
    assert words.poor_windows(first, 118) == [24, 48, 72]
    asked = []

    class Model:
        model = None

        def transcribe(self, clip, language, **options):
            asked.append((language, len(clip)//16000))
            return [], None
    runs = words.more_readings(Model(), np.zeros(118*16000, 'f4'), words.readings('ko'), first, 'ko')
    assert [(r['language'], r['shift']) for r in runs] == [('ko', 0), ('ko', -12), ('en', -12)]
    assert [r['window_start_s'] for r in runs[0]['segments']] == [0, 96]
    assert asked[:3] == [('ko', 24)]*3 and len(asked) == 3+2*6


def test_pasted_lyrics_need_no_extra_reading():
    assert words.readings('ko', pasted=True) == [] and words.readings('en') == [('en', -12)]


def test_no_graphics_card_means_one_at_a_time(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError
    monkeypatch.setattr(pipeline.subprocess, 'run', missing)
    assert pipeline.room_for(1, 0) is False


def test_a_step_beside_reports_its_failure():
    def fail():
        raise subprocess.CalledProcessError(1, 'step')
    pipeline.Beside(lambda: None).join()
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.Beside(fail).join()


def test_helper_keeps_going_after_a_failed_step(tmp_path):
    child = tmp_path/'child.py'
    child.write_text(f"""import os, sys
sys.path.insert(0, {str(ROOT/'scripts/melody_studio')!r})
from helper import serve
seen = []
def note(x):
    print('printed', x)
    if x == 'bad': raise ValueError(x)
    if x == 'gone': os._exit(3)
    seen.append(x)
    assert len(seen) == int(x)
serve(dict(note=note))
""", encoding='utf-8')
    with (tmp_path/'log').open('w') as log:
        helper = Helper([sys.executable, str(child)], log)
    helper.ask('note', 1)
    with pytest.raises(subprocess.CalledProcessError):
        helper.ask('note', 'bad')
    helper.ask('note', 2)
    with pytest.raises(subprocess.CalledProcessError):
        helper.ask('note', 'gone')
    helper.close()
    text = (tmp_path/'log').read_text()
    assert 'printed 1' in text and 'ValueError: bad' in text


@pytest.mark.parametrize('early,broken', [(True, False), (False, False), (True, True)])
def test_all_steps_run_once_with_or_without_the_shared_process(tmp_path, monkeypatch, early, broken):
    import json
    import types
    job, done = tmp_path/'job', []
    job.mkdir()
    (job/'info.json').write_text('{"language": "ko"}')
    work = tmp_path/'data/melody_studio/job'
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'BACKEND', tmp_path)
    monkeypatch.setattr(pipeline, 'check_backend', lambda: None)
    monkeypatch.setattr(pipeline, 'room_for', lambda *need: early)

    def finish(kind):
        done.append(kind)
        folder = dict(rosvot='rosvot_vocals', game='game_medium_vocals').get(kind)
        if folder:
            for i in range(2):
                (work/folder/f'clip{i:04}').mkdir(parents=True, exist_ok=True)
                (work/folder/f'clip{i:04}/predictions.json').write_text('{"notes": []}')
                (work/folder/f'clip{i:04}/features.npz').touch()
        elif kind == 'listen':
            (job/'prediction.json').write_text('{"notes": []}')

    def run(command, **options):
        name = Path(command[1]).stem
        kind = dict(rosvot='rosvot', syllable_listener='listen').get(name) or command[2]
        if kind == 'voice':
            (work/'track').mkdir()
            (work/'track/audio_verification.json').write_text('{"duration_s": 44}')
            (work/'lyrics/track').mkdir(parents=True)
            (work/'lyrics/track/phonetics.npz').touch()
        finish(kind)

    class Shared:
        def __init__(self, *args, **options):
            pass

        def ask(self, kind, *rest):
            if broken:
                raise subprocess.CalledProcessError(1, kind)
            finish(kind)

        def close(self):
            done.append('closed')
    monkeypatch.setattr(pipeline.subprocess, 'run', run)
    monkeypatch.setattr(pipeline, 'Helper', Shared)
    monkeypatch.setitem(sys.modules, 'notation', types.SimpleNamespace(arrange=lambda notes, features, duration: dict(notes=notes)))
    assert pipeline.run_job(job, lambda text: None) == dict(notes=[])
    steps = [d for d in done if d != 'closed']
    assert sorted(steps) == ['asr', 'game', 'listen', 'phones', 'rosvot', 'voice']
    assert steps[0] == 'voice' and steps[-1] == 'listen' and done.count('closed') == (3 if broken else 1)


class Speech:
    """Answers with the first number of each window, and refuses requests that are too large."""
    def __init__(self, room=99):
        self.room, self.sizes = room, []

    def generate(self, features, prompts, beam_size):
        assert len(features) == len(prompts)
        self.sizes.append(len(features))
        if len(features) > self.room:
            raise RuntimeError('out of memory')
        return [float(f[0]) for f in features]


def test_windows_share_requests_and_get_their_own_answers():
    speech = Speech()
    model = Together(speech, most=4, pack=lambda x: x)

    def job(i):
        # Window i needs i+1 requests, so windows drop out one after another.
        return [model.generate(np.array([[i+k/10]]), [[1, 2]], beam_size=5)[0] for k in range(i+1)]
    assert model.run([lambda i=i: job(i) for i in range(5)]) == [[i+k/10 for k in range(i+1)] for i in range(5)]
    assert speech.sizes == [4, 1, 4, 3, 2, 1]


def test_too_large_a_request_is_split():
    speech = Speech(room=2)
    model = Together(speech, most=8, pack=lambda x: x)
    assert model.run([lambda i=i: model.generate(np.array([[i]]), [[1]], beam_size=5)[0] for i in range(6)]) == [0, 1, 2, 3, 4, 5]
    assert speech.sizes == [6, 3, 1, 1, 1, 1, 1, 1]


def test_a_failing_window_does_not_hang_the_others():
    model = Together(Speech(room=0), pack=lambda x: x)
    with pytest.raises(RuntimeError):
        model.run([lambda: model.generate(np.array([[1]]), [[1]], beam_size=5), lambda: 7])

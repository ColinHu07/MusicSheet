import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/melody_studio'), str(ROOT/'scripts/melody_studio/workers')]
import pipeline
import words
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


def test_steps_run_side_by_side_and_failures_wait():
    meet, done = threading.Barrier(2, timeout=10), []

    def fail():
        raise subprocess.CalledProcessError(1, 'step')
    # Each side waits for the other, so this only ends if both run at once.
    pipeline.side_by_side([lambda: (meet.wait(), done.append('a'))], [lambda: (meet.wait(), done.append('b')), fail, lambda: done.append('never')])
    assert sorted(done) == ['a', 'b']


def test_no_graphics_card_means_one_at_a_time(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError
    monkeypatch.setattr(pipeline.subprocess, 'run', missing)
    assert pipeline.room_for_two() is False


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
    model = Together(speech, pack=lambda x: x)
    assert model.run([lambda i=i: model.generate(np.array([[i]]), [[1]], beam_size=5)[0] for i in range(6)]) == [0, 1, 2, 3, 4, 5]
    assert speech.sizes == [6, 3, 1, 1, 1, 1, 1, 1]


def test_a_failing_window_does_not_hang_the_others():
    model = Together(Speech(room=0), pack=lambda x: x)
    with pytest.raises(RuntimeError):
        model.run([lambda: model.generate(np.array([[1]]), [[1]], beam_size=5), lambda: 7])

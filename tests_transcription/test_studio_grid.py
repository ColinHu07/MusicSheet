import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('scipy')
PATH = Path(__file__).resolve().parents[1]/'scripts/melody_studio/notation.py'
spec = importlib.util.spec_from_file_location('studio_notation', PATH)
notation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notation)


def recording(bpm, first_bar, duration=90., offbeat_hats=False):
    """Synthetic features: a kick on each beat and a new chord on each bar line."""
    times = np.arange(int(duration*50))*.02
    period = 60/bpm
    def pulse(at, strength):
        return strength*np.exp(-.5*((times-at+notation.FLUX_LEAD_S)/.015)**2)
    kick, hats = np.zeros(len(times)), np.zeros(len(times))
    for beat in np.arange(first_bar % period, duration, period):
        kick += pulse(beat, 1.)
        if offbeat_hats:
            hats += pulse(beat+period/2, 1.3)
    chords = np.floor((times-first_bar)/(4*period)).astype(int) % 3
    chroma = np.full((len(times), 12), .05)
    for chord, tones in enumerate([(0, 4, 7), (5, 9, 0), (7, 11, 2)]):
        chroma[np.ix_(chords == chord, tones)] = 1.
    log_mel = np.zeros((len(times), 80))
    log_mel[:, :6] = np.cumsum(kick)[:, None]
    return dict(times_s=times, onset_flux=kick+hats, chroma=chroma, log_mel=log_mel)


def distance(a, b, period):
    return abs((a-b+period/2) % period-period/2)


@pytest.mark.parametrize('bpm', [85, 100, 128])
@pytest.mark.parametrize('beat_of_bar', range(4))
def test_bar_line_follows_the_chord_change(bpm, beat_of_bar):
    period = 60/bpm
    first_bar = .3+beat_of_bar*period
    features = recording(bpm, first_bar)
    grid = notation.estimate_grid(features, bpm)
    downbeat, evidence = notation.find_downbeat(features, bpm, grid['beat_phase_s'])
    assert evidence['applied']
    assert distance(downbeat, first_bar, 4*period) < .03


def test_bass_outweighs_offbeat_hats():
    features = recording(120, .3, offbeat_hats=True)
    assert distance(notation.estimate_grid(features, 120)['beat_phase_s'], .3, .5) < .03


def test_tempo_is_found_without_override():
    assert notation.estimate_grid(recording(118, .3))['bpm'] == 118


def test_origin_stays_at_or_before_the_first_note():
    features = recording(120, 1.8)
    grid = notation.estimate_grid(features, 120)
    for first in (.4, 1., 1.85, 9.):
        notes = [dict(start_s=first+i*.5, end_s=first+i*.5+.4, midi=60) for i in range(20)]
        origin = notation.score_origin(notes, features, grid)
        assert 0 <= origin <= first+.03


def test_missing_harmony_keeps_the_beat_phase():
    features = recording(120, .3)
    features['chroma'] = np.ones_like(features['chroma'])
    phase, evidence = notation.find_downbeat(features, 120, .3)
    assert phase == .3 and not evidence['applied']

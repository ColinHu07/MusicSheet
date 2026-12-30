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
    log_mel[:, :6] = kick[:, None]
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


def test_bar_line_holds_for_singing_that_starts_before_it():
    features = recording(120, 1.8)
    grid = notation.estimate_grid(features, 120)
    for first in (.3, .8, 1.8, 9.3):
        notes = [dict(start_s=first+i*.5, end_s=first+i*.5+.4, midi=60) for i in range(20)]
        origin = notation.score_origin(notes, features, grid)
        assert origin <= first
        assert distance(origin, 1.8, 2.) < .04


def test_offbeat_sixteenths_are_not_pulled_onto_the_eighths():
    bpm, step = 120, .125
    starts = [i*4*step+d*step for i in range(12) for d in (1, 3)]  # half a sixteenth-pair late: syncopation
    notes = [dict(start_s=a, end_s=a+.1, midi=60) for a in starts]
    assert [n['start_s'] for n in notation.follow_singer(notes, bpm, 0.)] == starts


def test_missing_harmony_keeps_the_beat_phase():
    features = recording(120, .3)
    features['chroma'] = np.ones_like(features['chroma'])
    phase, evidence = notation.find_downbeat(features, 120, .3)
    assert phase == .3 and not evidence['applied']


def test_bass_moves_the_bar_line_when_chords_are_pushed():
    """Chords arrive half a beat early, as in much pop; the bass still marks beat one."""
    period = .5
    features = recording(120, .3)
    features['chroma'] = np.roll(features['chroma'], -int(period/2/.02), axis=0)
    at_bar = distance(features['times_s'], .3, 4*period) < .06
    features['log_mel'][at_bar, :6] *= 3
    downbeat, _ = notation.find_downbeat(features, 120, .3)
    assert distance(downbeat, .3, 4*period) < .03


def test_late_phrase_is_written_on_the_beat():
    bpm, period = 120, .5
    late = [0. if i < 24 else .07 for i in range(48)]
    notes = [dict(start_s=i*period/2+d, end_s=i*period/2+d+.2, midi=60) for i, d in enumerate(late)]
    moved = notation.follow_singer(notes, bpm, 0.)
    errors = [abs(n['start_s']-i*period/2) for i, n in enumerate(moved)]
    assert max(errors[:18]+errors[30:]) < .02
    assert all(a['end_s'] <= b['start_s'] for a, b in zip(moved, moved[1:]))
    assert notes[40]['start_s'] == 40*period/2+.07


def test_free_rhythm_is_left_alone():
    starts = np.cumsum(np.random.default_rng(0).uniform(.2, .9, 60))
    notes = [dict(start_s=float(s), end_s=float(s)+.1, midi=60) for s in starts]
    moved = notation.follow_singer(notes, 120, 0., coherence=.9)
    assert [n['start_s'] for n in moved] == [n['start_s'] for n in notes]


def test_violin_register():
    assert notation.violin_shift([68, 70, 72]) == 0
    assert notation.violin_shift([55, 60, 63, 68]) == 12      # playable, but mostly on the lowest string
    assert notation.violin_shift([50, 70, 72, 74]) == 12      # nothing below G3
    assert notation.violin_shift([55, 60, 63, 84]) == 0       # an octave up would be too high
    assert notation.violin_shift([]) == 0
    assert notation.violin_shift([29]+[60, 65, 70]*20) == notation.violin_shift([60, 65, 70]*20)      # one stray note does not move the song
    assert [notation.in_reach(p) for p in (41, 55, 90, 104)] == [65, 55, 90, 92]


def test_key_change_is_written_at_its_bar():
    import xml.etree.ElementTree as ET
    notes = [dict(id=f'n{i}', start=i*48, end=i*48+48, pitch=69, velocity=80) for i in range(16)]
    score = dict(bpm=120, phase=0., fifths=-4, contexts=[], notes=notes, key_changes=[[2, 2]])
    measures = ET.fromstring(notation.engrave(score, 'x')).findall('part/measure')
    assert [m.findtext('attributes/key/fifths') for m in measures] == ['-4', None, '2', None]
    assert measures[0].find('note/accidental').text == 'natural'
    assert measures[2].find('note/accidental') is None

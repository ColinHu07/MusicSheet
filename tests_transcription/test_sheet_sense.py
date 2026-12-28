import sys
from pathlib import Path

import numpy as np
import pytest

from musicsheet import sheet_sense as S

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/melody_studio'))
from notation import as_written  # noqa: E402

CLOCK = (120., 1., None)      # a sixteenth lasts 1/8 s and the first bar starts at 1 s


def note(start, end, midi=69, sure=.9):
    return dict(start_s=start, end_s=end, midi=midi, fusion_score=sure)


def test_places_follow_the_evidence_but_stay_in_order():
    u = np.array([4.4, 4.6, 8.2])
    P = np.full((3, 4), .01)
    P[0, 1] = P[1, 1] = P[2, 1] = 1      # both of the first two would like place 4
    P[1, 2] = .3
    assert S.best_places(P, u).tolist() == [4, 5, 8]


def test_one_note_per_place_and_rests_only_where_not_held():
    notes = [note(1, 1.2), note(1.02, 1.2, sure=.3), note(1.5, 1.7), note(2.5, 2.7)]
    s = np.array([0, 0, 4, 12]); u = S.sixteenths([n['start_s'] for n in notes], CLOCK); en = S.sixteenths([n['end_s'] for n in notes], CLOCK)
    out = S.written(notes, s, np.array([True, True, False, False]), u, en, CLOCK)
    got = S.sixteenths([[n['written']['start_s'], n['written']['end_s']] for n in out], CLOCK)
    assert np.allclose(got, [[0, 4], [4, 6], [12, 14]])


def test_written_places_are_used_only_on_their_own_clock():
    n = [dict(note(1.03, 1.2), written=dict(start_s=1., end_s=1.25))]
    assert [(k['tick_start'], k['tick_end']) for k in as_written(n, 120., 1.)] == [(0, 24)]
    assert as_written(n, 120., 1.05) is None
    assert as_written([note(1, 1.2)], 120., 1.) is None


def test_recording_time_undoes_the_steady_clock():
    beats = [[0, 0], [10, 11], [20, 20]]
    t = np.array([0., 3., 12., 20.])
    assert np.allclose(S.from_steady(S.to_steady(t, beats), beats), t)


def song(up=0):
    r = np.random.default_rng(0); t = np.arange(0, 24, .02); midi = 60.+r.integers(0, 12, len(t)//25+1).repeat(25)[:len(t)]
    vocal = dict(times_s=t, rmvpe_midi=midi+up, rmvpe_voiced=np.ones(len(t)), rmvpe_confidence=np.full(len(t), .9), rms=np.full(len(t), .1))
    mix = dict(times_s=t, chroma=np.roll(r.random((len(t), 12)), up, 1))
    notes = [note(k/2+.01, k/2+.45, int(midi[k*25+3])+up) for k in range(46)]
    return notes, [n['midi'] for n in notes], vocal, mix, notes, notes, CLOCK


def test_pitch_evidence_and_network_move_with_the_key():
    torch = pytest.importorskip('torch')
    a, b = S.pitch_evidence(*song()), S.pitch_evidence(*song(5))
    assert np.allclose(np.roll(a, 5, 2), b, atol=1e-4)
    torch.manual_seed(0); n = S.pitch_network(a.shape[0], 8, 2).eval()
    m = dict(pitch_nets=1, **{f'pitch0/{k}': v.numpy() for k, v in n.state_dict().items()})
    assert np.allclose(np.roll(S.pitch_classes(a, m), 5, 1), S.pitch_classes(b, m), atol=1e-4)


def test_a_pitch_nobody_heard_is_never_written():
    C = np.zeros((9, 3, 12)); C[S.OWN, :, 0] = 1; C[0, 1, 5] = .4      # only the second note has some of pitch class 5
    P = np.full((3, 12), .01); P[:2, 5] = .8; P[2, 0] = .4; P[2, 5] = .5
    assert S.heard_pitch(C, P).tolist() == [0, 5, 0]


def test_without_weights_nothing_changes(tmp_path):
    assert S.load_model(tmp_path) is None

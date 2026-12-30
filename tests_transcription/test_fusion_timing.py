import pytest

pytest.importorskip('joblib')
pytest.importorskip('scipy')
from musicsheet.trained_fusion import ROSVOT_LEAD_S, build_candidates, select


def note(start, end, midi=60):
    return dict(start_s=start, end_s=end, midi=midi)


def fuse(*sources):
    candidates = build_candidates(sources, .14, True)
    return select(candidates, [.9]*len(candidates), .3)


def test_early_model_does_not_move_a_shared_attack():
    assert fuse([note(1., 1.5)], [note(.95, 1.5)], [])[0]['start_s'] == 1.


def test_early_model_alone_is_corrected():
    assert fuse([], [note(1., 1.5)], [])[0]['start_s'] == pytest.approx(1+ROSVOT_LEAD_S)


def test_touching_notes_stay_touching_without_overlap():
    notes = fuse([note(1., 1.5), note(1.5, 2., 62)], [note(.95, 1.45), note(1.45, 2., 62)], [])
    assert notes[0]['end_s'] == notes[1]['start_s'] == 1.5


def test_separate_notes_keep_their_gap():
    notes = fuse([note(1., 1.3), note(1.6, 2., 62)], [], [])
    assert (notes[0]['end_s'], notes[1]['start_s']) == (1.3, 1.6)


def test_very_short_note_keeps_a_positive_length():
    assert all(n['end_s'] > n['start_s'] for n in fuse([], [note(1., 1.04)], []))

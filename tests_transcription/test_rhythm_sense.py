import numpy as np
import pytest

from musicsheet import rhythm_sense as R
from musicsheet import syllable_listener as L


def test_trees_follow_their_branches():
    m = dict(t_feature=np.array([1, 0, 0]), t_threshold=np.array([.5, 0, 0]), t_left=np.array([1, 1, 2]), t_right=np.array([2, 1, 2]),
             t_value=np.array([0., 3., -1.]), t_roots=np.array([0]), t_depth=1, t_base=10., t_votes=1)
    assert R.trees(m, 't', np.array([[9., 0.], [9., 1.]])).tolist() == [13., 9.]


def repeated_bars(bars=16):
    """Eighths in every bar; one of them is barely heard, and there is one weak stray sixteenth."""
    slots = np.array([b*16+k for b in range(bars) for k in (0, 2, 4, 6, 8, 12)]); score = np.full(len(slots), 3.)
    quiet, stray = 7*16+4, 9*16+3
    score[slots == quiet] = -1.
    at = np.append(slots, stray); score = np.append(score, -1.); o = np.argsort(at)
    return at[o], score[o], quiet, stray


needs_weights = pytest.mark.skipif(R.load_model() is None, reason='weights are a local file')


@needs_weights
def test_a_place_other_bars_sing_is_likelier_than_a_stray_sixteenth():
    slots, score, quiet, stray = repeated_bars(); m = R.load_model()
    _, slot, A, Q = R.on_grid(slots*.125+1., score, [], 120, 1., None)
    assert slot.tolist() == slots.tolist()
    likely = R.trees(m, 'sheet', R.surroundings(A, Q))
    assert likely[quiet] > likely[stray]+2


def test_context_never_reads_the_place_it_judges():
    slots, score, quiet, _ = repeated_bars()
    _, _, A, Q = R.on_grid(slots*.125, score, [], 120, 0., None)
    changed = A.copy(); changed[quiet] = 1.
    near = 24
    assert np.allclose(R.surroundings(A, Q)[quiet, :near], R.surroundings(changed, Q)[quiet, :near])
    assert np.allclose(R.twins(A, Q)[quiet], R.twins(changed, Q)[quiet])


def toy():
    """Weights that pass the sound's own score through in two steps."""
    tree = dict(feature=[0, 0, 0], threshold=[0., 0, 0], left=[1, 1, 2], right=[2, 1, 2], value=[0., -2., 2.], roots=[0], depth=1, base=0., votes=1)
    return dict({f'{n}_{k}': np.array(v) for n in ('sheet', 'start') for k, v in tree.items()}, chain_bias=0., chain_gap=.6)


def test_missing_weights_are_not_an_error(tmp_path):
    assert R.load_model(tmp_path) is None


def test_short_recordings_keep_the_first_reading(monkeypatch):
    x = np.arange(1., 6., .5); F = np.zeros((len(x), 14))
    monkeypatch.setattr(L, 'detect', lambda song, m: (x, F, np.full(len(x), 2.)))
    monkeypatch.setattr(L, 'syllable_ends', lambda vocal, on: [a+.4 for a in on])
    monkeypatch.setattr(L, 'game_pitch', lambda frames, on, en, sessions: [60.]*len(on))
    monkeypatch.setattr(L, 'choose_pitch', lambda song, on, en, game, m: [dict(start_s=a, end_s=b, midi=60) for a, b in zip(on, en)])
    song = dict(vocal={}, frames={}); m = L.load_model(); sense = toy()
    heard = L.listen(song, m, {})
    assert L.listen(song, m, {}, lambda notes: (120, 1., None), sense) == heard
    longer = np.arange(1., 41., .5); x, F = longer, np.zeros((len(longer), 14))
    monkeypatch.setattr(L, 'detect', lambda song, m: (x, F, np.full(len(x), 2.)))
    again = L.listen(song, m, {}, lambda notes: (120, 1., None), sense)
    assert set(n['start_s'] for n in again) <= set(x) and all(a['end_s'] <= b['start_s'] for a, b in zip(again, again[1:]))
    assert len(again) == len(x)

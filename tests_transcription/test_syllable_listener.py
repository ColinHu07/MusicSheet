import numpy as np
import pytest

from musicsheet import syllable_listener as L


class Durations:
    def run(self, _, x):
        b = np.flatnonzero(x['boundaries'][0]); n = x['boundaries'].shape[1]
        return np.diff(np.r_[0, b, n])[None]/100, np.ones((1, len(b)+1), bool)


class Pitch:
    """Reads the mean of the first feature inside each region, like the real estimator reads its pitch."""
    longest = 0

    def run(self, _, x):
        n = x['boundaries'].shape[1]; Pitch.longest = max(Pitch.longest, n)
        edges = np.r_[0, np.flatnonzero(x['boundaries'][0]), n]
        return np.ones((1, len(edges)-1), bool), np.array([[x['x_est'][0, a:b, 0].mean() for a, b in zip(edges, edges[1:])]])


def test_chain_keeps_strong_starts_and_their_spacing():
    x = np.array([0., .05, .5, .58, 1.])
    assert L.chain(x, np.array([2., 1., 2., .3, -3.]), 0., 2.) == [0, 2]
    assert L.chain(x, np.full(5, -1.), 0., 2.) == []


def test_syllable_ends_at_the_next_one_or_when_the_voice_stops():
    t = np.arange(300)/100
    ends = L.syllable_ends(dict(times_s=t, rmvpe_voiced=(t < 2)*1.), [0., .5, 1.])
    assert ends == pytest.approx([.5, 1., 2.], abs=.02)


@pytest.mark.parametrize('seconds', [15, 95])
def test_pitch_reading_does_not_depend_on_the_pieces(seconds):
    on = [i*.5 for i in range(seconds*2)]; pitch = [60+i % 7 for i in range(len(on))]
    frames = dict(t0=0., x_est=np.repeat(np.array(pitch, 'f4'), 50)[:, None]*np.ones((1, 4), 'f4'))
    Pitch.longest = 0
    got = L.game_pitch(frames, on, [a+.5 for a in on], dict(bd2dur=Durations(), estimator=Pitch()))
    assert got == pytest.approx(pitch)
    assert Pitch.longest < 3500


def test_clips_join_without_gaps_or_shifts(tmp_path):
    ramp = lambda t: t[:, None]*np.ones((1, 3))
    clips = [dict(id='a', crop_start=0., crop_end=2.), dict(id='b', crop_start=2., crop_end=4.)]
    for c, (a, b) in zip(clips, [(0., 3.), (1., 4.)]):
        g = np.arange(round((b-a)*100))/100+a; r = np.arange(round((b-a)*187.5))/187.5+a
        for kind, z in (('game_medium_vocals', dict(times_s=g, x_seg=ramp(g), x_est=ramp(g))),
                        ('rosvot_vocals', dict(times_s=r, feat=ramp(r), boundary_logits=r, word_logits=r, f0=r))):
            d = tmp_path/kind/c['id']; d.mkdir(parents=True); np.savez(d/'features.npz', **z)
    m = L.merge_clips(tmp_path, clips); t = np.arange(400)/100
    assert len(m['f0']) == 400
    for k in ('x_seg', 'x_est', 'ros'): assert abs(m[k][:, 0]-t).max() < .011
    assert abs(m['ros_bd']-t).max() < .03


def song(seconds=6., pitch=60., voiced=True):
    rng = np.random.default_rng(0); n = int(seconds*100); t = np.arange(n)/100; pt = np.arange(int(seconds*50))/50
    p = np.full((len(pt), 392), 1e-4, 'f4'); p[:, 0] = .96
    f0 = np.full(n, 440*2**((pitch-69)/12)) if voiced else np.zeros(n)
    vocal = dict(times_s=t, rmvpe_midi=np.full(n, pitch if voiced else 0.), rmvpe_voiced=np.full(n, float(voiced)), rms=np.full(n, .1 if voiced else 1e-5))
    frames = dict(t0=0., x_seg=rng.normal(size=(n, 256)).astype('f4'), x_est=np.full((n, 256), pitch, 'f4'), ros=rng.normal(size=(n, 256)).astype('f4'),
                  ros_bd=np.full(n, -9.), ros_wd=np.full(n, -9.), f0=f0, mel=rng.normal(size=(n, 64)).astype('f4'))
    return dict(frames=frames, vocal=vocal, phone_t=pt, phone_p=p, syllables=[], rosvot=[], game=[])


def test_shipped_weights_run_and_notes_are_ordered():
    pytest.importorskip('torch')
    s = song(); s['game'] = [dict(start_s=float(a), end_s=float(a)+.5, midi=60) for a in np.arange(.5, 5.5, .5)]
    notes = L.listen(s, L.load_model(), dict(bd2dur=Durations(), estimator=Pitch()))
    assert all(a['start_s'] < a['end_s'] <= b['start_s']+1e-9 for a, b in zip(notes, notes[1:]))
    assert {n['midi'] for n in notes} <= {60}


def test_a_syllable_repeated_on_one_pitch_gets_its_own_note(monkeypatch):
    monkeypatch.setattr(L, 'detect', lambda song, m: (np.array([1., 1.5, 2.]), None, np.array([2., 1.5, -.4])))
    notes = L.listen(song(), L.load_model(), dict(bd2dur=Durations(), estimator=Pitch()))
    assert [n['midi'] for n in notes] == [60]*3
    assert [n['start_s'] for n in notes] == [1., 1.5, 2.]
    assert [n['uncertainty']['review_recommended'] for n in notes] == [False, False, True]


def test_nothing_sung_gives_no_notes(monkeypatch):
    monkeypatch.setattr(L, 'onset_curve', lambda X, m: np.zeros(len(X['f0'])))
    assert L.listen(song(voiced=False), L.load_model(), {}) == []

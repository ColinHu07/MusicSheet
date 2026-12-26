import numpy as np
from musicsheet.beat_map import beat_map, to_steady


def clicks(beats, seconds):
    times = np.arange(0, seconds, .02)
    flux = np.random.default_rng(0).uniform(0, .1, len(times))
    for beat in beats:
        flux += np.exp(-.5*((times-beat)/.015)**2)
    return times, flux


def test_one_tempo_needs_no_map():
    assert beat_map(*clicks(np.arange(.3, 118, .5), 120), 120) is None


def test_faster_section_is_followed():
    lengths = np.r_[np.full(80, .5), np.full(80, .5*120/121.5), np.full(80, .5)]
    beats = .3+np.r_[0, np.cumsum(lengths)]
    knots = beat_map(*clicks(beats, beats[-1]+1), 120)
    steady = to_steady(beats, knots)
    phase = steady/.5
    assert np.ptp(phase-np.arange(len(phase))) < .1  # one beat stays one beat throughout
    assert np.ptp(beats/.5-np.arange(len(phase))) > .9


def test_time_keeps_running_forward_and_past_the_knots():
    knots = [[1., 1.], [10., 10.2], [20., 20.2]]
    steady = to_steady(np.arange(0, 30, .5), knots)
    assert (np.diff(steady) > 0).all()
    assert abs(float(to_steady(25., knots))-25.2) < 1e-9
    assert float(to_steady(3., None)) == 3.

import numpy as np
from musicsheet.simple_rhythm import sounds_ternary, write_rhythm

BPM = 120  # sixteenth = 0.125 s


def sung(places, late=None, hold=1.):
    """Notes at the given sixteenths, each held for part of the way to the next."""
    late = np.zeros(len(places)) if late is None else late
    starts = [2+p*.125+d for p, d in zip(places, late)]
    ends = [a+hold*(b-a) for a, b in zip(starts, starts[1:]+[starts[-1]+.5])]
    return [dict(start_s=a, end_s=b, midi=60) for a, b in zip(starts, ends)]


def places(notes, bpm=BPM):
    return [n['tick_start']//12 for n in write_rhythm(notes, bpm, 2.)]


def test_loose_eighths_stay_eighths():
    truth = list(range(0, 64, 2))
    late = np.random.default_rng(0).uniform(-.045, .045, len(truth))
    late[0] = 0
    late[9] = .066  # over half way to the next sixteenth
    assert places(sung(truth, late)) == truth


def test_real_sixteenths_survive():
    truth = [b*4+k for b in range(8) for k in (0, 2, 3)]
    assert places(sung(truth)) == truth


def test_nothing_finer_than_a_sixteenth_and_no_note_lost():
    notes = sung([0, .5, 1, 1.5, 2, 4, 8])
    written = write_rhythm(notes, BPM, 2.)
    starts = [n['tick_start'] for n in written]
    assert len(written) == len(notes) and all(b > a for a, b in zip(starts, starts[1:]))
    assert all(n['tick_start'] % 12 == 0 and n['tick_end'] % 12 == 0 and n['tick_end'] > n['tick_start'] for n in written)


def test_breaths_are_not_rests_but_silence_is():
    written = write_rhythm(sung([0, 4, 8, 12], hold=.7), BPM, 2.)
    assert all(a['tick_end'] == b['tick_start'] for a, b in zip(written, written[1:]))
    notes = sung([0, 4, 16, 20])
    notes[1]['end_s'] = notes[1]['start_s']+.5
    written = write_rhythm(notes, BPM, 2.)
    assert (written[1]['tick_end'], written[2]['tick_start']) == (96, 192)


def test_triplets_are_recognised():
    assert sounds_ternary(sung([4*k/3 for k in range(24)]), BPM, 2.)
    assert not sounds_ternary(sung([2*k for k in range(24)]), BPM, 2.)
    assert not sounds_ternary(sung([b*4+k for b in range(8) for k in (0, 2, 3)]), BPM, 2.)


def test_empty():
    assert write_rhythm([], BPM, 0.) == []

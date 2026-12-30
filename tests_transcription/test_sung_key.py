import numpy as np
import pytest

from musicsheet.key import MAJOR, snap_to_scale, sung_scale


def voice(pitches, seconds=.5, rate=50):
    midi = np.repeat(np.asarray(pitches, float), int(seconds*rate))
    return dict(times_s=np.arange(len(midi))/rate, rmvpe_midi=midi, rmvpe_voiced=np.ones(len(midi)))


@pytest.mark.parametrize('tonic', range(12))
def test_scale_is_found_in_every_key(tonic):
    assert sung_scale(voice([60+tonic+d for d in MAJOR]*3)) == tonic


def test_scale_needs_enough_singing():
    assert sung_scale(voice([60])) is None


@pytest.mark.parametrize('measured, expected', [(61.6, 62), (60.4, 60), (72.4, 60)])
def test_off_scale_note_moves_towards_the_measured_pitch(measured, expected):
    vocal = voice([60, 62, 64, 65, 67, 69, 71]*8)
    vocal['rmvpe_midi'][:25] = np.r_[np.full(5, 61.), np.full(20, measured)]
    vocal['rmvpe_midi'][5:25] += np.tile([-.3, .3], 10)*(measured < 70)
    notes = snap_to_scale([dict(start_s=0., end_s=.5, midi=61)], vocal, 0)
    assert notes[0]['midi'] == expected
    assert notes[0]['midi_before_key'] == 61


def test_notes_in_the_scale_and_inputs_are_untouched():
    notes = [dict(start_s=0., end_s=.5, midi=60), dict(start_s=.5, end_s=1., midi=61)]
    before = [dict(n) for n in notes]
    vocal = voice([60, 61]+[60, 62, 64, 65, 67, 69, 71]*8)
    assert snap_to_scale(notes, vocal, 0)[0] == before[0]
    assert snap_to_scale(notes, voice([60, 61]), None) == before
    assert notes == before


def test_a_repeated_firm_accidental_stays():
    phrase = [60, 62, 64, 65, 67, 69, 70, 71]
    notes = [dict(start_s=3., end_s=3.5, midi=70), dict(start_s=0., end_s=.5, midi=61)]
    snapped = snap_to_scale(notes, voice(phrase*4), 0)
    assert snapped[0]['midi'] == 70
    assert snapped[1]['midi'] in (60, 62)


def test_accidental_needs_the_band():
    from musicsheet.key import held_accidentals
    vocal = voice([60, 62, 64, 65, 67, 70, 69, 71]*4)
    band = np.ones(12)
    assert held_accidentals(vocal, 0, band) == {10}
    band[10] = .5
    assert held_accidentals(vocal, 0, band) == set()


def test_only_lone_octave_jumps_move():
    from musicsheet.key import settle_octaves
    def line(*pitches):
        return [dict(start_s=i*.5, end_s=i*.5+.5, midi=p) for i, p in enumerate(pitches)]
    assert [n['midi'] for n in settle_octaves(line(68, 68, 53, 68, 70))] == [68, 68, 65, 68, 70]
    chorus = line(60, 62, 60, 72, 74, 72, 74, 72)
    assert settle_octaves(chorus) == chorus


def test_key_change_is_found_and_used():
    from musicsheet.key import key_sections, section_scales
    first, second = [60, 62, 64, 65, 67, 69, 71]*12, [62, 64, 66, 67, 69, 71, 73]*12
    assert key_sections(voice(first*2)) == [(0., 0)]
    vocal = voice(first+second)
    sections = key_sections(vocal)
    change = vocal['times_s'][-1]/2
    assert [k for _, k in sections] == [0, 2] and abs(sections[1][0]-change) < 3
    notes = [dict(start_s=2., end_s=2.5, midi=66), dict(start_s=change+5, end_s=change+5.5, midi=66)]
    snapped = snap_to_scale(notes, vocal, section_scales(vocal))
    assert snapped[0]['midi'] in (65, 67) and snapped[1]['midi'] == 66

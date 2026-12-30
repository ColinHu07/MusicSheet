import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/melody_studio')]
import notation
from musicsheet import strings


def tune(pitches, step=48, rest_after=()):
    notes, at = [], 0
    for i, p in enumerate(pitches):
        notes.append(dict(id=f'n{i}', start=at, end=at+step, pitch=p, velocity=80))
        at += step+(192 if i in rest_after else 0)
    return notes


@pytest.mark.parametrize('part', ['viola', 'cello'])
def test_parts_keep_the_tune_in_range(part):
    notes = tune([57, 60, 64, 69, 72, 76, 81, 79, 74, 67, 55])
    score = dict(notes=notes, bpm=120)
    out = strings.part_score(score, part)['notes']
    lo, hi = strings.RANGE[part]
    assert all((a['pitch']-b['pitch']) % 12 == 0 and a['start'] == b['start'] for a, b in zip(notes, out))
    assert lo <= min(n['pitch'] for n in out) and max(n['pitch'] for n in out) <= hi
    assert strings.part_shifts([], part) == []


def test_octave_changes_happen_at_rests():
    # The notes on either side of the rest lean to different octaves; one stray lean inside a passage is ignored.
    lean = np.full((9, len(strings.SHIFTS)), -5.)
    for i, k in enumerate([2, 2, 3, 2, 2, 3, 3, 3, 3]):
        lean[i, k] = 0.
    gap = np.array([999, 0, 0, 0, 0, 200, 0, 0, 0])
    turn = np.log(np.array([[.002, .998], [.01, .99], [.03, .97], [.2, .8]]))
    assert strings.passages(lean, gap, turn, 1.).tolist() == [2]*5+[3]*4


@pytest.mark.parametrize('part,sign,name', [('violin', 'G', 'Violin'), ('viola', 'C', 'Viola'), ('cello', 'F', 'Cello')])
def test_the_page_uses_the_clef_of_the_instrument(part, sign, name):
    score = dict(bpm=120, phase=0., fifths=2, contexts=[], notes=tune([69, 71, 73, 74]), chords=[])
    if part != 'violin':
        score = strings.part_score(score, part)
    root = ET.fromstring(notation.engrave(score, 'x'))
    assert root.findtext('.//clef/sign') == sign and root.findtext('.//part-name') == name
    assert notation.midi(score).count(bytes([0xc0, strings.PROGRAM[part]-1])) == 1

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/melody_studio')]
import notation
from musicsheet.chords import bass_notes, name_chords


def recording(chords, bar=2.):
    times = np.arange(0, bar*len(chords), .02)
    chroma = np.full((len(times), 12), .05)
    for i, notes in enumerate(chords):
        for n in notes or ():
            chroma[(times >= i*bar) & (times < (i+1)*bar), n % 12] = 1
        if notes is None:
            chroma[(times >= i*bar) & (times < (i+1)*bar)] = 0
    return times, chroma


def test_chords_change_at_their_bars():
    times, chroma = recording([(0, 4, 7), (0, 4, 7), (9, 0, 4), (5, 9, 0), None, (7, 11, 2)])
    assert name_chords(times, chroma, 120, 0., 12., 0) == [
        [0, 0, 'major'], [2*192, 9, 'minor'], [3*192, 5, 'major'], [5*192, 7, 'major']]


def test_bass_settles_shared_notes():
    times, chroma = recording([(0, 4, 7, 9)]*2)      # C and Am at once
    for root, name in ((0, 'major'), (9, 'minor')):
        magnitude = np.zeros((len(times), 3))
        magnitude[:, 0] = 1
        bass = bass_notes([36+root, 60, 64], magnitude)
        assert name_chords(times, chroma, 120, 0., 4., 0, bass=bass) == [[0, root, name]]



def test_chords_are_printed_over_long_notes():
    notes = [dict(id='n0', start=0, end=192, pitch=69, velocity=80)]
    score = dict(bpm=120, phase=0., fifths=-4, contexts=[], notes=notes, chords=[[0, 8, 'major'], [96, 5, 'minor']])
    found = ET.fromstring(notation.engrave(score, 'x')).findall('.//harmony')
    assert [(h.findtext('root/root-step'), h.findtext('root/root-alter'), h.find('kind').get('text'), h.findtext('offset')) for h in found] == [
        ('A', '-1', '', None), ('F', None, 'm', '96')]

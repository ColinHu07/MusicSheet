import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/melody_studio')]
import notation
from musicsheet import piano
from musicsheet.rhythm import BAR


def song(bars=8, fifths=0):
    tune = [72, 74, 76, 79, 77, 76, 74, 72]
    notes = [dict(id=f'n{i}', start=i*48, end=i*48+48, pitch=tune[i % 8], velocity=80) for i in range(bars*4) if i % 16 != 13]
    chords = [[i*BAR, r, q] for i, (r, q) in enumerate([(0, 'major'), (9, 'minor'), (5, 'major'), (7, 'major')]*(bars//4))]
    return dict(notes=notes, chords=chords, bpm=100, phase=0, fifths=fifths, contexts=[], key_changes=[])


def fake_weights(seed=0, d=16, heads=2):
    rng = np.random.default_rng(seed)
    n = lambda *s: rng.normal(0, .3, s).astype(np.float32)
    w = dict(c1=n(101, d), c0=n(d), c2=n(d, d), tok=n(46, d), ab=n(64, d), cnt=n(6, d), lag=n(10, 46, d), out=n(d, 46), ob=n(46), nf=np.ones(d))
    w.update(q0=n(d, 3*d), o0=n(d, d), u0=n(d, 4*d), v0=n(4*d, d), ub0=n(4*d), r0=n(heads, piano.FAR), n0=np.ones(d), m0=np.ones(d))
    return w


@pytest.mark.parametrize('weights', [None, fake_weights(), piano.load_model()])
def test_left_hand_is_playable(weights):
    score = song()
    grips = piano.left_hand(score, weights)
    pitch = piano.song_grid(score['notes'], score['chords'])[0]
    assert grips
    for g, after in zip(grips, grips[1:]+[dict(start=8*BAR)]):
        assert g['start'] < g['end'] <= after['start'] and g['start']//BAR == (g['end']-1)//BAR
        assert piano.LOW <= g['pitches'][0] and g['pitches'][-1] <= piano.HIGH
        assert g['pitches'] == sorted(set(g['pitches'])) and len(g['pitches']) <= piano.HAND
        assert g['pitches'][-1]-g['pitches'][0] <= piano.SPAN
        sung = pitch[g['start']//piano.STEP]
        assert not sung or g['pitches'][-1] < sung
    assert grips == piano.left_hand(score, weights)


def test_no_chords_means_no_left_hand():
    assert piano.left_hand(dict(song(), chords=[]), fake_weights()) == []
    assert piano.left_hand(dict(song(), notes=[])) == []


def test_pattern_follows_the_chords():
    grips = piano.left_hand(song())
    assert [g['pitches'] for g in grips[:3]] == [[36], [43], [48]]
    assert next(g for g in grips if g['start'] == BAR)['pitches'] == [45]


@pytest.mark.parametrize('fifths', [0, -4, 5])
def test_two_staves(fifths):
    score = song(fifths=fifths)
    grips = piano.left_hand(score, fake_weights(3))
    xml = piano.two_staves(notation.engrave(score, 'Song'), grips, fifths)
    root = ET.fromstring(xml)
    assert root.findtext('.//staves') == '2' and root.findtext('.//part-name') == 'Piano'
    heard, held = [], {}
    for bar, measure in enumerate(root.findall('part/measure')):
        at = bar*BAR
        for e in measure:
            if e.tag == 'backup':
                assert at == (bar+1)*BAR
                at -= int(e.findtext('duration'))
            if e.tag != 'note':
                continue
            length = int(e.findtext('duration'))
            begin = at-length if e.find('chord') is not None else at
            if e.findtext('staff') == '2' and e.find('rest') is None:
                p = 12*(int(e.findtext('pitch/octave'))+1)+dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)[e.findtext('pitch/step')]+int(e.findtext('pitch/alter', '0'))
                ties = {t.get('type') for t in e.findall('tie')}
                if 'stop' in ties:
                    held[p][1] = begin+length
                else:
                    held[p] = [begin, begin+length, p]
                    heard.append(held[p])
            if e.find('chord') is None:
                at += length
        assert at == (bar+1)*BAR
    assert sorted(map(tuple, heard)) == sorted((g['start'], g['end'], p) for g in grips for p in g['pitches'])


def test_it_can_be_drawn():
    pytest.importorskip('verovio')
    score = song()
    pages = notation.render_pages(piano.two_staves(notation.engrave(score, 'Song'), piano.left_hand(score), 0))
    assert len(pages) == 1 and 'class="grpSym"' in pages[0]

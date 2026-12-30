import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/melody_studio')]
import notation
from musicsheet import sung_words

VOCAB = dict(zip(['<pad>', 'a', 'i', 'o', 'm', 's'], range(6)))


def alignment(words):
    """words: (text, confidence, [(time, phones), ...])"""
    out = dict(words=[], syllables=[])
    for text, sure, sung in words:
        first = len(out['syllables'])
        out['syllables'] += [dict(nucleus_s=t, phones=p) for t, p in sung]
        out['words'].append(dict(text=text, asr_start_s=sung[0][0]-.1, asr_end_s=sung[-1][0]+.1, asr_confidence=sure,
                                 syllables=list(range(first, len(out['syllables'])))))
    return out


def notes(*starts, midi=None):
    return [dict(start_s=s, end_s=e, midi=m) for s, e, m in
            zip(starts, [*starts[1:], starts[-1]+.4], midi or range(60, 60+len(starts)))]


def test_words_split_where_they_are_sung():
    assert sung_words.pieces('나무', 2) == ['나', '무']
    assert sung_words.pieces('table', 1) == ['table']
    assert len(sung_words.pieces('banana', 3)) == 3
    for word, n in (('banana', 3), ('window', 2), ('river', 2)):
        assert ''.join(sung_words.pieces(word, n)) == word


def test_each_note_gets_its_syllable_and_held_notes_say_so():
    read = alignment([('window', .9, [(1.05, None), (1.55, None)]), ('sun', .9, [(2.55, None)])])
    lyrics = [n.get('lyric') for n in sung_words.attach(notes(1., 1.5, 2., 2.5), read)]
    assert [x.get('syllabic') for x in lyrics] == ['begin', 'end', None, 'single']
    assert lyrics[2] == dict(held=True)


def test_unheard_stretch_stays_blank():
    read = alignment([('sun', .9, [(1.05, None)])])
    assert ['lyric' in n for n in sung_words.attach(notes(1., 9.), read)] == [True, True]
    far = [dict(start_s=1., end_s=1.4, midi=60), dict(start_s=9., end_s=9.4, midi=64)]
    assert ['lyric' in n for n in sung_words.attach(far, read)] == [True, False]
    assert sung_words.attach(notes(1.), dict(words=[], syllables=[])) == notes(1.)
    assert sung_words.attach([], read) == []


def test_sound_decides_when_times_are_off():
    times = np.arange(0, 4, .02)
    probs = np.full((len(times), len(VOCAB)), .001, 'f4')
    for at, phone in ((1.1, 'a'), (1.6, 'i'), (2.1, 'o')):
        probs[abs(times-at) < .06, VOCAB[phone]] = .9
    # "i" is timed right between notes one and two, "o" right between two and three
    U = sung_words.units(alignment([('mi', .9, [(1.32, ['m', 'i'])]), ('so', .9, [(1.82, ['s', 'o'])])]))
    starts = [1., 1.5, 2.]
    assert sung_words.match(starts, U, sung_words.sound_cost(starts, U, times, probs, VOCAB)) == [-1, 0, 1]


def score(lyrics):
    return dict(bpm=120, phase=0., fifths=0, contexts=[], notes=[
        dict(id=f'n{i}', start=i*24, end=i*24+24, pitch=69+i, velocity=80, **({'lyric': x} if x else {})) for i, x in enumerate(lyrics)])


def test_syllables_reach_the_sheet():
    xml = notation.engrave(score([dict(text='win', syllabic='begin'), dict(text='dow', syllabic='end'), dict(held=True), None]), 'x')
    sung = ET.fromstring(xml).findall('.//note/lyric')
    assert [(x.findtext('syllabic'), x.findtext('text'), x.find('extend') is not None) for x in sung] == [('begin', 'win', False), ('end', 'dow', True)]
    for note in ET.fromstring(xml).findall('.//note'):      # MusicXML order: beams come before lyrics
        tags = [x.tag for x in note]
        assert 'lyric' not in tags or tags.index('lyric') > max(i for i, t in enumerate(tags) if t == 'beam')


def test_korean_syllables_have_no_hyphens():
    xml = notation.engrave(score([dict(text='나', syllabic='begin'), dict(text='무', syllabic='end')]), 'x')
    assert [x.text for x in ET.fromstring(xml).findall('.//syllabic')] == ['single', 'single']


def test_marks_and_labels_are_not_repeated():
    notes = score([None]*4)['notes']
    for note, velocity in zip(notes, (80, 82, 95, 96)):
        note['velocity'] = velocity
    root = ET.fromstring(notation.engrave(dict(score([]), notes=notes), 'x'))
    assert [mark[0].tag for mark in root.findall('.//dynamics')] == ['mf', 'f']
    assert root.find('.//part-abbreviation') is None and root.find('.//part-name').get('print-object') == 'no'


def test_bad_syllables_are_refused():
    for bad in ('la', dict(text=''), dict(text='x'*41, syllabic='single'), dict(text='la', syllabic='loud'), dict(text='a\nb', syllabic='single')):
        with pytest.raises(ValueError):
            notation.validate(score([bad])['notes'])


def test_the_reading_that_fits_the_sound_wins():
    times = np.arange(0, 4, .02)
    probs = np.full((len(times), len(VOCAB)), .001, 'f4')
    for at, phone in ((1., 'a'), (1.5, 'i'), (2.5, 'o')):
        probs[abs(times-at) < .06, VOCAB[phone]] = .9
    first = alignment([('ma', .6, [(1., ['m', 'a'])]), ('mi', .6, [(1.5, ['m', 'i'])]), ('ma', .6, [(2.5, ['m', 'a'])])])
    second = alignment([('so', .6, [(1., ['s', 'o'])]), ('so', .6, [(2.5, ['s', 'o'])])])
    chosen = sung_words.choose([first, second], times, probs, VOCAB)
    assert [w['text'] for w in chosen['words']] == ['ma', 'mi', 'so']
    assert [chosen['syllables'][w['syllables'][0]]['word_index'] for w in chosen['words']] == [0, 1, 2]
    assert sung_words.choose([], times, probs, VOCAB) == dict(words=[], syllables=[])


def test_looping_phrases_lose():
    times = np.arange(0, 3, .02)
    probs = np.full((len(times), len(VOCAB)), .05, 'f4')
    loop = alignment([('ma', .9, [(1., ['m', 'a'])])])
    loop['words'][0].update(phrase_logprob=-.1, phrase_repetition=9.)
    calm = alignment([('mi', .9, [(1., ['m', 'i'])])])
    calm['words'][0].update(phrase_logprob=-.1, phrase_repetition=1.2)
    assert [w['text'] for w in sung_words.choose([loop, calm], times, probs, VOCAB)['words']] == ['mi']


def test_pasted_lyrics_follow_the_singing():
    times = np.arange(0, 8, .02)
    probs = np.full((len(times), len(VOCAB)), .002, 'f4')
    probs[:, 0] = .9
    for at, phone in ((1., 'm'), (1.1, 'a'), (1.5, 's'), (1.6, 'i'), (5., 'm'), (5.1, 'o')):
        probs[abs(times-at) < .04] = .002
        probs[abs(times-at) < .04, VOCAB[phone]] = .95
    spell = dict(ma=['m', 'a'], si=['s', 'i'], mo=['m', 'o'])
    words = sung_words.read_text('[Chorus]\nMa, si\n(x2) mo!', lambda w: spell.get(w.lower(), []))
    assert [w['text'] for w in words] == ['Ma', 'si', 'mo']
    sung = sung_words.sing(words, times, probs, VOCAB)
    assert [w['text'] for w in sung['words']] == ['Ma', 'si', 'mo']
    assert np.allclose([s['nucleus_s'] for s in sung['syllables']], [1.1, 1.6, 5.1], atol=.05)
    assert [u['text'] for u in sung_words.units(sung)] == ['Ma', 'si', 'mo']


def test_lyrics_of_another_song_are_refused():
    times = np.arange(0, 4, .02)
    probs = np.full((len(times), len(VOCAB)), .1, 'f4')
    heard = alignment([('sun', .9, [(1., ['s', 'a'])]), ('moon', .9, [(2., ['m', 'o'])])])
    assert sung_words.follow('river road stone', lambda w: ['m', 'a'], times, probs, VOCAB, heard) is None


def test_upload_keeps_lyrics_apart_from_the_recording(tmp_path, monkeypatch):
    import io
    import json
    import types
    import server
    seen = []
    monkeypatch.setattr(server, 'check_backend', lambda: None)
    monkeypatch.setattr(server, 'worker', types.SimpleNamespace(submit=lambda *a: seen.append(a)))
    monkeypatch.setattr(server.subprocess, 'run', lambda *a, **k: types.SimpleNamespace(returncode=0,
        stdout=json.dumps(dict(streams=[dict(codec_name='mp3')], format=dict(duration='3')))))
    words = '나무\nwindow'.encode()
    class Request(server.Handler):
        def __init__(self, body, size):
            self.headers, self.rfile = {'Content-Length': str(len(body))}, io.BytesIO(body)
            self.server = types.SimpleNamespace(store=tmp_path)
            self.upload(dict(name=['a.mp3'], language=['ko'], lyrics=[str(size)]))
        def obj(self, value, code=200):
            self.answer = value, code
    info, code = Request(words+b'ID3sound', len(words)).answer
    assert code == 202 and len(seen) == 1
    assert (tmp_path/info['id']/'lyrics.txt').read_text(encoding='utf-8') == '나무\nwindow'
    assert (tmp_path/info['id']/'original.mp3').read_bytes() == b'ID3sound'
    info, _ = Request(b'ID3sound', 0).answer
    assert not (tmp_path/info['id']/'lyrics.txt').exists()
    with pytest.raises(ValueError):
        Request(b'ID3', 90000)

import json
from pathlib import Path
import subprocess
import sys
from time import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/melody_studio')]
pytest.importorskip('verovio')
pytest.importorskip('starlette')
pytest.importorskip('httpx')
from starlette.testclient import TestClient
import public_site as P

WORDS = 'la da na'.encode()


def score(job, status):
    status('Listening')
    assert (job/'original.mp3').stat().st_size and (job/'lyrics.txt').read_text() == 'la da na'
    return dict(bpm=120, phase=0., fifths=0, contexts=[], duration=12., chords=[[0, 0, 'major']],
                notes=[dict(id='n0', start=0, end=48, pitch=69, velocity=80)])


@pytest.fixture(scope='module')
def sound(tmp_path_factory):
    path = tmp_path_factory.mktemp('sound')/'a.wav'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=440:d=12', str(path)], check=True)
    return path.read_bytes()


def visit(songs, address='203.0.113.5'):
    return TestClient(P.site(songs), client=(address, 1))


def add(client, sound, name='My song.wav', **query):
    return client.post('/songs', params=dict(language='en', name=name, lyrics=len(WORDS), **query), content=WORDS+sound)


def test_a_song_becomes_a_sheet_and_is_then_deleted(sound):
    store, started = {}, []
    client = visit(P.Songs(store, started.append))
    assert client.get('/').status_code == 200 and client.get('/songs').json()['public']
    r = add(client, sound)
    song = r.json()['id']
    assert r.status_code == 202 and started == [song] and client.get('/songs/'+song).json()['status'] == 'queued'
    assert client.get(f'/songs/{song}/pdf').status_code == 404
    P.write_sheet(store, song, run=score)
    state = client.get('/songs/'+song).json()
    assert state['status'] == 'ready' and state['title'] == 'My song'
    assert client.get(f'/songs/{song}/pdf').content.startswith(b'%PDF')
    assert client.get(f'/songs/{song}/mid').content.startswith(b'MThd')
    assert b'<score-partwise' in client.get(f'/songs/{song}/musicxml').content
    assert len(client.get(f'/songs/{song}/pages').json()) == 1
    assert song+'/recording' not in store                     # the song itself is gone
    for path in (f'/songs/{song}/recording', '/songs/today', '/songs/open', '/songs/'+'0'*32, '/server.py'):
        assert client.get(path).status_code == 404, path
    P.forget(store)
    assert song in store
    P.forget(store, time()+P.KEEP+1)
    assert not [k for k in store if k.startswith(song)]


def test_limits(sound, monkeypatch):
    store = {}
    songs = P.Songs(store, lambda song: None, per_day=4, per_visitor=2)
    first, neighbour = visit(songs, '2001:db8::1'), visit(songs, '2001:db8::2')
    assert [add(c, sound).status_code for c in (first, neighbour, first)] == [202, 202, 429]
    assert '2001:db8' not in json.dumps(store['today'])
    monkeypatch.setattr(P, 'MAX_WAITING', 2)
    other = visit(songs)
    assert add(other, sound).status_code == 503
    assert [other.get('/songs/'+s).json()['ahead'] for s in store['open']] == [0, 1]
    monkeypatch.setattr(P, 'MAX_WAITING', 10)
    assert [add(other, sound).status_code for _ in range(2)] == [202, 202]
    assert add(visit(songs, '198.51.100.7'), sound).status_code == 503
    store['today'] = dict(store['today'], day='2020-01-01')
    assert add(first, sound).status_code == 202


def test_bad_uploads_cost_nothing(sound):
    store = {}
    client = visit(P.Songs(store, lambda song: 1/0))
    playlist = b'#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n'
    for body in (b'not audio', playlist, b'x'):
        assert client.post('/songs?language=en', content=body).status_code == 400
    assert client.post('/songs?language=fr', content=b'x').status_code == 400
    assert client.post('/songs?language=en&lyrics=nine', content=b'x').status_code == 400
    assert not store


def test_a_failure_is_told(sound):
    store = {}
    client = visit(P.Songs(store, lambda song: None))
    song = add(client, sound).json()['id']
    P.write_sheet(store, song, run=lambda job, status: 1/0)
    assert client.get('/songs/'+song).json()['status'] == 'failed' and song+'/recording' not in store
    lost = add(client, sound).json()['id']
    store[lost] = dict(store[lost], status='working', queued_at=time()-P.GIVE_UP-1)      # its machine vanished
    assert client.get('/songs/'+lost).json()['status'] == 'failed'

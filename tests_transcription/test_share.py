import http.client
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/melody_studio')]
pytest.importorskip('verovio')
import share
import server as studio


def fake(job):
    studio.update(job, status='working', stage='Listening')
    score = dict(bpm=120, phase=0., fifths=0, contexts=[], duration=12., chords=[[0, 0, 'major']],
                 notes=[dict(id='n0', start=0, end=48, pitch=69, velocity=80)])
    studio.commit(job, 0, score, studio.read(job/'info.json')['title'])
    studio.update(job, status='ready', stage='')


@pytest.fixture
def site(tmp_path):
    server = share.make_server(tmp_path/'store', 'long enough', 0, process=fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host = f'127.0.0.1:{server.server_port}'
    cookie = {}

    def call(method, path, body=None, origin='http://'+host, **headers):
        c = http.client.HTTPConnection(host, timeout=60)
        c.request(method, path, body, {**({'Origin': origin} if method == 'POST' else {}), **cookie, **headers})
        r = c.getresponse()
        data = r.read()
        if r.getheader('Set-Cookie'):
            cookie['Cookie'] = r.getheader('Set-Cookie').split(';')[0]
        return r.status, json.loads(data) if 'json' in r.getheader('Content-Type') else data
    call.server = server
    yield call
    server.shutdown()
    server.server_close()


def sound(path, seconds=12):
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'sine=440:d={seconds}', str(path)], check=True)
    return path.read_bytes()


def test_nothing_without_the_password(site):
    assert site('GET', '/')[0] == 200
    assert site('GET', '/songs')[0] == 401
    assert site('POST', '/songs?language=en', b'x')[0] == 401
    assert site('GET', '/songs/'+'a'*32)[0] == 401
    assert site('POST', '/login', 'long enough', origin='http://elsewhere.example')[0] == 403
    assert [site('POST', '/login', 'wrong')[0] for _ in range(21)] == [403]*20+[429]


def test_a_song_becomes_a_sheet(site, tmp_path):
    assert site('POST', '/login', 'long enough')[0] == 200
    words = 'la da na'.encode()
    code, song = site('POST', f'/songs?language=en&name=My%20song.wav&lyrics={len(words)}', words+sound(tmp_path/'a.wav'))
    assert code == 202 and song['title'] == 'My song' and song['status'] == 'queued'
    job = site.server.queue.store/song['id']
    assert (job/'lyrics.txt').read_text() == 'la da na' and not (job/'upload').exists()
    assert site('GET', f"/songs/{song['id']}/pdf")[0] == 404
    site.server.queue.step()
    assert site('GET', '/songs/'+song['id'])[1]['status'] == 'ready'
    assert site('GET', f"/songs/{song['id']}/pdf")[1].startswith(b'%PDF')
    assert len(site('GET', f"/songs/{song['id']}/pages")[1]) == 1
    # the studio's own files and other people's songs are not reachable
    assert {site('GET', p)[0] for p in ('/api/projects', f"/songs/{song['id']}/original.mp3", '/songs/'+'0'*32, '/..%2fserver.py')} == {404}


def test_bad_files_leave_nothing_behind(site, tmp_path):
    site('POST', '/login', 'long enough')
    playlist = b'#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n'
    for body in (b'not audio', playlist, sound(tmp_path/'s.wav', 3)):
        assert site('POST', '/songs?language=en', body)[0] == 400
    assert site('POST', '/songs?language=fr', b'x')[0] == 400
    assert not list(site.server.queue.store.iterdir())


def test_the_line_has_an_end_and_old_songs_go(site, tmp_path, monkeypatch):
    queue = site.server.queue
    jobs = []
    for i in range(2):
        job = queue.store/f'{i:032x}'
        job.mkdir()
        studio.write(job/'info.json', dict(id=job.name, title='x', status='ready' if i else 'queued', queued_at=0))
        (tmp_path/'work'/job.name).mkdir(parents=True)
        jobs.append(job)
    share.forget(queue.store, tmp_path/'work')
    assert [j.exists() for j in jobs] == [True, False]        # a waiting song is never deleted
    assert [(tmp_path/'work'/j.name).exists() for j in jobs] == [True, False]
    monkeypatch.setattr(share, 'MAX_WAITING', 1)
    queue.add(jobs[0])
    with pytest.raises(share.Refused):
        queue.reserve()


def test_without_a_password_only_this_computer_gets_in(tmp_path):
    server = share.make_server(tmp_path/'store', None, 0, process=fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for host, code in ((f'127.0.0.1:{server.server_port}', 200), (f'localhost:{server.server_port}', 200), ('songs.example', 403)):
            c = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=20)
            c.request('GET', '/songs', headers={'Host': host})
            assert c.getresponse().status == code
    finally:
        server.shutdown()
        server.server_close()

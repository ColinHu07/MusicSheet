"""The upload page as a public website: anyone adds a song, a graphics card somewhere else writes the sheet.

This file knows nothing about the host. It needs a store (a dictionary that outlives the process) and a function
that starts the transcription of a song; cloud/modal_app.py supplies both. Every song costs money, so songs are
counted per visitor and per day before anything is started.
"""
from datetime import datetime, timezone
import hashlib
from ipaddress import ip_address, ip_network
from pathlib import Path
import re
import secrets
import shutil
import tempfile
import threading
from time import time
from uuid import uuid4

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from share import FILES, KEEP, MAX_UPLOAD, PAGE, SECURITY, Refused, to_mp3
import server as studio

MAX_WAITING = 10
GIVE_UP = 3600                            # a song that is not done after this long will not be
KINDS = {'pdf': 'application/pdf', 'musicxml': 'application/vnd.recordare.musicxml+xml', 'mid': 'audio/midi'}


def visitor(address, salt):
    """A name for one visitor that cannot be turned back into an address once the day's salt is gone."""
    try:
        ip = ip_address(address)
        if ip.version == 6:               # one household has a whole /64
            ip = ip_network(f'{ip}/64', strict=False).network_address
    except ValueError:
        ip = 'unknown'
    return hashlib.sha256(f'{salt}{ip}'.encode()).hexdigest()[:16]


class Songs:
    """The songs in the store: what is known of each under its id, its files under id/kind."""

    def __init__(self, store, start, per_day=40, per_visitor=3):
        self.store, self.start, self.per_day, self.per_visitor = store, start, per_day, per_visitor
        self.guard = threading.Lock()     # one web process counts, so a lock is enough

    def info(self, song):
        info = self.store.get(song) if re.fullmatch('[0-9a-f]{32}', song) else None
        if info and info['status'] in ('queued', 'working') and time()-info['queued_at'] > GIVE_UP:
            info = dict(info, status='failed')
        return info

    def waiting(self):
        """Ids of the songs that have not been started, oldest first."""
        return [s for s in self.store.get('open', []) if (self.info(s) or {}).get('status') == 'queued']

    def today(self):
        day = datetime.now(timezone.utc).date().isoformat()
        count = self.store.get('today')
        return count if count and count['day'] == day else dict(day=day, salt=secrets.token_hex(16), total=0, visitors={})

    def room(self, address):
        """Refuse a song that is over a limit. Returns today's count and the visitor's name in it."""
        count = self.today()
        who = visitor(address, count['salt'])
        if count['total'] >= self.per_day:
            raise Refused('The site has made all the sheets it can for today. Please come back tomorrow.', 503)
        if count['visitors'].get(who, 0) >= self.per_visitor:
            raise Refused(f'You can make {self.per_visitor} sheets a day. Please come back tomorrow.', 429)
        if len(self.waiting()) >= MAX_WAITING:
            raise Refused('Too many songs are waiting. Please try again later.', 503)
        return count, who

    def add(self, address, title, language, lyrics, recording, duration):
        song = uuid4().hex
        info = dict(id=song, title=title, language=language, status='queued', stage='', queued_at=time(), duration_s=duration)
        with self.guard:
            count, who = self.room(address)
            count['total'] += 1
            count['visitors'][who] = count['visitors'].get(who, 0)+1
            self.store['today'] = count
            self.store[song+'/recording'] = dict(mp3=recording, lyrics=lyrics)
            self.store[song] = info
            self.store['open'] = self.waiting()+[song]
        try:
            self.start(song)
        except Exception:
            self.store[song] = dict(info, status='failed')
            self.store.pop(song+'/recording', None)
            raise
        return info

    def state(self, song):
        info = self.info(song)
        if not info:
            raise Refused('Not found.', 404)
        out = {k: info[k] for k in ('id', 'title', 'status', 'stage', 'duration_s', 'note') if k in info}
        if info['status'] == 'queued':
            waiting = self.waiting()
            out['ahead'] = waiting.index(song) if song in waiting else 0
        if info['status'] == 'failed':
            out['error'] = 'This song could not be turned into a sheet.'
        return out

    def file(self, song, kind):
        if (self.info(song) or {}).get('status') != 'ready':
            raise Refused('Not found.', 404)
        data = self.store.get(f'{song}/{kind}')
        if data is None:
            raise Refused('Not found.', 404)
        return data


def forget(store, now=None):
    """Delete songs older than a day."""
    now = now or time()
    for key in list(store.keys()):
        if re.fullmatch('[0-9a-f]{32}', key):
            info = store.get(key)
            if info and now-info['queued_at'] > KEEP:
                for name in [key+'/recording', key+'/pages', *(f'{key}/{kind}' for kind in KINDS), key]:
                    store.pop(name, None)


def write_sheet(store, song, run=None):
    """Transcribe one song. Runs beside the graphics card; the site only reads what this leaves in the store."""
    info = store.get(song)
    recording = store.get(song+'/recording')
    if not info or not recording:
        return
    def report(**changes):
        info.update(changes)
        store[song] = info
    job = Path(tempfile.mkdtemp(prefix='song'))/song
    work = studio.ROOT/'data/melody_studio'/song
    try:
        report(status='working', stage='Starting', started_at=time())
        shutil.rmtree(work, ignore_errors=True)       # left by a machine that was taken away halfway
        job.mkdir()
        (job/'original.mp3').write_bytes(recording['mp3'])
        if recording['lyrics']:
            (job/'lyrics.txt').write_text(recording['lyrics'], encoding='utf-8')
        studio.write(job/'info.json', info)
        score = (run or studio.run_job)(job, lambda stage: report(stage=stage))
        studio.commit(job, 0, score, info['title'])
        pages = studio.pages(job/'r0')
        store[song+'/pages'] = pages
        store[song+'/pdf'] = studio.pdf(pages, info['title'])
        store[song+'/musicxml'] = studio.score_xml(job/'r0').encode()
        store[song+'/mid'] = (job/'r0/score.mid').read_bytes()
        report(status='ready', stage='', finished_at=time(), note=score.get('lyrics_note', ''))
    except Exception as error:
        print(f'{type(error).__name__}: {error}', flush=True)
        log = job/'pipeline.log'
        if log.is_file():
            print(log.read_text(encoding='utf-8', errors='replace')[-6000:], flush=True)
        report(status='failed', stage='')
    finally:
        store.pop(song+'/recording', None)            # nobody needs the song any more
        for folder in (work, job.parent):
            shutil.rmtree(folder, ignore_errors=True)


def site(songs):
    def answer(data, code=200):
        return JSONResponse(data, code, headers=SECURITY)

    def page(request):
        name, mime = FILES[request.url.path]
        return Response((PAGE/name).read_bytes(), headers={**SECURITY, 'Content-Type': mime})

    def hello(request):
        return answer(dict(public=True, per_visitor=songs.per_visitor))

    def state(request):
        return answer(songs.state(request.path_params['song']))

    def file(request):
        song, kind = request.path_params['song'], request.path_params['kind']
        if kind == 'pages':
            return answer(songs.file(song, kind))
        if kind not in KINDS:
            raise Refused('Not found.', 404)
        return Response(songs.file(song, kind), headers={**SECURITY, 'Content-Type': KINDS[kind],
                        'Content-Disposition': f'attachment; filename="sheet.{kind}"'})

    async def upload(request):
        query = request.query_params
        language = query.get('language')
        if language not in ('ko', 'en'):
            raise Refused('Choose Korean or English.')
        length, words = int(request.headers.get('Content-Length') or 0), int(query.get('lyrics', '0'))
        if not 0 < length <= MAX_UPLOAD:
            raise Refused(f'Choose a file up to {MAX_UPLOAD >> 20} MB.', 413)
        if not 0 <= words <= min(studio.MAX_LYRICS, length-1):
            raise Refused('These lyrics are too long.')
        title = Path(query.get('name', 'Untitled')).stem.strip()[:120] or 'Untitled'
        address = request.client.host if request.client else ''
        await run_in_threadpool(songs.room, address)
        with tempfile.TemporaryDirectory() as temp:
            source, recording = Path(temp)/'upload', Path(temp)/'song.mp3'
            got, lyrics = 0, b''
            with source.open('wb') as f:
                async for chunk in request.stream():
                    got += len(chunk)
                    if got > length:
                        raise Refused('The upload was interrupted.')
                    missing = words-len(lyrics)
                    lyrics += chunk[:missing] if missing else b''
                    f.write(chunk[missing:])
            if got != length:
                raise Refused('The upload was interrupted.')
            text = lyrics.decode('utf-8').strip()
            duration = await run_in_threadpool(to_mp3, source, recording)
            info = await run_in_threadpool(songs.add, address, title, language, text, recording.read_bytes(), duration)
        return answer(songs_state(info), 202)

    def songs_state(info):
        return {k: info[k] for k in ('id', 'title', 'status', 'stage', 'duration_s')}

    def refused(request, error):
        return answer({'error': str(error)}, error.code)

    def unclear(request, error):
        return answer({'error': 'That request was not understood.'}, 400)

    def missing(request, error):
        return answer({'error': 'Not found.'}, error.status_code)

    def broken(request, error):
        return answer({'error': 'Something went wrong.'}, 500)

    one = '/songs/{song:str}'
    return Starlette(routes=[*(Route(path, page) for path in FILES), Route('/songs', hello), Route('/songs', upload, methods=['POST']),
                             Route(one, state), Route(one+'/{kind:str}', file)],
                     exception_handlers={Refused: refused, ValueError: unclear, 404: missing, 405: missing, 500: broken})

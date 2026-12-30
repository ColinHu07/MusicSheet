"""A small upload page for other people: one song in, one sheet out.

python scripts/melody_studio/share.py --only-here                    no password, for this computer alone
python scripts/melody_studio/share.py --password-file password.txt   for other people

It listens on this computer only. Reaching it from outside needs a tunnel, which is never started here.
Visitors see only the songs they uploaded, and songs are deleted after a day.
"""
import argparse
from collections import deque
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
from time import sleep, time
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import server as studio

PAGE=Path(__file__).parent/'share'
FILES={'/':('index.html','text/html; charset=utf-8'),'/share.js':('share.js','text/javascript; charset=utf-8'),
       '/share.css':('share.css','text/css; charset=utf-8')}
MAX_UPLOAD=80*1024*1024
MAX_SECONDS=8*60
MAX_WAITING=10
KEEP=24*3600
# Only plain audio containers: playlists could make ffmpeg open other files or addresses.
CONTAINERS='mp3,wav,flac,ogg,mov,mp4,m4a,aac,aiff,matroska,webm'
INPUT=['-protocol_whitelist','file','-format_whitelist',CONTAINERS]
SECURITY={'Content-Security-Policy':"default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
          'Referrer-Policy':'no-referrer','X-Content-Type-Options':'nosniff','Cache-Control':'no-store'}


class Refused(Exception):
    def __init__(self,message,code=400):
        super().__init__(message)
        self.code=code


def to_mp3(source,dest):
    """Check an upload and turn it into the MP3 that the transcription expects. Returns its length."""
    probe=subprocess.run(['ffprobe','-v','error',*INPUT,'-select_streams','a:0','-show_entries',
        'stream=codec_type:format=duration','-of','json',str(source)],capture_output=True,timeout=45)
    data=json.loads(probe.stdout) if not probe.returncode else {}
    if not data.get('streams'):raise Refused('This file has no audio we can read. Try MP3, WAV, M4A, FLAC or OGG.')
    try:
        subprocess.run(['ffmpeg','-v','error','-nostdin',*INPUT,'-i',str(source),'-map','0:a:0','-map_metadata','-1',
            '-t',str(MAX_SECONDS+1),'-ar','44100','-ac','2','-b:a','256k','-f','mp3',str(dest)],
            check=True,capture_output=True,timeout=180)
    except subprocess.SubprocessError:
        raise Refused('This file could not be read to the end.') from None
    duration=studio.clip_duration(dest)
    if not duration or duration<10:raise Refused('Choose a recording of at least 10 seconds.')
    if duration>MAX_SECONDS:raise Refused(f'Choose a song of up to {MAX_SECONDS//60} minutes.')
    return duration


def running(names):
    """Whether one of these programs is open (Windows only)."""
    if not names:return False
    try:listing=subprocess.run(['tasklist','/fo','csv','/nh'],capture_output=True,text=True,errors='replace',timeout=30).stdout.casefold()
    except (OSError,subprocess.SubprocessError):return False
    return any(f'"{name.casefold()}"' in listing for name in names)


class Queue:
    """Songs are done one at a time, in order, and not while a listed program is open."""
    def __init__(self,store,pause_for=(),process=None):
        self.store,self.pause_for,self.process=store,pause_for,process or studio.process
        self.jobs=deque()
        self.change=threading.Condition()
        self.current=None
        self.paused=False

    def reserve(self):
        with self.change:
            if len(self.jobs)>=MAX_WAITING:raise Refused('Too many songs are waiting. Please try again later.',503)

    def add(self,job):
        with self.change:
            self.jobs.append(job)
            self.change.notify()

    def ahead(self,job):
        with self.change:
            return self.jobs.index(job)+(self.current is not None) if job in self.jobs else 0

    def step(self,wait=20):
        with self.change:
            while not self.jobs:self.change.wait()
        while running(self.pause_for):
            self.paused=True
            sleep(wait)
        self.paused=False
        with self.change:self.current=self.jobs.popleft()
        try:self.process(self.current)
        except Exception as error:print(f'{self.current.name}: {error}',flush=True)
        finally:
            with self.change:self.current=None

    def run(self):
        while True:self.step()


def forget(store,work,now=None):
    """Delete songs older than a day, with everything made from them. Only ids in this page's own store."""
    now=now or time()
    for path in store.glob('*/info.json'):
        job=path.parent
        info=studio.read(path)
        if re.fullmatch('[0-9a-f]{32}',job.name) and info['status'] in ('ready','failed') and now-info.get('queued_at',now)>KEEP:
            for folder in (work/job.name,job):
                if folder.is_dir():shutil.rmtree(folder,ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    timeout=60

    def log_message(self,*args):
        pass                              # song ids act as keys, so addresses are not logged

    def reply(self,data,mime,code=200,extra=()):
        self.send_response(code)
        for k,v in {**SECURITY,'Content-Type':mime,'Content-Length':str(len(data)),**dict(extra)}.items():self.send_header(k,v)
        self.end_headers()
        self.wfile.write(data)

    def obj(self,data,code=200,extra=()):
        self.reply(json.dumps(data,ensure_ascii=False).encode(),'application/json; charset=utf-8',code,extra)

    def token(self):
        return hmac.new(self.server.key,self.server.password.encode(),hashlib.sha256).hexdigest()

    def inside(self):
        if self.server.password is None:return True
        cookie=re.search(r'(?:^|;\s*)sheet=([0-9a-f]{64})(?:;|$)',self.headers.get('Cookie',''))
        return bool(cookie) and hmac.compare_digest(cookie[1],self.token())

    def login(self):
        tries=self.server.tries
        with self.server.guard:
            while tries and time()-tries[0]>60:tries.popleft()
            if len(tries)>=20:raise Refused('Too many attempts. Wait a minute.',429)
        given=self.body(1000)
        if not hmac.compare_digest(given,self.server.password.encode()):
            with self.server.guard:tries.append(time())
            raise Refused('That password is not right.',403)
        secure='' if self.headers.get('Host','').split(':')[0] in ('127.0.0.1','localhost') else '; Secure'
        self.obj({},extra={'Set-Cookie':f'sheet={self.token()}; Path=/; HttpOnly; SameSite=Strict; Max-Age=2592000{secure}'})

    def body(self,limit):
        length=int(self.headers.get('Content-Length') or 0)
        if not 0<length<=limit:raise Refused('That is too large or empty.',413)
        return self.rfile.read(length)

    def route(self):
        url=urlsplit(self.path)
        path=url.path
        here=(f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
        if self.server.password is None and self.headers.get('Host') not in here:
            raise Refused('This page only works on the computer it runs on.',403)
        if self.command=='POST' and urlsplit(self.headers.get('Origin') or '').netloc!=self.headers.get('Host'):
            raise Refused('Open the page itself to do this.',403)
        if self.command=='GET' and path in FILES:
            name,mime=FILES[path]
            return self.reply((PAGE/name).read_bytes(),mime)
        if self.command=='POST' and path=='/login' and self.server.password is not None:return self.login()
        if not self.inside():raise Refused('Enter the password first.',401)
        if self.command=='GET' and path=='/songs':return self.obj({})
        if self.command=='POST' and path=='/songs':return self.upload(parse_qs(url.query))
        found=re.fullmatch(r'/songs/([0-9a-f]{32})(?:/(pages|pdf|musicxml|mid))?',path)
        if not found or self.command!='GET':raise FileNotFoundError
        job=self.server.queue.store/found[1]
        info=studio.read(job/'info.json')
        if not found[2]:return self.obj(self.state(job,info))
        if info['status']!='ready':raise FileNotFoundError
        self.sheet(job/'r0',info,found[2])

    def state(self,job,info):
        queue=self.server.queue
        out={k:info[k] for k in ('id','title','status','stage','duration_s') if k in info}
        if info['status']=='queued':out.update(ahead=queue.ahead(job),paused=queue.paused)
        if info['status']=='failed':out['error']='This song could not be turned into a sheet.'
        if info['status']=='ready':out['note']=studio.read(job/'r0/score.json').get('lyrics_note','')
        return out

    def sheet(self,folder,info,kind):
        with studio.lock:
            if kind=='pages':return self.obj(studio.pages(folder))
            if kind=='pdf':data=studio.pdf(studio.pages(folder),info['title'])
            elif kind=='mid':data=(folder/'score.mid').read_bytes()
            else:data=studio.score_xml(folder).encode()
        mime={'pdf':'application/pdf','mid':'audio/midi','musicxml':'application/vnd.recordare.musicxml+xml'}[kind]
        self.reply(data,mime,extra={'Content-Disposition':f'attachment; filename="sheet.{kind}"'})

    def upload(self,query):
        queue=self.server.queue
        queue.reserve()
        language=query.get('language',[''])[0]
        if language not in ('ko','en'):raise Refused('Choose Korean or English.')
        length=int(self.headers.get('Content-Length') or 0)
        words=int(query.get('lyrics',['0'])[0])
        if not 0<length<=MAX_UPLOAD:raise Refused(f'Choose a file up to {MAX_UPLOAD>>20} MB.',413)
        if not 0<=words<=min(studio.MAX_LYRICS,length-1):raise Refused('These lyrics are too long.')
        title=Path(query.get('name',['Untitled'])[0]).stem.strip()[:120] or 'Untitled'
        job=queue.store/uuid4().hex
        job.mkdir()
        try:
            text=self.rfile.read(words).decode('utf-8').strip() if words else ''
            if text:(job/'lyrics.txt').write_text(text,encoding='utf-8')
            remaining=length-words
            with (job/'upload').open('wb') as f:
                while remaining:
                    chunk=self.rfile.read(min(262144,remaining))
                    if not chunk:raise Refused('The upload was interrupted.')
                    f.write(chunk)
                    remaining-=len(chunk)
            duration=to_mp3(job/'upload',job/'original.mp3')
            (job/'upload').unlink()
            info=dict(id=job.name,title=title,language=language,status='queued',stage='',queued_at=time(),duration_s=duration)
            studio.write(job/'info.json',info)
            queue.reserve()
        except Exception:
            shutil.rmtree(job,ignore_errors=True)
            raise
        queue.add(job)
        self.obj(self.state(job,info),202)

    def handle_request(self):
        try:self.route()
        except ConnectionError:pass
        except TimeoutError:self.close_connection=True
        except Refused as error:self.fail(str(error),error.code)
        except FileNotFoundError:self.fail('Not found.',404)
        except (ValueError,KeyError,TypeError):self.fail('That request was not understood.',400)
        except Exception as error:
            print(f'{type(error).__name__}: {error}',flush=True)
            self.fail('Something went wrong.',500)

    def fail(self,message,code):
        self.close_connection=True
        try:self.obj({'error':message},code)
        except OSError:pass

    do_GET=do_POST=handle_request


class Server(ThreadingHTTPServer):
    allow_reuse_address=sys.platform!='win32'      # on Windows this would let two servers share one port


def make_server(store,password,port=8790,pause_for=(),process=None):
    if password is not None and len(password)<8:raise SystemExit('Use a password of at least 8 characters.')
    server=Server(('127.0.0.1',port),Handler)
    studio.initialize(store)
    server.daemon_threads=True
    server.password,server.key=password,secrets.token_bytes(32)
    server.guard,server.tries=threading.Lock(),deque()
    server.queue=Queue(store,pause_for,process)
    return server


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8790)
    parser.add_argument('--store',type=Path,default=studio.ROOT/'outputs/melody_share')
    access=parser.add_mutually_exclusive_group(required=True)
    access.add_argument('--password-file',type=Path)
    access.add_argument('--only-here',action='store_true',help='No password; refuses every address but this computer')
    parser.add_argument('--open',action='store_true',help='Open the page in the default browser')
    parser.add_argument('--pause-for',nargs='*',default=[],help='Program names, such as game.exe: no song starts while one is open')
    args=parser.parse_args()
    studio.check_backend()
    password=None if args.only_here else args.password_file.read_text(encoding='utf-8-sig').strip()
    url=f'http://127.0.0.1:{args.port}/'
    try:server=make_server(args.store.resolve(),password,args.port,args.pause_for)
    except OSError:
        if args.open:
            import webbrowser
            print(f'Port {args.port} is in use, so the page is probably running already.',flush=True)
            return webbrowser.open(url)
        raise
    def tidy():
        while True:
            forget(server.queue.store,studio.ROOT/'data/melody_studio')
            sleep(600)
    for job in (tidy,server.queue.run):threading.Thread(target=job,daemon=True).start()
    print(f'The upload page is ready at {url}',flush=True)
    if args.open:
        import webbrowser
        webbrowser.open(url)
    server.serve_forever()


if __name__=='__main__':main()

"""Syllable-first melody: hear where each sung syllable starts, then give every syllable one pitch.

1. A small network reads frozen GAME and ROSVOT features, pitch, spectrum and phone evidence and returns the chance
   that a sung syllable starts at each moment.
2. Its peaks, the vowel peaks of the phone recogniser and the note models' own starts are scored and thinned to a chain.
3. GAME's pitch estimator reads each syllable, and a small scorer chooses between that, the measured pitch and the note models.

Everything is read from audio-derived files that the earlier stages saved. No score, tempo or beat grid is used.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
if __package__:
    from .key import section_scales,scale_at,snap_to_scale,settle_octaves
    from . import rhythm_sense,sheet_sense,sung_words
else:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from musicsheet.key import section_scales,scale_at,snap_to_scale,settle_octaves
    from musicsheet import rhythm_sense,sheet_sense,sung_words

ROOT=Path(__file__).resolve().parents[1]
BACKEND=Path(os.environ.get('MUSICSHEET_BACKEND_ROOT',ROOT))
MODEL=ROOT/'checkpoints/syllable_listener_20261225_v1'
GAME=BACKEND/'models/transcription/GAME_20261117_medium/GAME-1.0.3-medium-onnx'
RATE=100              # frames per second of the merged features
VOWEL_LAG_S=.052      # a vowel peaks this long after its note starts
ROSVOT_LEAD_S=.044    # ROSVOT starts run this early
BIG=('seg','est','ros','mel')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))

# ---- inputs -------------------------------------------------------------------------------------------------------

def merge_clips(work,clips):
    """One 100 Hz table for the whole song from the per-clip features of the ROSVOT and GAME stages."""
    work=Path(work);T=int(round(clips[-1]['crop_end']*RATE));t=np.arange(T)/RATE;out={}
    for c in clips:
        i=np.flatnonzero((t>=c['crop_start']-1e-9)&((t<c['crop_end']-1e-9)|(c is clips[-1])))
        if not len(i):continue
        with np.load(work/'game_medium_vocals'/c['id']/'features.npz') as g,np.load(work/'rosvot_vocals'/c['id']/'features.npz') as r:
            k=np.clip(np.round((t[i]-g['times_s'][0])*RATE).astype(int),0,len(g['times_s'])-1)
            hop=float(r['times_s'][1]-r['times_s'][0]);u=t[i]-float(r['times_s'][0]);j=np.clip(np.round(u/hop).astype(int),0,len(r['times_s'])-1)
            pool=lambda q:np.array([q[max(0,min(int((x-.005)/hop),len(q)-1)):int((x+.005)/hop)+2].max() for x in u])
            part=dict(x_seg=g['x_seg'][k],x_est=g['x_est'][k],ros=r['feat'][j],ros_bd=pool(r['boundary_logits']),ros_wd=pool(r['word_logits']),f0=r['f0'][np.minimum(j,len(r['f0'])-1)])
        for name,v in part.items():
            if name not in out:out[name]=np.zeros((T,)+v.shape[1:],'f4')
            out[name][i]=v
    return dict(out,t0=0.)

def log_mel(wav,rate=16000):
    import librosa
    S=librosa.feature.melspectrogram(y=np.asarray(wav,'f4'),sr=rate,n_fft=512,win_length=400,hop_length=rate//RATE,n_mels=64,fmin=50,fmax=7900)
    return np.log(S.T+1e-6).astype('f4')

def bumps(t,times,w=.02,amp=None):
    o=np.zeros(len(t),'f4')
    for i,x in enumerate(times):
        a=1 if amp is None else amp[i];l,r=np.searchsorted(t,[x-4*w,x+4*w]);o[l:r]=np.maximum(o[l:r],a*np.exp(-.5*((t[l:r]-x)/w)**2))
    return o

def network_inputs(song,m):
    """Feature groups at 50 Hz: large embeddings reduced by a fixed projection, small ones as frame pairs."""
    o=song['frames'];T=len(o['f0']);t=float(o['t0'])+np.arange(T)/RATE;X={'seg':o['x_seg'],'est':o['x_est'],'ros':o['ros']}
    X['bd']=np.stack([np.clip(o['ros_bd'],-12,12)/6,np.clip(o['ros_wd'],-12,12)/6],1)
    q=o['mel'];q=(q-q.mean())/(q.std() or 1);d=np.zeros_like(q);d[2:]=q[2:]-q[:-2];X['mel']=np.c_[q,d*2]
    f=o['f0'];v=f>0;mi=np.where(v,69+12*np.log2(np.maximum(f,1)/440),0);q=mi.copy()
    if v.any():q=np.interp(np.arange(T),np.flatnonzero(v),mi[v])
    dv=lambda k:np.clip(np.r_[np.zeros(k),q[2*k:]-q[:-2*k],np.zeros(k)],-6,6)/3
    c=q-np.round(q);en=o['mel'].max(1);en=(en-en.mean())/(en.std() or 1)
    X['f0']=np.stack([v*1.,dv(2)*v,dv(5)*v,dv(10)*v,np.abs(dv(5))*v,gaussian_filter1d(dv(2)*v,3),c*2*v,(q-np.median(q))/12*v,en,np.r_[0,0,en[2:]-en[:-2]]],1)
    ro,ga=song['rosvot'],song['game'];X['src']=np.stack([bumps(t,[n[k] for n in s]) for s in(ro,ga) for k in('start_s','end_s')],1)
    pt=song['phone_t'];a,b=np.searchsorted(pt,[t[0]-.1,t[-1]+.1]);pt=pt[a:b];pp=song['phone_p'][a:b];P=pp@m['phone_groups'].T
    A=gaussian_filter1d(pp*m['phone_groups'][1],2,axis=0)+1e-4;ch=np.zeros(len(P));z=A/np.linalg.norm(A,axis=1,keepdims=True);ch[4:-4]=1-(z[8:]*z[:-8]).sum(1)
    pk,_=find_peaks(P[:,1],height=.1,distance=3);Q=np.c_[P,gaussian_filter1d(P[:,1],1.5),ch]
    X['pho']=np.c_[np.stack([np.interp(t,pt,Q[:,j]) for j in range(Q.shape[1])],1),bumps(t,pt[pk]),bumps(t,pt[pk]-.05)]
    y=song['syllables'];cf=[.3+.7*x['confidence'] for x in y]
    X['ali']=np.stack([bumps(t,[x['attack_estimate_s'] for x in y],amp=cf),bumps(t,[x['nucleus_s'] for x in y],amp=cf),bumps(t,[x['nucleus_s']-.05 for x in y],amp=cf)],1)
    n=T//2;out={}
    for k,x in X.items():
        x=np.asarray(x,'f4')[:2*n]
        if k in BIG:x=np.clip((x-m[f'pca_{k}_mean'])@m[f'pca_{k}'],-5,5)
        out[k]=(np.c_[x[::2],x[1::2]] if k in('bd','f0','src') else (x[::2]+x[1::2])/2).astype('f4')
    return t[:2*n].reshape(-1,2).mean(1),out

# ---- where syllables start ----------------------------------------------------------------------------------------

def network(use,sizes,h=64):
    import torch.nn as nn
    import torch.nn.functional as F
    class Block(nn.Module):
        def __init__(self,d):
            super().__init__();self.n=nn.LayerNorm(h);self.c=nn.Conv1d(h,h,5,padding=2*d,dilation=d);self.l=nn.Linear(h,h)
        def forward(self,x):return x+self.l(F.gelu(self.c(self.n(x).transpose(1,2)).transpose(1,2)))
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.p=nn.ModuleDict({k:nn.Linear(sizes[k],h) for k in use})
            self.b=nn.Sequential(*[Block(d) for d in(1,2,4,8,1)]);self.o=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,1))
        def forward(self,X):return self.o(self.b(sum(self.p[k](X[k]) for k in use))).squeeze(-1)
    return Net()

def onset_curve(X,m):
    """Chance that a syllable starts, averaged over the networks in m."""
    import torch
    out=[]
    for i in range(int(m['nets'])):
        w={k[len(f'net{i}/'):]:torch.tensor(v) for k,v in m.items() if k.startswith(f'net{i}/')};use=[str(k) for k in m['use']]
        n=network(use,{k:X[k].shape[1] for k in use});n.load_state_dict(w);n.eval()
        with torch.inference_mode():out.append(torch.sigmoid(n({k:torch.tensor(X[k])[None] for k in use}))[0].numpy())
    return np.mean(out,0)

def peaks(t,p,th,gap):
    q=gaussian_filter1d(p,.7);i,_=find_peaks(q,height=th,distance=max(1,round(gap*50)));o=[]
    for j in i:
        d=q[j-1]-2*q[j]+q[j+1];o.append(float(t[j]+.02*np.clip(.5*(q[j-1]-q[j+1])/d if d else 0,-.5,.5)))
    return o

def candidates(song,t,p,m):
    """Possible syllable starts and the evidence for each."""
    v=song['vocal'];vt=v['times_s'];mi=v['rmvpe_midi'];vo=(v['rmvpe_voiced']>.5)&(mi>0);e=np.log(v['rms']+1e-4)
    pt=song['phone_t'];P=song['phone_p']@m['phone_groups'].T;q=gaussian_filter1d(P[:,1],.7);k,_=find_peaks(q,height=.05,distance=3);vp=pt[k]-VOWEL_LAG_S;vh=q[k]
    A=gaussian_filter1d(song['phone_p']*m['phone_groups'][1],2,axis=0)+1e-4;A/=np.linalg.norm(A,axis=1,keepdims=True)
    x=peaks(t,p,.06,.06);inside=lambda a:t[0]<a<t[-1]
    for a in vp:
        if inside(a) and (not x or min(abs(a-b) for b in x)>.07):x.append(float(a))
    ga=[n['start_s'] for n in song['game']];ro=[n['start_s']+ROSVOT_LEAD_S for n in song['rosvot']]
    for a in ga+ro:
        if inside(a) and min((abs(a-b) for b in x),default=9)>.07:x.append(a)
    x=np.array(sorted(x))
    if not len(x):return x,np.zeros((0,14))
    nn=gaussian_filter1d(p,.7);lg=np.log(np.maximum(nn,1e-3)/(1-np.minimum(nn,.999)))
    def span(z,tt,a,b,f,default):
        lo=np.searchsorted(tt,x+a);hi=np.searchsorted(tt,x+b);return np.array([f(z[i:j]) if j>i else default for i,j in zip(lo,hi)])
    F=[np.array([lg[(t>=a-.03)&(t<=a+.03)].max(initial=-7) for a in x]),np.array([nn[(t>=a-.08)&(t<=a+.08)].sum() for a in x])]
    if len(vp):j=np.array([np.argmin(abs(vp-a)) for a in x]);d=abs(vp[j]-x);F+=[np.where(d<.08,vh[j],0),np.minimum(d,.2)]
    else:F+=[np.zeros(len(x)),np.full(len(x),.2)]
    for s in(ro,ga):
        d=np.minimum(abs(x[:,None]-np.array(s)[None]).min(1),.2) if s else np.full(len(x),.2);F.append(np.exp(-(d/.04)**2/2))
    F+=[span(vo*1.,vt,0,.12,np.mean,0),span(vo*1.,vt,-.1,0,np.mean,0)]
    med=lambda z:float(np.median(z[~np.isnan(z)])) if (~np.isnan(z)).any() else np.nan
    mm=np.where(vo,mi,np.nan);dp=np.minimum(abs(np.nan_to_num(span(mm,vt,.05,.17,med,np.nan)-span(mm,vt,-.13,-.01,med,np.nan))),3);F+=[np.minimum(dp,1),(dp>.6)*1.]
    after=span(e,vt,.02,.14,np.mean,-9);F+=[after-span(e,vt,-.08,0,np.min,-9),after-(np.percentile(e[vo],50) if vo.any() else 0)]
    F.append(span(P[:,2:7].sum(1),pt,-.12,.05,np.max,0));i=np.clip(np.searchsorted(pt,x),8,len(pt)-9);F.append(1-(A[i-4]*A[np.minimum(i+4,len(A)-1)]).sum(1))
    return x,np.stack(F,1)

def chain(x,sc,bias,gapw):
    """Best subset of starts: sum of (score - bias), less a penalty for spacing under 0.16 s; never closer than 0.07 s."""
    n=len(x);B=np.zeros(n);back=-np.ones(n,int)
    for i in range(n):
        b=0.;k=-1
        for j in range(i-1,max(-1,i-12),-1):
            g=x[i]-x[j]
            if g<.07:continue
            v=B[j]-gapw*max(0,.16-g)/.09
            if v>b:b,k=v,j
        far=B[:max(0,i-11)].max(initial=0)
        if far>b:b,k=far,int(np.argmax(B[:i-11]))
        B[i]=sc[i]-bias+b;back[i]=k
    o=[];i=int(np.argmax(B)) if n and B.max()>0 else -1
    while i>=0:o.append(i);i=back[i]
    return o[::-1]

linear=lambda F,m,k:((F-m[k+'_mean'])/m[k+'_scale'])@m[k+'_coef']+float(m[k+'_bias'])

def detect(song,m):
    """Possible starts, the evidence for each and their scores from the sound."""
    t,X=network_inputs(song,m);x,F=candidates(song,t,onset_curve(X,m),m)
    return x,F,linear(F,m,'start') if len(x) else np.zeros(0)

# ---- one pitch per syllable ---------------------------------------------------------------------------------------

def syllable_ends(vocal,on,longest=4.):
    """A syllable lasts until the next one, or until the voice stops for 100 ms."""
    t=vocal['times_s'];vo=vocal['rmvpe_voiced']>.5;out=[]
    for a,b in zip(on,list(on[1:])+[on[-1]+longest] if on else []):
        i,j=np.searchsorted(t,[a+.06,min(b,a+longest)]);w=vo[i:j];e=min(b,a+longest)
        if w.any():
            for q in range(int(np.argmax(w)),len(w)):
                if not w[q:q+5].any():e=t[i+q];break
        out.append(float(max(e,min(b,a+.08))))
    return out

def game_pitch(frames,on,en,sessions,step=20.,ctx=3.):
    """GAME's estimator on our syllables, in overlapping pieces because its memory grows with the square of the length."""
    t0=float(frames['t0']);x=frames['x_est'];T=len(x);n=max(1,int(np.ceil(T/RATE/step-.4)));edge=[t0+T/RATE*k/n for k in range(n+1)];edge[0]=-np.inf;edge[-1]=np.inf;out=[0.]*len(on)
    for u,v in zip(edge,edge[1:]):
        J=[i for i,a in enumerate(on) if u<=a<v]
        if not J:continue
        lo=int(np.clip((max(u,t0)-ctx-t0)*RATE,0,T));hi=int(np.clip((max(min(v,t0+T/RATE)+ctx,en[J[-1]]+.5)-t0)*RATE,0,T));N=hi-lo;start=t0+lo/RATE
        bd=np.zeros((1,N),bool);bd[0,[f for f in(round((a-start)*RATE) for a in on+en) if 0<f<N-1]]=True;mask=np.ones((1,N),bool)
        dur,mn=sessions['bd2dur'].run(None,dict(boundaries=bd,maskT=mask))
        _,pitch=sessions['estimator'].run(None,dict(x_est=x[None,lo:hi].astype('f4'),boundaries=bd,maskT=mask,maskN=mn,threshold=np.array(.2,np.float32)))
        st=np.r_[0,np.cumsum(dur[0])[:-1]]+start
        for i in J:out[i]=float(pitch[0][int(np.argmin(abs(st-on[i])))])
    return out

def choose_pitch(song,on,en,game,m):
    v=song['vocal'];t=v['times_s'];vo=(v['rmvpe_voiced']>.5)&(v['rmvpe_midi']>0);raw=v['rmvpe_midi']
    mi=raw-(float(np.angle(np.exp(2j*np.pi*raw[vo]).mean())/2/np.pi) if vo.any() else 0);scales=section_scales(v,song.get('band'));out=[]
    dist=lambda x,p:abs((x-p+6)%12-6)
    for i,(a,e) in enumerate(zip(on,en)):
        scale=scale_at(scales,a)
        q=mi[(t>=a)&(t<e)&vo]
        if not len(q):q=mi[(t>=a-.04)&(t<e+.04)&vo]
        g=game[i];C=dict(game=g)
        for name in('rosvot','game'):
            o=[(min(e,n['end_s'])-max(a,n['start_s']),n) for n in song[name] if min(e,n['end_s'])>max(a,n['start_s'])]
            if o:C['s_'+name]=float(max(o,key=lambda z:z[0])[1]['midi'])
        if len(q):C.update(med=np.median(q[len(q)//4:]) if len(q)>3 else np.median(q),mode=float(np.bincount(np.maximum(np.round(q),0).astype(int)).argmax()),late=np.median(q[len(q)//2:]))
        near=[round(game[j])%12 for j in(i-1,i+1) if 0<=j<len(game)];P={}
        for n,x in C.items():P.setdefault(round(float(x))%12,[]).append((n,float(x)))
        best=None
        for p,members in P.items():
            nm={n for n,_ in members}
            f=[*(n in nm for n in('game','s_rosvot','s_game','med','mode','late')),min(dist(g,p),2),np.exp(-min(dist(g,p),3)**2/.1),
               float(np.mean(dist(q,p)<.5)) if len(q) else 0,float(np.mean(dist(q[len(q)//3:],p)<.35)) if len(q) else 0,min(dist(np.median(q),p),3) if len(q) else 3,
               scale is not None and p in scale,p in near,(e-a<.15)*('game' in nm)*1.]
            s=float(linear(np.array(f,float),m,'pitch'))
            if best is None or s>best[0]:best=(s,min((x for _,x in members),key=lambda x:abs(x-g)))
        out.append(int(round(best[1])))
    return settle_octaves(snap_to_scale([dict(start_s=a,end_s=e,midi=p) for a,e,p in zip(on,en,out)],v,scales))

def listen(song,m,sessions,clock=None,sense=None,sheets=None):
    """song: frames, vocal, phone_t, phone_p, syllables, rosvot, game (note lists). Returns one note per sung syllable.

    clock(notes) gives tempo, first bar line and beat map. With it and the rhythm_sense weights, the starts are
    chosen a second time, now also by what fits the rest of the song. With the sheet_sense weights as well, the starts
    are heard again by its networks and every note gets the pitch, place and length a published sheet would most likely give it.
    """
    x,F,score=detect(song,m)
    def notes(score,bias,gap,x=x,estimate=None):
        k=chain(x,score,float(bias),float(gap))
        if not k:return []
        on=[float(x[i]) for i in k];en=syllable_ends(song['vocal'],on);sure=1/(1+np.exp(-score[k]));ge=game_pitch(song['frames'],on,en,sessions)
        if estimate is not None:estimate[:]=ge
        return [dict(n,velocity=82,quantized=False,fusion_score=float(s),uncertainty=dict(event_score=float(s),calibrated_probability=False,register_verified=False,
            below_violin_range=n['midi']<55,review_recommended=bool(s<.5))) for n,s in zip(choose_pitch(song,on,en,ge,m),sure)]
    heard=notes(score,m['chain_bias'],m['chain_gap'])
    if not heard or clock is None or sense is None:return heard
    score=rhythm_sense.rescore(x,F,score,heard,clock(heard),sense)
    heard=heard if score is None else notes(score,sense['chain_bias'],sense['chain_gap']) or heard
    if sheets is None or score is None:return heard
    # Hear the starts again with the networks that learned from published sheets.
    t,X=network_inputs(song,m);first=onset_curve(X,m);second=onset_curve(X,sheet_sense.part(sheets,'listen'));n=int(sheets['listen/nets'])
    x,F=candidates(song,t,(first+n*second)/(n+1),m);E=sheet_sense.start_evidence(x,F,linear(F,m,'start'),heard,clock(heard),t,(first,(first+n*second)/(n+1)),sheets)
    ge=[];final=notes(rhythm_sense.trees(sheets,'start',E),sheets['chain_bias'],sheets['chain_gap'],x,ge)
    return sheet_sense.rewrite(final,ge,song,clock(final),sheets) if final else heard

# ---- running inside the studio ------------------------------------------------------------------------------------

def load_model(path=MODEL):
    with np.load(Path(path)/'weights.npz') as z:return {k:z[k] for k in z.files}

def game_sessions(path=GAME):
    import torch  # noqa: F401  loads the CUDA libraries that ONNX Runtime needs
    import onnxruntime as ort
    so=ort.SessionOptions();so.intra_op_num_threads=max(2,min(8,(os.cpu_count() or 4)//2));so.log_severity_level=3
    # The estimator is nearly all of this step's time. bd2dur is tiny, and its CUDA version fails on a single region.
    use=dict(bd2dur=['CPUExecutionProvider'],estimator=['CPUExecutionProvider'])
    if 'CUDAExecutionProvider' in ort.get_available_providers():
        try:
            import torch                         # its CUDA libraries are the ones ONNX Runtime loads
            if hasattr(ort,'preload_dlls'):ort.preload_dlls()
            if torch.cuda.is_available():use['estimator'].insert(0,('CUDAExecutionProvider',
                {'arena_extend_strategy':'kSameAsRequested','cudnn_conv_algo_search':'HEURISTIC','cudnn_conv_use_max_workspace':'0'}))
        except (ImportError,OSError,RuntimeError):pass
    out={}
    for n,providers in use.items():
        try:out[n]=ort.InferenceSession(str(Path(path)/(n+'.onnx')),so,providers=providers)
        except Exception:                        # for example, a game has taken the graphics memory
            if len(providers)<2:raise
            out[n]=ort.InferenceSession(str(Path(path)/(n+'.onnx')),so,providers=['CPUExecutionProvider'])
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--model',type=Path,default=MODEL);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    if a.out.exists():raise FileExistsError('Preserve previous predictions; use a new output path')
    import librosa
    work=a.work;frames=merge_clips(work,read(work/'audio_manifest.json'));wav,_=librosa.load(work/'track/audio/vocals.wav',sr=16000,mono=True)
    mel=log_mel(wav);n=len(frames['f0']);frames['mel']=np.pad(mel,((0,max(0,n-len(mel))),(0,0)),mode='edge')[:n]
    with np.load(work/'track/features/vocal_features.npz') as z:vocal={k:z[k] for k in z.files}
    with np.load(work/'track/features/audio_features.npz') as z:band=(z['times_s'],z['chroma'] if z['chroma'].shape[1]==12 else z['chroma'].T)
    with np.load(work/'lyrics/track/phonetics.npz') as z:pt,pp=z['times_s'],z['probabilities'].astype('f4')
    song=dict(frames=frames,vocal=vocal,band=band,mix=dict(times_s=band[0],chroma=band[1]),phone_t=pt,phone_p=pp,syllables=read(work/'lyrics/track/syllable_alignment.json')['syllables'],
        rosvot=read(work/'rosvot_vocals.json')['notes'],game=read(work/'game_medium_vocals.json')['notes'])
    sys.path.insert(0,str(ROOT/'scripts/melody_studio'))
    from notation import song_clock
    with np.load(work/'track/features/audio_features.npz') as z:sound={k:z[k] for k in z.files}
    def clock(notes):grid,beats,_,phase=song_clock(notes,sound);return grid['bpm'],phase,beats
    sense=rhythm_sense.load_model();sheets=sheet_sense.load_model()
    notes=listen(song,load_model(a.model),game_sessions(),clock,sense,sheets)
    vocab=Path(os.environ.get('MUSICSHEET_BACKEND_ROOT',ROOT))/'models/transcription/phonetic_xlsr_20261111/vocab.json'
    words=work/'lyrics/track/sung_words.json'
    notes=sung_words.attach(notes,read(words if words.is_file() else work/'lyrics/track/syllable_alignment.json'),(pt,pp),read(vocab) if vocab.is_file() else None)
    a.out.write_text(json.dumps(dict(notes=notes,reference_used_at_inference=False,model=a.model.name,rhythm_model=rhythm_sense.MODEL.name if sense else None,sheet_model=sheet_sense.MODEL.name if sense and sheets else None),ensure_ascii=False,allow_nan=False),encoding='utf-8');print(f'Saved {len(notes)} notes to {a.out}')
if __name__=='__main__':main()

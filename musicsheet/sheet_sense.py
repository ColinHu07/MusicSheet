"""Write the melody the way published violin sheets write it.

Four parts learned from violin sheets lined up with their recordings. None uses a score when it runs.

1. starts: two more listening networks, averaged with the syllable listener's, and trees that score every possible start.
2. places: which sixteenth a start is written on. Singers run early and late; plain rounding follows them.
3. lengths: whether a note is held to the next one or followed by a rest.
4. pitch: networks that look at the sung pitch, the note models, the chords, the key and the repeats of a passage.
   They shift with the key, so every sheet teaches all twelve keys.

The weights are a local file, not part of the repository. Without them the syllable listener's result stands.
"""
from pathlib import Path
import numpy as np
if __package__:
    from . import rhythm_sense as RS
    from .beat_map import to_steady
    from .key import settle_octaves
else:
    import sys;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from musicsheet import rhythm_sense as RS
    from musicsheet.beat_map import to_steady
    from musicsheet.key import settle_octaves

MODEL=Path(__file__).resolve().parents[1]/'checkpoints/sheet_sense_20261227_v1'
OPT=np.arange(-1,3)     # places tried for a start, counted from the sixteenth just before it
OWN=7                   # channel of the pitch the listener chose
SURER=.2               # how much likelier another pitch must be than the listener's
LEAVE=6.                # cost, in log-probability, of writing two starts on one place

def load_model(path=MODEL):
    """None without the weights file."""
    if not (Path(path)/'weights.npz').is_file():return None
    with np.load(Path(path)/'weights.npz') as z:return {k:z[k] for k in z.files}

def part(m,name):
    """Entries of one network."""
    return {k[len(name)+1:]:v for k,v in m.items() if k.startswith(name+'/')}

def from_steady(st,beats):
    """Recording time of a moment on the steady clock."""
    st=np.asarray(st,float)
    if not beats:return st
    a,b=np.array(beats,float).T;i=np.clip(np.searchsorted(b,st,'right')-1,0,len(b)-2);return a[i]+(st-b[i])*(a[i+1]-a[i])/(b[i+1]-b[i])

def sixteenths(sec,clock):
    bpm,phase,beats=clock;return (np.asarray(to_steady(sec,beats),float)-phase)*bpm/15

# ---- 1. starts ----------------------------------------------------------------------------------------------------

def start_evidence(x,F,score,heard,clock,t,curves,m):
    """Everything rhythm_sense looks at, the separate listening curves, and the neighbouring possible starts."""
    at,slot,A,Q=RS.on_grid(x,score,heard,*clock);sheet=RS.trees(m,'sheet',RS.surroundings(A,Q))[slot]
    S=np.pad(score,3,constant_values=-6);X=np.pad(x,3,constant_values=np.nan)
    near=[np.stack([S[3+k:len(S)-3+k],np.nan_to_num(np.clip(abs(X[3+k:len(X)-3+k]-x),0,2),nan=2)],1) for k in(-3,-2,2,3)]
    return np.c_[RS.evidence(x,F,score,at,slot,clock[0]),sheet,np.stack([np.interp(x,t,c) for c in curves],1),np.concatenate(near,1)]

# ---- 2. places ----------------------------------------------------------------------------------------------------

def place_evidence(u,sure,held,midi,bpm,A,Q,prior):
    """One row per start and place tried. u: starts in sixteenths; held: sung length in sixteenths."""
    n=len(u);fl=np.floor(u).astype(int);near=abs(u[:,None]-u[None]);turn=np.exp(2j*np.pi*u)
    def lag(w):
        """how far the notes around this one run after the grid"""
        k=np.exp(-.5*(near/w)**2);k[near<1e-9]=0;return np.angle(k@turn)/2/np.pi
    lags=[lag(w) for w in(4,12,40)];far=u[-1]+99
    d1=u-np.r_[-99,u[:-1]];d2=np.r_[u[1:],far]-u;d3=u-np.r_[-99,-99,u][:n];d4=np.r_[u[2:],far,far][:n]-u
    r=np.round(u-lags[1]);before=np.r_[-99,r[:-1]];after=np.r_[r[1:],r[-1]+99];T=RS.twins(A,Q);out=[]
    for k in OPT:
        s=np.clip(fl+k,0,len(A)-1);e=fl+k-u
        out.append(np.stack([e,abs(e),*(e+l for l in lags),np.minimum(fl+k-before,17),np.minimum(after-fl-k,17),(fl+k-before)-np.minimum(d1,40),(after-fl-k)-np.minimum(d2,40),
            s%2,s%4,s%16,prior[s],A[s],T[s,0],T[s,1],T[s,2],np.minimum(d1,20),np.minimum(d2,20),np.minimum(d3,30),np.minimum(d4,30),sure,np.minimum(held,16),np.full(n,bpm),midi-np.r_[midi[:1],midi[:-1]],np.full(n,k),15/bpm*e],1))
    return np.stack(out,1)

def best_places(P,u):
    """The likeliest places that keep the starts in order. P: probability of each place tried."""
    fl=np.floor(u).astype(int);P=P/P.sum(1,keepdims=True);G=np.log(P+1e-6);n=len(fl);B=G[0].copy();back=np.zeros((n,4),int)
    for i in range(1,n):
        v=np.where(fl[i-1]+OPT[:,None]<fl[i]+OPT[None],B[:,None],B[:,None]-LEAVE);back[i]=v.argmax(0);B=v.max(0)+G[i]
    k=int(B.argmax());o=[k]
    for i in range(n-1,0,-1):k=int(back[i,k]);o.append(k)
    return np.maximum.accumulate(np.maximum(fl+OPT[np.array(o[::-1])],0))

# ---- 3. lengths ---------------------------------------------------------------------------------------------------

def length_evidence(s,u,en,sure,bpm):
    """s: written places; u, en: sung start and end in sixteenths."""
    s=np.asarray(s,float);nx=np.r_[s[1:],s[-1]+16];gap=nx-s;un=np.r_[u[1:],u[-1]+16]
    return np.c_[gap,en-u,np.minimum(un-en,16),(un-en)/np.maximum(un-u,.1),nx-en,s%4,s%16,nx%4,nx%16,np.full(len(s),bpm),np.r_[99,gap[:-1]],np.r_[gap[1:],99],sure,(un-en)*15/bpm]

# ---- 4. pitch -----------------------------------------------------------------------------------------------------

def classes(p,w=None):
    """Pitches as weight on twelve pitch classes, shared between neighbours when between two."""
    p=np.asarray(p,float);o=np.zeros(12);w=np.ones(len(p)) if w is None else w;f=np.floor(p);r=p-f
    np.add.at(o,f.astype(int)%12,w*(1-r));np.add.at(o,(f.astype(int)+1)%12,w*r);return o

def repeats(mi,vo,t,a,e,clock):
    """What is sung at the same place of the most similar other passages of the song."""
    u=sixteenths(t,clock);b0=int(np.floor(u[0]/16))*16;n=int(u[-1]-b0)+2;k=np.clip(np.round(u-b0).astype(int),0,n-1);O=np.zeros((n,12))
    np.add.at(O,(k[vo],np.round(mi[vo]).astype(int)%12),1);O/=np.maximum(np.bincount(k,minlength=n)[:,None],1)
    around=lambda z:np.convolve(z,np.ones(33),'same');size=around((O**2).sum(1))+1.;out=np.zeros((len(a),12));like=np.zeros((2,len(a)))
    if n<48:return out,like
    away=np.array([q for q in range(-(n//8)*8,n,8) if abs(q)>=16]);M=np.zeros((len(away),n))
    for i,q in enumerate(away):
        lo,hi=max(0,-q),min(n,n-q)
        if hi-lo<32:continue
        z=np.zeros(n);z[lo:hi]=(O[lo:hi]*O[lo+q:hi+q]).sum(1);other=np.zeros(n);other[lo:hi]=size[lo+q:hi+q];c=around(z)/np.sqrt(size*np.maximum(other,1e-9));c[other<=0]=0;M[i]=c
    x=np.clip(np.round(sixteenths(a,clock)-b0).astype(int),0,n-1);y=np.clip(np.maximum(np.round(sixteenths(e,clock)-b0).astype(int),x+1),1,n);cum=np.concatenate([np.zeros((1,12)),np.cumsum(O,0)])
    for i in range(len(a)):
        c=M[:,x[i]];o=np.argsort(-c)[:4];w=np.exp(12*(c[o]-1));p=0
        for q,v in zip(away[o],w):l,h=np.clip([x[i]+q,y[i]+q],0,n);p=p+v*(cum[h]-cum[l])/max(1,h-l)
        out[i]=p/(w.sum()+1e-9);like[:,i]=c[o[0]],c[o].mean()
    return out,like

def pitch_evidence(notes,estimate,vocal,mix,rosvot,game,clock):
    """(channels, notes, 12): evidence for every pitch class of every note. mix: times_s, chroma."""
    t=vocal['times_s'].astype(float);raw=vocal['rmvpe_midi'].astype(float);vo=(vocal['rmvpe_voiced']>.5)&(raw>0)
    mi=raw-(float(np.angle(np.exp(2j*np.pi*raw[vo]).mean())/2/np.pi) if vo.any() else 0)
    mt=mix['times_s'].astype(float);ch=np.asarray(mix['chroma'],float);ch=ch if ch.shape[1]==12 else ch.T;ch=ch/(ch.sum(1,keepdims=True)+1e-6);cum=np.concatenate([np.zeros((1,12)),np.cumsum(ch,0)])
    a=np.array([n['start_s'] for n in notes]);e=np.array([n['end_s'] for n in notes]);n=len(a);H=np.zeros((5,n,12));S=np.zeros((8,n));lr=np.log(vocal['rms']+1e-4);med=np.median(lr[vo]) if vo.any() else 0
    def chord(x,y):i,j=np.searchsorted(mt,x),np.searchsorted(mt,y);return (cum[j]-cum[i])/np.maximum(j-i,1)[:,None]
    for i in range(n):
        x,y=np.searchsorted(t,[a[i],e[i]]);x=min(x,len(t)-3);y=max(y,x+3);q=mi[x:y][vo[x:y]];k=len(q)
        if k:
            H[0,i]=classes(q)/k;H[1,i]=classes(q[k//2:])/len(q[k//2:]);H[2,i]=classes(q[:max(1,k//3)])/max(1,k//3);H[3,i,np.bincount(np.round(q).astype(int)%12,minlength=12).argmax()]=1;H[4,i]=classes([np.median(q[k//4:])])
            S[3,i]=min(q.std(),4)/2;S[4,i]=(q[k//2:].mean()-q[:max(1,k//2)].mean())/4
        S[0,i]=k/(y-x);S[1,i]=vocal['rmvpe_confidence'][x:y].mean();S[2,i]=(lr[x:y].max()-med)/2
    C=list(H)
    for N in(rosvot,game):
        o=np.zeros((n,12));b=np.array([q['start_s'] for q in N]);f=np.array([q['end_s'] for q in N])
        for i in range(n if len(N) else 0):
            over=np.minimum(e[i],f)-np.maximum(a[i],b)
            for q in np.flatnonzero(over>0):o[i,round(N[q]['midi'])%12]+=over[q]/(e[i]-a[i])
        C.append(o)
    own=np.zeros((n,12));own[np.arange(n),[q['midi']%12 for q in notes]]=1;C+=[own,np.stack([classes([p]) for p in estimate])]
    bar=240/clock[0];C+=[chord(a,e)*4,chord(a-bar/2,a+bar/2)*4,chord(a,np.minimum(a+bar/4,e+9))*4]
    w=(e-a)[:,None];song=(H[0]*w).sum(0);C.append(np.repeat(song[None]/(song.max()+1e-6),n,0));apart=a[:,None]-a[None];local=np.exp(-.5*(apart/8)**2)@(H[0]*w);C+=[local/(local.max(1,keepdims=True)+1e-6),np.repeat(ch.mean(0)[None]*6,n,0)]
    S[5]=np.log(e-a)/2+1;S[6]=np.minimum(np.r_[a[1:]-e[:-1],1],1);S[7]=(np.round(sixteenths(a,clock))%4==0)*1.
    again,like=repeats(mi,vo,t,a,e,clock);C.append(again);k=np.exp(-.5*(apart/6)**2);k/=k.sum(1,keepdims=True)
    return np.concatenate([np.stack(C),np.repeat(np.stack([*S,*like,k@S[3],k@S[0],k@S[1],k@S[4]])[:,:,None],12,2)]).astype('f4')

def pitch_network(channels,h,layers,drop=0.):
    """Convolutions over neighbouring notes and around the circle of pitch classes."""
    import torch,torch.nn as nn,torch.nn.functional as F
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.i=nn.Conv2d(channels,h,1);self.b=nn.ModuleList([nn.Conv2d(h,h,(3,12)) for _ in range(layers)]);self.n=nn.ModuleList([nn.GroupNorm(1,h) for _ in range(layers)])
            self.f=nn.ModuleList([nn.Conv2d(h,h,1) for _ in range(layers)]);self.o=nn.Conv2d(h,1,1);self.w=nn.Parameter(torch.tensor(1.5));self.d=nn.Dropout(drop)
        def forward(self,x):
            z=self.i(x)
            for c,n,f in zip(self.b,self.n,self.f):z=z+self.d(f(F.gelu(c(F.pad(F.pad(n(z),(0,11,0,0),mode='circular'),(0,0,1,1))))))
            return self.o(F.gelu(z))[:,0]+self.w*x[:,OWN]
    return Net()

def pitch_classes(C,m):
    """Chance of every pitch class for every note, averaged over the networks."""
    import torch
    out=[]
    for i in range(int(m['pitch_nets'])):
        w={k:torch.tensor(v) for k,v in part(m,f'pitch{i}').items()};n=pitch_network(C.shape[0],w['i.weight'].shape[0],sum(k.startswith('b.') and k.endswith('.weight') for k in w));n.load_state_dict(w);n.eval()
        with torch.inference_mode():out.append(torch.softmax(n(torch.tensor(C)[None]),-1)[0].numpy())
    return np.mean(out,0)

def heard_pitch(C,P):
    """Pitch class of every note: the networks' choice when it is clearly likelier and something in the recording has it.

    Sheets often write half-spoken lines on one invented note. That is an arranger's choice, not something to copy.
    """
    i=np.arange(P.shape[0]);own=C[OWN].argmax(1);new=P.argmax(1);sung=C[0,i,new];models=C[5,i,new]+C[6,i,new]+C[8,i,new]
    return np.where((P[i,new]-P[i,own]>SURER)&((sung>.05)|(models>.3)),new,own)

# ---- together -----------------------------------------------------------------------------------------------------

def place_table(notes,clock,m):
    """Evidence for the places of these notes, with their starts and ends in sixteenths."""
    u=np.maximum(sixteenths([n['start_s'] for n in notes],clock),0);en=sixteenths([n['end_s'] for n in notes],clock);midi=np.array([n['midi'] for n in notes]);sure=np.array([n['fusion_score'] for n in notes])
    A=np.zeros((int(u.max())//16+3)*16);slot=np.round(u).astype(int);np.maximum.at(A,slot,sure);Q=np.zeros((len(A),12));Q[slot,midi%12]=1
    return place_evidence(u,sure,en-u,midi,clock[0],A,Q,RS.sigmoid(RS.trees(m,'sheet',RS.surroundings(A,Q)))),u,en,sure

def written(notes,s,held,u,en,clock):
    """The notes with the times they are written at (on the song's steady clock) next to the times they were sung."""
    bpm,phase,beats=clock;s=np.asarray(s,int);sure=[n['fusion_score'] for n in notes];keep=[]
    for i in range(len(s)):      # one note per place: the surer start stays
        if keep and s[keep[-1]]==s[i]:
            if sure[i]>sure[keep[-1]]:keep[-1]=i
        else:keep.append(i)
    out=[]
    for a,i in enumerate(keep):
        after=s[keep[a+1]] if a+1<len(keep) else None;end=max(s[i]+1,int(rest_place(s[i],en[i]-u[i]+s[i])))
        if after is not None and (held[i] or end>=after):end=after
        out.append(dict(notes[i],written=dict(start_s=float(s[i]*15/bpm+phase),end_s=float(end*15/bpm+phase))))
    return out

def rest_place(start,release):
    """Rests start on an eighth unless the note before them would vanish."""
    return max(np.ceil((release-.5)/2)*2,start+2 if start%2==0 else start+1)

def rewrite(notes,estimate,song,clock,m):
    """Places, lengths and pitch for the final notes. Written times are on the song's steady clock."""
    X,u,en,sure=place_table(notes,clock,m);p=RS.sigmoid(RS.trees(m,'place',X.reshape(-1,X.shape[2]))).reshape(-1,len(OPT));s=best_places(p,u)
    held=RS.trees(m,'length',length_evidence(s,u,en,sure,clock[0]))>0
    C=pitch_evidence(notes,estimate,song['vocal'],song['mix'],song['rosvot'],song['game'],clock);q=heard_pitch(C,pitch_classes(C,m))
    return written(settle_octaves([dict(n,midi=n['midi']+(int(k)-n['midi']+6)%12-6) for n,k in zip(notes,q)]),s,held,u,en,clock)

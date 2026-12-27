"""Judge possible note starts by what makes sense in a printed vocal melody.

The syllable listener scores each possible start from the sound alone. Here every start is also placed
on the song's own sixteenth grid and compared with the rest of the song: what surrounds it, what the
most similar other bars do at the same place, and how much the song uses sixteenths. One set of trees
learned from published violin sheets how likely a note start is there; a second set weighs that against
the sound. Neither can add a start the listener did not hear as at least possible.
"""
from pathlib import Path
import numpy as np
if __package__:from .beat_map import to_steady
else:
    import sys;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from musicsheet.beat_map import to_steady

MODEL=Path(__file__).resolve().parents[1]/'checkpoints/rhythm_sense_20261227_v1'
SHORTEST=8   # bars; a shorter recording says too little about itself
sigmoid=lambda s:1/(1+np.exp(-np.asarray(s,float)))
logit=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))

def load_model(path=MODEL):
    """The weights are a local file, not part of the repository. None without them: the first reading then stands."""
    if not (Path(path)/'weights.npz').is_file():return None
    with np.load(Path(path)/'weights.npz') as z:return {k:z[k] for k in z.files}

def trees(m,name,X):
    """Sum of boosted regression trees kept as plain arrays; a leaf points to itself."""
    f,th,l,r,v=(m[f'{name}_{k}'] for k in('feature','threshold','left','right','value'))
    at=np.repeat(m[f'{name}_roots'][None],len(X),0).astype(int);row=np.arange(len(X))[:,None]
    for _ in range(int(m[f'{name}_depth'])):at=np.where(X[row,f[at]]<=th[at],l[at],r[at])
    return float(m[f'{name}_base'])+v[at].sum(1)/float(m[f'{name}_votes'])

def twins(A,Q):
    """What the most similar other bars do at each sixteenth, ignoring that place itself when comparing."""
    n=len(A)//16*16;out=np.zeros((len(A),3))
    if n<64:return out
    B=A[:n].reshape(-1,16);C=Q[:n].reshape(-1,16,12);bars=np.arange(len(B))
    d2=(B[:,None]-B[None])**2;e=B[:,None]*B[None]*np.einsum('aip,bip->abi',C,C);act=B.sum(1)
    for k in range(16):
        keep=np.ones(16,bool);keep[max(0,k-1):k+2]=False
        D=d2[:,:,keep].sum(2)-e[:,:,keep].sum(2);np.fill_diagonal(D,1e9);D[:,act<1]=1e8
        o=np.argsort(D,1)[:,:4];near=np.take_along_axis(D,o,1);w=np.exp(-near/1.5);w/=w.sum(1,keepdims=True)+1e-9;v=B[o,k]
        out[bars*16+k]=np.c_[(w*v).sum(1),v.mean(1),near[:,0]]
    return out

def surroundings(A,Q):
    """Context of every sixteenth, never including how likely that sixteenth itself sounded."""
    n=len(A);pad=np.r_[np.zeros(16),A,np.zeros(16)];near=np.stack([pad[16+o:16+o+n] for o in range(-12,13) if o],1)
    pos=np.arange(n)%16;odd=pos%2;w=np.exp(-.5*(np.arange(-64,65)/32)**2)
    smooth=lambda z:np.convolve(np.pad(z,64),w,'valid')
    use=np.array([A[k::16].mean() for k in range(16)])
    return np.c_[near,twins(A,Q),pos%2,pos%4,pos,smooth(A*odd)/(smooth(A)+1),np.full(n,(A*odd).sum()/(A.sum()+1)),use[pos]/(use.max()+1e-6)]

def on_grid(x,score,notes,bpm,phase,beats):
    """Sixteenth of each possible start, how likely each sixteenth sounded, and the pitch heard there."""
    at=(np.asarray(to_steady(x,beats),float)-phase)*bpm/15;slot=np.maximum(np.round(at).astype(int),0)
    n=(slot.max()//16+2)*16;A=np.zeros(n);np.maximum.at(A,slot,sigmoid(score));Q=np.zeros((n,12))
    for note in notes:Q[slot[np.argmin(abs(x-note['start_s']))],note['midi']%12]=1
    return at,slot,A,Q

def evidence(x,F,score,at,slot,bpm):
    before,after=np.r_[9,np.diff(x)],np.r_[np.diff(x),9]
    return np.c_[score,F,at-slot,np.minimum(before,1),np.minimum(after,1),np.r_[-5,score[:-1]],np.r_[score[1:],-5],np.full(len(x),60/bpm)]

def rescore(x,F,score,notes,clock,m):
    """New log-odds for each possible start, or None when the recording is too short to judge."""
    bpm,phase,beats=clock;at,slot,A,Q=on_grid(x,score,notes,bpm,phase,beats)
    if len(A)<16*SHORTEST:return None
    sheet=trees(m,'sheet',surroundings(A,Q))[slot]
    return logit(sigmoid(trees(m,'start',np.c_[evidence(x,F,score,at,slot,bpm),sheet])))

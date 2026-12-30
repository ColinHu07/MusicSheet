"""Name the chord under each half bar from the recording's harmony.

Only major and minor triads are named. The result is a guide for playing along, not a harmonic analysis.
"""
import numpy as np

CHANGE=.10              # cost of a new chord at a bar line, in units of template fit
MIDBAR=.2               # extra cost of a new chord in the middle of a bar
OUTSIDE=.1              # cost of a chord that is not in the key
BASS=.5                 # weight of the lowest notes, which mostly play the root
QUIET=.05               # half bars softer than this share of the usual level carry no chord

def _templates():
    out=np.zeros((24,12))
    for r in range(12):
        for m in (0,1):
            for step,w in ((0,1.),(3 if m else 4,.8),(7,.9)):out[r+12*m,(r+step)%12]=w
    out-=out.mean(1,keepdims=True);return out/np.linalg.norm(out,axis=1,keepdims=True)

def _in_key(fifths):
    tonic=7*fifths%12;majors={tonic,(tonic+5)%12,(tonic+7)%12};minors={(tonic+2)%12,(tonic+4)%12,(tonic+9)%12}
    return np.array([r in majors for r in range(12)]+[r in minors for r in range(12)])

def name_chords(times,chroma,bpm,phase,duration,fifths,key_changes=(),bass=None,half=96):
    """times: on the steady clock. bass: the same for the low notes alone.
    Returns [tick, root pitch class, 'major' or 'minor'] at every change of chord."""
    chroma=np.asarray(chroma,float);chroma=chroma if chroma.shape[1]==12 else chroma.T;times=np.asarray(times,float)
    step=120/bpm;n=int(np.ceil((min(duration,times[-1])-phase)/step))
    if n<1:return []
    edges=np.searchsorted(times,phase+step*np.arange(n+1));total=np.vstack([np.zeros(12),np.cumsum(chroma,0)])
    size=np.maximum(np.diff(edges),1)[:,None];v=(total[edges[1:]]-total[edges[:-1]])/size
    loud=np.linalg.norm(v,axis=1);sounding=loud>QUIET*max(float(np.median(loud[loud>0])) if (loud>0).any() else 0,1e-9)
    v=v-v.mean(1,keepdims=True);fit=(v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9))@_templates().T
    if bass is not None:
        low=np.vstack([np.zeros(12),np.cumsum(np.asarray(bass,float),0)]);low=(low[edges[1:]]-low[edges[:-1]])/size
        low=low/np.maximum(low.max(1,keepdims=True),1e-9);fit+=BASS*np.tile(low,2)
    changes=dict((b,f) for b,f in key_changes)
    for i in range(n):
        if i%2==0:fifths=changes.get(i//2,fifths)
        fit[i]-=OUTSIDE*~_in_key(fifths)
    fit[~sounding]=0;cost=fit[0];back=[]
    for i in range(1,n):
        best=int(cost.argmax());jump=cost[best]-CHANGE-MIDBAR*(i%2);stay=cost>=jump
        back.append(np.where(stay,np.arange(24),best));cost=np.where(stay,cost,jump)+fit[i]
    c=int(cost.argmax());path=[c]
    for b in reversed(back):c=int(b[c]);path.append(c)
    out=[];last=None
    for i,c in enumerate(reversed(path)):
        if sounding[i] and c!=last:out.append([i*half,c%12,'minor' if c>=12 else 'major']);last=c
    return out

def bass_notes(midi,magnitude,top=52):
    """Pitch classes of everything below top, from the constant-Q spectrum."""
    midi=np.asarray(midi);out=np.zeros((len(magnitude),12))
    for k in np.flatnonzero(midi<top):out[:,int(midi[k])%12]+=magnitude[:,k]
    return out

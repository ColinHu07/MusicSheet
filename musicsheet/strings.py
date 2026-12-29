"""Write the violin melody for viola or cello.

Published viola and cello parts of a song are its violin part in lower octaves: same notes, same rhythm. What an
arranger chooses is the octave of each passage. A small model learned those choices from published parts; it looks at
where a passage would lie on the instrument and changes octave mostly at rests. Without its weights the whole song
moves by the octaves that suit the instrument best.
"""
from pathlib import Path

import numpy as np

RANGE=dict(viola=(48,81),cello=(36,74))       # C string to a comfortable first-to-fifth position
CENTRE=dict(viola=63.5,cello=51.5)
CLEF=dict(violin=('G',2),viola=('C',3),cello=('F',4))
PROGRAM=dict(violin=41,viola=42,cello=43)
SHIFTS=np.array([12,0,-12,-24,-36])
WEIGHTS=Path(__file__).resolve().parents[1]/'checkpoints/string_parts_20261229_v1/weights.npz'


def gaps(starts,ends):
    return np.r_[999,np.asarray(starts)[1:]-np.asarray(ends)[:-1]]


def evidence(pitch,starts,ends,part):
    """Per note and octave shift: how high the note, its passage and the song would lie. Also which shifts are unplayable."""
    v=np.asarray(pitch,float);n=len(v);lo,hi=RANGE[part];gap=gaps(starts,ends)
    around=lambda r:np.array([v[max(0,i-r):i+r+1].mean() for i in range(n)])
    phrase=np.cumsum((gap>=24)|(np.r_[999,np.diff(starts)]>=96));low,high=np.zeros(n),np.zeros(n)
    for q in np.unique(phrase):
        k=phrase==q;low[k],high[k]=v[k].min(),v[k].max()
    heights=[v,around(4),around(16),low,high,*(np.full(n,np.percentile(v,p)) for p in (50,5,95))]
    out=[]
    for shift in SHIFTS:
        z=[(h+shift-(lo+hi)/2)/12 for h in heights]
        out.append(np.stack([f for q in z for f in (q,q*q)]+[np.maximum(0,lo-v-shift)/12,np.maximum(0,v+shift-hi)/12,
                                                          np.full(n,max(0,lo-v.min()-shift)/12)],1))
    return np.stack(out,1),np.stack([(v+s<lo)|(v+s>hi+3) for s in SHIFTS],1)


def fit_of(x,bad,w):
    z=np.where(bad,-30.,0)+x@w
    return z-np.logaddexp.reduce(z,1,keepdims=True)


def rest_size(gap):
    return np.digitize(np.maximum(gap,0),[12,48,96])


def passages(fit,gap,turn,trust):
    """The best octave for every note, when changing costs more inside a passage than after a rest."""
    size=rest_size(gap);best=fit[0]*trust;back=[]
    for i in range(1,len(fit)):
        step=best[:,None]+np.where(np.eye(len(SHIFTS),dtype=bool),turn[size[i],1],turn[size[i],0]-np.log(2))
        back.append(step.argmax(0));best=step.max(0)+trust*fit[i]
    out=[int(best.argmax())]
    for b in back[::-1]:out.append(int(b[out[-1]]))
    return np.array(out[::-1])


def load_model(path=WEIGHTS):
    if not Path(path).is_file():return None
    with np.load(path) as z:return {k:z[k] for k in z.files}


def part_shifts(notes,part,model=None):
    """Semitones to move each note (dicts with pitch, start and end in ticks) for this instrument."""
    if not notes:return []
    v,a,b=(np.array([n[k] for n in notes]) for k in ('pitch','start','end'));lo,hi=RANGE[part]
    if model:
        x,bad=evidence(v,a,b,part)
        shift=SHIFTS[passages(fit_of(x,bad,model[part+'_w']),gaps(a,b),model[part+'_turn'],float(model[part+'_trust']))]
    else:
        cost=[3*((v+s<lo)|(v+s>hi)).sum()+abs(np.median(v)+s-CENTRE[part]) for s in SHIFTS]
        shift=np.full(len(v),SHIFTS[int(np.argmin(cost))])
    shift=shift+12*np.maximum(0,np.ceil((lo-v-shift)/12)).astype(int)      # nothing below the lowest string
    return [int(s) for s in shift]


def part_score(score,part,model=None):
    """The score of the violin melody, written for viola or cello."""
    moves=part_shifts(score['notes'],part,model)
    return dict(score,part=part,notes=[dict(n,pitch=n['pitch']+m) for n,m in zip(score['notes'],moves)])

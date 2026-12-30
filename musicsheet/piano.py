"""Arrange the melody for piano: the right hand plays it, the left hand accompanies.

The left hand is written sixteenth by sixteenth by a small network that learned from the piano arrangements of
821 pop songs (POP909, https://github.com/music-x-lab/POP909-Dataset, MIT license). It sees the melody, the chord
names, the beat and what the left hand has played so far. Without its weights a fixed pattern is used: root, fifth and
octave on the first three eighths of every half bar.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .rhythm import BAR, _add, _pieces, spell_pitch

STEP=BAR//16
LOW,HIGH=28,60          # E1 to middle C
SPAN=14                 # widest left-hand grip, a ninth
HAND=4                  # most notes struck together
LAGS=(8,16,32,64,128)   # sixteenths ago whose grips are shown to the network again
FAR=130                 # how many sixteenths back the network tells apart
FLOOR=4                 # below this many strikes a bar the network is nudged to play more
LEVELS=dict(auto=0,easy=1,medium=2,busy=3)
WEIGHTS=Path(__file__).resolve().parents[1]/'checkpoints/piano_left_hand_20261230_v1/weights.npz'


def load_model(path=WEIGHTS):
    if not Path(path).is_file():return None
    with np.load(path) as z:return {k:z[k].astype(np.float32) for k in z.files}


def song_grid(notes,chords,bars=None):
    """Melody pitch (0 in rests) and attacks per sixteenth, and the chord of each half bar: root, plus 12 for minor."""
    end=max([n['end'] for n in notes]+[1]);bars=bars or -(-end//BAR);size=16*bars
    pitch,attack=np.zeros(size,int),np.zeros(size,bool)
    for n in notes:
        a=min(round(n['start']/STEP),size-1);b=max(a+1,round(n['end']/STEP));pitch[a:b]=n['pitch'];attack[a]=True
    named=np.full(2*bars,-1);at=BAR//2
    for tick,root,quality in sorted(chords):named[max(0,round(tick/at)):]=root%12+12*(quality=='minor')
    return pitch,attack,named


def filled(named):
    """Carry each chord over places without one."""
    out=np.array(named);known=np.flatnonzero(out>=0)
    if not len(known):return None
    out[:known[0]]=out[known[0]]
    for i in range(1,len(out)):
        if out[i]<0:out[i]=out[i-1]
    return out


def evidence(pitch,attack,chord,bpm,level):
    """What the network sees at every sixteenth, relative to the chord's root."""
    size=len(pitch);each=lambda v:np.repeat(v,8)[:size];one=lambda v,n:np.eye(n,dtype=np.float32)[v]
    c=each(chord);root=c%12;following,wait=np.zeros(len(chord),int),np.zeros(len(chord),int);j=len(chord)
    for i in range(len(chord)-1,-1,-1):
        if i+1<len(chord) and chord[i+1]!=chord[i]:j=i+1
        following[i]=0 if j>=len(chord) else 1+(chord[j]-chord[i])%12;wait[i]=min(j-i,4)
    new=np.r_[True,chord[1:]!=chord[:-1]]
    around=lambda v,places:np.stack([np.r_[np.zeros(16),v*1.,np.zeros(48)][np.arange(size)+16+k] for k in places],1)
    return np.concatenate([one(np.arange(size)%16,16),one(c//12,2),one(root,12),one(each(following),13),one(each(wait),5),
        each(new*1.)[:,None],one(np.where(pitch>0,1+(pitch-root)%12,0),13),np.where(pitch>0,(pitch-70)/12,0)[:,None],
        attack[:,None]*1.,around(attack,range(-8,17)),around(pitch>0,(-8,-4,4,8,16,24,32)),
        np.full((size,1),(bpm-105)/20),one(np.full(size,level),4)],1).astype(np.float32)


def _gelu(x):
    return .5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+.044715*x**3)))


class Network:
    """A small causal transformer, run one symbol at a time."""
    def __init__(self,weights,seen):
        self.w=w=weights;self.layers=sum(k[0]=='q' for k in w);self.heads=len(w['r0'])
        self.seen=_gelu(seen@w['c1']+w['c0'])@w['c2'];self.steps=[];self.past=[[] for _ in range(self.layers)]

    def _norm(self,x,g):return g*x/np.sqrt((x*x).mean()+1e-6)

    def next(self,step,last,last_pitch,count,past):
        """Log scores for the next symbol on this sixteenth."""
        w=self.w;x=self.seen[step]+w['tok'][last]+w['ab'][last_pitch]+w['cnt'][count]+w['lag'][np.arange(len(past)),past].sum(0)
        self.steps.append(step);keep=4*FAR;back=np.minimum(step-np.array(self.steps[-keep:]),FAR-1);d=len(x)//self.heads
        for i in range(self.layers):
            q,k,v=((self._norm(x,w[f'n{i}'])@w[f'q{i}']).reshape(3,self.heads,d));self.past[i].append((k,v))
            K,V=(np.stack([p[j] for p in self.past[i][-keep:]]) for j in (0,1))
            a=np.einsum('hd,jhd->hj',q,K)/np.sqrt(d)+w[f'r{i}'][:,back];a=np.exp(a-a.max(1,keepdims=True));a/=a.sum(1,keepdims=True)
            x=x+np.einsum('hj,jhd->hd',a,V).reshape(-1)@w[f'o{i}']
            x=x+_gelu(self._norm(x,w[f'm{i}'])@w[f'u{i}']+w[f'ub{i}'])@w[f'v{i}']
        return self._norm(x,w['nf'])@w['out']+w['ob']


def learned_left(pitch,attack,chord,bpm,weights,level=0,heat=.5,seed=0,strike_heat=.9,floor=FLOOR,push=1.):
    """Pitches struck by the left hand on every sixteenth. heat: how freely pitches are drawn, strike_heat: whether to strike
    at all. Too low, and silence, the likelier choice on most sixteenths, takes over.
    Songs whose chords last whole bars can lock it into one long note a bar, so when the last two bars
    held fewer than floor strikes a bar, striking is made likelier by push for each one missing."""
    net=Network(weights,evidence(pitch,attack,chord,bpm,level));rng=np.random.default_rng(seed)
    edges=np.zeros((len(pitch),2),int);symbols=len(weights['ob']);out=[];last=last_pitch=0
    for i in range(len(pitch)):
        base=24+chord[i//8]%12-8;grip=[]
        thin=0 if i<16 else max(0,floor-sum(map(bool,out[-32:]))*16/min(i,32))
        past=np.concatenate([edges[i-k]*(i>=k) for k in LAGS])
        while True:
            z=np.array(net.next(i,last,last_pitch,min(len(grip),HAND),past),float)
            p=np.arange(symbols)+base;ok=(p>=LOW)&(p<=HIGH)
            if pitch[i]:ok&=p<pitch[i]
            if grip:ok&=(p>grip[-1])&(p<=grip[0]+SPAN)
            if len(grip)==HAND:ok[:]=False
            ok[0]=True;z[~ok]=-np.inf
            struck=np.logaddexp.reduce(z[1:])-z[0]+(0 if grip else push*thin)
            if not ok[1:].any() or rng.random()>=1/(1+np.exp(-np.clip(struck/strike_heat,-50,50))):k=0
            else:k=1+int((z[1:]/heat+rng.gumbel(size=symbols-1)).argmax())
            last=k;last_pitch=0 if k==0 else int(p[k])-LOW+1
            if k==0:break
            grip.append(int(p[k]))
        out.append(grip)
        if grip:edges[i]=grip[0]-base,grip[-1]-base
    return out


def pattern_left(pitch,chord):
    """The fixed pattern: root, fifth, octave, held."""
    out=[[] for _ in pitch]
    for i in range(len(pitch)):
        if i%8 in (0,2,4):
            p=36+chord[i//8]%12+{0:0,2:7,4:12}[i%8]
            if p<=HIGH and not 0<pitch[i]<=p:out[i]=[int(p)]
    return out


def agreement(a,b):
    """How many notes two left hands share, counting octaves by half."""
    a,b=({(i,p) for i,g in enumerate(x) for p in g} for x in (a,b));names=lambda x:{(i,p%12) for i,p in x}
    return (2*len(a&b)+len(names(a)&names(b)))/max(len(a)+len(b),1)


def left_hand(score,weights=None,level='medium',tries=3):
    """Grips as dicts with start, end (ticks) and pitches. Each is held to the next one or to the end of its bar."""
    pitch,attack,named=song_grid(score['notes'],score.get('chords') or ());chord=filled(named)
    if not score['notes'] or chord is None:return []
    if weights:      # of a few versions, the one most like the others
        versions=[learned_left(pitch,attack,chord,score['bpm'],weights,LEVELS[level],seed=k) for k in range(tries)]
        struck=max(versions,key=lambda v:sum(agreement(v,o) for o in versions))
    else:struck=pattern_left(pitch,chord)
    entry=8*int(np.flatnonzero(named>=0)[0])       # nothing before the first chord
    at=[i for i,g in enumerate(struck) if g and i>=entry]
    return [dict(start=i*STEP,end=min(j,(i//16+1)*16)*STEP,pitches=struck[i]) for i,j in zip(at,at[1:]+[len(struck)])]


def two_staves(xml,grips,fifths,key_changes=()):
    """Add the left hand as a second staff under a one-voice score from musicsheet.rhythm.musicxml."""
    root=ET.fromstring(xml);key_changes=dict(key_changes)
    for name in root.iter('part-name'):name.text='Piano'
    for name in root.iter('part-abbreviation'):name.text='Pno.'
    for name in root.iter('instrument-name'):name.text='Piano'
    for program in root.iter('midi-program'):program.text='1'
    title=root.find('work/work-title')
    if title is not None and title.text:title.text=title.text.removesuffix(' - violin melody')+' - piano'
    for bar,measure in enumerate(root.findall('part/measure')):
        fifths=key_changes.get(bar,fifths)
        for note in measure.findall('note'):
            place=max(i for i,c in enumerate(note) if c.tag in ('voice','type','dot','accidental','time-modification','stem'))+1
            staff=ET.Element('staff');staff.text='1';note.insert(place,staff)
        if bar==0:
            attributes=measure.find('attributes');clef=attributes.find('clef');clef.set('number','1')
            staves=ET.Element('staves');staves.text='2';attributes.insert(list(attributes).index(clef),staves)
            bass=_add(attributes,'clef',number=2);_add(bass,'sign','F');_add(bass,'line',4)
        _add(_add(measure,'backup'),'duration',BAR)
        cursor=bar*BAR;right=cursor+BAR;mine=[g for g in grips if cursor<=g['start']<right];altered={};written=[]
        signature={s:(1 if fifths>0 else -1) for s in ('FCGDAEB' if fifths>0 else 'BEADGCF')[:abs(fifths)]}
        def write(a,b,pitches):
            for length,kind,dots in _pieces(b-a):
                for j,p in enumerate(pitches or [None]):
                    e=_add(measure,'note')
                    if j:_add(e,'chord')
                    if p is None:_add(e,'rest')
                    else:
                        step,alter,octave=spell_pitch(p,fifths);tag=_add(e,'pitch');_add(tag,'step',step)
                        if alter:_add(tag,'alter',alter)
                        _add(tag,'octave',octave)
                    _add(e,'duration',length)
                    starts=a==first;ends=a+length==b
                    if p is not None and not starts:_add(e,'tie',type='stop')
                    if p is not None and not ends:_add(e,'tie',type='start')
                    _add(e,'voice',2);_add(e,'type',kind)
                    for _ in range(dots):_add(e,'dot')
                    if p is not None and altered.get((step,octave),signature.get(step,0))!=alter:
                        _add(e,'accidental',{-2:'flat-flat',-1:'flat',0:'natural',1:'sharp',2:'double-sharp'}[alter])
                    if p is not None:altered[step,octave]=alter
                    _add(e,'staff',2)
                    if j==0:written.append((e,a,length,kind,p is not None))
                    if p is not None and not (starts and ends):
                        tied=_add(e,'notations')
                        if not starts:_add(tied,'tied',type='stop')
                        if not ends:_add(tied,'tied',type='start')
                a+=length
        for g in mine:
            if g['start']>cursor:first=cursor;write(cursor,g['start'],None)
            first=g['start'];write(first,min(g['end'],right),g['pitches']);cursor=min(g['end'],right)
        if cursor<right:first=cursor;write(cursor,right,None)
        _beams(written)
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n'+ET.tostring(root,encoding='unicode')


def played(score,grips):
    """Both hands as one list of notes, the accompaniment softer than the melody."""
    left=[dict(start=g['start'],end=g['end'],pitch=p,velocity=60) for g in grips for p in g['pitches']]
    return sorted(score['notes']+left,key=lambda n:(n['start'],n['pitch']))


def _beams(written):
    """Join eighths and sixteenths within each half bar of eighths, else within each beat."""
    depth={'eighth':1,'16th':2,'32nd':3};groups=[];group=[];half=BAR//2
    fine={a//half for _,a,_,kind,sounds in written if sounds and depth.get(kind,0)>1}
    for item in written:
        e,a,length,kind,sounds=item;key=a//half if a//half not in fine else (a//half,a//(BAR//4))
        if not sounds or kind not in depth:
            groups.append(group);group=[];continue
        if group and (key!=last or a!=group[-1][1]+group[-1][2]):groups.append(group);group=[]
        group.append(item);last=key
    for group in groups+[group]:
        for i,(e,_,_,kind,_) in enumerate(group):
            if len(group)<2:break
            for level in range(1,depth[kind]+1):
                before=i>0 and depth[group[i-1][3]]>=level;after=i+1<len(group) and depth[group[i+1][3]]>=level
                value='continue' if before and after else 'end' if before else 'begin' if after else 'forward hook' if i==0 else 'backward hook'
                beam=ET.Element('beam',number=str(level));beam.text=value
                e.insert([c.tag for c in e].index('staff')+1,beam)
                if level>1:e.remove(beam);e.insert([c.tag for c in e].index('beam')+level-1,beam)

"""Put the recognized words under the notes, one syllable per note.

The words, and roughly when each syllable is sung, come from the lyric stage. Notes and syllables run in the same order,
so the best pairing is one path through both. A note without a syllable of its own holds the one before it, and
words that no note was found for are left out. Everything here is a reading of the recording, never a published lyric.
"""
import re
import numpy as np

EARLY=.05               # notes start this long before the vowel is loudest, on average
SPREAD=.12              # timing difference, in seconds, that costs one unit
TIMING=.5               # weight of timing against sound
HELD=4.                 # cost of a note that gets no syllable of its own
MISSED=4.               # cost of a recognized syllable that gets no note
UNKNOWN=1.5             # cost of a pair when the sounds cannot be compared
FAR=1.5                 # seconds: never pair across more than this
CHANCE=8.               # word choice: a syllable must fit better than this to be worth keeping
SURE=2.                 # word choice: weight of the recognizer's own confidence
PHRASE=3.               # word choice: weight of the recognizer's confidence in the whole phrase
LOOPING=4.              # word choice: cost per syllable in a phrase that repeats itself suspiciously
SQUEEZED=2.             # word choice: cost per syllable of a word given almost no time
SWITCH=1.7              # word choice: cost of changing between readings
APART=.06               # word choice: seconds that words from different readings may overlap
HOLD_GAP=.12            # seconds of silence that end a held syllable
VOWELS=set('aeiouyɑɒæɛɜɞəɚɐɪɨʉɯʊʌɔœøɵɶᵻ')

def hangul(text):return re.findall('[가-힣]',text)

def pieces(word,n):
    """Split a word as sung on n syllables. Fewer parts come back when the spelling has fewer vowels."""
    word=word.strip()
    if hangul(word):
        out=[]
        for part in re.findall(r"[가-힣]|[^가-힣\s]+",word):
            if hangul(part) or not out:out.append(part)
            elif re.search('[A-Za-z]',part):out.append(part)
            else:out[-1]+=part
        return out
    if n<2:return [word]
    runs=[m for m in re.finditer(r"[aeiouy]+",word,re.I)]
    runs=[m for i,m in enumerate(runs) if not (m.end()==len(word.rstrip(".,!?'\"")) and m.group().lower()=='e' and len(runs)>n)]
    while len(runs)>n:runs.pop(min(range(1,len(runs)),key=lambda i:runs[i].start()-runs[i-1].end()))
    cuts=[0]
    for a,b in zip(runs,runs[1:]):
        gap=b.start()-a.end();cut=a.end() if gap<2 else a.end()+gap//2
        if word[cut-1:cut+1].lower() in('th','sh','ch','ng','ph','wh','ck') and gap>=2:cut=a.end() if word[cut-1:cut+1].lower()!='ng' and word[cut-1:cut+1].lower()!='ck' else cut+1
        cuts.append(cut)
    return [word[a:b] for a,b in zip(cuts,cuts[1:]+[len(word)])]

def units(alignment):
    """Syllables in reading order: text, place in the word, and when the vowel is sung."""
    S=alignment['syllables'];out=[]
    for w,word in enumerate(alignment['words']):
        at=[S[i]['nucleus_s'] for i in word['syllables']];a,b=word['asr_start_s'],word['asr_end_s'];text=word['text'].strip(' .,!?"“”')
        if not re.search(r'\w',text):continue
        p=pieces(text,max(1,len(at)));n=len(p)
        if len(at)!=n:at=list(np.interp((np.arange(n)+.5)/n,(np.arange(len(at))+.5)/len(at),at)) if len(at)>1 else list(a+(b-a)*(np.arange(n)+.3)/n)
        sure=float(word.get('asr_confidence',0))
        phones=[S[i].get('phones') for i in word['syllables']]
        out+=[dict(text=x,word=w,at=float(t),sure=sure,phones=phones[k] if len(phones)==n else None) for k,(x,t) in enumerate(zip(p,at))]
    return out

def _columns(phone,names,vocab):
    """How much each class of the sound model counts as this phone: itself fully, close relatives partly."""
    vowel=lambda x:any(c in VOWELS for c in x)
    w=np.array([.6 if x and x[0]==phone[0] and vowel(x)==vowel(phone) else 0. for x in names],'f4')
    if phone in vocab:w[vocab[phone]]=1
    return w

def sound_cost(starts,U,times,probs,vocab):
    """How badly each syllable's vowel and consonants fit what is heard at each note. NaN where the sounds are unknown."""
    s=np.asarray(starts,float);n=len(s);after=np.r_[s[1:],s[-1]+1];names=['']*probs.shape[1]
    for k,v in vocab.items():
        if v<len(names):names[v]=k
    def loudest(a,b):
        out=np.zeros((n,probs.shape[1]),'f4');i=np.searchsorted(times,a);j=np.searchsorted(times,b)
        for k in range(n):
            if i[k]<len(times):out[k]=probs[i[k]:max(j[k],i[k]+1)].max(0)
        return out
    inside=loudest(s-.04,np.minimum(after-.02,s+.6));around=loudest(s-.18,s+.12);seen={}
    def heard(phone,where,key):
        if (phone,key) not in seen:seen[phone,key]=np.log((where*_columns(phone,names,vocab)).max(1)+.01)
        return seen[phone,key]
    C=np.full((n,len(U)),np.nan)
    for j,u in enumerate(U):
        if not u['phones']:continue
        vowel=heard(u['phones'][-1],inside,0);first=[p for p in u['phones'][:-1] if p!=u['phones'][-1]]
        C[:,j]=-(.65*vowel+.35*np.mean([heard(p,around,1) for p in first],0) if first else vowel)
    return C

def word_scores(alignment,times,probs,vocab):
    """How much better each word's sounds fit the recording than chance, summed over its syllables. None: not usable."""
    names=['']*probs.shape[1];seen={};out=[]
    for k,v in vocab.items():
        if v<len(names):names[v]=k
    def heard(phone,a,b):
        if phone not in seen:seen[phone]=np.log((probs*_columns(phone,names,vocab)).max(1)+.01)
        i,j=np.searchsorted(times,[a,b]);return float(seen[phone][i:max(j,i+1)].max()) if i<len(times) else np.log(.01)
    S=alignment['syllables']
    for w in alignment['words']:
        own=[S[i] for i in w['syllables']];long=w['asr_end_s']-w['asr_start_s']
        if not own:out.append(None);continue
        total=0.
        for u in own:
            t=u['nucleus_s'];rest=[p for p in u['phones'][:-1] if p!=u['phones'][-1]]
            fit=heard(u['phones'][-1],t-.06,t+.08)
            if rest:fit=.65*fit+.35*np.mean([heard(p,t-.25,t+.04) for p in rest])
            total+=fit
        each=CHANCE+SURE*np.log(max(w['asr_confidence'],.01))+PHRASE*w.get('phrase_logprob',0.)
        each-=LOOPING*(w.get('phrase_repetition',0.)>2.4)+SQUEEZED*(long<.05*len(own))
        out.append(total+each*len(own))
    return out

def choose(runs,times,probs,vocab):
    """One reading of the song from several: at every moment the words whose sounds are really there, in order and without overlap.

    runs: what align_lyrics returned for each language and window layout. Changing runs costs a little, so phrases stay whole.
    """
    W=[]
    for r,run in enumerate(runs):
        for i,(w,score) in enumerate(zip(run['words'],word_scores(run,times,probs,vocab))):
            if score is None:continue
            W.append((w['asr_start_s'],w['asr_end_s'],score,r,i))
    W.sort(key=lambda w:(w[0],w[3],w[4]));n=len(W)
    if not n:return dict(words=[],syllables=[])
    a,b,score,run=(np.array([w[k] for w in W],float) for k in range(4));best=np.zeros(n);back=np.full(n,-1)
    for j in range(n):
        value=score[j]-SWITCH
        ok=np.flatnonzero((b[:j]<=a[j]+APART)|(run[:j]==run[j])) if j else []      # neighbours within one reading may touch
        if len(ok):
            v=best[ok]-SWITCH*(run[ok]!=run[j]);k=int(v.argmax())
            if v[k]>-SWITCH:value=score[j]+v[k];back[j]=ok[k]
        best[j]=value
    j=int(best.argmax());path=[]
    while j>=0:path.append(j);j=back[j]
    words=[];syllables=[]
    for j in reversed(path):
        _,_,_,r,i=W[j];w=dict(runs[r]['words'][i]);own=[dict(runs[r]['syllables'][k],word_index=len(words)) for k in w['syllables']]
        w['syllables']=list(range(len(syllables),len(syllables)+len(own)));syllables+=own;words.append(w)
    return dict(words=words,syllables=syllables)

def match(starts,U,sound=None):
    """Index of the syllable for every note, or -1. Order is kept. sound: what sound_cost returns."""
    n,m=len(starts),len(U)
    if not n or not m:return [-1]*n
    apart=np.abs(np.array([u['at'] for u in U])-EARLY-np.asarray(starts,float)[:,None])
    pair=np.where(apart<FAR,TIMING*np.minimum(apart/SPREAD,3)+.15*apart,1e9)
    pair+=np.where(np.isfinite(sound),sound,UNKNOWN) if sound is not None else UNKNOWN
    skipped=np.r_[0,np.cumsum([MISSED*(.4+.6*u['sure']) for u in U])]
    # cost[j]: everything up to this note paired with the first j syllables
    cost=skipped.copy();step=np.full((n+1,m+1),2)
    for i in range(1,n+1):
        held=cost+HELD;own=np.r_[np.inf,cost[:-1]+pair[i-1]];best=np.minimum(held,own)-skipped;cost=np.minimum.accumulate(best)
        step[i]=np.where(cost<best-1e-9,2,np.where(own<=held,0,1));cost=cost+skipped
    i,j=n,m;out=[-1]*n
    while i or j:
        k=step[i,j]
        if k==0 and i:i-=1;j-=1;out[i]=j
        elif k==1 and i:i-=1
        else:j-=1
    return out

def attach(notes,alignment,phonetics=None,vocab=None):
    """The notes, each with lyric=dict(text, syllabic) as MusicXML wants it, or lyric=dict(held=True) when it carries on the one before."""
    U=units(alignment);on=[n['start_s'] for n in notes]
    if not U or not notes:return [dict(n) for n in notes]
    sound=sound_cost(on,U,*phonetics,vocab) if phonetics is not None and vocab else None
    own=match(on,U,sound);kept=set(own);words={}
    for k in sorted(kept-{-1}):words.setdefault(U[k]['word'],[]).append(k)
    out=[];last=None
    for note,k in zip(notes,own):
        note=dict(note);note.pop('lyric',None)
        if k>=0:
            w=words[U[k]['word']];i=w.index(k);syllabic='single' if len(w)==1 else 'begin' if i==0 else 'end' if i==len(w)-1 else 'middle'
            note['lyric']=dict(text=U[k]['text'],syllabic=syllabic)
        # a note right behind a sung syllable holds it; after a breath or an unheard word nothing is claimed
        elif last is not None and 'lyric' in last and note['start_s']-last['end_s']<HOLD_GAP and note['midi']!=last['midi']:note['lyric']=dict(held=True)
        out.append(note);last=note
    return out

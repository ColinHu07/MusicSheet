"""Put the recognized words under the notes, one syllable per note.

The words, and roughly when each syllable is sung, come from the lyric stage. Notes and syllables run in the same order,
so the best pairing is one path through both. A note without a syllable of its own holds the one before it, and
words that no note was found for are left out. Everything here is a reading of the recording, never a published lyric.
"""
import re
from difflib import SequenceMatcher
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
ANYTHING=-1.            # pasted lyrics: log score of a moment that belongs to no word
LEFT_OUT=10.            # pasted lyrics: cost per phone of a word that is not sung
FITS=.05                # pasted lyrics: at least this share of the words must have been heard too
PULL=2.                 # pasted lyrics: how strongly a word is held near where the recognizer heard it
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

def read_text(text,g2p):
    """Words of pasted lyrics with their phones. Headings such as [Chorus] and bare marks are left out."""
    text=re.sub(r'\[[^\]\n]*\]|\([x×]?\s*\d+\s*[x×]?\)',' ',text.replace('’',"'").replace('‘',"'"));out=[]
    for word in re.split(r'[\s\-–—]+',text):
        bare=word.strip('.,!?;:"“”()~*…\'')
        phones=g2p(bare) if re.search(r'\w',bare) else []
        if phones:out.append(dict(text=bare,phones=phones))
    return out

def _anchors(words,heard):
    """Rough time of the pasted words that the recognizer also heard, from runs of equal syllables."""
    norm=lambda x:re.sub(r"[^\w]",'',x.lower())
    def parts(W,times=None):
        return [(c,i) for i,w in enumerate(W) for c in (hangul(w['text']) or [norm(w['text'])]) if c]
    A,B=parts(words),parts(heard['words']);at={}
    for k in SequenceMatcher(None,[a for a,_ in A],[b for b,_ in B],autojunk=False).get_matching_blocks():
        if k.size<3:continue
        for q in range(k.size):
            w=heard['words'][B[k.b+q][1]];at.setdefault(A[k.a+q][1],(w['asr_start_s']+w['asr_end_s'])/2)
    return at

def sing(words,times,probs,vocab,heard=None):
    """When each pasted word is sung: one path through the whole song. Same shape as align_lyrics returns.

    Between words anything may happen (instruments, ad-libs that are not in the text), and words that are not sung
    can be left out at a cost. heard: the recognizer's own reading, which roughly places the words it got right.
    """
    names=['']*probs.shape[1];cols={};word_of=[];sound=[];kind=[]      # kind 0: between words, 1: phone, 2: gap inside a word
    for k,v in vocab.items():
        if v<len(names):names[v]=k
    blank=np.log(probs[:,0]+1e-3);rest=np.maximum(blank,ANYTHING);gap=len(words)
    for w,word in enumerate(words):
        word_of.append(w);sound.append(None);kind.append(0)
        for i,p in enumerate(word['phones']):
            if i:word_of.append(w);sound.append(None);kind.append(2)
            word_of.append(w);sound.append(p);kind.append(1)
            if p not in cols:cols[p]=np.log((probs*_columns(p,names,vocab)).max(1)+3e-3)
    word_of.append(gap);sound.append(None);kind.append(0)
    kind=np.array(kind);word_of=np.array(word_of);n=len(kind);between=np.flatnonzero(kind==0);T=len(times)
    order=list(cols);C=np.stack([rest,blank,*(cols[p] for p in order)],1).astype('f4')
    column=np.array([0 if k==0 else 1 if k==2 else 2+order.index(p) for k,p in zip(kind,sound)])
    pull=np.full(gap+1,np.nan)
    for w,t in (_anchors(words,heard) if heard else {}).items():pull[w]=t
    has=np.isfinite(pull)[word_of]&(kind==1);aim=np.nan_to_num(pull)[word_of]
    phone=kind==1;hop=np.zeros(n,bool);hop[2:]=phone[2:]&phone[:-2]&(np.array([a!=b for a,b in zip(sound[2:],sound[:-2])]))
    left_out=np.r_[0,np.cumsum([LEFT_OUT*len(w['phones']) for w in words])]
    score=np.full(n,-np.inf);score[between]=-left_out*1.;back=np.zeros((T,n),np.int8);came=np.zeros((T,len(between)),np.int32)
    came[0]=0;idx=np.arange(len(between))
    for t in range(T):
        if t:
            one=np.r_[-np.inf,score[:-1]];two=np.where(hop,np.r_[-np.inf,-np.inf,score[:-2]],-np.inf)
            best=np.maximum(np.maximum(score,one),two);back[t]=np.where(score>=best,0,np.where(one>=best,1,2))
        else:best=score
        e=C[t,column]
        if has.any():e=e-np.where(has,PULL*np.minimum(np.maximum(abs(times[t]-aim)-.4,0),3),0)
        score=best+e
        # words may be passed over between two rests
        r=score[between]+left_out;m=np.maximum.accumulate(r);first=np.maximum.accumulate(np.where(r>=m,idx,0));came[t]=first;score[between]=m-left_out
    state=n-1 if score[n-1]>=score[n-2] else n-2;path=np.empty(T,int)
    place=np.full(n,-1);place[between]=idx
    for t in range(T-1,-1,-1):
        if kind[state]==0:state=between[came[t,place[state]]]
        path[t]=state;state-=back[t,state]
    out=dict(words=[],syllables=[]);base=0;spans={}
    for t,k in enumerate(path):spans.setdefault(int(k),[]).append(t)
    for w,word in enumerate(words):
        states=[base+1+2*i for i in range(len(word['phones']))];base+=2*len(word['phones'])
        if any(k not in spans for k in states):continue
        peak=[spans[k][int(np.argmax(C[spans[k],column[k]]))] for k in states]
        nuclei=[i for i,p in enumerate(word['phones']) if any(c in VOWELS for c in p)]
        row=dict(text=word['text'],asr_start_s=float(times[spans[states[0]][0]]),asr_end_s=float(times[spans[states[-1]][-1]]+.02),asr_confidence=1.,syllables=[])
        for j,i in enumerate(nuclei):
            row['syllables'].append(len(out['syllables']))
            out['syllables'].append(dict(word_index=len(out['words']),nucleus_s=float(times[peak[i]]),phones=word['phones'][(nuclei[j-1]+1 if j else 0):i+1]))
        out['words'].append(row)
    return out

def follow(text,g2p,times,probs,vocab,heard):
    """The pasted lyrics lined up with the recording, or None when they clearly belong to something else."""
    words=read_text(text,g2p)
    if not words or len(_anchors(words,heard))<FITS*len(words):return None
    return sing(words,times,probs,vocab,heard)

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

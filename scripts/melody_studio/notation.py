"""Keep edit identity, fixed score ticks and the source clock separate."""
from pathlib import Path
from io import BytesIO
import json
import math
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from musicsheet.rhythm import (
    DIV, BAR, musicxml, read_musicxml, quantize_rhythm, _notation_triplet_contexts)
from musicsheet.beat_map import beat_map, to_steady
from musicsheet.simple_rhythm import sounds_ternary, write_rhythm
from musicsheet.midi import midi_bytes
from musicsheet.audio import sha256
from musicsheet.chords import bass_notes, name_chords
from musicsheet.strings import PROGRAM
from musicsheet.key import key_sections, sung_scale
from musicsheet.learned_rhythm import RhythmModel

# One octave of tempos. Audio alone rarely tells 72 from 144 BPM, so faster songs are written in half time.
TEMPO_RANGE = range(70, 140)
# The 128 ms analysis window makes onset flux rise early (13-26 ms on synthetic clicks).
FLUX_LEAD_S = .02


def beat_phase(times, flux, bpm, log_mel=None):
    """Beat time modulo one period: strongest average attack, with extra weight on the bass."""
    period = 60/bpm
    offsets = np.arange(0, period, .005)
    beats = np.arange(max(int((times[-1]-period)/period), 1))*period
    def average_attack(values):
        scores = np.array([np.interp(offset+beats, times, values).mean() for offset in offsets])
        return (scores-scores.mean())/max(float(scores.std()), 1e-9)
    scores = average_attack(flux)
    if log_mel is not None:
        # Bass and kick mark the beat; hi-hats alone often favour the off-beat.
        rise = np.maximum(np.diff(np.asarray(log_mel, float)[:, :6], axis=0), 0).mean(axis=1)
        scores = scores+.5*average_attack(np.r_[0, rise])
    phase = float((offsets[int(np.argmax(scores))]+FLUX_LEAD_S) % period)
    concentration = abs(np.sum(flux*np.exp(2j*np.pi*times/period)))/max(float(flux.sum()), 1e-9)
    return phase, float(concentration)


def estimate_grid(features, bpm=None):
    """Integer tempo and pulse phase from recording onset flux only."""
    times = np.asarray(features['times_s'], float)
    if len(times) < 20:
        raise ValueError('Audio feature sequence is too short for notation')
    flux = np.asarray(features['onset_flux'], float)
    flux = np.maximum(flux - np.percentile(flux, 35), 0)
    candidates = []
    def coherence(rate):
        return float(abs(np.sum(flux*np.exp(2j*np.pi*times*rate/60)))/max(float(flux.sum()),1e-9))
    for candidate in TEMPO_RANGE:
        # Long-span pulse agreement at the beat, half-beat and quarter-beat tells
        # neighbouring tempos apart; short-lag autocorrelation could not.
        pulse = [coherence(candidate*k) for k in (1, 2, 4)]
        candidates.append(dict(bpm=candidate, score=pulse[0]+.5*pulse[1]+.5*pulse[2],
                               phase_coherence=pulse[0]))
    candidates.sort(key=lambda x: -x['score'])
    if bpm is None:
        bpm = candidates[0]['bpm']
        method = 'Onset-flux phase coherence at beat, half and quarter beat, integer 70..139 BPM; faster songs read as half time'
    else:
        if not isinstance(bpm, int) or not 30 <= bpm <= 240:
            raise ValueError('BPM override must be an integer in 30..240')
        method = 'Explicit user BPM override; phase estimated from recording onset flux'
    phase, concentration = beat_phase(times, flux, bpm, features['log_mel'] if 'log_mel' in features else None)
    return dict(bpm=bpm, beat_phase_s=phase, phase_concentration=concentration,
                method=method, candidate_tempos=candidates[:8], score_used=False,
                meter='4/4 provisional; downbeat from harmonic change, see find_downbeat', key='No key signature asserted; explicit accidentals')


def find_downbeat(features, bpm, beat_phase):
    """Time of the first bar line, assuming 4/4: where chords change and the bass comes in."""
    times = np.asarray(features['times_s'], float)
    chroma = np.asarray(features['chroma'], float)
    if chroma.shape[0] != len(times):
        chroma = chroma.T
    period = 60/bpm
    beats = np.arange(beat_phase, times[-1]-2*period, period)
    if len(beats) < 32:
        return float(beat_phase), dict(applied=False, reason='recording too short')
    def mean(values, start, end):
        total = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
        a = np.clip(np.searchsorted(times, beats+start), 0, len(times)-1)
        z = np.clip(np.searchsorted(times, beats+end), a+1, len(times))
        return (total[z]-total[a])/(z-a)[:, None]
    def unit(values):
        return values/np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-9)
    # Two beats either side: one beat alone mistakes a pushed chord or passing note for the change.
    evidence = [1-(unit(mean(chroma, -2*period, -.03))*unit(mean(chroma, .03, 2*period))).sum(axis=1)]
    if 'log_mel' in features:
        bass = np.asarray(features['log_mel'], float)[:, :6]
        rise = np.r_[0, np.maximum(np.diff(bass, axis=0), 0).mean(axis=1)]
        evidence += [mean(rise[:, None], -.05, .08)[:, 0], mean(bass.mean(axis=1)[:, None], 0, period/2)[:, 0]]
    scores = np.zeros(4)
    for values in evidence:
        values = values[4:]  # No full bar of audio precedes the first beats.
        if values.std() > 1e-6:
            scores += [values[(k-4) % 4::4].mean()/values.std() for k in range(4)]
    if np.ptp(scores) < .05:
        return float(beat_phase), dict(applied=False, reason='no chord or bass change')
    scores -= scores.mean()
    return float(beat_phase+period*int(np.argmax(scores))), dict(applied=True, bar_line_evidence_by_beat=scores.tolist())


def score_origin(notes, features, grid):
    """Bar-one time on the source clock, aligned to the vocal pulse.

    Singing that starts before the first bar line heard gets earlier bars. Bar one may then begin before
    the recording does (a negative time); its notes never do.
    """
    period = 60/grid['bpm']
    first = notes[0]['start_s']
    origin, _ = find_downbeat(features, grid['bpm'], grid['beat_phase_s'])
    while origin > first:
        origin -= 4*period
    # Singers sit slightly behind or ahead of the band all song long. A larger offset is not latency.
    pulse = np.exp(4j*np.pi*(np.array([n['start_s'] for n in notes])-origin)/period).mean()
    late = float(np.angle(pulse)/(4*np.pi))
    if len(notes) >= 12 and abs(pulse) >= .25 and abs(late) <= .15:
        origin += late*period
    return origin-4*period if origin > first else origin


def phrase_dynamics(notes, features_dir, bpm):
    """Bounded source-RMS expression; one written velocity per short phrase block."""
    path=Path(features_dir)/'vocal_features.npz'
    if not path.exists() or not notes:
        return [dict(n,velocity=82) for n in notes],dict(method='constant_velocity_missing_vocal_features',velocity=82)
    with np.load(path) as features:
        times=np.asarray(features['times_s']);rms=np.asarray(features['rms'])
    period=60/bpm
    groups=[];current=[];start=None;previous=None
    for i,note in enumerate(notes):
        if current and (note['start_s']-previous['end_s']>=.65*period or note['start_s']-start>=8*period):
            groups.append(current);current=[]
        if not current:start=note['start_s']
        current.append(i);previous=note
    if current:groups.append(current)
    levels=[]
    for group in groups:
        mask=np.zeros(len(times),bool)
        for i in group:mask|=(times>=notes[i]['start_s'])&(times<notes[i]['end_s'])
        samples=rms[mask]
        levels.append(float(np.median(samples[samples>1e-5])) if (samples>1e-5).any() else 1e-5)
    db=20*np.log10(np.maximum(levels,1e-5))
    center=float(np.median(db));span=max(float(np.percentile(db,85)-np.percentile(db,15)),6.)
    desired=np.clip(82+(db-center)/span*16,70,96)
    # Smooth neighboring phrase levels and limit abrupt MIDI jumps. This changes
    # velocity only; no random pitch, onset, duration or timing humanization.
    smooth=[]
    for i,value in enumerate(desired):
        local=float(np.median(desired[max(0,i-1):min(len(desired),i+2)]))
        smooth.append(int(round(np.clip(local,smooth[-1]-6,smooth[-1]+6))) if smooth else int(round(local)))
    output=[dict(n) for n in notes];records=[]
    for group,level,velocity in zip(groups,levels,smooth):
        for i in group:output[i]['velocity']=velocity
        records.append(dict(first_event=group[0],last_event=group[-1],vocal_rms=level,velocity=velocity))
    return output,dict(method='Local vocal RMS, median-smoothed phrase blocks up to eight beats; velocities 70..96, adjacent change at most six',
        source_features_sha256=sha256(path),written_to_musicxml=True,timing_changed=False,groups=records)


def follow_singer(notes, bpm, origin, reach=4., coherence=.4, limit=.15):
    """Take out how far the voice runs ahead of or behind the eighth-note pulse around each note.

    score_origin corrects one average offset for the song; singers drift from phrase to phrase.
    More than limit is syncopation (a run of off-beat sixteenths looks the same), so it stays as sung.
    Only the times used for writing rhythm change. reach and limit are in beats.
    """
    if not notes:
        return []
    period = 60/bpm
    starts = np.array([n['start_s'] for n in notes])
    pulse = np.exp(4j*np.pi*(starts-origin)/period)
    moved = []
    for note, start in zip(notes, starts):
        weight = np.exp(-.5*((starts-start)/(reach*period))**2)
        weight[weight < .01] = 0
        mean = (weight*pulse).sum()/weight.sum()
        steady = abs(mean) >= coherence and (weight > .1).sum() >= 6
        lag = float(np.angle(mean)/(4*np.pi))
        lag = lag*period if steady and abs(lag) <= limit else 0.
        moved.append(dict(note, start_s=note['start_s']-lag, end_s=note['end_s']-lag))
    earliest = min(origin, float(starts[0]))
    for note in moved:
        note['start_s'] = max(note['start_s'], earliest)
        earliest = note['start_s']+.03
    for note, following in zip(moved, moved[1:]):
        note['end_s'] = min(max(note['end_s'], note['start_s']+.03), following['start_s'])
    moved[-1]['end_s'] = max(moved[-1]['end_s'], moved[-1]['start_s']+.03)
    return moved


def violin_shift(pitches):
    """Octaves up, in semitones: the tune above the open G string, and its middle at G4 or higher.

    A low singer copied as sung would keep the violin on its lowest string. A few stray low notes do not decide
    for the whole song; in_reach moves those on their own.
    """
    if not len(pitches):
        return 0
    low = sorted(pitches)[int(len(pitches)*.03)]
    shift = max(0, 12*math.ceil((55-low)/12))
    if np.median(pitches)+shift < 67 and max(pitches)+shift+12 <= 93:
        shift += 12
    return shift


def in_reach(pitch):
    """The same note in the nearest octave a violin plays comfortably: open G string to C7."""
    while pitch < 55:
        pitch += 12
    while pitch > 96:
        pitch -= 12
    return pitch


def song_clock(raw, features):
    """Beat grid, tempo map (None when steady), the notes on the steady clock, and the time of bar one."""
    grid = estimate_grid(features)
    beats = beat_map(features['times_s'], features['onset_flux'], grid['bpm']) if raw else None
    if beats:
        # Everything after this works on a clock where the song keeps one tempo.
        features = dict(features, times_s=to_steady(features['times_s'], beats))
        grid = estimate_grid(features, grid['bpm'])
    moved = [dict(n, start_s=float(to_steady(n['start_s'], beats)), end_s=float(to_steady(n['end_s'], beats))) for n in raw]
    return grid, beats, moved, score_origin(moved, features, grid) if raw else 0


def as_written(notes, bpm, origin):
    """Notes whose places musicsheet/sheet_sense.py already chose. None when that was on another clock."""
    if not all('written' in n for n in notes):
        return None
    places = np.array([[n['written']['start_s'], n['written']['end_s']] for n in notes])
    places = (places-origin)*bpm/15
    ticks = np.round(places).astype(int)
    if abs(places-ticks).max() > .1 or ticks.min() < 0:
        return None
    return [dict(n, tick_start=int(a)*12, tick_end=int(b)*12) for n, (a, b) in zip(notes, ticks)]


def arrange(raw, features, duration):
    with np.load(features/'audio_features.npz') as z:
        grid, beats, moved, phase = song_clock(raw, z)
        chroma = z['chroma']
        harmony = dict(times=to_steady(z['times_s'], beats), chroma=chroma,
                       bass=bass_notes(z['midi'], z['cqt_magnitude']) if 'cqt_magnitude' in z else None)
        chroma = chroma.mean(axis=1 if chroma.shape[0] == 12 else 0)
    profiles = [[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88],
                [6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17]]
    _, tonic, minor = max((float(np.corrcoef(chroma,np.roll(profile,k))[0,1]), k, mode)
                          for mode,profile in enumerate(profiles) for k in range(12))
    tonic = (tonic+3*minor)%12
    sections = []
    if (features/'vocal_features.npz').is_file():
        with np.load(features/'vocal_features.npz') as z:
            sung = sung_scale(z)
            sections = key_sections(z)
        # The sung pitches settle the key better than the backing track's chroma.
        tonic = tonic if sung is None else sung
    signature = [0,-5,2,-3,4,-1,6,1,-4,3,-2,5]
    fifths = signature[sections[0][1]] if len(sections) > 1 else signature[tonic]
    bpm = grid['bpm']
    # A new key is written at the bar line nearest to where the singing changes.
    changes = [[max(1, round((float(to_steady(start, beats))-phase)*bpm/240)), signature[k]] for start, k in sections[1:]]
    shift = violin_shift([n['midi'] for n in raw])
    voiced,_ = phrase_dynamics([dict(n,midi=in_reach(n['midi']+shift)) for n in raw],features,bpm)
    aligned = follow_singer([dict(n,start_s=m['start_s'],end_s=m['end_s']) for n,m in zip(voiced,moved)],bpm,phase)
    if sounds_ternary(aligned,bpm,phase):
        model_dir = ROOT/'checkpoints/rhythm_network_r01_20261031_run3'
        strength = json.loads((model_dir/'FROZEN_BEFORE_EVALUATION.json').read_text())['decoder_strength']
        quantized,_ = quantize_rhythm(aligned,bpm,phase,RhythmModel(model_dir),strength)
    else:
        quantized = as_written(voiced,bpm,phase) or write_rhythm(aligned,bpm,phase)
    notes = [dict(id=f'n{i}',start=n['tick_start'],end=n['tick_end'],pitch=n['midi'],
                  velocity=n.get('velocity',80),**({'lyric':n['lyric']} if n.get('lyric') else {})) for i,n in enumerate(quantized)]
    chords = name_chords(bpm=bpm, phase=phase, duration=float(to_steady(duration, beats)), fifths=fifths, key_changes=changes, **harmony)
    return dict(chords=chords,bpm=bpm,phase=phase,shift=shift,fifths=fifths,duration=duration,beats=beats,key_changes=changes,
                contexts=_notation_triplet_contexts(quantized),notes=notes,
                review_ids=[f'n{i}' for i,n in enumerate(quantized) if n.get('extra_review')])


def import_example(xml, meta):
    notes = read_musicxml(xml)['parts']['P1']
    scale = DIV * meta['bpm']/60
    contexts, cursor, beginning = [], 0, None
    for el in ET.parse(xml).findall('./part/measure/note'):
        ticks = int(el.findtext('duration'))
        if el.find('./notations/tuplet[@type="start"]') is not None:
            beginning = cursor
        cursor += ticks
        if el.find('./notations/tuplet[@type="stop"]') is not None and beginning is not None:
            contexts.append(dict(start=beginning,end=cursor,group=str(beginning)))
            beginning = None
    review_ids = sorted({el.get('id','').split('_')[0] for el in ET.parse(xml).findall('.//note[@color]')})
    return dict(bpm=meta['bpm'],phase=meta['phase'],shift=meta['violin_shift_semitones'],review_ids=review_ids,
                fifths=meta['written_key_fifths'],duration=meta['duration_s'],contexts=contexts,
                notes=[dict(id=f'n{i}',start=round(n['start_s']*scale),end=round(n['end_s']*scale),
                            pitch=n['midi'],velocity=n.get('velocity',80)) for i,n in enumerate(notes)])


def check_lyric(lyric):
    """A sung syllable, or a mark that the note carries on the one before."""
    if not isinstance(lyric,dict):
        raise ValueError('Invalid syllable.')
    if lyric.get('held') is True:
        return dict(held=True)
    text = lyric.get('text')
    if not isinstance(text,str) or not 0<len(text.strip())<=40 or not text.isprintable():
        raise ValueError('A syllable needs 1 to 40 characters.')
    if lyric.get('syllabic') not in ('single','begin','middle','end'):
        raise ValueError('Invalid syllable position.')
    return dict(text=text.strip(),syllabic=lyric['syllabic'])


def validate(notes):
    if not isinstance(notes,list) or len(notes)>20000:
        raise ValueError('Expected a list of up to 20,000 notes.')
    clean, ids = [], set()
    for n in notes:
        if not isinstance(n,dict):
            raise ValueError('Invalid note.')
        uid = n.get('id')
        if not isinstance(uid,str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',uid) or uid in ids:
            raise ValueError('Each note needs a unique ID.')
        ids.add(uid)
        if any(type(n.get(k)) is not int for k in ('start','end','pitch','velocity')):
            raise ValueError('Pitch and timing must use whole MIDI notes and score ticks.')
        if not (0<=n['start']<n['end']<=BAR*2048 and 0<=n['pitch']<=127 and 1<=n['velocity']<=127):
            raise ValueError('Check the pitch, position and length of the selected note.')
        clean.append({k:n[k] for k in ('id','start','end','pitch','velocity')})
        if n.get('lyric') is not None:
            clean[-1]['lyric'] = check_lyric(n['lyric'])
    clean.sort(key=lambda n:n['start'])
    if any(a['end']>b['start'] for a,b in zip(clean,clean[1:])):
        raise ValueError('These notes overlap. Shorten the previous note or enable “Shift following notes”.')
    return clean


def engrave(score, title):
    notes = validate(score['notes'])
    edges = {n[k] for n in notes for k in ('start','end')}
    # Preserve original tuplet groups unless an edit introduces a straight subdivision inside.
    groups = [g for g in score['contexts'] if any(g['start']<t<g['end'] and t%3 for t in edges)
              and all((t-g['start'])%8==0 for t in edges if g['start']<t<g['end'])]
    for t in sorted(edges):
        if t%3 and not any(g['start']<=t<=g['end'] for g in groups):
            a=(t//24)*24
            if any((v-a)%8 for v in edges if a<v<a+24):
                raise ValueError('This edit mixes straight and triplet subdivisions within half a beat. Choose another position or length.')
            groups.append(dict(start=a,end=a+24,group=str(a)))
    flagged=set(score.get('review_ids',[]))
    events = [dict(tick_start=n['start'],tick_end=n['end'],midi=n['pitch'],velocity=n['velocity'],
                   extra_review=n['id'] in flagged,lyric=n.get('lyric')) for n in notes]
    return musicxml(events,score['bpm'],score['phase'],title,key_fifths=score['fifths'],triplet_contexts=groups,
                    key_changes=score.get('key_changes') or (),chords=score.get('chords') or (),part=score.get('part','violin'))


def midi(score):
    unit=60/(score['bpm']*DIV)
    return midi_bytes([dict(start_s=n['start']*unit,end_s=n['end']*unit,midi=n['pitch'],
                            velocity=n['velocity']) for n in score['notes']],score['bpm'],PROGRAM[score.get('part','violin')]-1)


def with_tempo_header(xml):
    """Reserve a page heading for Studio's opening tempo instead of sharing the bar-number row."""
    root=ET.fromstring(xml)
    measure=root.find('part/measure')
    part_list=root.find('part-list')
    if measure is None or part_list is None:
        return xml
    for index,direction in enumerate(measure):
        if direction.tag=='note': break
        if direction.tag!='direction': continue
        words=direction.find('direction-type/words')
        sound=direction.find('sound[@tempo]')
        if words is None or sound is None: continue
        caption=(words.text or '').strip()
        match=re.fullmatch(r'Quarter note = ([\d.]+); provisional 4/4',caption)
        if match:
            caption=f'{match[1]} BPM  ·  provisional 4/4'
        elif not re.fullmatch(r'[\d.]+ BPM',caption):
            continue
        credit=ET.Element('credit',page='1')
        ET.SubElement(credit,'credit-words',justify='left',valign='top').text=caption
        root.insert(list(root).index(part_list),credit)
        measure.remove(direction)
        measure.insert(index,sound)
        return ET.tostring(root,encoding='unicode')
    return xml


def render_pages(xml):
    import verovio
    # Verovio stores its default resource directory per thread on Windows.
    verovio.setDefaultResourcePath(str(Path(verovio.__file__).parent/'data'))
    toolkit=verovio.toolkit()
    toolkit.setOptions(dict(pageWidth=2000,pageHeight=2200,scale=45,header='encoded',footer='none',lyricWordSpace=2.,
                            svgViewBox=True,adjustPageHeight=True,mnumInterval=0,spacingSystem=8))
    if not toolkit.loadData(xml):
        raise ValueError('Could not engrave the edited notation.')
    return [toolkit.renderToSVG(i) for i in range(1,toolkit.getPageCount()+1)]


def chord_drawing(text, ns):
    """A chord name for the PDF. Its fonts have no flat and sharp signs, so those are drawn."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    signs = {'\uea64': 'M0 -80 L0 0 M0 -34 C10 -46 29 -43 29 -29 C29 -16 12 -5 0 0',
             '\uea66': 'M9 -80 L9 2 M24 -84 L24 -2 M0 -51 L33 -60 M0 -22 L33 -31'}
    x, y, out = float(text.get('x')), text.get('y'), []
    for part in text.iter(ns + 'tspan'):
        name = (part.text or '').strip()
        if name in signs:
            sign = ET.Element(ns + 'path', d=signs[name], fill='none', stroke='#000000',
                              transform=f'translate({x+20} {y}) scale(4)')
            sign.set('stroke-width', '7')
            out.append(sign)
            x += 165
        elif name:
            word = ET.Element(ns + 'text', x=str(x), y=y)
            word.set('font-size', '405px')
            word.set('font-family', 'Helvetica')
            word.text = name
            out.append(word)
            x += stringWidth(name, 'Helvetica', 405)
    return out


def pdf_drawing(svg):
    from copy import deepcopy
    from svglib.svglib import svg2rlg
    SVG_NS = "{http://www.w3.org/2000/svg}"
    # svglib does not resolve Verovio's nested SVG viewport/use elements reliably.
    doc = ET.fromstring(svg)
    defs = {n.get('id'): n for n in doc.iter() if n.get('id')}
    for parent in list(doc.iter()):
        for child in list(parent):
            if child.tag != SVG_NS + 'use':
                continue
            href = child.get('{http://www.w3.org/1999/xlink}href', child.get('href', ''))
            group = ET.Element(SVG_NS + 'g', {k: v for k, v in child.attrib.items() if not k.endswith('href')})
            group.append(deepcopy(defs[href[1:]]))
            i = list(parent).index(child)
            parent.remove(child)
            parent.insert(i, group)
    for syllable in doc.iter(SVG_NS + 'g'):
        if syllable.get('class') == 'syl':
            for text in syllable.iter(SVG_NS + 'text'):
                text.set('font-family', 'Helvetica')
    for chord in doc.iter(SVG_NS + 'g'):
        if chord.get('class') == 'harm':
            for text in chord.findall(SVG_NS + 'text'):
                chord.remove(text)
                chord.extend(chord_drawing(text, SVG_NS))
    # svglib measures nested tspans wrongly, which puts centred and right-aligned text in the wrong place.
    for text in doc.iter(SVG_NS + 'text'):
        words = [t for t in text.iter(SVG_NS + 'tspan') if (t.text or '').strip()]
        if len(words) == 1:
            word = words[0]
            text.attrib.update({k: v for k, v in word.attrib.items() if k.startswith('font')})
            text.text = word.text.strip()
            for child in list(text):
                text.remove(child)
    outer = list(map(float, doc.attrib['viewBox'].split()))
    for child in doc.findall(SVG_NS + 'svg'):
        box = list(map(float, child.attrib['viewBox'].split()))
        child.tag = SVG_NS + 'g'
        child.set('transform', f'scale({outer[2]/box[2]} {outer[3]/box[3]})')
        child.attrib.pop('viewBox')
    return svg2rlg(BytesIO(ET.tostring(doc)))


def korean_font():
    """A registered font with Korean letters for the syllables, or None. The built-in PDF fonts have none."""
    import os
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    name='StudioSyllables'
    if name in pdfmetrics.getRegisteredFontNames():
        return name
    for path in (Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/malgun.ttf',
                 Path('/usr/share/fonts/truetype/nanum/NanumGothic.ttf'),
                 Path('/System/Library/Fonts/Supplemental/AppleGothic.ttf'),
                 Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')):
        if path.is_file():
            pdfmetrics.registerFont(TTFont(name,str(path)))
            return name
    return None


def use_font(shape,font):
    """Switch texts the standard PDF fonts cannot show to the given font."""
    if isinstance(getattr(shape,'text',None),str) and re.search('[\u1100-\uffef]',shape.text):
        shape.fontName=font
    for child in getattr(shape,'contents',()):
        use_font(child,font)


def pdf(pages,title):
    import os
    from xml.sax.saxutils import escape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.graphics import renderPDF
    from reportlab.lib.pagesizes import A4
    output=BytesIO()
    c=Canvas(output,pagesize=A4)
    c.setTitle(title)
    width,height=A4
    font='Helvetica-Bold'
    local_font=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/malgunbd.ttf'
    if local_font.is_file():
        font='StudioSheetTitle'
        if font not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(font,str(local_font)))
    hangul_font=korean_font()
    if font=='Helvetica-Bold' and hangul_font and re.search('[\u1100-\uffef]',title):
        font=hangul_font
    heading=Paragraph(escape(title),ParagraphStyle('sheetTitle',fontName=font,fontSize=15,leading=19,wordWrap='CJK'))
    _,heading_height=heading.wrap(width-50,height)
    heading_bottom=height-20-heading_height
    music_top=heading_bottom-26
    for i,page in enumerate(pages,1):
        drawing=pdf_drawing(page)
        if hangul_font:
            use_font(drawing,hangul_font)
        scale=min((width-50)/drawing.width,(music_top-28)/drawing.height)
        heading.drawOn(c,25,heading_bottom)
        c.setFont('Helvetica',9)
        c.drawRightString(width-25,heading_bottom-16,f'{i} / {len(pages)}')
        c.translate(25,music_top-scale*drawing.height)
        c.scale(scale,scale)
        renderPDF.draw(drawing,c,0,0)
        c.showPage()
    c.save()
    return output.getvalue()

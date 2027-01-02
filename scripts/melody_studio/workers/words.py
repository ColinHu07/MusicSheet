"""Local full-corpus ASR and phonetic candidates for syllable-to-note review.

No score-derived text, note labels, or tempo are inputs. Old outputs remain read-only.
All ASR and phone times remain unverified; failures and gaps are retained.
"""
from pathlib import Path
import argparse
import dataclasses
from functools import partial
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(os.environ.get("MUSICSHEET_BACKEND_ROOT", Path(__file__).resolve().parents[3])).resolve()
ENGLISH = set()
DEVICE = 'cpu' if os.environ.get('MUSICSHEET_DEVICE') == 'cpu' else 'cuda'      # see audio_stems.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from together import windows_together

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def audio16(path):
    import numpy as np
    decoded = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'f32le',
                              '-ar', '16000', '-ac', '1', 'pipe:1'], capture_output=True, check=True)
    return np.frombuffer(decoded.stdout, dtype='<f4').copy()


def readings(language, pasted=False):
    """Which readings to make besides the first, as (language, window shift).

    On 17 annotated songs a reading in the other language with the first reading's windows added nothing, and with
    pasted lyrics the first reading alone finds enough of the words to line them up.
    """
    if pasted:
        return []
    return [(language, -12)] if language == 'en' else [(language, -12), ('en', -12)]


def poor_windows(first, seconds):
    """Windows of the first reading to read once more: empty ones, and those Whisper itself would try again."""
    windows = {start: [] for start in range(0, seconds, 24)}
    for row in first:
        windows[row['window_start_s']].append(row)
    return [start for start, rows in windows.items()
            if not rows or any(r['compression_ratio'] > 2.4 or r['avg_logprob'] < -1 for r in rows)]


def more_readings(model, audio, wanted, first=None, language='ko'):
    """The song read again in the languages it may be sung in, with the windows cut in another place.

    One language and one set of cuts lose whole lines, mostly in songs that mix languages. sung_words.choose
    later keeps the words whose sounds are really in the recording.
    """
    import numpy as np
    def read(language, shift, start):
        left = max(start, 0)
        clip = audio[left*16000:(start+24)*16000]
        if len(clip) < 1600:
            return []
        segments, _ = model.transcribe(clip, language=language, beam_size=5, word_timestamps=True,
            condition_on_previous_text=False, temperature=[0., .2, .4, .6], vad_filter=False)
        rows = []
        for segment in segments:
            row = dataclasses.asdict(segment)
            for part in [row, *(row.get('words') or [])]:
                part['start'] += left
                part['end'] += left
            rows.append(row)
        return rows
    seconds = int(np.ceil(len(audio)/16000))
    poor = [] if first is None else poor_windows(first, seconds)
    places = [(tongue, shift, start) for tongue, shift in wanted for start in range(shift, seconds, 24)]
    found = windows_together(model, [partial(read, *place) for place in [(language, 0, start) for start in poor]+places])
    runs = []
    if first is not None:
        # The first reading is one of the runs, so only its poor windows are read again.
        rows = [r for r in first if r['window_start_s'] not in poor]+[r for again in found[:len(poor)] for r in again]
        runs.append(dict(language=language, shift=0, segments=sorted(rows, key=lambda r: r['start'])))
    for tongue, shift in wanted:
        rows = [r for place, new in zip(places, found[len(poor):]) if place[:2] == (tongue, shift) for r in new]
        runs.append(dict(language=tongue, shift=shift, segments=rows))
        print(json.dumps(dict(reading=tongue, shift=shift, segments=len(rows))), flush=True)
    return runs


def sung_words(folder, scores, ts, vocab, align_lyrics):
    """One text from all readings, for printing under the notes. The note finder keeps using the first reading."""
    source = folder/'more_readings.json'
    if not source.exists():
        return
    from musicsheet.sung_words import choose, follow
    from phonetics import make_g2p
    aligned = []
    for run in json.loads(source.read_text(encoding='utf-8'))['runs']:
        result = align_lyrics(run, scores, ts, vocab)
        phrases = [s for s in run['segments'] for _ in s.get('words') or []]
        assert len(phrases) == len(result['words'])
        for word, phrase in zip(result['words'], phrases):
            word.update(phrase_logprob=phrase['avg_logprob'], phrase_repetition=phrase['compression_ratio'])
        aligned.append(result)
    result = choose(aligned, ts, scores, vocab)
    status = 'machine reading, unverified'
    pasted = folder/'pasted.txt'
    if pasted.exists():
        followed = follow(pasted.read_text(encoding='utf-8'), make_g2p(), ts, scores, vocab, result)
        status = 'pasted lyrics lined up with the recording' if followed else 'machine reading; the pasted lyrics did not fit this recording'
        result = followed or result
    save(folder/'sung_words.json', dict(result, status=status))


def load_whisper():
    from whisper_runtime import WhisperModel
    return WhisperModel('large-v3', device=DEVICE, compute_type='int8' if DEVICE == 'cpu' else 'int8_float16',
        download_root=str(ROOT/'models/transcription/lyrics_asr_cache'), local_files_only=True, cpu_threads=2 if DEVICE == 'cuda' else 0)


def first_reading(model, audio, language):
    import numpy as np
    def read(start):
        clip = audio[start*16000:(start+24)*16000]
        if len(clip) < 1600:
            return []
        segments, _ = model.transcribe(clip, language=language, beam_size=5,
            word_timestamps=True, condition_on_previous_text=False, temperature=0., vad_filter=False)
        rows = []
        for seg in segments:
            row = dataclasses.asdict(seg)
            row['start'] += start
            row['end'] += start
            row['window_start_s'] = start
            for word in row.get('words') or []:
                word['start'] += start
                word['end'] += start
            rows.append(row)
        return rows
    windows = windows_together(model, [partial(read, start) for start in range(0, int(np.ceil(len(audio)/16000)), 24)])
    return [row for rows in windows for row in rows]


def more_stage(tracks):
    """The readings that were skipped because of pasted lyrics, for when those did not fit the recording."""
    model = load_whisper()
    for song in tracks:
        folder = OUT/song
        asr = json.loads((folder/'lyrics_asr.json').read_text(encoding='utf-8'))
        language = asr['language']
        save(folder/'more_readings.json', dict(runs=more_readings(model, audio16(song_source(song)), readings(language),
                                                                  asr['segments'], language)))


def text_stage(tracks):
    """Choose the words once more from the readings that exist now."""
    import numpy as np
    align_lyrics, vocab, _ = phone_tools()
    for song in tracks:
        with np.load(OUT/song/'phonetics.npz') as sounds:
            sung_words(OUT/song, sounds['probabilities'].astype(np.float32), sounds['times_s'], vocab, align_lyrics)


def asr_stage(tracks):
    import numpy as np
    model = None
    for song in tracks:
        folder = OUT / song
        folder.mkdir(parents=True, exist_ok=True)
        final = folder / 'lyrics_asr.json'
        if final.exists():
            print(song, 'ASR already complete', flush=True)
            continue
        cached = CACHED / song / 'lyrics_asr.json'
        if cached.exists():
            shutil.copy2(cached, final)
            save(folder/'asr_lineage.json', dict(reused_from=str(cached), sha256=digest(cached),
                 source_unchanged=True, new_inference=False))
            print(song, 'reused frozen ASR', flush=True)
            continue
        if model is None:
            model = load_whisper()
            (OUT/'speech_model_loaded').touch()
        source = song_source(song)
        audio = audio16(source)
        language = 'en' if song in ENGLISH else 'ko'
        rows = first_reading(model, audio, language)
        print(json.dumps(dict(track=song, segments=len(rows))), flush=True)
        save(final, dict(segments=rows, status='unverified_audio_derived_lyrics', language=language,
             duration_s=len(audio)/16000, source=str(source), source_sha256=digest(source),
             score_read=False, notes_read=False, audio_uploaded=False,
             model='Systran/faster-whisper-large-v3',
             limits=['Short-window edges can duplicate or truncate words',
                     'ASR confidence is not correctness', 'Absence of text is not absence of singing',
                     'Sung repetitions, humming, rap and code switching can be omitted or mistranscribed']))
        save(folder/'more_readings.json', dict(runs=more_readings(model, audio, readings(language, (folder/'pasted.txt').is_file()), rows, language)))
        save(folder/'asr_lineage.json', dict(new_inference=True, script_sha256=digest(Path(__file__)),
             source_sha256=digest(source), cached_models_only=True))


def speech_sounds(audio, torch, model, normalize):
    """How likely each speech sound is, 50 times a second."""
    import numpy as np
    points, probabilities = [], []
    for start in range(0, int(np.ceil(len(audio)/16000)), 12):
        left = max(0, start-1)
        right = min(len(audio)/16000, start+13)
        x = audio[int(left*16000):int(right*16000)]
        if len(x) < 400:
            continue
        if normalize:
            x = (x-x.mean()) / np.sqrt(x.var()+1e-7)
        with torch.no_grad():
            logits = model(torch.from_numpy(x[None]).to(DEVICE)).logits[0]
        scores = torch.softmax(logits, dim=-1).cpu().numpy()
        ts = left+(np.arange(len(scores))*320+200)/16000
        keep = (ts >= start) & (ts < start+12)
        points.append(ts[keep])
        probabilities.append(scores[keep])
    return np.concatenate(points), np.concatenate(probabilities)


def sound_stage(tracks):
    """The part of phone_stage that needs no words, so it can run while the words are being recognized."""
    import numpy as np
    import torch
    from transformers import Wav2Vec2ForCTC
    torch.set_num_threads(2)
    modeldir = ROOT/'models/transcription/phonetic_xlsr_20261111'
    config = json.loads((modeldir/'preprocessor_config.json').read_text())
    model = None
    for song in tracks:
        path = OUT/song/'phonetics.npz'
        if path.exists():
            continue
        if model is None:
            model = Wav2Vec2ForCTC.from_pretrained(modeldir, local_files_only=True).eval().to(DEVICE)
        ts, scores = speech_sounds(audio16(song_source(song)), torch, model, config.get('do_normalize', True))
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name('phonetics.part.npz')
        np.savez_compressed(temp, times_s=ts, probabilities=scores.astype(np.float16))
        temp.replace(path)


def phone_tools():
    # On Windows, keep phonemizer's temporary DLL copies in this writable
    # directory instead of the app's restricted per-process temp directory.
    # Elsewhere the system's short temp path is needed: eSpeak cannot read data
    # from a path of 160 characters, and phonemizer links a long one from there.
    if sys.platform == 'win32':
        import tempfile
        local_temp = OUT/'_runtime_temp'
        local_temp.mkdir(exist_ok=True)
        os.environ['TEMP'] = str(local_temp)
        os.environ['TMP'] = str(local_temp)
        tempfile.tempdir = str(local_temp)
    import phonetics as phonetic_alignment
    # eSpeak's unstressed ROSES/I# vowel is ᵻ. The older vowel whitelist
    # omitted it, losing the second nucleus of e.g. "fallin'". This local
    # process-only extension leaves the frozen prior pipeline untouched.
    phonetic_alignment.VOWELS.add('\u1d7b')
    align_lyrics = phonetic_alignment.align_lyrics
    nucleus_rule = 'espeak_reduced_vowel_1d7b_v1'
    modeldir = ROOT/'models/transcription/phonetic_xlsr_20261111'
    vocab = json.loads((modeldir/'vocab.json').read_text(encoding='utf-8'))
    return align_lyrics, vocab, nucleus_rule


def phone_stage(tracks):
    import numpy as np
    align_lyrics, vocab, nucleus_rule = phone_tools()
    for song in tracks:
        folder = OUT/song
        final = folder/'syllable_alignment.json'
        if final.exists():
            prior = json.loads(final.read_text(encoding='utf-8'))
            if prior.get('nucleus_rule') == nucleus_rule:
                print(song, 'phone alignment already complete', flush=True)
                continue
            # Preserve the first draft before applying the newly discovered
            # vowel-inventory correction inside this versioned output folder.
            archive = folder/'prior_to_reduced_vowel_fix'
            archive.mkdir(exist_ok=True)
            for name in ['syllable_alignment.json', 'syllables_enriched.json', 'chunks.json', 'phone_lineage.json']:
                if (folder/name).exists() and not (archive/name).exists():
                    shutil.copy2(folder/name, archive/name)
        cached = CACHED/song/'syllable_alignment.json'
        if cached.exists() and not (folder/'phonetics.npz').exists():
            shutil.copy2(CACHED/song/'phonetics.npz', folder/'phonetics.npz')
        asr_path = folder/'lyrics_asr.json'
        if not asr_path.exists():
            print(song, 'waiting for ASR', flush=True)
            continue
        asr = json.loads(asr_path.read_text(encoding='utf-8'))
        source = Path(asr['source'])
        assert digest(source) == asr['source_sha256']
        ppg_path = folder/'phonetics.npz'
        reused_ppg = ppg_path.exists()
        if not reused_ppg:
            sound_stage([song])
        with np.load(ppg_path) as cached_ppg:
            ts, scores = cached_ppg['times_s'], cached_ppg['probabilities'].astype(np.float32)
        result = align_lyrics(asr, scores, ts, vocab)
        result.update(track=song, phonetic_model='facebook/wav2vec2-xlsr-53-espeak-cv-ft',
                      asr_sha256=digest(asr_path), audio_uploaded=False, human_verified=False,
                      nucleus_rule=nucleus_rule,
                      nucleus_rule_reference='https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages/gmw/en.md')
        save(final, result)
        sung_words(folder, scores, ts, vocab, align_lyrics)
        save(folder/'phone_lineage.json', dict(new_acoustic_inference=not reused_ppg,
             new_ctc_alignment=True, source_sha256=digest(source), nucleus_rule=nucleus_rule,
             reused_ppg=str(CACHED/song/'phonetics.npz') if cached.exists() else (str(ppg_path) if reused_ppg else None),
             asr_sha256=digest(asr_path), script_sha256=digest(Path(__file__)), cached_models_only=True))
        if cached.exists():
            old = json.loads(cached.read_text(encoding='utf-8'))
            changes = []
            for word_index, (before, after) in enumerate(zip(old['words'], result['words'])):
                assert before['text'] == after['text']
                if len(before['syllables']) != len(after['syllables']):
                    changes.append(dict(word_index=word_index, word=after['text'],
                         old_candidates=len(before['syllables']), new_candidates=len(after['syllables']),
                         asr_start_s=after['asr_start_s'], asr_end_s=after['asr_end_s']))
            save(folder/'reduced_vowel_fix_audit.json', dict(old_syllables=len(old['syllables']),
                 new_syllables=len(result['syllables']), changes=changes,
                 fix='Recognize eSpeak unstressed vowel U+1D7B as a nucleus; not a manual pitch label.',
                 old_outputs_unchanged=True, boundaries_still_unverified=True))
        print(json.dumps(dict(track=song, words=len(result['words']), syllables=len(result['syllables']),
                              supported=sum(s['supported_input'] for s in result['syllables']))), flush=True)

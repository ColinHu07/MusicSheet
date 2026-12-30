# Running Melody Studio locally

Studio runs on loopback. Install the editor as shown in the README, then run `python scripts/melody_studio/server.py --open`. On Windows the launcher in that directory uses the checkout's `.venv`. Use `--port 8791` to open a separate instance. Use a separate `--store` for each concurrent instance.

## Importing MP3s

Full transcription uses a CUDA-capable NVIDIA GPU and FFmpeg (`ffmpeg` and `ffprobe` on PATH). The checkout includes all Studio worker scripts and MusicSheet-trained weights. The third-party models, separated Python environments, piano samples and user library are external. The app reads cached models offline. A fresh installation must provision these dependencies before importing a song.

If you already have the working music-transcription workspace, point Studio at its asset directory before starting the server. The new checkout supplies the app, workers and first-party checkpoints.

```powershell
$env:MUSICSHEET_BACKEND_ROOT = 'D:\path\to\your\transcription-workspace'
python scripts/melody_studio/server.py --open
```

By default the asset root is the checkout. Studio expects these paths underneath it:

| Path | Contents |
| --- | --- |
| `vendor/rvc-2.3.260718/RVC20260718Nvidia50x0/` | CUDA PyTorch runtime, BS-Roformer separation code and checkpoint, RMVPE extractor and checkpoint. Studio calls only separation and pitch extraction. The expected weight hashes are in `workers/audio_stems.py`. |
| `vendor/ROSVOT_20261117/` | [ROSVOT](https://github.com/RickyL-2000/ROSVOT) checkout at `3c8332bf43adae35f6e4d64971862f2f6139b310` with the upstream ROSVOT, RWBD and RMVPE checkpoints. |
| `models/transcription/GAME_20261117_medium/GAME-1.0.3-medium-onnx/` | The five [GAME](https://github.com/openvpi/GAME) ONNX graphs and config. |
| `models/transcription/lyrics_asr_cache/` | Local faster-whisper cache for `Systran/faster-whisper-large-v3`. |
| `models/transcription/phonetic_xlsr_20261111/` | Local `facebook/wav2vec2-xlsr-53-espeak-cv-ft` model, vocabulary and preprocessing config. |
| `data/instruments/salamander_subset/` (optional) | Local sample manifest and recordings for piano playback. Without a bank the browser synthesizes the note preview. |

The worker Python paths can be set independently:

| Variable | Required environment |
| --- | --- |
| `MUSICSHEET_ACOUSTIC_PYTHON` | PyTorch CUDA, the separation and pitch dependencies, librosa, SciPy, soundfile, transformers, phonemizer and espeakng-loader. Defaults to the bundled Windows acoustic runtime. |
| `MUSICSHEET_RESEARCH_PYTHON` | ROSVOT dependencies, torch, ONNX Runtime GPU, NumPy, SciPy, joblib and scikit-learn 1.7.2. Defaults to `.venv-transcription-research-20261117/Scripts/python.exe`. |
| `MUSICSHEET_LYRICS_PYTHON` | faster-whisper and CTranslate2 configured for CUDA. Defaults to `.venv-lyrics/Scripts/python.exe`. |

Uploaded audio, score revisions and logs are stored in `outputs/melody_studio`. Intermediate stems, feature arrays and automatically recognized words are in `data/melody_studio`. Both directories are ignored by Git.

## How notes are made

Studio works from syllables to notes. It separates the vocal, recognizes the words, reads the sounds in them, and then runs `musicsheet/syllable_listener.py`:

1. A small network marks where each sung syllable starts. It uses features from GAME and ROSVOT, the measured pitch, and the phone recognizer, so it also hears syllables that the word recognizer missed.
2. Weak or crowded starts are dropped.
3. Each syllable gets one pitch, chosen from GAME's pitch estimate for that syllable, the measured pitch and the two note models, and then moved onto the sung scale.

Where a syllable starts is decided twice: first from the sound alone, then again with `musicsheet/rhythm_sense.py`. That step places every possible start on the song's sixteenth grid and asks how likely a printed vocal melody would have a note there, given the notes around it and what the most similar other bars do. It learned this from the note positions of 103 published violin sheets of other songs, so it can drop an unlikely extra note or recover a quiet one, but it can only choose among starts the listener heard as possible. Recordings shorter than eight bars keep the first reading. Its weights are not in the repository: the step runs only when `checkpoints/rhythm_sense_20261227_v1/weights.npz` exists locally, and is skipped otherwise.

If `checkpoints/sheet_sense_20261227_v1/weights.npz` also exists, `musicsheet/sheet_sense.py` goes over the result once more. It learned from 179 published violin sheets lined up with their recordings, and does four things: hears the starts again with two more networks, chooses the sixteenth each start is written on (singers run early and late, so plain rounding misplaces notes), decides which notes are held and which are followed by a rest, and corrects the pitch from the sung pitch, the note models, the chords, the key and the repeats of the passage. A pitch is only corrected to one that the recording contains. Measured on those 179 songs, each scored by a version that had not trained on it, against the printed sheets:

| | before | with this step |
| --- | --- | --- |
| Printed notes found at the right place | 82.1% | 85.6% |
| ... with the right pitch, octave aside | 68.0% | 73.6% |
| ... and the right length | 51.1% | 57.8% |
| Extra notes, per printed note | 18.3% | 15.9% |

On the 17 annotated songs, which were kept out of this training, right place and pitch went from 77.0% to 82.6%, better on every song. An arranger does not write exactly what was sung, so 100% is not reachable. These weights are not in the repository either.

4. The words are read again with the audio cut in different places, as English for English songs and as both Korean and English for all others (not when lyrics are pasted, which need only the first reading), because a single reading loses whole lines, mostly in songs that mix languages. `musicsheet/sung_words.py` keeps the words whose sounds are really heard at that moment. The chosen words are put under the notes, one syllable per note. Notes and syllables keep the same order, and a pair is judged by its timing and by whether that syllable's vowel and consonants are heard at the note. A note without a syllable of its own holds the one before it, and is left blank when nothing was recognized there. The words are a machine reading of the recording and contain mistakes. Pasting the lyrics in the import window replaces them: the pasted words are lined up with the whole recording, may be skipped where they are not sung, and are ignored when hardly any of them were heard; the note editor has a Syllable box to correct them.

A run of several notes on one held syllable can come out as a single note. The listener's weights are in `checkpoints/syllable_listener_20261225_v1/weights.npz` (plain arrays). To rerun this step for an imported song: `python musicsheet/syllable_listener.py --work data/melody_studio/<song> --out notes.json`. It works on CPU and needs the GAME model.

The earlier three-source ensemble is still in `checkpoints/event_fusion_20261117_v1` and `musicsheet/trained_fusion.py`, but Studio no longer uses it.

Raw predictions contain source-time notes and model scores. Studio then estimates the beat grid from the full recording (one main tempo between 70 and 139 BPM, followed through the song when the band speeds up or slows down slightly, the strongest beat, and the bar line where chords change and the bass comes in, assuming 4/4), writes the rhythm the way printed vocal melodies do (a new key signature where the song changes key, nothing finer than a sixteenth, sixteenths where the singing clearly uses them, notes held to the next syllable, rests only at real silences; songs in triplets use the older rhythm model instead) and fits the melody to violin range (the whole song moves by octaves; a few stray low notes move on their own). When singing starts before the first bar line, earlier bars are added, so the first bar can begin before the recording does. The export menu also writes the melody for viola and cello (`musicsheet/strings.py`): the same notes and rhythm in the alto or bass clef, with the octave of each passage chosen by a small model learned from published parts. Its weights are not in the repository; without `checkpoints/string_parts_20261229_v1/weights.npz` the whole song moves by the octaves that suit the instrument best. The piano export (`musicsheet/piano.py`) puts the melody in the right hand and writes a left hand from the melody, the chord names and the beat; without `checkpoints/piano_left_hand_20261230_v1/weights.npz` it uses a fixed pattern. Chord names above the staff (`musicsheet/chords.py`) come from the pitches and the bass of the full recording, at most one per half bar and only major or minor; they are estimates. Score position and written octave can therefore differ from the raw prediction. The model saw the 17 annotated songs during development. Its scores are uncalibrated and its octave accuracy on new singers remains unverified.

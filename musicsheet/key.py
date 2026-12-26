"""Find the seven-note scale a melody is sung in, and move off-scale notes onto it."""
import numpy as np

MAJOR = (0, 2, 4, 5, 7, 9, 11)


def sung_scale(vocal):
    """Major tonic (0-11) whose scale holds the most sung pitch. A minor key returns its relative major."""
    midi = np.asarray(vocal['rmvpe_midi'], float)
    voiced = np.isfinite(midi) & (np.asarray(vocal['rmvpe_voiced']) > .5) & (np.nan_to_num(midi) > 0)
    midi = midi[voiced]
    if len(midi) < 100:
        return None
    # Frames between two notes say little about the scale, so only near-centred pitch counts.
    midi = midi[abs(midi-np.round(midi)) < .35]
    held = np.bincount(np.round(midi).astype(int) % 12, minlength=12)
    return int(np.argmax([sum(held[(k+d) % 12] for d in MAJOR) for k in range(12)]))


def held_accidentals(vocal, tonic, band=None, hold_s=.1, share=.02, played=.8):
    """Off-scale pitch classes sung steadily often enough to be deliberate, such as a borrowed flat seventh.

    band: average energy of the 12 pitch classes in the full recording. A half-spoken line drifts between
    scale notes and looks like an accidental; a deliberate one is also in the chords.
    """
    midi = np.nan_to_num(np.asarray(vocal['rmvpe_midi'], float))
    pitch = np.round(midi).astype(int)
    centred = (np.asarray(vocal['rmvpe_voiced']) > .5) & (midi > 0) & (abs(midi-pitch) < .35)
    label = np.where(centred, pitch, -1)
    edges = np.r_[0, np.flatnonzero(np.diff(label))+1, len(label)]
    hop = float(np.median(np.diff(vocal['times_s'])))
    steady = np.zeros(12)
    for a, z in zip(edges, edges[1:]):
        if label[a] >= 0 and z-a >= max(2, round(hold_s/hop)):
            steady[label[a] % 12] += z-a
    band = np.ones(12) if band is None else np.asarray(band, float)/np.mean(band)
    return {k for k in range(12) if (k-tonic) % 12 not in MAJOR and band[k] >= played and steady[k] > 0 and steady[k] >= share*steady.sum()}


def snap_to_scale(notes, vocal, tonic, band=None):
    """Move each stray off-scale note one semitone, towards the measured pitch."""
    if tonic is None:
        return [dict(n) for n in notes]
    scale = {(tonic+d) % 12 for d in MAJOR} | held_accidentals(vocal, tonic, band)
    times = np.asarray(vocal['times_s'])
    voiced = np.asarray(vocal['rmvpe_voiced']) > .5
    out = []
    for note in notes:
        note = dict(note)
        if note['midi'] % 12 not in scale:
            start, length = note['start_s'], note['end_s']-note['start_s']
            # Skip the slide into the note and its release.
            held = (times >= start+.2*length) & (times < note['end_s']-.1*length) & voiced
            offset = (np.median(np.asarray(vocal['rmvpe_midi'])[held])-note['midi']+6) % 12-6 if held.any() else 0
            note['midi_before_key'] = note['midi']
            note['midi'] += 1 if offset >= 0 else -1
        out.append(note)
    return out


def settle_octaves(notes, keep=4., free=7, leap=.5, breath_s=1.5):
    """Move a note by an octave only when that removes large leaps on both sides of it."""
    if len(notes) < 3:
        return [dict(n) for n in notes]
    pitch = np.array([n['midi'] for n in notes])
    shifts = np.array([-12, 0, 12])
    cost, back = keep*(shifts != 0), []
    for i in range(1, len(notes)):
        jump = np.maximum(abs(pitch[i]+shifts[None]-pitch[i-1]-shifts[:, None])-free, 0)*leap
        if notes[i]['start_s']-notes[i-1]['end_s'] > breath_s:
            jump = jump*.3
        options = cost[:, None]+jump
        back.append(options.argmin(0))
        cost = options.min(0)+keep*(shifts != 0)
    k = int(cost.argmin())
    path = [k]
    for row in back[::-1]:
        k = int(row[k])
        path.append(k)
    return [dict(n, midi=int(p+shifts[k])) for n, p, k in zip(notes, pitch, path[::-1])]

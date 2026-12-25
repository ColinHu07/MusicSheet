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


def snap_to_scale(notes, vocal, tonic):
    """Move each off-scale note one semitone, towards the measured pitch."""
    if tonic is None:
        return [dict(n) for n in notes]
    scale = {(tonic+d) % 12 for d in MAJOR}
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

"""Write sung notes the way printed vocal melodies are written.

What printed vocal lines do, and this module follows:
- nothing is finer than a sixteenth note;
- a note lasts until the next syllable, and a rest appears only where the singer really stops;
- sixteenths come in passages, so one is written only when its own timing is clear or its
  neighbours use sixteenths too.
"""
from __future__ import annotations
import numpy as np

TICKS = 12            # one sixteenth; 48 ticks per quarter note
SPREAD = .09          # beats; usual distance between a sung start and its written place
OFFBEAT = .1          # small cost of an off-beat eighth
INTERVAL = .4         # weight of the gap between notes against their absolute places
HABIT = 1.5           # weight of how often nearby notes fall between eighths
REACH = 16.           # beats over which that habit is measured
USUAL, TRUST = .25, 4.  # share of such notes assumed before looking, and its weight in notes
SILENCE = .45         # beats of silence that make a written rest


def _places(beats, cost):
    """Most likely sixteenth for every note, in order and never two on one place."""
    slots = [np.arange(max(0, int(np.floor(b))-2), max(0, int(np.floor(b))-2)+6) for b in beats]

    def place_cost(i):
        miss = abs(slots[i]-beats[i])/4/SPREAD
        return (np.where(miss < 2, .5*miss**2, 2*miss-2)
                + np.where(slots[i] % 2 == 1, cost[i], np.where(slots[i] % 4 == 2, OFFBEAT, 0)))

    total, back = place_cost(0), []
    for i in range(1, len(beats)):
        steps = slots[i][None]-slots[i-1][:, None]
        miss = np.minimum(abs(steps-(beats[i]-beats[i-1]))/4, .5)/SPREAD
        options = total[:, None]+np.where(steps <= 0, 1e6*(1-steps), 0)+INTERVAL*.5*miss**2
        back.append(options.argmin(0))
        total = options.min(0)+place_cost(i)
    k = int(total.argmin())
    path = [k]
    for row in back[::-1]:
        k = int(row[k])
        path.append(k)
    places = [int(slots[i][k]) for i, k in enumerate(path[::-1])]
    for i in range(1, len(places)):  # more notes than sixteenths: keep them all, in order
        places[i] = max(places[i], places[i-1]+1)
    return np.array(places)


def sounds_ternary(notes, bpm, origin):
    """True when starts fit thirds of a beat clearly better than quarters of a beat."""
    beats = np.array([(n['start_s']-origin)*bpm/60 for n in notes])
    if len(beats) < 12:
        return False
    miss = {k: abs(beats*k-np.round(beats*k)).mean() for k in (3, 4)}
    return bool(miss[3] < .7*miss[4])


def write_rhythm(notes, bpm, origin):
    """Notes with tick_start and tick_end; origin is the time of a bar line at or before note one."""
    if not notes:
        return []
    period = 60/bpm
    beats = np.array([(n['start_s']-origin)/period*4 for n in notes])
    near = np.exp(-.5*((beats[:, None]-beats[None])/4/REACH)**2)
    np.fill_diagonal(near, 0)
    cost = np.full(len(notes), HABIT*np.log((1-USUAL)/USUAL))
    for _ in range(4):
        places = _places(beats, cost)
        share = (near@(places % 2 == 1)+TRUST*USUAL)/(near.sum(1)+TRUST)
        updated = np.maximum(HABIT*np.log((1-share)/np.maximum(share, 1e-3)), 0)
        if np.allclose(updated, cost):
            break
        cost = updated
    written = []
    for i, note in enumerate(notes):
        start = int(places[i])
        release = (note['end_s']-origin)/period*4
        following = int(places[i+1]) if i+1 < len(notes) else None
        if following is None:
            end = max(start+1, int(np.ceil(release/2)*2))
        elif (notes[i+1]['start_s']-note['end_s'])/period < SILENCE:
            end = following
        else:  # Rests start on an eighth and last at least that long.
            end = max(int(np.ceil((release-.5)/2)*2), start+2 if start % 2 == 0 else start+1)
            if end >= following-1:
                end = following
        off = start/4-beats[i]/4
        written.append(dict(note, tick_start=start*TICKS, tick_end=end*TICKS, onset_deviation_beats=off,
                            extra_review=bool(note.get('extra_review') or abs(off) > .20)))
    return written

"""Follow a song whose tempo drifts, so bar lines stay on the music from start to end.

A recording at 130 BPM that pushes to 131 for one verse is more than half a beat off a constant
grid by the end of it. beat_map lines the recording up with a constant-tempo clock; notes and
features moved onto that clock with to_steady can be written against a plain grid.
"""
from __future__ import annotations
import numpy as np

STICK = 10.     # evidence needed to change tempo
LARGEST = 12    # hundredths of a beat gained or lost per bar: 3 % of the tempo
WORTH = .1      # beats of drift below which the constant grid is kept


def beat_map(times, flux, bpm):
    """Knots [recording seconds, steady seconds], or None when one tempo fits the whole song."""
    times, flux = np.asarray(times, float), np.asarray(flux, float)
    bar, hop = 4*60/bpm, float(np.median(np.diff(times)))
    bars = int((times[-1]-times[0])/bar)
    if bars < 8:
        return None
    flux = np.maximum(flux-np.percentile(flux, 35), 0)
    width = int(round(bar/hop)) | 1
    level = np.convolve(flux, np.ones(width)/width, 'same')+1e-9
    attack = np.minimum(flux/level, 6)-1  # Loud passages count no more than quiet ones.
    bump = np.exp(-.5*(np.arange(-5, 6)*hop/.02)**2)
    attack = np.convolve(attack, bump/bump.sum(), 'same')

    offsets = np.arange(100)
    rates = np.arange(-LARGEST, LARGEST+1)
    evidence = np.zeros((bars, 100))
    for part, weight in ((0, 1.), (.5, .6), (.25, .2), (.75, .2)):
        for beat in range(4):
            at = times[0]+(np.arange(bars)[:, None]+(beat+part+offsets/100)/4)*bar
            evidence += weight*np.interp(at, times, attack)
    change = STICK*.25*np.minimum(abs(rates[:, None]-rates[None]), 4)
    source = (offsets[:, None]-rates[None]) % 100
    score, back = np.repeat(evidence[0][:, None], len(rates), 1), []
    for row in evidence[1:]:
        options = score[:, :, None]-change[None]
        back.append(np.take_along_axis(options.argmax(1), source, 0))
        score = np.take_along_axis(options.max(1), source, 0)+row[:, None]
    offset, rate = np.unravel_index(score.argmax(), score.shape)
    path = [rate]
    for came in back[::-1]:
        offset, rate = source[offset, rate], came[offset, rate]
        path.append(rate)
    gained = rates[np.array(path[::-1])]
    drift = np.r_[0, np.cumsum(gained[1:])]/100
    if np.ptp(drift) < WORTH:
        return None
    steady = times[0]+(np.arange(bars)+.5)*bar
    recording = steady+drift*bar/4
    bend = np.flatnonzero(np.r_[True, np.diff(gained[1:]) != 0, True])  # knots only where the tempo changes
    return [[round(float(recording[i]), 4), round(float(steady[i]), 4)] for i in bend]


def to_steady(seconds, knots):
    """Recording time to steady time; the end tempos carry on past the first and last knot."""
    seconds = np.asarray(seconds, float)
    if not knots:
        return seconds
    a, b = np.array(knots, float).T
    i = np.clip(np.searchsorted(a, seconds, 'right')-1, 0, len(a)-2)
    return b[i]+(seconds-a[i])*(b[i+1]-b[i])/(a[i+1]-a[i])

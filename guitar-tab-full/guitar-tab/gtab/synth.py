"""Tiny plucked-string synthesizer (Karplus-Strong) so the demo can PLAY the tab back.
Also used by make_synthetic.py to create fake test data."""
import numpy as np

from .common import OPEN_MIDI, SR


def pluck(freq, dur, sr=SR, decay=0.996, rng=None):
    """y[n] = x[n] + decay/2 * (y[n-P] + y[n-P-1]),  x = short noise burst."""
    from scipy.signal import lfilter
    rng = rng or np.random.default_rng()
    n = int(dur * sr)
    if n <= 0:
        return np.zeros(0, np.float32)
    P = max(2, int(round(sr / freq - 0.5)))
    x = np.zeros(n)
    x[:P] = rng.uniform(-1, 1, min(P, n))
    a = np.zeros(P + 2)
    a[0], a[P], a[P + 1] = 1.0, -decay / 2, -decay / 2
    out = lfilter([1.0], a, x)
    fade = np.minimum(1, np.linspace(5, 0, n))       # short fade-out at note end
    return (out * fade).astype(np.float32)


def render(notes, sr=SR, rng=None):
    if not notes:
        return np.zeros(sr, np.float32)
    total = max(n[1] for n in notes) + 0.5
    y = np.zeros(int(total * sr), np.float32)
    for start, end, s, fret in notes:
        f = 440.0 * 2 ** ((OPEN_MIDI[s] + fret - 69) / 12)
        seg = pluck(f, end - start, sr, rng=rng)
        a = int(start * sr)
        y[a:a + len(seg)] += 0.3 * seg
    return y / max(1.0, np.abs(y).max())

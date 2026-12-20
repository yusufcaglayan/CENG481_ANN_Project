"""Frame-wise tab (T, 6)  ->  list of notes (start, end, string, fret)."""
from .common import FPS, OPEN_MIDI


def tab_to_notes(tab, onset_prob=None, onset_thresh=0.5, min_frames=2):
    """A note starts when a string switches to a new fret, OR (if the onset head exists)
    when the same fret is re-plucked (onset prob > threshold). This is what separates
    two repeated identical notes, which frame-wise output alone cannot do.
    Notes shorter than `min_frames` are treated as flicker and dropped."""
    T = tab.shape[0]
    notes = []
    for s in range(6):
        start, cur = None, 0
        for t in range(T + 1):
            c = int(tab[t, s]) if t < T else 0
            replucked = (onset_prob is not None and t < T and c != 0 and c == cur
                         and onset_prob[t, s] > onset_thresh
                         and start is not None and t - start >= min_frames)
            if c != cur or replucked:
                if cur != 0 and start is not None and t - start >= min_frames:
                    notes.append((start / FPS, t / FPS, s, cur - 1))
                start, cur = (t, c) if c != 0 else (None, 0)
    notes.sort(key=lambda n: (n[0], n[2]))
    return notes


def note_midi(n):
    return OPEN_MIDI[n[2]] + n[3]

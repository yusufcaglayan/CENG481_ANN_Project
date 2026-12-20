"""Notes -> readable tab: ASCII text and MusicXML (opens in MuseScore, with TAB staff)."""
from xml.sax.saxutils import escape

from .common import OPEN_MIDI, STRING_NAMES

SLOTS_PER_BEAT = 4          # 16th-note grid
SLOTS_PER_BAR = 16          # 4/4
STEP = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
ALTER = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
TYPES = {16: ("whole", 0), 12: ("half", 1), 8: ("half", 0), 6: ("quarter", 1),
         4: ("quarter", 0), 3: ("eighth", 1), 2: ("eighth", 0), 1: ("16th", 0)}


def quantize(notes, bpm):
    """-> dict slot -> list of (string, fret)."""
    slot_sec = 60.0 / bpm / SLOTS_PER_BEAT
    grid = {}
    for start, end, s, fret in notes:
        k = int(round(start / slot_sec))
        chord = grid.setdefault(k, {})
        chord[s] = fret                    # one note per string per slot
    return {k: sorted(v.items()) for k, v in grid.items()}


def ascii_tab(notes, bpm=120.0, bars_per_line=4):
    grid = quantize(notes, bpm)
    if not grid:
        return "(no notes detected)"
    n_bars = max(grid) // SLOTS_PER_BAR + 1
    lines_out = []
    for b0 in range(0, n_bars, bars_per_line):
        rows = {s: STRING_NAMES[s] + "|" for s in range(6)}
        for b in range(b0, min(b0 + bars_per_line, n_bars)):
            for k in range(b * SLOTS_PER_BAR, (b + 1) * SLOTS_PER_BAR):
                chord = dict(grid.get(k, []))
                for s in range(6):
                    cell = str(chord[s]) if s in chord else "-"
                    rows[s] += cell.ljust(2, "-") + "-"
            for s in range(6):
                rows[s] += "|"
        lines_out += [rows[s] for s in reversed(range(6))] + [""]   # high e on top
    return f"tempo ~{bpm:.0f} bpm, 16th-note grid\n\n" + "\n".join(lines_out)


def _split(d):
    out = []
    for v in sorted(TYPES, reverse=True):
        while d >= v:
            out.append(v)
            d -= v
    return out


def musicxml(notes, bpm=120.0, title="Transcription"):
    grid = quantize(notes, bpm)
    n_bars = (max(grid) // SLOTS_PER_BAR + 1) if grid else 1
    slots = sorted(grid)
    x = ['<?xml version="1.0" encoding="UTF-8"?>',
         '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
         '"http://www.musicxml.org/dtds/partwise.dtd">',
         '<score-partwise version="3.1">',
         f'<work><work-title>{escape(title)}</work-title></work>',
         '<part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>',
         '<part id="P1">']
    for b in range(n_bars):
        x.append(f'<measure number="{b + 1}">')
        if b == 0:
            tun = "".join(
                f'<staff-tuning line="{s + 1}"><tuning-step>{STEP[OPEN_MIDI[s] % 12]}</tuning-step>'
                f'<tuning-octave>{OPEN_MIDI[s] // 12 - 1}</tuning-octave></staff-tuning>'
                for s in range(6))
            x.append('<attributes><divisions>4</divisions><key><fifths>0</fifths></key>'
                     '<time><beats>4</beats><beat-type>4</beat-type></time>'
                     '<clef><sign>TAB</sign><line>5</line></clef>'
                     f'<staff-details><staff-lines>6</staff-lines>{tun}</staff-details></attributes>')
            x.append(f'<direction placement="above"><direction-type><metronome><beat-unit>quarter'
                     f'</beat-unit><per-minute>{bpm:.0f}</per-minute></metronome></direction-type>'
                     f'<sound tempo="{bpm:.0f}"/></direction>')
        bar0, bar1 = b * SLOTS_PER_BAR, (b + 1) * SLOTS_PER_BAR
        events = [k for k in slots if bar0 <= k < bar1]
        cur = bar0
        for i, k in enumerate(events):
            if k > cur:
                x += [_rest(d) for d in _split(k - cur)]
            nxt = events[i + 1] if i + 1 < len(events) else bar1
            pieces = _split(nxt - k)
            for j, d in enumerate(pieces):
                tie = ("start" if j == 0 else "both" if j < len(pieces) - 1 else "stop") \
                    if len(pieces) > 1 else None
                for c, (s, fret) in enumerate(grid[k]):
                    x.append(_note(s, fret, d, chord=c > 0, tie=tie))
            cur = nxt
        if cur < bar1:
            x += [_rest(d) for d in _split(bar1 - cur)]
        x.append("</measure>")
    x += ["</part>", "</score-partwise>"]
    return "\n".join(x)


def _rest(d):
    t, dot = TYPES[d]
    return f'<note><rest/><duration>{d}</duration><type>{t}</type>{"<dot/>" * dot}</note>'


def _note(s, fret, d, chord=False, tie=None):
    midi = OPEN_MIDI[s] + fret
    t, dot = TYPES[d]
    alter = f"<alter>{ALTER[midi % 12]}</alter>" if ALTER[midi % 12] else ""
    ties = "" if tie is None else "".join(f'<tie type="{v}"/>' for v in
                                          (["stop", "start"] if tie == "both" else [tie]))
    tied = "" if tie is None else "".join(f'<tied type="{v}"/>' for v in
                                          (["stop", "start"] if tie == "both" else [tie]))
    return (f'<note>{"<chord/>" if chord else ""}<pitch><step>{STEP[midi % 12]}</step>{alter}'
            f'<octave>{midi // 12 - 1}</octave></pitch><duration>{d}</duration>{ties}'
            f'<type>{t}</type>{"<dot/>" * dot}<notations>{tied}<technical>'
            f'<string>{6 - s}</string><fret>{fret}</fret></technical></notations></note>')

"""Creates a FAKE dataset in exactly the GuitarSet folder/file format (synthesized plucks +
.jams labels). Only for checking that the code runs end to end before the real data is ready."""
import os, sys
import numpy as np, jams, soundfile as sf
from gtab.common import SR, OPEN_MIDI
from gtab.synth import render

root = sys.argv[1] if len(sys.argv) > 1 else "data/Synthetic"
n_per_player = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rng = np.random.default_rng(0)
os.makedirs(f"{root}/annotation", exist_ok=True); os.makedirs(f"{root}/audio_mono-mic", exist_ok=True)
for p in range(6):
    for k in range(n_per_player):
        notes, t = [], 0.0
        while t < 12:
            h = rng.integers(0, 10)                       # hand position for this chord
            strings = rng.choice(6, rng.integers(1, 4), replace=False)
            d = rng.choice([0.25, 0.5, 1.0])
            for s in strings:
                notes.append((t, t + d, int(s), int(h + rng.integers(0, 4))))
            t += d
        base = f"0{p}_Synth{k}-100-C_comp"
        sf.write(f"{root}/audio_mono-mic/{base}_mic.wav", render(notes, rng=rng), SR)
        jam = jams.JAMS(); jam.file_metadata.duration = t + 1
        for s in range(6):
            ann = jams.Annotation(namespace="note_midi", time=0, duration=t + 1)
            ann.annotation_metadata.data_source = str(s)
            for a, b, ss, f in notes:
                if ss == s:
                    ann.append(time=a, duration=b - a, value=float(OPEN_MIDI[s] + f))
            jam.annotations.append(ann)
        jam.save(f"{root}/annotation/{base}.jams")
print("synthetic dataset written to", root)

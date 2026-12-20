"""İlk _aug0.npz dosyasının ilk 400 karesini çizer: üstte CQT, altta tab."""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np

N_FRAMES = 400
STRING_NAMES = ["E", "A", "D", "G", "B", "e"]   # sütun 0 = kalın E ... 5 = ince e

here = os.path.dirname(os.path.abspath(__file__))
path = sorted(glob.glob(os.path.join(here, "data", "features", "*_aug0.npz")))[0]
d = np.load(path)
cqt = d["cqt"][:N_FRAMES].astype(np.float32)    # (T, 192)
tab = d["tab"][:N_FRAMES].astype(np.int64)      # (T, 6) sınıf: 0 = sessiz, k = perde k-1

fret = np.ma.masked_less(tab - 1, 0)            # sessiz kareleri gizle

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1.4]})

im1 = ax1.imshow(cqt.T, aspect="auto", origin="lower", cmap="magma",
                 interpolation="nearest")
ax1.set_title(f"{os.path.basename(path)} — ilk {len(cqt)} kare")
ax1.set_xlabel("zaman (kare)")
ax1.set_ylabel("frekans (CQT bin)")
fig.colorbar(im1, ax=ax1, pad=0.01, label="genlik")

cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("white")
im2 = ax2.imshow(fret.T, aspect="auto", origin="lower", cmap=cmap,
                 interpolation="nearest", vmin=0, vmax=max(1, int(fret.max() or 1)))
ax2.set_yticks(range(6))
ax2.set_yticklabels(STRING_NAMES)
ax2.set_xlabel("zaman (kare)")
ax2.set_ylabel("tel")
fig.colorbar(im2, ax=ax2, pad=0.01, label="perde")

ax1.tick_params(labelbottom=True)               # üst grafikte de x etiketleri görünsün
fig.tight_layout()
out = os.path.join(here, "example.png")
fig.savefig(out, dpi=120)
print("kaydedildi:", out)

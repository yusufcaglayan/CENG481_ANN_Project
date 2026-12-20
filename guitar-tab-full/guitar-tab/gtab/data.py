"""Loading the precomputed .npz files and the leave-one-player-out split."""
import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset


def list_files(feat_dir):
    files = sorted(glob.glob(os.path.join(feat_dir, "*.npz")))
    info = []
    for f in files:
        name = os.path.basename(f)
        player = int(name.split("_")[0])
        aug = int(name.rsplit("_aug", 1)[1].split(".")[0])
        base = name.rsplit("_aug", 1)[0]
        info.append({"path": f, "player": player, "aug": aug, "base": base})
    return info


def split(feat_dir, test_player, use_aug=True, val_frac=0.1, seed=0):
    """Train on 5 players, test on the 6th. A few train recordings are held out for
    validation (early stopping, tuning lambda). Augmented copies never go to val/test."""
    info = list_files(feat_dir)
    test = [d for d in info if d["player"] == test_player and d["aug"] == 0]
    rest_bases = sorted({d["base"] for d in info if d["player"] != test_player})
    rng = np.random.default_rng(seed)
    n_val = max(1, int(len(rest_bases) * val_frac))
    val_bases = set(rng.choice(rest_bases, n_val, replace=False))
    val = [d for d in info if d["base"] in val_bases and d["aug"] == 0]
    train = [d for d in info if d["player"] != test_player and d["base"] not in val_bases
             and (use_aug or d["aug"] == 0)]
    return train, val, test


def load(path):
    z = np.load(path)
    return z["cqt"].astype(np.float32), z["tab"].astype(np.int64), z["onset"].astype(np.float32)


class ChunkDataset(Dataset):
    """Cuts every recording into fixed-length chunks (default 200 frames ~ 4.6 s)."""

    def __init__(self, files, chunk=200):
        self.chunk = chunk
        self.data = [load(d["path"]) for d in files]
        self.index = []
        for i, (cqt, _, _) in enumerate(self.data):
            for start in range(0, max(1, len(cqt) - chunk + 1), chunk // 2):
                self.index.append((i, start))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, s = self.index[k]
        cqt, tab, onset = self.data[i]
        sl = slice(s, s + self.chunk)
        x, y, o = cqt[sl], tab[sl], onset[sl]
        pad = self.chunk - len(x)
        if pad > 0:   # short file -> pad with silence
            x = np.pad(x, ((0, pad), (0, 0)))
            y = np.pad(y, ((0, pad), (0, 0)))
            o = np.pad(o, ((0, pad), (0, 0)))
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(o)

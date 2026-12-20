"""Neural networks.

CRNN (our model):
  CQT (T x 192) --CNN--> local harmonic patterns per frame
               --BiGRU--> context from neighbouring frames (past AND future)
               --> tablature head: 6 strings x 21 classes per frame
               --> onset head:     6 strings, "does a note start here?"

TabCNN (baseline, Wiggins & Kim 2019):
  looks at a 9-frame window around each frame, decides every frame alone.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import N_BINS, N_CLASSES, N_STRINGS


def conv_block(cin, cout, pool_freq):
    layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU()]
    if pool_freq:
        layers.append(nn.MaxPool2d((1, 2)))      # pool ONLY along frequency, keep time resolution
    return nn.Sequential(*layers)


class CRNN(nn.Module):
    def __init__(self, use_rnn=True, use_onset=True, hidden=128, dropout=0.3):
        super().__init__()
        self.use_rnn, self.use_onset = use_rnn, use_onset
        self.cnn = nn.Sequential(
            conv_block(1, 32, False),
            conv_block(32, 32, True),     # 192 -> 96
            nn.Dropout(dropout),
            conv_block(32, 64, True),     # 96 -> 48
            conv_block(64, 64, True),     # 48 -> 24
            nn.Dropout(dropout),
        )
        feat = 64 * (N_BINS // 8)         # 64 channels x 24 frequency bins = 1536
        self.proj = nn.Sequential(nn.Linear(feat, 2 * hidden), nn.ReLU(), nn.Dropout(dropout))
        if use_rnn:
            self.rnn = nn.GRU(2 * hidden, hidden, batch_first=True, bidirectional=True)
        else:   # ablation: same size, but no information flows between frames
            self.rnn = nn.Sequential(nn.Linear(2 * hidden, 2 * hidden), nn.ReLU())
        self.tab_head = nn.Linear(2 * hidden, N_STRINGS * N_CLASSES)
        self.onset_head = nn.Linear(2 * hidden, N_STRINGS) if use_onset else None

    def forward(self, x):                 # x: (B, T, 192)
        B, T, _ = x.shape
        h = self.cnn(x.unsqueeze(1))      # (B, 64, T, 24)
        h = h.permute(0, 2, 1, 3).reshape(B, T, -1)
        h = self.proj(h)                  # (B, T, 256)
        h = self.rnn(h)[0] if self.use_rnn else self.rnn(h)
        tab = self.tab_head(h).view(B, T, N_STRINGS, N_CLASSES)   # logits
        onset = self.onset_head(h) if self.use_onset else None     # logits (B, T, 6)
        return tab, onset


class TabCNN(nn.Module):
    """Re-implementation of TabCNN. Input is a sequence; we cut a 9-frame window per frame."""
    CONTEXT = 9

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(),
            nn.Conv2d(32, 64, 3), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
        )
        # 9x192 -> 3x186 after three 3x3 convs -> 1x93 after pooling
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 1 * 93, 128), nn.ReLU(),
                                nn.Dropout(0.5), nn.Linear(128, N_STRINGS * N_CLASSES))
        self.use_onset = False

    def forward(self, x):                 # (B, T, 192)
        B, T, Fq = x.shape
        p = self.CONTEXT // 2
        xp = F.pad(x, (0, 0, p, p))                         # pad time
        win = xp.unfold(1, self.CONTEXT, 1)                 # (B, T, 192, 9)
        win = win.permute(0, 1, 3, 2).reshape(B * T, 1, self.CONTEXT, Fq)
        out = self.fc(self.conv(win)).view(B, T, N_STRINGS, N_CLASSES)
        return out, None


def build_model(cfg):
    if cfg.get("arch", "crnn") == "tabcnn":
        return TabCNN()
    return CRNN(use_rnn=cfg.get("rnn", True), use_onset=cfg.get("onset", True))

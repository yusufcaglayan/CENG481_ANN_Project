"""Running a trained model on one recording."""
import numpy as np
import torch

from .model import build_model


def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ck["cfg"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck["cfg"]


@torch.no_grad()
def predict(model, cqt, device="cpu", max_len=4000):
    """cqt (T, 192) -> log-probs (T, 6, 21) and onset probs (T, 6) or None."""
    logps, onsets = [], []
    for s in range(0, len(cqt), max_len):        # very long files in pieces
        x = torch.from_numpy(np.ascontiguousarray(cqt[s:s + max_len])).float()[None].to(device)
        tab, onset = model(x)
        logps.append(tab.log_softmax(-1)[0].cpu().numpy())
        if onset is not None:
            onsets.append(onset.sigmoid()[0].cpu().numpy())
    logp = np.concatenate(logps)
    return logp, (np.concatenate(onsets) if onsets else None)

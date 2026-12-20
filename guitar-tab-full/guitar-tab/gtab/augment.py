"""Audio data augmentation (applied to TRAINING audio only, before the CQT).

Four effects from the proposal: background noise, room reverb, volume change,
simulated phone microphone. `random_chain` applies a random subset of them.
"""
import numpy as np
from scipy import signal


def add_noise(y, rng, snr_db=None):
    """White/pink-ish background noise at a random signal-to-noise ratio."""
    snr_db = rng.uniform(10, 30) if snr_db is None else snr_db
    noise = rng.standard_normal(len(y)).astype(np.float32)
    if rng.random() < 0.5:  # make it pinkish (more low frequency, like room hum)
        b, a = signal.butter(1, 0.05)
        noise = signal.lfilter(b, a, noise).astype(np.float32)
    p_sig = np.mean(y ** 2) + 1e-12
    p_noise = np.mean(noise ** 2) + 1e-12
    noise *= np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return y + noise


def add_reverb(y, rng, sr):
    """Convolve with a synthetic room impulse response (exponentially decaying noise)."""
    rt60 = rng.uniform(0.2, 0.8)                     # reverb time in seconds
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)   # -60 dB at rt60
    ir[0] = 1.0                                       # direct sound
    ir /= np.max(np.abs(ir))
    wet = signal.fftconvolve(y, ir)[: len(y)]
    mix = rng.uniform(0.2, 0.5)
    out = (1 - mix) * y + mix * wet / (np.max(np.abs(wet)) + 1e-9) * np.max(np.abs(y))
    return out.astype(np.float32)


def change_gain(y, rng):
    return y * 10 ** (rng.uniform(-12, 6) / 20)


def phone_mic(y, rng, sr):
    """Cheap phone: band-pass 300-3400 Hz, low sample rate, a little clipping."""
    sos = signal.butter(4, [300, 3400], btype="band", fs=sr, output="sos")
    n = len(y)
    y = signal.sosfilt(sos, y)
    # down to 8 kHz and back up (loses high frequencies like a phone call)
    y = signal.resample_poly(signal.resample_poly(y, 8000, sr), sr, 8000)
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    drive = rng.uniform(1.0, 3.0)
    y = np.tanh(drive * y / (np.max(np.abs(y)) + 1e-9))
    return y.astype(np.float32)


def random_chain(y, sr, rng):
    y = y.astype(np.float32)
    if rng.random() < 0.5:
        y = add_reverb(y, rng, sr)
    if rng.random() < 0.3:
        y = phone_mic(y, rng, sr)
    if rng.random() < 0.7:
        y = add_noise(y, rng)
    y = change_gain(y, rng)
    return np.clip(y, -1, 1).astype(np.float32)

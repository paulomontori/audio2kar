"""A simple synthesizer, only good enough to hear and compare the notes."""

import numpy as np

SR = 44100


def render(tracks, seconds):
    n = int((seconds + 1) * SR)
    sound = np.zeros(n)
    noise = np.random.default_rng(0).standard_normal(SR)
    hiss = np.diff(noise, prepend=0.0)
    for track in tracks:
        p = track["program"]
        sustains = 16 <= p <= 23 or 40 <= p <= 111  # organs, strings, winds and synths hold the note
        for start, end, pitch, velocity in track["notes"]:
            a = int(max(0, start) * SR)
            if a >= n:
                continue
            if track["drums"]:
                s = drum(int(pitch), noise, hiss)
            else:
                hz = 440 * 2 ** ((pitch - 69) / 12)
                d = max(0.06, min(end - start, 12)) + 0.08
                t = np.arange(int(d * SR)) / SR
                envelope = np.minimum(1, t / (0.03 if sustains else 0.004)) * np.minimum(1, (d - t) / 0.08)
                envelope = envelope * (0.75 if sustains else np.exp(-t * (1.2 + pitch / 50)))
                harmonics = (np.sin(2 * np.pi * hz * k * t) / k**1.5 for k in range(1, 7) if hz * k < 15000)
                s = envelope * sum(harmonics) * (0.4 if 32 <= p <= 39 else 0.22)
            b = min(n, a + len(s))
            sound[a:b] += (velocity / 127) ** 1.5 * s[: b - a]
    return sound[: int(seconds * SR)]


def drum(key, noise, hiss):
    d = 0.35 if key in (49, 51, 52, 55, 57, 59) else 0.18
    t = np.arange(int(d * SR)) / SR
    if key in (35, 36):
        return 1.1 * np.sin(2 * np.pi * (50 * t + 4 * (1 - np.exp(-t * 35)))) * np.exp(-t * 18)
    if key in (37, 38, 39, 40):
        return (0.35 * noise[: len(t)] + 0.4 * np.sin(2 * np.pi * 185 * t)) * np.exp(-t * 24)
    if key in (41, 43, 45, 47, 48, 50):
        return 0.8 * np.sin(2 * np.pi * (70 + 4 * (key - 41)) * t) * np.exp(-t * 14)
    return 0.16 * hiss[: len(t)] * np.exp(-t * (9 if d > 0.3 else 45))


def level(y, target=0.08):
    y = y * (target / (np.sqrt(np.mean(y**2)) + 1e-9))
    return np.tanh(y * 1.2) / 1.2


def portrait(y):
    """What sounds (notes over time) and the attacks, to compare two sounds."""
    import librosa

    y = librosa.resample(np.asarray(y, "float32"), orig_sr=SR, target_sr=22050)
    c = np.abs(librosa.cqt(y, sr=22050, hop_length=512, fmin=librosa.midi_to_hz(28), n_bins=72))
    attacks = librosa.onset.onset_strength(y=y, sr=22050, hop_length=512)
    return np.log1p(20 * c / (np.percentile(c, 99) + 1e-9)), attacks

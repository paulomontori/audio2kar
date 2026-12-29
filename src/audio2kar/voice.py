"""What was measured in the voice, and how it supports each note. Uses nothing but the recording."""

import numpy as np

from audio2kar.common import HOP, SR, frame

SECONDS = HOP / SR  # length of a frame


class Voice:
    def __init__(self, midi, loudness):
        self.midi, self.loudness, self.n = midi, loudness, len(midi)
        self.usual = float(np.percentile(loudness, 90)) or 1.0
        self.singing = np.isfinite(midi) & (loudness > 0.2 * self.usual)
        rise = np.maximum(np.diff(loudness, prepend=loudness[:1]), 0)
        rise = rise / (np.percentile(rise, 99) + 1e-9)
        # seconds from each frame to the closest attack
        attacks = np.flatnonzero(rise > 0.35)
        self.to_attack = np.full(self.n, 9.0)
        if len(attacks):
            i = np.clip(np.searchsorted(attacks, np.arange(self.n)), 1, len(attacks) - 1) if len(attacks) > 1 else 0
            gap = np.abs(attacks[i] - np.arange(self.n))
            if len(attacks) > 1:
                gap = np.minimum(gap, np.abs(attacks[i - 1] - np.arange(self.n)))
            self.to_attack = gap * SECONDS

    def pitch(self, start, end):
        """(pitch, how sure) in a stretch, without its beginning, which usually slides up to the note."""
        a = max(0, frame(start + 0.15 * (end - start)))
        x = self.midi[a : max(frame(end), a + 3)]
        good = x[np.isfinite(x)]
        if len(good) < 3:
            return None, 0.0
        middle = float(np.median(good))
        return middle, len(good) / len(x) * float(np.mean(np.abs(good - middle) < 0.7))

    def steady(self, start, end):
        """(median pitch, share of the whole stretch within a semitone of it)."""
        x = self.midi[max(0, frame(start)) : max(frame(end), frame(start) + 1)]
        good = x[np.isfinite(x)]
        if len(good) < 3:
            return None, 0.0
        middle = float(np.median(good))
        return middle, float(np.sum(np.abs(good - middle) < 1) / len(x))

    def plateau(self, start, end):
        """Seconds of the longest stretch that stays on one pitch, within half a semitone. A slide has none."""
        x = self.midi[max(0, frame(start)) : max(frame(end), frame(start) + 1)]
        longest = 0
        for i in range(len(x)):
            if not np.isfinite(x[i]):
                continue
            j = i
            while j < len(x) and abs(x[j] - x[i]) < 0.5:
                j += 1
            longest = max(longest, j - i)
        return longest * SECONDS

    def sings(self, start, end):
        a = max(0, frame(start))
        x = self.singing[a : max(frame(end), a + 1)]
        return float(x.mean()) if len(x) else 0.0

    def dip(self, when, around=0.1):
        """How much the voice fades just before it attacks again near a moment, in dB. 0: it does not."""
        a, b = max(0, frame(when - around)), min(self.n, frame(when + around) + 1)
        x = 20 * np.log10(np.maximum(self.loudness[a:b], 1e-3 * self.usual) / self.usual)
        if len(x) < 3:
            return 0.0
        low = int(np.argmin(x))
        return float(max(0.0, min(x[: low + 1].max(), x[low:].max()) - x[low]))

    def longest_silence(self, start, end):
        """Seconds of the longest stretch without voice."""
        longest = run = 0
        for s in self.singing[max(0, frame(start)) : frame(end)]:
            run = 0 if s else run + 1
            longest = max(longest, run)
        return longest * SECONDS

    def vibrato(self, start, end):
        """Semitones, from peak to peak, of a regular oscillation of 4 to 8.5 Hz. 0: there is none."""
        x = self.midi[max(0, frame(start)) : frame(end)]
        good = np.isfinite(x)
        if len(x) * SECONDS < 0.25 or good.mean() < 0.8:
            return 0.0
        t = np.arange(len(x))
        x = np.interp(t, t[good], x[good])
        x = x - np.polyval(np.polyfit(t, x, 1), t)
        power = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1024)) ** 2
        hz = np.fft.rfftfreq(1024, SECONDS)
        inside, moving = (hz >= 4) & (hz <= 8.5), (hz >= 1.5) & (hz <= 20)
        if power[inside].sum() < 0.5 * power[moving].sum():
            return 0.0
        return float(np.percentile(x, 95) - np.percentile(x, 5))


def describe(notes, voice):
    """Adds to each note what the voice says about it: a new list of dicts, in the same order.

    Notes need start, end and pitch. What else they bring is kept: syllable, place inside it, confidence of the line.
    """
    out = []
    for i, n in enumerate(notes):
        a, b = n["start"], n["end"]
        x = voice.midi[max(0, frame(a)) : max(frame(b), frame(a) + 1)]
        good = x[np.isfinite(x)]
        loud = voice.loudness[max(0, frame(a)) : max(frame(b), frame(a) + 1)]
        level = max(float(loud.mean()) if len(loud) else 0.0, 1e-3 * voice.usual)
        t = min(max(frame(a), 0), voice.n - 1)
        before, after = notes[i - 1] if i else None, notes[i + 1] if i + 1 < len(notes) else None
        out.append(
            {
                **n,
                "length": b - a,
                "f0": float(np.median(good)) if len(good) else None,
                "spread": float(np.percentile(good, 90) - np.percentile(good, 10)) if len(good) else None,
                "voiced": len(good) / max(1, len(x)),
                "loudness": float(20 * np.log10(level / voice.usual)),
                "to_attack": float(voice.to_attack[t]),
                "dip": voice.dip(a),
                "silence": voice.longest_silence(a, b),
                "vibrato": voice.vibrato(a, b),
                "from_previous": n["pitch"] - before["pitch"] if before else None,
                "to_next": after["pitch"] - n["pitch"] if after else None,
                "gap": after["start"] - b if after else None,
            }
        )
    return out

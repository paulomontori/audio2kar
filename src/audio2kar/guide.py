"""The guide melody: measures the pitch of the voice and gives each syllable its notes."""

import numpy as np

from audio2kar.common import HOP, SR, UserError, frame, load_audio, plain


def measure_pitch(vocals, folder):
    """Pitch (MIDI number, NaN when silent) and loudness of the voice, frame by frame."""
    saved = folder / "pitch.npz"
    if saved.exists():
        d = np.load(saved)
        return d["midi"], d["loudness"]
    import librosa

    y = load_audio(vocals, SR, mono=True)
    f0, _, _ = librosa.pyin(y, sr=SR, fmin=65.4, fmax=1046.5, hop_length=HOP, frame_length=2048)
    midi = librosa.hz_to_midi(f0)
    loudness = librosa.feature.rms(y=y, hop_length=HOP, frame_length=2048)[0][: len(midi)]
    midi = midi[: len(loudness)]
    sounding = np.isfinite(midi)
    if sounding.any():  # discounts the overall tuning of the recording
        z = np.exp(2j * np.pi * midi[sounding]).mean()
        midi = midi - np.angle(z) / (2 * np.pi)
    midi[loudness < 0.02 * (loudness.max() or 1)] = np.nan
    np.savez(saved, midi=midi, loudness=loudness)
    return midi, loudness


def hyphenator(language):
    import pyphen

    name = pyphen.language_fallback({"pt": "pt_BR", "en": "en_US"}.get(language, language)) or "en_US"
    dictionary = pyphen.Pyphen(lang=name, left=1 if language in ("pt", "es", "it") else 2, right=2)
    return lambda word: dictionary.inserted(word, "\x00").split("\x00")


def make_syllables(words, language, midi, loudness):
    """Splits the words and decides when each syllable starts."""
    split = hyphenator(language)
    # where the voice attacks again or changes note: good places to start a syllable
    jump = np.zeros(len(midi))
    for i in range(4, len(midi) - 4):
        a, b = midi[i - 4 : i], midi[i : i + 4]
        if np.isfinite(a).sum() > 1 and np.isfinite(b).sum() > 1:
            jump[i] = min(abs(np.nanmedian(b) - np.nanmedian(a)), 3)
    attack = np.maximum(np.diff(loudness, prepend=loudness[:1]), 0)
    jump += 2 * attack / (attack.max() or 1)
    syllables = []
    for w in words:
        parts = split(w["text"])
        length = w["end"] - w["start"]
        weights = np.array([1 + len(x) for x in parts], float)
        cuts = w["start"] + length * np.concatenate([[0], np.cumsum(weights) / weights.sum()])
        slack = min(0.12, 0.3 * length / len(parts))
        letters = [sum("a" <= c <= "z" for c in plain(x)) for x in parts]
        if len(parts) > 1 and all(letters) and sum(letters) == len(w.get("letters", [])):
            for k in range(1, len(parts)):  # the aligner already said when each letter starts
                cuts[k] = w["letters"][sum(letters[:k])]
            shortest = min(0.08, length / len(parts))
            for k in range(1, len(parts)):
                cuts[k] = max(cuts[k], cuts[k - 1] + shortest)
            for k in range(len(parts) - 1, 0, -1):
                cuts[k] = min(cuts[k], cuts[k + 1] - shortest)
            slack = 0
        for k in range(1, len(parts) if slack else 1):
            a, b = frame(cuts[k] - slack), frame(cuts[k] + slack) + 1
            around = jump[a:b]
            if len(around) and around.max() > 0.5:
                cuts[k] = (a + int(around.argmax())) * HOP / SR
        for k, text in enumerate(parts):
            syllables.append(
                {
                    "text": text,
                    "break": w["break"] if k == 0 else "",
                    "new_word": k == 0,
                    "sure": w.get("sure"),
                    "start": float(cuts[k]),
                    "end": float(cuts[k + 1]),
                }
            )
    return syllables


def end_of_voice(start, end, loudness):
    """Where the voice stops between start and end: the first pause of about 60 ms after it begins."""
    a, b = frame(start), max(frame(end), frame(start) + 3)
    sounding = loudness[a:b] > 0.2 * np.percentile(loudness, 90)
    last, pause = None, 0
    for i, s in enumerate(sounding):
        pause = 0 if s else pause + 1
        if s:
            last = i
        elif last is not None and pause >= 5:
            break
    return end if last is None else min(end, max(start + (last + 1) * HOP / SR, start + 0.1))


def notes_of_syllables(syllables, midi, loudness, tracks=None):
    """One note per syllable, or more if the voice settles on another pitch, and silence when the voice stops.

    Each note knows its syllable and its place inside it: 0 is the first.
    """
    notes, measured = [], 0
    for index, s in enumerate(syllables):
        start, end = s["start"], end_of_voice(s["start"], s["end"], loudness)
        a = frame(start)
        stretch = midi[a : max(frame(end), a + 3)]
        good = np.where(np.isfinite(stretch))[0]
        if len(good) < 3:
            notes.append({"start": start, "end": end, "pitch": None, "syllable": index, "place": 0})
            continue
        measured += 1
        smooth = np.array([np.median(stretch[good[max(0, i - 6) : i + 7]]) for i in range(len(good))])
        whole = np.round(smooth).astype(int)
        groups, first = [], 0
        for i in range(1, len(whole) + 1):
            if i == len(whole) or whole[i] != whole[first]:
                groups.append((first, i))
                first = i
        steady = [g for g in groups if (good[g[1] - 1] - good[g[0]]) * HOP / SR >= 0.22]
        if not steady:  # the start of a syllable usually slides up to the note
            pitch = int(round(float(np.median(smooth[len(smooth) // 5 :]))))
            notes.append({"start": start, "end": end, "pitch": pitch, "syllable": index, "place": 0})
            continue
        for k, g in enumerate(steady):
            begins = start if k == 0 else (a + good[g[0]]) * HOP / SR
            if k:
                notes[-1]["end"] = begins
            notes.append({"start": begins, "end": end, "pitch": int(whole[g[0]]), "syllable": index, "place": k})
    known = [n["pitch"] for n in notes if n["pitch"] is not None]
    if not known:
        raise UserError("Could not measure any note in the voice.")
    for i, n in enumerate(notes):
        near = [m["pitch"] for m in notes[max(0, i - 8) : i + 9] if m["pitch"] is not None]
        centre = float(np.median(near or known))
        if n["pitch"] is None:  # breathy or spoken syllable: repeats its neighbour
            n["pitch"] = notes[i - 1]["pitch"] if i and notes[i - 1]["pitch"] is not None else int(round(centre))
        while n["pitch"] - centre > 7:  # octave error
            n["pitch"] -= 12
        while centre - n["pitch"] > 7:
            n["pitch"] += 12
    if not tune_to_instruments(notes, midi, tracks):
        tune_to_scale(notes, midi)
    for n, following in zip(notes, notes[1:]):
        n["end"] = min(n["end"], max(following["start"], n["start"] + 0.05))
    for n in notes:
        n["sure"] = syllables[n["syllable"]].get("sure")
    return notes, measured / len(syllables)


def tune_to_instruments(notes, midi, tracks):
    """Voice between two notes: picks the one the instruments play most, in the song and at that moment."""
    pitched = [t for t in tracks or [] if not t["drums"] and "voice" not in t["name"].lower()]
    played = np.array([n[:3] for t in pitched for n in t["notes"]])
    if len(played) < 200:
        return False
    start, end, pitch_class = played[:, 0], played[:, 1], np.round(played[:, 2]).astype(int) % 12
    overall = np.bincount(pitch_class, np.minimum(end - start, 2), minlength=12)
    overall /= overall.max()
    for n in notes:
        heard = midi[frame(n["start"]) : frame(n["end"])]
        heard = heard[np.isfinite(heard)]
        if not len(heard):
            continue
        sung = n["pitch"] + (float(np.median(heard[len(heard) // 5 :])) - n["pitch"] + 6) % 12 - 6
        overlap = np.clip(np.minimum(end, n["end"]) - np.maximum(start, n["start"]), 0, None)
        now = np.bincount(pitch_class, overlap, minlength=12)
        use = 0.5 * overall + 0.5 * now / (now.max() or 1)
        options = range(n["pitch"] - 1, n["pitch"] + 2)
        n["pitch"] = min(options, key=lambda v: abs(sung - v) - 0.45 * np.log(use[v % 12] + 0.05))
    return True


def tune_to_scale(notes, midi):
    """Moves short notes outside the scale to the nearest one in it, if the song has a clear scale."""
    weight = np.zeros(12)
    for n in notes:
        weight[n["pitch"] % 12] += n["end"] - n["start"]
    major = (0, 2, 4, 5, 7, 9, 11)
    key = max(range(12), key=lambda k: sum(weight[(k + g) % 12] for g in major))
    scale = {(key + g) % 12 for g in major}
    if sum(weight[g] for g in scale) < 0.8 * weight.sum():
        return
    for n in notes:
        if n["pitch"] % 12 in scale or n["end"] - n["start"] >= 0.35:
            continue
        heard = midi[frame(n["start"]) : frame(n["end"])]
        heard = heard[np.isfinite(heard)]
        off = (float(np.median(heard)) - n["pitch"] + 6) % 12 - 6 if len(heard) else 0
        n["pitch"] += 1 if off > 0 else -1

"""The backing track: transcribed instruments or, without them, simple chords."""

import json

import numpy as np

from audio2kar.common import SR, load_audio, log
from audio2kar.devices import run_step

QUIETEST_DRUMS = -37  # dB relative to the backing; below this, the transcribed drums are made up


def has_drums(audio, folder):
    """Checks the separated sound: for voice and guitar songs, the transcription sometimes invents drums."""
    measure = folder / "drums.json"
    if not measure.exists() and not run_step("separate", audio, folder):
        return True
    try:
        return json.loads(measure.read_text(encoding="utf-8"))["db"] >= QUIETEST_DRUMS
    except (OSError, ValueError, KeyError):
        return True


def transcribe_instruments(audio, folder):
    saved = folder / "instruments.json"
    if saved.exists():
        log("4/5 Instruments already transcribed, reusing them.")
    else:
        log("4/5 Transcribing the instruments (the slowest step)...")
        if not run_step("instruments", audio, folder):
            log("    Falling back to the simple backing, with chords only.")
            return None
    tracks = json.loads(saved.read_text(encoding="utf-8"))
    hits = sum(len(t["notes"]) for t in tracks if t["drums"])
    if hits and not has_drums(audio, folder):
        log(f"    Dropped {hits} drum hits: the recording has no drums.")
        tracks = [t for t in tracks if not t["drums"]]
    return tracks


def arrange(tracks, transpose):
    """Joins tracks with the same sound and keeps at most 14 (free MIDI channels) plus the drums."""
    joined = {}
    for t in tracks:
        # leftovers of the voice in the backing: the sung melody already has its own track
        if not t["drums"] and "voice" in t["name"].lower():
            continue
        key = "drums" if t["drums"] else t["program"]
        name = "Drums" if t["drums"] else t["name"]
        d = joined.setdefault(key, {"name": name, "program": t["program"], "drums": t["drums"], "notes": []})
        for start, end, pitch, velocity in t["notes"]:
            pitch = int(round(pitch)) + (0 if t["drums"] else transpose)
            if 0 <= pitch <= 127:
                d["notes"].append((start, end, pitch, max(1, min(127, int(round(velocity))))))
    for d in joined.values():  # the same key cannot sound twice at once on the same channel
        d["notes"].sort()
        last, kept = {}, []
        for start, end, pitch, velocity in d["notes"]:
            before = last.get(pitch)
            if before is not None and kept[before][1] > start:
                if start - kept[before][0] < 0.02:
                    kept[before][1] = max(kept[before][1], end)
                    continue
                kept[before][1] = start
            last[pitch] = len(kept)
            kept.append([start, end, pitch, velocity])
        d["notes"] = kept
    with_notes = [d for d in joined.values() if d["notes"]]
    drums = [d for d in with_notes if d["drums"]]
    others = sorted((d for d in with_notes if not d["drums"]), key=lambda d: -len(d["notes"]))
    return others[:14] + drums


def find_chords(backing):
    """Tempo and one major or minor chord per beat."""
    import librosa

    y = load_audio(backing, SR, mono=True)
    tempo, beats = librosa.beat.beat_track(y=y, sr=SR, hop_length=512)
    bpm = float(np.atleast_1d(tempo)[0]) or 100.0
    duration = len(y) / SR
    times = librosa.frames_to_time(beats, sr=SR, hop_length=512)
    if len(times) < 8:
        times = np.arange(0, duration, 60 / bpm)
    step = float(np.median(np.diff(times)))
    before = np.arange(times[0] - step, 0, -step)[::-1]
    after = np.arange(times[-1] + step, duration, step)
    times = np.concatenate([before, times, after])
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y), sr=SR, hop_length=512)
    frames = np.clip(librosa.time_to_frames(np.append(times, duration), sr=SR, hop_length=512), 0, chroma.shape[1])
    energy = librosa.feature.rms(y=y, hop_length=512)[0]
    shapes = []
    for root in range(12):
        for third in (4, 3):
            m = np.zeros(12)
            m[[root, (root + third) % 12, (root + 7) % 12]] = (1.0, 0.8, 0.8)
            shapes.append(m / np.linalg.norm(m))
    shapes = np.array(shapes)
    floor = 0.03 * (energy.max() or 1)
    scores, silent = [], []
    for a, b in zip(frames[:-1], frames[1:]):
        c = chroma[:, a : max(b, a + 1)].mean(axis=1) if a < chroma.shape[1] else np.zeros(12)
        scores.append(shapes @ (c / (np.linalg.norm(c) + 1e-9)))
        silent.append(energy[a : max(b, a + 1)].mean() < floor if a < len(energy) else True)
    scores = np.array(scores)
    # most likely path, with a cost for changing chords
    total, back = scores[0].copy(), np.zeros(scores.shape, int)
    for i in range(1, len(scores)):
        best = int(total.argmax())
        change = total[best] - 0.18
        back[i] = np.where(total >= change, np.arange(24), best)
        total = np.maximum(total, change) + scores[i]
    states = [int(total.argmax())]
    for i in range(len(scores) - 1, 0, -1):
        states.append(int(back[i][states[-1]]))
    states.reverse()
    limits = np.append(times, duration)
    chords = []
    for i, state in enumerate(states):
        if not silent[i]:
            span = {"start": float(limits[i]), "end": float(limits[i + 1])}
            chords.append({**span, "root": state // 2, "minor": bool(state % 2)})
    return bpm, chords

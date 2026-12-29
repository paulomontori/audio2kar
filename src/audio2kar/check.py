"""Checks a .kar against the original recording and builds a page to hear both.

Reads the .kar itself, not the work files, and measures three things every 10 seconds:
  melody       is the note in the .kar the one being sung? (in any octave)
  lyrics       does each word appear when it is sung?
  instruments  does the backing sound like the recording without the voice?
Melody and instruments also come with a chance score: what the same .kar would get if it were out of place.
"""

import difflib
import json
from importlib import resources
from pathlib import Path

import numpy as np

from audio2kar import lyrics, synth
from audio2kar.common import (
    AUDIO_SUFFIXES,
    HOP,
    SR,
    UserError,
    clock,
    frame,
    kar_name,
    load_audio,
    log,
    plain,
    safe_name,
    work_folder,
)  # fmt: skip
from audio2kar.convert import check_audio, separate
from audio2kar.karfile import lines_of, read_kar

WINDOW = 10  # seconds in each column of the chart
TOLERANCE = 0.5  # accepted delay between the word in the .kar and the sung one
FASTEST = 7  # syllables per second: above this, the line is squeezed


# ---------------------------------------------------------------- measures
def by_window(measures, duration):
    """[(second, weight, right)] -> percentage per window; None where there is nothing to measure."""
    n = int(np.ceil(duration / WINDOW))
    total, right = np.zeros(n), np.zeros(n)
    for t, weight, ok in measures:
        i = min(n - 1, max(0, int(t / WINDOW)))
        total[i] += weight
        right[i] += weight * ok
    return [round(100 * r / t) if t > 0 else None for t, r in zip(total, right)]


def notes_of_voice(vocals):
    """Strongest of the 12 notes in the voice. Not the method used to write the melody, on purpose."""
    import librosa

    y = load_audio(vocals, SR, mono=True)
    tuning = float(librosa.estimate_tuning(y=y, sr=SR))
    c = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(36), n_bins=72, tuning=tuning))
    total = np.zeros((48, c.shape[1]))
    for harmonic, weight in ((0, 1.0), (12, 0.6), (19, 0.35), (24, 0.25)):
        part = c[harmonic : harmonic + 48]
        total[: len(part)] += weight * part
    pitch_class = total.argmax(0) % 12  # 36 is a C
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0][: len(pitch_class)]
    singing = rms > 0.25 * np.percentile(rms, 80)
    return pitch_class[: len(rms)], singing


def measure_melody(notes, pitch_class, singing, shift=0.0, key=0):
    out = []
    for start, end, pitch, _ in notes:
        a, b = frame(start + shift), frame(end + shift)
        if b >= len(pitch_class) or a < 0:
            continue
        b = max(b, a + 3)
        q = pitch_class[a:b][singing[a:b]]
        if len(q) >= 3:
            count = np.bincount(q, minlength=12)
            right = float(count[(pitch - key) % 12] >= 0.4 * len(q))
            out.append((start, end - start, right, int((pitch - count.argmax()) % 12)))
    return out


def average(measures):
    p = sum(m[1] for m in measures)
    return 100 * sum(m[1] * m[2] for m in measures) / p if p else None


def measure_lyrics(lines, heard):
    """Marks each word of the .kar with its distance, in seconds, to the same word heard in the voice."""
    words = [w for line in lines for w in line]
    a, b = [plain(w["text"]) for w in words], [plain(w["text"]) for w in heard]
    for w in words:
        w["off"] = None
    for i, j, n in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(n):
            words[i + k]["off"] = words[i + k]["start"] - heard[j + k]["start"]
    return words


def voice_without_words(words, singing):
    """Stretches of over 5 s where the voice sings and no word starts."""
    points = [0.0] + [w["start"] for w in words] + [len(singing) * HOP / SR]
    out = []
    for a, b in zip(points[:-1], points[1:]):
        if b - a > 5:
            q = singing[frame(a + 1.5) : frame(b)]  # the previous word may still be sounding
            if q.sum() * HOP / SR > 5:
                out.append((a + 1.5 + int(np.argmax(q)) * HOP / SR, b))
    return out


def similarity(c0, c1):
    k = min(c0.shape[1], c1.shape[1])
    c0, c1 = c0[:, :k], c1[:, :k]
    strength = np.linalg.norm(c0, axis=0)
    x, z = c0 - c0.mean(0), c1 - c1.mean(0)
    cosine = (x * z).sum(0) / (np.linalg.norm(x, axis=0) * np.linalg.norm(z, axis=0) + 1e-9)
    return np.clip(cosine, 0, 1), strength > 0.1 * strength.max()


def delay(a0, a1, limit=5.0):
    """How many seconds the .kar is late (+) or early (-); None if the rhythm does not make it clear."""
    k = min(len(a0), len(a1))
    step = 512 / 22050
    m = min(int(limit / step), k // 3)
    x, z = a0[:k] - a0[:k].mean(), a1[:k] - a1[:k].mean()
    scores = []
    for d in range(-m, m + 1):
        u, v = (x[: k - d], z[d:]) if d >= 0 else (x[-d:], z[: k + d])
        scores.append(float((u * v).sum() / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)))
    scores = np.array(scores)
    i = int(scores.argmax())
    far = np.abs(np.arange(len(scores)) - i) > 0.15 / step
    clear = scores[i] > 0.15 and scores[i] > 1.15 * scores[far].max()
    return (i - m) * step if clear else None


# ---------------------------------------------------------------- everything together
def find_pair(path, kar=None):
    """Takes the recording or the .kar and returns both."""
    if not path.exists():
        raise UserError(f"File not found: {path}")
    if path.suffix.lower() in (".kar", ".mid"):
        for f in sorted(path.parent.iterdir()):
            if f.suffix.lower() in AUDIO_SUFFIXES and path.stem in (f.stem, kar_name(f)):
                return f, path
        raise UserError(f"The recording of {path.name} is not in the same folder.")
    check_audio(path)
    if kar:
        if not Path(kar).exists():
            raise UserError(f"File not found: {kar}")
        return path, Path(kar)
    for name in (kar_name(path), path.stem):
        if (path.parent / f"{name}.kar").exists():
            return path, path.parent / f"{name}.kar"
    raise UserError(f'There is no .kar for "{path.stem}" yet. Run this first: audio2kar convert "{path.name}"')


def heard_words(vocals, folder):
    """Reuses the times already measured, whatever the model."""
    try:
        d = json.loads((folder / "words.json").read_text(encoding="utf-8"))
        if "no filter" in d["request"]:
            return d["words"]
    except (OSError, ValueError, KeyError):
        pass
    return lyrics.transcribe(vocals, folder, None, "small")[0]


def check(audio, kar):
    """Measures, writes the page and returns (page, measures, problems)."""
    import soundfile as sf

    tracks, syllables = read_kar(kar)
    if not any(t["notes"] for t in tracks):
        raise UserError("This .kar has no notes.")
    folder = work_folder(audio)
    vocals, music = separate(audio, folder)
    out = audio.parent / "audio2kar-check" / safe_name(kar.stem)
    out.mkdir(parents=True, exist_ok=True)
    y = load_audio(audio, synth.SR, True)
    duration = len(y) / synth.SR
    problems, measures = [], []

    def problem(t, text):
        problems.append({"t": t, "text": text})

    log("Checking the melody...")
    melody = next((t for t in tracks if t["name"].strip().lower() == "melody"), None)
    others = [t for t in tracks if t is not melody]
    pitch_class, singing = notes_of_voice(vocals)
    key = 0
    if melody:
        m = measure_melody(melody["notes"], pitch_class, singing)
        offsets = np.bincount([x[3] for x in m], weights=[x[1] for x in m], minlength=12) if m else np.zeros(12)
        k = int(offsets.argmax())
        if k and offsets[k] > 0.4 * offsets.sum() and offsets[k] > 2 * offsets[0]:
            key = k if k <= 6 else k - 12
            m = measure_melody(melody["notes"], pitch_class, singing, key=key)
        shifts = (-23.7, -11.3, 11.3, 23.7)
        chance = [average(measure_melody(melody["notes"], pitch_class, singing, d, key)) for d in shifts]
        chance = [x for x in chance if x is not None]
        if m:
            measures.append(
                {
                    "id": "melody",
                    "name": "Melody",
                    "about": "Time in which the note of the .kar is the one being sung, in any octave.",
                    "value": round(average(m)),
                    "chance": round(np.mean(chance)) if chance else None,
                    "parts": by_window([x[:3] for x in m], duration),
                }
            )
    else:
        problem(0, 'The .kar has no track called "Melody", so the melody was not checked.')

    log("Checking the lyrics...")
    lines = lines_of(syllables)

    def on_time(w):
        return w["off"] is not None and abs(w["off"]) <= TOLERANCE

    if lines:
        words = measure_lyrics(lines, heard_words(vocals, folder))
        found = [w["off"] for w in words if w["off"] is not None]
        measures.append(
            {
                "id": "lyrics",
                "name": "Lyrics timing",
                "about": f"Words that appear within {TOLERANCE} s of being sung. It does not say if the text is right: "
                "lyrics written by ear can have mistakes and still score 100%.",
                "value": round(100 * np.mean([on_time(w) for w in words])),
                "chance": None,
                "parts": by_window([(w["start"], 1, float(on_time(w))) for w in words], duration),
            }
        )
        if found and abs(np.median(found)) > 0.25:
            d = float(np.median(found))
            problem(0, f"All the lyrics are about {abs(d):.1f} s {'late' if d > 0 else 'early'}.")
        for i, line in enumerate(lines):
            n = sum(w["syllables"] for w in line)
            length = line[-1]["end"] - line[0]["start"]
            if n > 3 and length < n / FASTEST:
                problem(line[0]["start"], f"Line {i + 1} is squeezed: {n} syllables in {length:.1f} s.")
        for a, b in voice_without_words(words, singing):
            problem(a, f"The voice sings from {clock(a)} to {clock(b)}, but no word appears.")
    else:
        problem(0, "The .kar has no lyrics.")

    log("Playing the .kar and checking the instruments...")
    music_sound = synth.render(others, duration)
    if any(t["notes"] for t in others):
        c0, a0 = synth.portrait(load_audio(music, synth.SR, True))
        compared = music_sound
        if key:  # .kar in another key: compares in the key of the recording
            same_key = [
                t if t["drums"] else {**t, "notes": [[a, b, n - key, v] for a, b, n, v in t["notes"]]} for t in others
            ]
            compared = synth.render(same_key, duration)
        c1, a1 = synth.portrait(compared)
        cosine, active = similarity(c0, c1)
        q = 22050 / 512  # frames per second
        # several shifts: songs repeat, and a single one could land on the same chord
        shifts = (-31.3, -17.9, -7.3, 7.3, 17.9, 31.3)
        chance = np.mean([similarity(c0, np.roll(c1, int(s * q), axis=1))[0][active].mean() for s in shifts])
        measures.append(
            {
                "id": "instruments",
                "name": "Instruments",
                "about": "How much the backing sounds like the recording without the voice.",
                "value": round(100 * float(cosine[active].mean())),
                "chance": round(100 * float(chance)),
                "parts": by_window([(i / q, 1, float(cosine[i])) for i in np.where(active)[0]], duration),
            }
        )
        lag = delay(a0, a1)
        if lag is not None and abs(lag) > 0.12:
            problem(0, f"The backing is {abs(lag):.1f} s {'late' if lag > 0 else 'early'}.")
    if key:
        where = "above" if key > 0 else "below"
        problem(0, f"The .kar is {abs(key)} semitone(s) {where} the recording. The measures already discount that.")
    end = max(n[1] for t in tracks for n in t["notes"])
    if end > duration + 3:
        problem(0, f"The .kar is longer than the recording: {clock(end)} against {clock(duration)}.")

    # weak columns: below 60% for melody and lyrics; barely above chance for the instruments
    for m in measures:
        floor = m["chance"] + 0.3 * max(0, m["value"] - m["chance"]) if m["id"] == "instruments" else 60
        m["weak"] = [i for i, v in enumerate(m["parts"]) if v is not None and v < floor]
        if len(m["weak"]) > 0.6 * sum(v is not None for v in m["parts"]):  # general problem: one line is enough
            problem(0, f"{m['name']}: hardly any part matches the recording.")
            continue
        for i in m["weak"]:
            span = f"{clock(i * WINDOW)} and {clock(min(duration, (i + 1) * WINDOW))}"
            problem(i * WINDOW, f"{m['name']}: only {m['parts'][i]}% between {span}.")
    problems.sort(key=lambda p: p["t"])

    log("Saving the sounds of the page...")
    melody_sound = synth.render([melody], duration) if melody else np.zeros(len(music_sound))
    k = min(len(y), len(music_sound))
    original = synth.level(y[:k])
    whole = synth.level(music_sound[:k] + 1.3 * melody_sound[:k])
    sounds = {"original": original, "kar": whole, "both": np.stack([original, whole], 1)}
    if melody:
        voice = load_audio(vocals, synth.SR, True)[:k]
        voice = np.pad(synth.level(voice), (0, k - len(voice)))
        sounds["voice"] = np.stack([voice, synth.level(melody_sound[:k])], 1)
    for name, sound in sounds.items():
        sf.write(str(out / f"{name}.flac"), sound, synth.SR)

    data = {
        "song": kar.stem,
        "audio": audio.name,
        "kar": kar.name,
        "duration": duration,
        "window": WINDOW,
        "measures": measures,
        "problems": problems,
        "hasVoice": "voice" in sounds,
        "lines": [[{"x": w["text"], "t": round(w["start"], 2), "ok": on_time(w)} for w in line] for line in lines],
    }
    template = resources.files("audio2kar").joinpath("check.html").read_text(encoding="utf-8")
    page = out / "check.html"
    embedded = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page.write_text(template.replace("/*DATA*/null", embedded), encoding="utf-8")
    return page, measures, problems


def report(measures, problems):
    log()
    for m in measures:
        chance = f"   (out of place, it would get {m['chance']}%)" if m["chance"] is not None else ""
        log(f"  {m['name']:15} {m['value']:3d}%{chance}")
    log(f"  Spots to listen to: {len(problems)}")
    for p in problems[:12]:
        log(f"    {clock(p['t'])}  {p['text']}")
    if len(problems) > 12:
        log(f"    ... and {len(problems) - 12} more on the page.")

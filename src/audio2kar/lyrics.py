"""What is sung and when: hears the words, reads the lyrics file and matches one to the other."""

import difflib
import json
import re
from pathlib import Path

import numpy as np

from audio2kar.common import UserError, clock, log, plain
from audio2kar.devices import run_step

LONGEST_LINE = 42  # letters per line on the karaoke screen

# A word is a dict: text, start, end (seconds) and break: "\\" starts a new screen, "/" a new line, "" neither.


def transcribe(vocals, folder, language, model):
    """Words heard by Whisper, with approximate times, and the language."""
    saved = folder / "words.json"
    request = [language, model, "no filter"]
    if saved.exists():
        d = json.loads(saved.read_text(encoding="utf-8"))
        if d["request"] == request:
            log("2/5 Word times already measured, reusing them.")
            return d["words"], d["language"]
    log("2/5 Listening to the voice to time each word...")
    from faster_whisper import WhisperModel

    whisper = WhisperModel(model, device="auto", compute_type="default")
    # vad_filter stays off: it was made for speech and throws away sung passages
    segments, info = whisper.transcribe(
        str(vocals), language=language, word_timestamps=True, vad_filter=False, condition_on_previous_text=False
    )
    words = []
    for n, segment in enumerate(segments):
        for w in segment.words or []:
            if w.word.strip():
                words.append({"text": w.word.strip(), "start": float(w.start), "end": float(w.end), "line": n})
    if not words:
        raise UserError("No sung words found in this recording.")
    data = {"request": request, "language": info.language, "words": words}
    saved.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return words, info.language


def read_lyrics(path):
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", "replace")
    words, line_break = [], ""
    for line in text.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"\[.*\]", line):  # blank line or [Chorus]: new screen
            line_break = "\\"
            continue
        for i, w in enumerate(line.split()):
            if not plain(w) and words:  # loose punctuation stays with the previous word
                words[-1]["text"] += " " + w
                continue
            words.append({"text": w, "break": (line_break or "/") if i == 0 else ""})
        line_break = ""
    if not words:
        raise UserError("The lyrics file is empty.")
    words[0]["break"] = "\\"
    return words


def spread(words, start, end):
    """Shares a stretch of time among words, by their length."""
    weights = np.array([2 + len(plain(w["text"])) for w in words], float)
    cuts = start + (end - start) * np.concatenate([[0], np.cumsum(weights) / weights.sum()])
    for w, a, b in zip(words, cuts[:-1], cuts[1:]):
        w["start"], w["end"] = float(a), float(b)


def fit(lyrics, heard):
    """Gives the lyrics the times of the words heard; whatever did not match is shared among its neighbours."""
    a, b = [plain(w["text"]) for w in lyrics], [plain(w["text"]) for w in heard]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            for i, j in zip(range(i1, i2), range(j1, j2)):
                lyrics[i]["start"], lyrics[i]["end"] = heard[j]["start"], heard[j]["end"]
        elif op == "replace":
            spread(lyrics[i1:i2], heard[j1]["start"], heard[j2 - 1]["end"])
    matched = sum("start" in w for w in lyrics)
    i = 0
    while i < len(lyrics):
        if "start" in lyrics[i]:
            i += 1
            continue
        j = i
        while j < len(lyrics) and "start" not in lyrics[j]:
            j += 1
        length = sum(0.12 + 0.05 * len(w["text"]) for w in lyrics[i:j])
        before = lyrics[i - 1]["end"] if i else None
        after = lyrics[j]["start"] if j < len(lyrics) else None
        if before is None and after is None:
            raise UserError("The lyrics do not match what is sung. Is it the right song?")
        if before is None:
            start, end = max(0.0, after - length), after
        elif after is None:
            start, end = before, before + length
        else:
            start, end = before, max(after, before + 0.05 * (j - i))
            if end - start > 2 * length:  # there is a pause in between: stay close to the next word
                start = end - length
        spread(lyrics[i:j], start, end)
        i = j
    return matched / len(lyrics)


def align(words, audio, folder):
    """Replaces Whisper's approximate times with the aligner's. If that fails, Whisper's times stay."""
    request = [[plain(w["text"]), bool(w["break"]) or i == 0] for i, w in enumerate(words)]
    latin = sum(any("a" <= c <= "z" for c in text) for text, _ in request)
    if latin < 0.8 * len(request):
        log("    The lyrics have many numbers or another alphabet: using Whisper's times.")
        return False
    saved = folder / "aligned.json"

    def read():
        try:
            d = json.loads(saved.read_text(encoding="utf-8"))
            return d["times"] if d["lyrics"] == request else None
        except (OSError, ValueError, KeyError):
            return None

    times = read()
    if times is None:
        log("    Looking for each word of the lyrics in the voice...")
        (folder / "lyrics.json").write_text(json.dumps(request), encoding="utf-8")
        times = read() if run_step("align", audio, folder) else None
    if times is None:
        log("    Could not align the lyrics: using Whisper's times.")
        return False
    if np.median([t[0] for t in times if t]) < 0.1:
        log("    These do not look like the lyrics of this recording: using Whisper's times.")
        return False
    for w, t in zip(words, times):
        w.pop("start", None)
        if t:
            w["start"], w["letters"] = t[1][0], t[1]
    i = 0
    while i < len(words):  # numbers and signs, which the aligner cannot read, go between their neighbours
        j = i
        while j < len(words) and "start" not in words[j]:
            j += 1
        if j > i:
            end = words[j]["start"] if j < len(words) else words[i - 1]["start"] + 0.4 * (j - i + 1)
            start = words[i - 1]["start"] if i else max(0.0, end - 0.4 * (j - i))
            skip = 1 if i else 0
            for k in range(i, j):
                words[k]["start"] = start + (end - start) * (k - i + skip) / (j - i + skip)
        i = j + 1
    for w, following in zip(words, words[1:]):
        w["end"] = following["start"]
    words[-1]["end"] = words[-1]["start"] + 1.0
    warn_doubtful_lines(words, times)
    return True


def warn_doubtful_lines(words, times):
    lines = []
    for w, t in zip(words, times):
        if w["break"] or not lines:
            lines.append((w["start"], [], []))
        lines[-1][1].append(w["text"])
        lines[-1][2].append(t[0] if t else np.nan)
    doubtful = [(start, " ".join(texts)) for start, texts, n in lines if np.isfinite(n).any() and np.nanmean(n) < 0.15]
    if doubtful:
        log("    Check these lines: they may not be what is sung there.")
        for start, text in doubtful[:15]:
            log(f"      {clock(start)}  {text}")


def lyrics_from_heard(heard):
    """Lyrics by ear, split into lines and screens."""
    words, line = [], None
    for k, w in enumerate(heard):
        line_break = ""
        if w["line"] != line:
            pause = w["start"] - heard[k - 1]["end"] if k else 99
            line_break = "\\" if pause > 3 else "/"
            line = w["line"]
        words.append({"text": w["text"], "break": line_break, "start": w["start"], "end": w["end"]})
    first = 0
    for k in range(1, len(words) + 1):
        if k == len(words) or words[k]["break"]:
            split_line(words[first:k])
            first = k
    return words


def split_line(line):
    """Whisper sometimes joins two lines: splits what does not fit at a capital letter, a comma or a pause."""

    def length(words):
        return len(" ".join(w["text"] for w in words))

    if length(line) <= LONGEST_LINE:
        return
    best, cut = None, None
    for k in range(1, len(line)):
        a, b, before = length(line[:k]), length(line[k:]), line[k - 1]
        if min(a, b) < 10:
            continue
        points = 2 * (line[k]["text"][0].isupper() and not re.match(r"I\b", line[k]["text"]))
        points += 1.5 * (before["text"][-1] in ",.;:!?") + 2 * min(1, max(0, line[k]["start"] - before["end"]))
        points -= 2 * abs(a - b) / (a + b)
        if best is None or points > best:
            best, cut = points, k
    if cut:
        line[cut]["break"] = "/"
        split_line(line[:cut])
        split_line(line[cut:])


def save_draft(words, path):
    text = ""
    for w in words:
        text += {"\\": "\n\n", "/": "\n", "": " "}[w["break"]] + w["text"]
    path.write_text(text.strip() + "\n", encoding="utf-8")


def tidy_times(words):
    for i, w in enumerate(words):
        if i:
            w["start"] = max(w["start"], words[i - 1]["start"] + 0.06)
        w["end"] = max(w["end"], w["start"] + 0.06)
    for w, following in zip(words, words[1:]):
        w["end"] = min(w["end"], following["start"])

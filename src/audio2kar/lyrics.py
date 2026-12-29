"""What is sung and when: hears the words, reads the lyrics file and matches one to the other."""

import difflib
import json
import re
from pathlib import Path

import numpy as np

from audio2kar.common import HOP, SR, UserError, clock, frame, log, plain
from audio2kar.devices import run_step

LONGEST_LINE = 42  # letters per line on the karaoke screen
ALIKE = 0.6  # how similar two words must be for Whisper's time to be trusted
RUSHED = 1.8  # a line sung this many times faster than usual in the song was probably squeezed
CONFIDENT = 0.4  # aligner's confidence above which a disagreement with Whisper is not its fault
FAR = 1.0  # seconds between the aligner and Whisper that make a line suspicious
BETTER = 0.1  # how much surer the aligner must be of a new place to leave one that was possible
CLOSE = 0.6  # seconds between them that confirm the line
UNSUNG = 2.5  # seconds of voice without any words that make the lines around it suspicious

# A word is a dict: text, start, end (seconds) and break: "\\" starts a new screen, "/" a new line, "" neither.
# It may also have: letters (start of each letter), confidence (of the aligner, 0 to 1) and heard (when Whisper heard
# that same word; missing if it heard something else).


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


def alike(a, b):
    return a == b or difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= ALIKE


def match_in_order(a, b):
    """[(index in a, index in b)] of the words that go together, for the whole song at once.

    difflib takes the longest equal stretch first. In a song with repeated verses that can be another repetition, and
    everything between them is lost. Here the total counts, with a bonus for words in a row.
    """
    known = {}

    def similar(x, y):
        if (x, y) not in known:
            known[x, y] = 1.0 if x == y else 0.6 if alike(x, y) else None
        return known[x, y]

    best = [[0.0] * (len(b) + 1) for _ in range(len(a) + 1)]
    run = [[False] * (len(b) + 1) for _ in range(len(a) + 1)]  # the best way ends in a pair
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            best[i][j] = max(best[i - 1][j], best[i][j - 1])
            like = similar(x, y)
            if like:
                total = best[i - 1][j - 1] + like + (0.3 if run[i - 1][j - 1] else 0.0)
                if total >= best[i][j]:
                    best[i][j], run[i][j] = total, True
    pairs, i, j = [], len(a), len(b)
    while i and j:
        if run[i][j]:
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif best[i][j] == best[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def fit(lyrics, heard):
    """Gives the lyrics the times of the words heard; whatever did not match is shared among its neighbours.

    Returns the share of words that were really heard. Only those keep "heard", the time that can be trusted: where
    Whisper heard other words, even if as many, the times are just a guess.
    """
    pairs = match_in_order([plain(w["text"]) for w in lyrics], [plain(w["text"]) for w in heard])
    i1 = j1 = 0
    for i2, j2 in [*pairs, (len(lyrics), len(heard))]:
        if i2 - i1 == j2 - j1:  # as many other words
            for w, h in zip(lyrics[i1:i2], heard[j1:j2]):
                w["start"], w["end"] = h["start"], h["end"]
        elif i2 > i1 and j2 > j1:
            spread(lyrics[i1:i2], heard[j1]["start"], heard[j2 - 1]["end"])
        if i2 < len(lyrics):
            lyrics[i2]["start"], lyrics[i2]["end"] = heard[j2]["start"], heard[j2]["end"]
            lyrics[i2]["heard"] = heard[j2]["start"]
        i1, j1 = i2 + 1, j2 + 1
    matched = sum("heard" in w for w in lyrics)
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
            w["start"], w["letters"], w["confidence"] = t[1][0], t[1], t[0]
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
    return True


# ---------------------------------------------------------------- lines the aligner got wrong
def lines_of_words(words):
    """[[word, ...], ...]: the same word dicts, grouped by line."""
    lines = []
    for w in words:
        if w["break"] or not lines:
            lines.append([])
        lines[-1].append(w)
    return lines


def sung_length(line):
    """Seconds from the first to the last letter, and the number of letters."""
    last = line[-1]["letters"][-1] if line[-1].get("letters") else line[-1]["start"]
    return last - line[0]["start"], sum(len(plain(w["text"])) for w in line)


def how_sure(line):
    """Confidence of the aligner in a line, from 0 to 1, or None if it was not used."""
    known = [w["confidence"] for w in line if "confidence" in w]
    return float(np.mean(known)) if known else None


def usual_pace(lines):
    """Letters per second in the typical line of the song."""
    paces = [n / s for s, n in map(sung_length, lines) if n >= 8 and s > 0.3]
    return float(np.median(paces)) if paces else 10.0


def judge_lines(lines, singing):
    """What is suspicious about the times of each line: a set of reasons per line.

    singing says, frame by frame, whether there is voice. Each line is compared with the rest of its own song, because
    the aligner is less sure of everything in some songs.
    """
    if not lines:
        return []
    sure = [np.mean([w["confidence"] for w in line if "confidence" in w] or [np.nan]) for line in lines]
    known = [c for c in sure if np.isfinite(c)] or [1.0]
    middle = np.median(known)
    unsure = float(np.clip(middle - 4.5 * np.median(np.abs(np.array(known) - middle)), 0.2, 0.35))
    pace = usual_pace([line for line, c in zip(lines, sure) if c >= CONFIDENT] or lines)
    reasons = []
    for line, c in zip(lines, sure):
        r = set()
        heard = [abs(w["start"] - w["heard"]) for w in line if "heard" in w]
        enough = len(heard) >= max(2, len(line) / 2)  # one or two words may belong to another repetition
        if enough and np.median(heard) < CLOSE:  # two models agree: no doubt left
            reasons.append(r)
            continue
        seconds, letters = sung_length(line)
        if c < unsure:
            r.add("unsure")
        if letters >= 8 and letters > RUSHED * pace * max(seconds, 0.05):
            r.add("rushed")
        if c < CONFIDENT and enough and np.median(heard) > FAR:
            r.add("far from what was heard")
        silent = [not singing[frame(w["start"]) : frame(w["start"] + 0.2) + 1].any() for w in line]
        if len(line) >= 3 and np.mean(silent) >= 0.4:
            r.add("in silence")
        reasons.append(r)
    for k in range(len(lines) - 1):  # voice left without words: something around it was squeezed
        a, b = frame(sung_length(lines[k])[0] + lines[k][0]["start"] + 0.8), frame(lines[k + 1][0]["start"])
        if singing[a:b].sum() * HOP / SR > UNSUNG:
            for near in (k, k + 1):
                if reasons[near] and sure[near] < CONFIDENT:
                    reasons[near].add("voice without words next to it")
    for before, r, after in zip(reasons, reasons[1:], reasons[2:]):
        if r and rejected(before) and rejected(after):
            r.add("between wrong lines")
    return reasons


def rejected(reasons):
    """The times of this line should not guide anything else. They may still be right."""
    return "unsure" in reasons or len(reasons) >= 2


def misplaced(reasons):
    """There are signs that the line is in the wrong place, and not only that the aligner was unsure of the words."""
    signs = {"rushed", "in silence", "voice without words next to it"}
    return rejected(reasons) and bool(signs & set(reasons))


def place_in_voice(run, start, end, pace, singing):
    """A guess for lines nobody could find: shares them along the voice in the window, at the usual pace of the song."""
    a = frame(start)
    voiced = np.flatnonzero(singing[a : frame(end)])
    letters = np.array([max(1, sung_length(line)[1]) for line in run], float)
    if len(voiced) < 5:
        return False
    if len(voiced) * HOP / SR < letters.sum() / pace / RUSHED:  # too little voice for these words: use all the window
        voiced = np.arange(frame(end) - a)
    first = np.concatenate([[0], np.cumsum(letters)])[:-1] / letters.sum()
    begins = [(a + voiced[min(len(voiced) - 1, int(f * len(voiced)))]) * HOP / SR for f in first]
    for line, n, begin, limit in zip(run, letters, begins, [*begins[1:], end]):
        spread(line, begin, max(begin + 0.06 * len(line), min(limit, begin + n / pace)))
        for w in line:
            w.pop("letters", None)
            w["confidence"] = 0.0
    return True


def repair(words, reasons, singing, audio, folder):
    """Gives new times only to the misplaced lines, looking for each one in a window of its own.

    The lines around them stay as they are, and limit the window. What the aligner still cannot find is spread along
    the voice, so a wrong line never drags the others. But when none of the lines in a row was squeezed, their old
    times are possible, and only clearly better ones replace them. Returns the lines that stayed as a guess.
    """
    lines = lines_of_words(words)
    pace = usual_pace([line for line, r in zip(lines, reasons) if not rejected(r)] or lines)
    runs, k = [], 0
    while k < len(lines):
        j = k
        while j < len(lines) and misplaced(reasons[j]):
            j += 1
        if j > k:
            length, _ = sung_length(lines[k - 1]) if k else (0, 0)
            start = lines[k - 1][0]["start"] + length + 0.1 if k else 0.0
            end = lines[j][0]["start"] if j < len(lines) else len(singing) * HOP / SR
            squeezed = any("rushed" in r for r in reasons[k:j])
            runs.append((lines[k:j], start, max(end, start + 0.5), squeezed))
        k = j + 1
    if not runs:
        return []
    windows, owners, old = [], [], {}
    for n, (run, start, end, _) in enumerate(runs):
        old[n] = [dict(w) for line in run for w in line]
        if not place_in_voice(run, start, end, pace, singing):
            continue
        for line in run:
            seconds, slack = sung_length(line)[1] / pace, 3.0
            a, b = max(start, line[0]["start"] - slack), min(end, line[0]["start"] + seconds + slack)
            if b - a > 0.5:
                request = [[plain(w["text"]), i == 0] for i, w in enumerate(line)]
                windows.append([round(a, 2), round(b, 2), request])
                owners.append(line)
    saved = folder / "realigned.json"

    def read():
        try:
            d = json.loads(saved.read_text(encoding="utf-8"))
            return d["times"] if d["windows"] == windows else None
        except (OSError, ValueError, KeyError):
            return None

    times = read()
    if times is None and windows:
        log(f"    Looking again for {len(windows)} lines that were in the wrong place...")
        (folder / "windows.json").write_text(json.dumps(windows), encoding="utf-8")
        times = read() if run_step("realign", audio, folder) else None
    guesses, reached = [], 0.0
    for line, found in zip(owners, times or [None] * len(owners)):
        good = [t for t in found or [] if t]
        if len(good) == len(line) and np.mean([t[0] for t in good]) >= 0.35 and good[0][1][0] >= reached:
            length, letters = good[-1][1][-1] - good[0][1][0], sung_length(line)[1]
            if letters <= RUSHED * pace * max(length, 0.05):
                for w, t in zip(line, good):
                    w["start"], w["letters"], w["confidence"] = t[1][0], t[1], t[0]
                reached = good[-1][1][-1]
                continue
        guesses.append(line)
    for line, following in zip(lines, lines[1:]):  # a guess gives way to what comes after it
        limit = following[0]["start"]
        if any(line is g for g in guesses) and line[-1]["end"] > limit:
            spread(line, min(line[0]["start"], limit - 0.06 * len(line)), limit)
    for n, (run, _, _, squeezed) in enumerate(runs):
        ours = [w for line in run for w in line]
        gain = np.mean([w["confidence"] for w in ours]) - np.mean([w.get("confidence", 0.0) for w in old[n]])
        if not squeezed and (gain < BETTER or any(line is g for line in run for g in guesses)):
            for w, before in zip(ours, old[n]):
                w.clear()
                w.update(before)
            guesses = [g for g in guesses if not any(line is g for line in run)]
    for w, following in zip(words, words[1:]):
        w["end"] = following["start"]
    return guesses


def warn_doubtful_lines(lines, heard=()):
    if not lines:
        return
    log("    Check these lines: they may not be what is sung there.")
    for line in lines[:15]:
        log(f"      {clock(line[0]['start'])}  {' '.join(w['text'] for w in line)}")
        a, b = line[0]["start"] - 0.5, line[-1]["start"] + 0.5
        there = " ".join(w["text"] for w in heard if a <= w["start"] <= b)
        if there:
            log(f"            heard there: {there}")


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

"""Uses the melody of a ready-made .kar of the same song as the guide.

Both songs are counted in beats, and each line of the lyrics gets one shift between them. The shifts are chosen
together, for the whole song: each line prefers the shift where the voice sings its notes, and also the shift of its
neighbours. So a line whose words were timed wrong follows the others instead of dragging the melody with it.
The same shift then times both the notes and the words. Pitches and their order are never changed, only transposed.
"""

import difflib
import re
from dataclasses import dataclass

import numpy as np

from audio2kar.common import HOP, SR, UserError, frame, log, plain
from audio2kar.karfile import read_beats, read_kar

STEP = 0.25  # beats between two shifts to try
AROUND = 1.0  # beats to try on each side of every estimate
NEAR = 4  # lines on each side whose estimate is also tried
# weights of the cost of a shift
PITCH, SILENCE, ATTACK, WORDS = 1.0, 0.6, 0.3, 0.5
ANCHOR = 1.0  # extra cost of leaving a place that two lines in a row confirm
JUMP, STAY, MOST = 0.25, 0.25, 0.9  # cost of changing the shift: fixed, plus the square of the change, up to a limit
ENOUGH = 0.5  # share of the notes the voice must sing for the ready-made line to be used
# a line taken more than FAR seconds away from where the aligner put it needs better proof: more notes sung, and a clear
# difference to the second best place
FAR, PROOF, SURE = 1.0, 0.6, 0.12
BREATH = 0.06  # silence between two equal notes in a row, so the syllables do not blur


# ---------------------------------------------------------------- time in beats
class Beats:
    """Converts between seconds and beats, going on at the same pace before the first beat and after the last."""

    def __init__(self, times):
        self.times = np.asarray(times, float)
        if len(self.times) < 4:
            raise UserError("Could not find the beat of the song.")
        self.length = float(np.median(np.diff(self.times)))

    def at(self, seconds):
        t, n = self.times, len(self.times)
        if seconds < t[0]:
            return (seconds - t[0]) / self.length
        if seconds > t[-1]:
            return n - 1 + (seconds - t[-1]) / self.length
        return float(np.interp(seconds, t, np.arange(n)))

    def seconds(self, beat):
        t, n = self.times, len(self.times)
        if beat < 0:
            return t[0] + beat * self.length
        if beat > n - 1:
            return t[-1] + (beat - n + 1) * self.length
        return float(np.interp(beat, np.arange(n), t))


# ---------------------------------------------------------------- the ready-made file
def read_words(syllables):
    """[(time, text)] -> [{text, start, letters}], with the start of each letter estimated inside its syllable."""
    words, space = [], True
    ends = [t for t, _ in syllables[1:]] + [t + 0.5 for t, _ in syllables[-1:]]
    for (t, s), end in zip(syllables, ends):
        space = space or s[:1] in ("\\", "/")
        letters, done = max(1, len(plain(s))), 0
        for part in re.findall(r"\s+|\S+", s.lstrip("\\/")):
            if part.isspace():
                space = True
                continue
            if space or not words:
                words.append({"text": "", "start": t, "letters": []})
            words[-1]["text"] += part
            for _ in plain(part):
                words[-1]["letters"].append(t + min(end - t, 0.6) * done / letters)
                done += 1
            space = False
    return [w for w in words if plain(w["text"])]


def find_melody(tracks, syllables):
    """The track whose notes start together with the syllables, one note at a time."""
    times = np.array([t for t, _ in syllables])
    best, chosen = 0.5, []
    for t in tracks:
        if t["drums"] or not t["notes"]:
            continue
        starts = np.array([n[0] for n in t["notes"]])
        together = np.mean([np.abs(starts - x).min() < 0.06 for x in times])
        if together > best:
            best, chosen = together, t["notes"]
    melody = []
    for start, end, pitch, _ in sorted(chosen, key=lambda n: (n[0], -n[2])):
        if melody and start - melody[-1][0] < 0.03:
            continue
        if melody:
            melody[-1][1] = min(melody[-1][1], start)
        melody.append([start, end, pitch])
    return melody


def match_words(ours, theirs):
    """{index in ours: index in theirs}. What is left over is looked for in other repetitions of the same words."""
    a, b = [plain(w["text"]) for w in theirs], [plain(w["text"]) for w in ours]
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    pairs = {j + k: i + k for i, j, n in matcher.get_matching_blocks() for k in range(n)}
    j = 0
    while j < len(b):
        if j in pairs:
            j += 1
            continue
        end = j
        while end < len(b) and end not in pairs:
            end += 1
        while j < end:
            x = matcher.find_longest_match(0, len(a), j, end)
            if x.size < 3:
                break
            pairs.update({x.b + k: x.a + k for k in range(x.size)})
            j = x.b + x.size
        j = end
    return pairs


# ---------------------------------------------------------------- the voice
class Voice:
    def __init__(self, midi, loudness):
        self.midi, self.n = midi, len(midi)
        self.singing = np.isfinite(midi) & (loudness > 0.2 * np.percentile(loudness, 90))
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
            self.to_attack = gap * HOP / SR

    def pitch(self, start, end):
        """(pitch, how sure) in a stretch, without its beginning, which usually slides up to the note."""
        a = max(0, frame(start + 0.15 * (end - start)))
        x = self.midi[a : max(frame(end), a + 3)]
        good = x[np.isfinite(x)]
        if len(good) < 3:
            return None, 0.0
        middle = float(np.median(good))
        return middle, len(good) / len(x) * float(np.mean(np.abs(good - middle) < 0.7))

    def sings(self, start, end):
        a = max(0, frame(start))
        x = self.singing[a : max(frame(end), a + 1)]
        return float(x.mean()) if len(x) else 0.0


def off_key(a, b):
    """Semitones between two pitches, in any octave."""
    return abs((a - b + 6) % 12 - 6)


def best_key(notes, voice):
    """Semitones from the ready-made file to the recording, octave included. Notes: [start, end, pitch]."""
    d = [v - p for a, b, p in notes for v, sure in [voice.pitch(a, b)] if v is not None and sure > 0.5]
    if not d:
        return 0
    return max(range(-26, 27), key=lambda k: (np.mean(np.abs(np.array(d) - k) <= 0.6), -abs(k)))


# ---------------------------------------------------------------- one shift per line
@dataclass
class Line:
    """A line of our lyrics and what the ready-made file has for it. Times in beats of the recording, unshifted."""

    notes: list  # [start, end, pitch]
    words: list  # [(start in the ready-made file, start measured by the aligner)]
    trusted: bool = True  # whether the measured starts can be believed
    estimate: float | None = None
    solid: bool = False  # trusted, and the line before or after asks for the same shift
    shift: float = 0.0
    margin: float = 0.0
    sung: float = 0.0


def candidates(lines, grid):
    """Shifts to try for each line: around its own estimate and those of the lines near it.

    An estimate that is not trusted is still worth trying, but it earns nothing by itself: the voice decides.
    """
    known = [x.estimate for x in lines if x.estimate is not None and x.trusted]
    typical = float(np.median(known))
    out = []
    for i in range(len(lines)):
        around = [x.estimate for x in lines[max(0, i - NEAR) : i + NEAR + 1] if x.estimate is not None] + [typical]
        reach = int(AROUND / STEP)
        steps = {round((e - grid) / STEP) + d for e in around for d in range(-reach, reach + 1)}
        out.append([grid + s * STEP for s in sorted(steps)])
    return out


def cost(line, shift, beats, voice, key):
    """How badly the voice fits this line at this shift, from 0 (perfect) to about 2.4."""
    total = weight = silent = length = away = 0.0
    for start, end, pitch in line.notes:
        a, b = beats.seconds(start + shift), beats.seconds(end + shift)
        d = max(b - a, 0.05)
        length += d
        silent += d * (1 - voice.sings(a, b))
        t = frame(a)
        away += min(voice.to_attack[t] if 0 <= t < voice.n else 1.0, 0.16) / 0.16
        sung, sure = voice.pitch(a, b)
        if sung is not None:
            w = sure * min(d, 1.0)
            total += w * min(off_key(sung, pitch + key), 2.0) / 2  # beyond 2 semitones, wrong is just wrong
            weight += w
    if not line.notes:
        return 0.0
    voiced = total / weight if weight > 0.1 else 1.0
    measured = [abs(t - w - shift) * beats.length for w, t in line.words] if line.trusted else []
    words = 0.0
    if measured:
        far = float(np.median(measured))
        words = WORDS * min(far, 0.5) / 0.5 + (ANCHOR * min(max(far - 0.5, 0.0), 1.0) if line.solid else 0.0)
    return PITCH * voiced + SILENCE * silent / length + ATTACK * away / len(line.notes) + words


def change(a, b):
    """Cost of going from one shift to another. It has a limit, so clear evidence can still move the song."""
    a, b = np.asarray(a), np.asarray(b)
    return np.minimum(STAY * (a - b) ** 2 + JUMP * (a != b), MOST)


def choose_shifts(options, costs, spans=None):
    """The cheapest sequence of shifts for the whole song (Viterbi) and, for each line, how much the second best
    place, at least half a beat away, would cost more.

    spans: first and last word of each line, in beats before the shift. With them, no line starts before the last word
    of the line above it.
    """
    n = len(options)

    def move(i, before, after):
        """Cost of each shift of line i given each shift of the line above."""
        before, after = np.asarray(before)[:, None], np.asarray(after)[None]
        total = change(before, after)
        if spans:
            total = total + 50.0 * (spans[i][0] + after < spans[i - 1][1] + before - 0.1)
        return total

    forward, backward = [np.asarray(costs[0], float)], [np.zeros(len(options[-1]))]
    for i in range(1, n):
        forward.append((forward[-1][:, None] + move(i, options[i - 1], options[i])).min(0) + costs[i])
    for i in range(n - 2, -1, -1):
        after = np.asarray(costs[i + 1]) + backward[0]
        backward.insert(0, (move(i + 1, options[i], options[i + 1]) + after).min(1))
    path = [int(np.argmin(forward[-1]))]
    for i in range(n - 1, 0, -1):
        path.insert(0, int(np.argmin(forward[i - 1] + move(i, options[i - 1], [options[i][path[0]]])[:, 0])))
    shifts, margins = [], []
    for i, j in enumerate(path):
        total = forward[i] + backward[i]
        other = [t for o, t in zip(options[i], total) if abs(o - options[i][j]) >= 0.5]
        shifts.append(options[i][j])
        margins.append(float(min(other) - total[j]) if other else 9.0)
    return shifts, margins


def fit_lines(lines, beats, voice):
    """Finds the shift of every line, how sure it is, and the key. Lines without notes are left alone."""
    for line in lines:
        measured = [t - w for w, t in line.words]
        line.estimate = float(np.median(measured)) if len(measured) >= 2 and line.notes else None
    active = [x for x in lines if x.notes]
    known = [x.estimate for x in active if x.estimate is not None and x.trusted]
    if not known:
        raise UserError("The words of the ready-made file do not match this recording.")
    for x, y in zip(active, active[1:]):
        if x.trusted and y.trusted and None not in (x.estimate, y.estimate) and abs(x.estimate - y.estimate) <= 0.5:
            x.solid = y.solid = True
    # where in the beat the shifts usually fall
    grid = float(np.angle(np.exp(2j * np.pi * np.array(known)).mean()) / (2 * np.pi))
    grid += float(np.median([(e - grid + 0.5) % 1 - 0.5 for e in known]))
    placed = [
        [beats.seconds(a + x.estimate), beats.seconds(b + x.estimate), p]
        for x in active
        if x.estimate is not None and x.trusted
        for a, b, p in x.notes
    ]
    key = best_key(placed, voice)
    options = candidates(active, grid)
    costs = [np.array([cost(x, s, beats, voice, key) for s in o]) for x, o in zip(active, options)]
    spans = [(min(w for w, _ in x.words), max(w for w, _ in x.words)) for x in active]
    for x, shift, margin in zip(active, *choose_shifts(options, costs, spans)):
        x.shift, x.margin = shift, margin
        x.sung = share_sung(x, shift, beats, voice, key)
    return key


def believable(line, beats):
    if not line.notes or line.sung < ENOUGH:
        return False
    moved = line.estimate is not None and abs(line.shift - line.estimate) * beats.length > FAR
    return not moved or (line.sung >= PROOF and line.margin >= SURE)


def share_sung(line, shift, beats, voice, key):
    """Share of the notes that the voice sings, forgiving a singer who is up to 0.2 s early or late."""
    best = 0.0
    for late in np.arange(-0.2, 0.21, 0.05):
        hits = heard = 0
        for start, end, pitch in line.notes:
            sung, _ = voice.pitch(beats.seconds(start + shift) + late, beats.seconds(end + shift) + late)
            if sung is not None:
                heard += 1
                hits += off_key(sung, pitch + key) <= 0.6
        if heard >= 0.5 * len(line.notes):
            best = max(best, hits / heard)
    return best


# ---------------------------------------------------------------- the guide
def hold(notes, singing):
    """Keeps each note sounding while the voice sings, up to the next one. Adds no note and moves none."""
    for x, following in zip(notes, [*notes[1:], None]):
        limit = following["start"] if following else x["end"] + 3
        i = last = frame(x["end"])
        silence = 0.0
        while i < min(len(singing), frame(limit)) and silence <= 0.08:
            silence = 0.0 if singing[i] else silence + HOP / SR
            i += 1
            if not silence:
                last = i
        x["end"] = max(x["end"], last * HOP / SR)
        if following:
            gap = BREATH if following["pitch"] == x["pitch"] else BREATH / 3
            space = limit - x["start"]
            x["end"] = max(min(x["end"], limit - gap), min(x["end"], x["start"] + 0.75 * space))
    return notes


def find_beats(backing, tracks):
    """The beat of the recording, corrected by when its instruments really play."""
    import librosa

    from audio2kar.common import load_audio

    y = load_audio(backing, SR, mono=True)
    _, times = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP, units="time")
    if len(times) < 8:
        raise UserError("Could not find the beat of this recording.")
    beats = Beats(times)
    played = [n[0] for t in tracks or [] for n in t["notes"] if times[0] < n[0] < times[-1]]
    if len(played) >= 50:
        turn = np.exp(2j * np.pi * 4 * np.array([beats.at(t) for t in played])).mean()
        beats = Beats(times + np.angle(turn) / (2 * np.pi) * beats.length / 4)
    return beats


def beats_ratio(pairs):
    """Beats of the recording per beat of the file: 1, or 2 or 1/2 when one of them counts twice as fast."""
    slopes = [(b1 - a1) / (b0 - a0) for (a0, a1), (b0, b1) in zip(pairs, pairs[3:]) if 0.7 < b0 - a0 < 12 and b1 > a1]
    if not slopes:
        return 1.0
    middle = float(np.median(slopes))
    return min((0.5, 1.0, 2.0), key=lambda r: abs(np.log(middle / r)))


class Reference:
    """The ready-made melody, already fitted to the recording."""

    def __init__(self, path, words, trusted, midi, loudness, backing, tracks):
        """words: ours, already timed. trusted: one bool per line, whether those times can be believed."""
        from audio2kar.lyrics import lines_of_words

        try:
            theirs, syllables = read_kar(path)
            their_beats = Beats(read_beats(path))
        except UserError:
            raise
        except Exception as e:  # mido fails in many ways with a damaged file
            raise UserError(f"Could not read {path.name}. Is it a damaged file?") from e
        self.words = read_words(syllables)
        self.melody = find_melody(theirs, syllables) if syllables else []
        if not self.words or not self.melody:
            raise UserError(f"{path.name} does not have lyrics and a melody that go together.")
        self.lines = lines_of_words(words)
        pairs = match_words(words, self.words)
        if len(pairs) < 0.3 * len(words):
            raise UserError(f"The lyrics of {path.name} are too different from this recording.")
        self.voice = Voice(midi, loudness)
        self.beats = find_beats(backing, tracks)

        believed = [t for line, t in zip(self.lines, trusted) for _ in line]
        clean = [
            (their_beats.at(self.words[i]["start"]), self.beats.at(words[j]["start"]))
            for j, i in sorted(pairs.items())
            if believed[j]
        ]
        self.ratio = beats_ratio(clean)
        self.at = lambda t: self.ratio * their_beats.at(t)  # their seconds -> beats of the recording, unshifted
        starts = [w["start"] for w in self.words] + [self.words[-1]["start"] + 3]
        self.owned, self.fits, j = [], [], 0
        for line, trust in zip(self.lines, trusted):
            mine = {k: pairs[j + k] for k in range(len(line)) if j + k in pairs}
            j += len(line)
            wanted = sorted(set(mine.values()))
            if wanted and wanted[-1] - wanted[0] < 1.5 * len(wanted):  # words they have and we do not still sound
                wanted = range(wanted[0], wanted[-1] + 1)
            notes = [n for i in wanted for n in self.melody if starts[i] - 0.08 <= n[0] < starts[i + 1] - 0.08]
            self.owned.append(mine)
            enough = len(mine) >= 0.6 * len(line)
            self.fits.append(
                Line(
                    [[self.at(a), self.at(b), p] for a, b, p in notes] if enough else [],
                    [(self.at(self.words[i]["start"]), self.beats.at(line[k]["start"])) for k, i in mine.items()],
                    trust,
                )
            )
        self.key = fit_lines(self.fits, self.beats, self.voice)
        self.used = [believable(x, self.beats) for x in self.fits]

    def time_words(self):
        """Gives the words the same times as the notes, in the lines that use the ready-made melody."""
        for line, mine, fit, used in zip(self.lines, self.owned, self.fits, self.used):
            if not used:
                continue
            place = {k: self.beats.seconds(self.at(self.words[i]["start"]) + fit.shift) for k, i in mine.items()}
            known = sorted(place)
            for k, w in enumerate(line):
                w.pop("letters", None)
                if k in place:
                    w["start"] = place[k]
                    letters = self.words[mine[k]]["letters"]
                    w["letters"] = [self.beats.seconds(self.at(t) + fit.shift) for t in letters]
                else:  # a word they do not have goes between its neighbours
                    before, after = [x for x in known if x < k], [x for x in known if x > k]
                    if before and after:
                        a, b = before[-1], after[0]
                        w["start"] = place[a] + (place[b] - place[a]) * (k - a) / (b - a)
                    else:
                        near = before[-1] if before else after[0]
                        w["start"] = place[near] + 0.25 * (k - near)
        words = [w for line in self.lines for w in line]
        for w, following in zip(words, words[1:]):
            w["end"] = max(following["start"], w["start"] + 0.06)
        words[-1]["end"] = max(words[-1]["end"], words[-1]["start"] + 0.5)

    def guide(self, automatic):
        """The notes of the ready-made melody and, in the lines where it does not fit, the automatic ones."""
        begins = np.array([line[0]["start"] for line in self.lines])
        notes = []
        for n in automatic:
            k = int(np.searchsorted(begins, n["start"] + 0.02)) - 1
            if k < 0 or not self.used[k]:
                notes.append(dict(n))
        for fit, used in zip(self.fits, self.used):
            for a, b, p in fit.notes if used else []:
                span = {"start": self.beats.seconds(a + fit.shift), "end": self.beats.seconds(b + fit.shift)}
                notes.append({**span, "pitch": int(p) + self.key})
        kept = []
        for n in sorted(notes, key=lambda n: n["start"]):
            if n["start"] < 0 or (kept and n["start"] - kept[-1]["start"] < 0.05):
                continue
            if kept:
                kept[-1]["end"] = max(kept[-1]["start"] + 0.04, min(kept[-1]["end"], n["start"]))
            kept.append(n)
        return hold(kept, self.voice.singing)

    def report(self):
        log(f"    {sum(self.used)} of {len(self.used)} lines use the ready-made melody; the others, the automatic one.")

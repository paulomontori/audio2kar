"""Tidies the automatic notes so that the guide is easy to follow.

It only uses the voice (pitch, loudness, attacks and silence), the times of the syllables, the notes nearby and how sure
the aligner was. It never sees a ready-made melody. Each rule changes a note only when the voice gives a reason to.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from audio2kar.common import frame
from audio2kar.voice import SECONDS

ATTACK = 0.05  # seconds from an attack that support a new note...
DIP = 2.0  # ...or how much the voice fades before it, in dB
SILENCE = 0.2  # seconds without voice that end a note: longer than any consonant
SHORTEST = 0.08  # seconds; no rule leaves a note shorter than this

# Inside a syllable, a small step is a second note only if the voice settles on both pitches. A bigger one is no wobble.
# Five songs with answers chose 0.2, but anything from 0.16 to 0.24 gives almost the same.
SMALL = 2  # semitones
SETTLED = 0.2  # seconds within half a semitone


@dataclass(frozen=True)
class Rules:
    """The only numbers chosen by comparing with ready-made melodies (audio2kar.evaluate tune)."""

    unsure: float = 0.2  # confidence of the aligner below which a line gets one note per syllable
    sustained: float = 0.3  # seconds that make a second note in a syllable believable by themselves
    border: float = 0.05  # seconds a border between two notes may move to where the pitch really changes
    breath: float = 0.1  # seconds of silence between two equal notes in a row


def clean(notes, voice, rules=Rules()):
    """Returns (new notes, how many times each rule was used). The notes given are not changed.

    Notes: start, end, pitch, syllable (index), place (inside the syllable, 0 is the first) and sure (confidence of the
    aligner in that line, or None).
    """
    changes = Counter()
    kept = drop_silent([dict(n) for n in notes], voice, changes)
    kept = join_unsupported(kept, voice, rules, changes)
    trust_steady_octaves(kept, voice, changes)
    place_borders(kept, voice, rules, changes)
    follow_the_voice(kept, voice, changes)
    separate_equal_notes(kept, rules, changes)
    return kept, changes


def octave_free(a, b):
    """Semitones from b to a, in the closest octave: between -6 and 6."""
    return (a - b + 6) % 12 - 6


def drop_silent(notes, voice, changes):
    """The note of a syllable without any voice was invented. Unless the whole song is like that, it goes."""
    kept = []
    for n in notes:
        a, b = max(0, frame(n["start"])), max(frame(n["end"]), frame(n["start"]) + 1)
        pitched, loud = np.isfinite(voice.midi[a:b]), voice.loudness[a:b] > 0.2 * voice.usual
        if len(loud) and pitched.mean() < 0.4 and loud.mean() < 0.3:
            changes["dropped, no voice"] += 1
        else:
            kept.append(n)
    return kept or notes


def join_unsupported(notes, voice, rules, changes):
    """One note per syllable, unless the voice clearly goes to another pitch and stays there, or attacks it.

    Notes of different syllables are never joined, not even when the voice ties them. It was tried: it erased more
    syllables that are sung than it removed doubled notes, and the guide sounded worse.
    """
    kept = []
    for n in notes:
        before = kept[-1] if kept else None
        if not n.get("place") or before is None or before["syllable"] != n["syllable"]:
            kept.append(n)
            continue
        sure = n.get("sure")
        t = min(max(frame(n["start"]), 0), voice.n - 1)
        length, attacked = n["end"] - n["start"], voice.to_attack[t] <= ATTACK or voice.dip(n["start"]) >= DIP
        sustained = length >= rules.sustained and n["pitch"] != before["pitch"]  # the same one just goes on
        trembling = abs(n["pitch"] - before["pitch"]) <= 1 and voice.vibrato(before["start"], n["end"]) > 0
        settled = min(voice.plateau(m["start"], m["end"]) for m in (before, n)) >= SETTLED
        passing = abs(n["pitch"] - before["pitch"]) <= SMALL and not settled
        if (sure is None or sure >= rules.unsure) and not trembling and not passing and (sustained or attacked):
            kept.append(n)
            continue
        if length > before["end"] - before["start"]:
            before["pitch"] = n["pitch"]
        before["end"] = n["end"]
        changes["joined, same syllable"] += 1
    return kept


def trust_steady_octaves(notes, voice, changes):
    """Goes back to the octave that was sung when the note had been moved to be near the others without need.

    pyin does miss octaves, but then the pitch is broken, or far from everything around it. So a note never ends up more
    than an octave away from both of its neighbours.
    """
    sung = [voice.steady(n["start"], n["end"]) for n in notes]
    moved = {}
    for i, n in enumerate(notes):
        pitch, firm = sung[i]
        if pitch is None or abs(pitch - n["pitch"]) <= 6 or firm < 0.75:
            continue
        near = [abs(pitch - p) for p, _ in sung[max(0, i - 1) : i] + sung[i + 1 : i + 2] if p is not None]
        length = n["end"] - n["start"]
        if near and (min(near) <= 9.5 and length >= 0.22 or min(near) <= 13 and length >= 0.4):
            moved[i] = n["pitch"]
            n["pitch"] += 12 * round((pitch - n["pitch"]) / 12)
    while alone := [i for i in moved if min(leaps(notes, i), default=0) > 12]:
        for i in alone:  # taking one back may leave the next one alone
            notes[i]["pitch"] = moved.pop(i)
    if moved:
        changes["octave as sung"] += len(moved)


def leaps(notes, i):
    """Semitones from a note to the one before and to the one after."""
    return [abs(notes[i]["pitch"] - m["pitch"]) for m in notes[max(0, i - 1) : i] + notes[i + 1 : i + 2]]


def place_borders(notes, voice, rules, changes):
    """Moves the border between two notes to where the voice goes from one pitch to the other, if it is close by."""
    for a, b in zip(notes, notes[1:]):
        if a["pitch"] % 12 == b["pitch"] % 12 or b["start"] - a["end"] > 0.05:
            continue
        now = frame(b["start"])
        first = max(frame(b["start"] - rules.border), frame(a["start"] + SHORTEST))
        last = min(frame(b["start"] + rules.border), frame(b["end"] - SHORTEST))
        if last - first < 3 or not first <= now <= last:
            continue
        x = voice.midi[first:last]
        wrong_a, wrong_b = (
            np.where(np.isfinite(x), np.minimum(np.abs(octave_free(x, n["pitch"])), 1.5), 0.75) for n in (a, b)
        )
        # for each place: how wrong a is before it, plus how wrong b is after it, plus a little for moving
        total = np.concatenate([[0], np.cumsum(wrong_a)]) + np.concatenate([np.cumsum(wrong_b[::-1])[::-1], [0]])
        total += 0.05 * np.abs(np.arange(len(total)) + first - now)
        best = int(np.argmin(total))
        if total[now - first] - total[best] > 0.5:
            b["start"] = (first + best) * SECONDS
            a["end"] = min(a["end"], b["start"])  # never longer: the tiny gap that is left helps to tell them apart
            changes["border moved"] += 1


def follow_the_voice(notes, voice, changes):
    """Ends a note at a real silence, and holds it while the voice stays on it, up to the next one."""
    for n, following in zip(notes, [*notes[1:], None]):
        a, b = max(0, frame(n["start"])), min(frame(n["end"]), voice.n)
        silent, began = 0, False
        for i in range(a, b):
            silent, began = (0, True) if voice.singing[i] else (silent + 1, began)
            if began and silent * SECONDS >= SILENCE:
                n["end"] = max((i - silent + 1) * SECONDS, n["start"] + SHORTEST)
                changes["ended at a silence"] += 1
                break
        else:
            limit = min(frame(following["start"]) if following else voice.n, voice.n)
            i = last = b
            while i < limit and i - last <= 4:  # up to 50 ms without pitch: a consonant, not a silence
                if voice.singing[i]:
                    if abs(octave_free(voice.midi[i], n["pitch"])) > 0.8:
                        break
                    last = i + 1
                i += 1
            if (last - b) * SECONDS > 0.05:
                n["end"] = last * SECONDS
                changes["held longer"] += 1


def separate_equal_notes(notes, rules, changes):
    """Two syllables on the same pitch need a small gap, or they sound like one long note."""
    for a, b in zip(notes, notes[1:]):
        if a["pitch"] == b["pitch"] and b["start"] - a["end"] < rules.breath:
            space = b["start"] - a["start"]
            a["end"] = min(a["end"], max(b["start"] - rules.breath, a["start"] + 0.75 * space))
            changes["separated"] += 1

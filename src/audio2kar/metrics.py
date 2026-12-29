"""Compares a guide melody with the right one, note by note, without hiding the bad parts behind an average.

Usage: python -m audio2kar.metrics MADE.kar RIGHT.kar

RIGHT.kar must be in the time of the recording, and should not come from the same pitch detector as the guide.
"""

import json
import sys

import numpy as np

from audio2kar.karfile import lines_of, read_kar

ONSET = 0.08  # seconds a note may be early or late
WINDOW = 10  # seconds of each section
DISASTER = 40  # F1 below which a section is lost, not just imperfect
RUSHED = 1.8  # a line sung this many times faster than the usual one of the song was squeezed


def pair_up(made, right, fits):
    """Pairs each right note with the closest made note that fits, one to one: [(index in made, index in right)]."""
    options = []
    for j, r in enumerate(right):
        for i, m in enumerate(made):
            if fits(m, r):
                options.append((abs(m[0] - r[0]), i, j))
    pairs, a, b = [], set(), set()
    for _, i, j in sorted(options):
        if i not in a and j not in b:
            pairs.append((i, j))
            a.add(i)
            b.add(j)
    return pairs


def scores(hits, made, right):
    p, r = 100 * hits / max(1, made), 100 * hits / max(1, right)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(1e-9, p + r)}


def same_pitch(m, r):
    return (m[2] - r[2]) % 12 == 0


def on_time(m, r):
    return abs(m[0] - r[0]) <= ONSET


def ends_together(m, r):
    return abs(m[1] - r[1]) <= max(ONSET, 0.2 * (r[1] - r[0]))


def spread_of(values):
    if not len(values):
        return {"median": None, "p90": None, "p95": None}
    return {"median": float(np.median(values)), **{f"p{q}": float(np.percentile(values, q)) for q in (90, 95)}}


def compare(made, right):
    """made and right: [[start, end, pitch], ...], in seconds of the recording. Pitches count in any octave."""
    good = pair_up(made, right, lambda m, r: on_time(m, r) and same_pitch(m, r))
    whole = pair_up(made, right, lambda m, r: on_time(m, r) and same_pitch(m, r) and ends_together(m, r))
    near = pair_up(made, right, lambda m, r: abs(m[0] - r[0]) <= 0.5 and same_pitch(m, r))
    paired_made, paired_right = {i for i, _ in near}, {j for _, j in near}

    def covered(note, others):
        """How many of the other notes, of the same pitch, sound mostly inside this one."""
        return sum(
            same_pitch(o, note) and min(o[1], note[1]) - max(o[0], note[0]) > 0.5 * (o[1] - o[0]) for o in others
        )

    out = {
        "notes": {"made": len(made), "right": len(right)},
        "onset_pitch": scores(len(good), len(made), len(right)),
        "onset_pitch_offset": scores(len(whole), len(made), len(right)),
        "onset_error": spread_of([abs(made[i][0] - right[j][0]) for i, j in near]),
        "duration_error": spread_of([abs((made[i][1] - made[i][0]) - (right[j][1] - right[j][0])) for i, j in good]),
        "extra": len(made) - len(paired_made),
        "missing": len(right) - len(paired_right),
        "merged": sum(covered(m, right) > 1 for m in made),
        "fragmented": sum(covered(r, made) > 1 for r in right),
    }
    sections = []
    end = max([n[0] for n in [*made, *right]], default=0)
    hit_made, hit_right = {i for i, _ in good}, {j for _, j in good}
    for t in range(0, int(end) + 1, WINDOW):
        m = [i for i, n in enumerate(made) if t <= n[0] < t + WINDOW]
        r = [j for j, n in enumerate(right) if t <= n[0] < t + WINDOW]
        if len(r) >= 4:
            hits = len(hit_right & set(r)) + len(hit_made & set(m))
            sections.append({"start": t, "f1": 100 * hits / (len(m) + len(r))})
    lost = [s for s in sections if s["f1"] < DISASTER]
    out["sections"] = sections
    out["lost_sections"] = 100 * len(lost) / max(1, len(sections))
    out["worst_section"] = min(sections, key=lambda s: s["f1"], default=None)
    return out


def squeezed_lines(syllables):
    """Starts of the lines whose words go by much faster than in the rest of the song."""
    lines = [
        (li[0]["start"], li[-1]["end"] - li[0]["start"], sum(w["syllables"] for w in li)) for li in lines_of(syllables)
    ]
    paces = [n / max(length, 0.05) for _, length, n in lines if n >= 4]
    if not paces:
        return []
    usual = np.median(paces)
    return [start for start, length, n in lines if n >= 4 and n / max(length, 0.05) > RUSHED * usual]


def melody_of(path):
    tracks, syllables = read_kar(path)
    notes = next((t["notes"] for t in tracks if t["name"].lower() == "melody"), None)
    if notes is None:
        sys.exit(f"{path}: no track named Melody")
    return [n[:3] for n in notes], syllables


def main(args):
    if len(args) != 2:
        sys.exit(__doc__)
    made, syllables = melody_of(args[0])
    result = compare(made, melody_of(args[1])[0])
    result["squeezed_lines"] = squeezed_lines(syllables)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])

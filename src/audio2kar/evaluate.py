"""Measures the automatic guide against ready-made melodies, which never take part in making it.

Separate steps, for developing audio2kar; nobody needs them to convert a song:

  python -m audio2kar.evaluate teach RECORDING MELODY.kar ANSWERS
      Fits the ready-made melody to the recording and writes ANSWERS/NAME.json. It is only a proposal: listen to it
      (audio2kar convert --melody makes a .kar with the same notes), change "approved" to false in the lines that are
      wrong, and write in "reviewed" who checked it and how. ANSWERS must be away from the recordings.

  python -m audio2kar.evaluate score ANSWERS RUN [RUN ...] [--json FILE]
      Each RUN is a folder with recordings already converted with --guide auto, by one version of audio2kar. Shows
      how each one did, song by song. Only the approved lines count.

  python -m audio2kar.evaluate listen ANSWERS RUN [RUN ...] --out FOLDER
      Makes blinded excerpts of the same passages from two or more automatic runs, with fixed synthesis and a common
      gain. Fill ratings.json before opening answer-key.json. The score also reports how many lines and notes were not
      scored, so difficult passages cannot disappear silently from the average.

  python -m audio2kar.evaluate tune ANSWERS RUN
      Chooses the few numbers of the cleaning (cleanup.Rules) with all the songs but one, and measures them in the one
      left out, taking turns. Changes nothing: it shows whether the choice holds for songs it has not seen.
"""

import argparse
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from audio2kar import metrics
from audio2kar.common import UserError, clock, kar_name, load_audio, log, safe_name, work_folder

NEAR = 0.5  # seconds around a line where the notes still belong to it
FEATURES = ("length", "spread", "voiced", "loudness", "to_attack", "dip", "silence", "vibrato", "sure")


# ---------------------------------------------------------------- the answers
def teach(audio, melody, answers):
    """Writes the proposal of answers for a recording and returns its path."""
    from audio2kar import backing
    from audio2kar.convert import check_audio, fit_reference, listen

    check_audio(audio)
    if answers.resolve() in (audio.parent.resolve(), *audio.parent.resolve().parents):
        raise UserError("Keep the answers in a folder away from the recordings, so they can never reach the guide.")
    options = argparse.Namespace(lyrics=None, language=None, model="small")
    folder = work_folder(audio)
    song = listen(audio, options, folder)
    starts = [line[0]["start"] for line in song.lines]
    reference = fit_reference(melody, song, backing.transcribe_instruments(audio, folder))
    lines = []
    for line, start, fit, used in zip(song.lines, starts, reference.fits, reference.used):
        place = reference.beats.seconds
        notes = [[place(a + fit.shift), place(b + fit.shift), int(p) + reference.key] for a, b, p in fit.notes]
        lines.append(
            {
                "text": " ".join(w["text"] for w in line),
                "start": notes[0][0] if used else start,
                "approved": bool(used),
                "sung": round(fit.sung, 2),  # share of the notes that the voice sings
                "margin": round(fit.margin, 2),  # how much worse the second best place is
                "notes": notes if used else [],
            }
        )
    answers.mkdir(parents=True, exist_ok=True)
    target = answers / f"{safe_name(audio.stem)}.json"
    data = {"song": audio.stem, "reviewed": "", "lines": lines}
    target.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"\n{sum(x['approved'] for x in lines)} of {len(lines)} lines could be fitted: {target}")
    log("Listen before trusting them, above all these:")
    for x in lines:
        if x["approved"] and (x["sung"] < 0.6 or x["margin"] < 0.12):
            log(f"  {clock(max(0, x['start']))}  sung {x['sung']:.0%}  {x['text']}")
    return target


def read_answers(folder):
    out = []
    for path in sorted(folder.glob("*.json")):
        out.append(json.loads(path.read_text(encoding="utf-8")))
        if not out[-1]["reviewed"]:
            log(f"WARNING: nobody has reviewed {path.name} yet.")
    if not out:
        raise UserError(f"No answers in {folder}")
    return out


# ---------------------------------------------------------------- the score
def right_notes(answer):
    return sorted(n for line in answer["lines"] if line["approved"] for n in line["notes"])


def counted(notes, answer):
    """For each note, whether it belongs to an approved line: the closest one, and less than NEAR seconds away."""
    spans = []
    for line, following in zip(answer["lines"], [*answer["lines"][1:], None]):
        if line["notes"]:
            spans.append((line["notes"][0][0], line["notes"][-1][1], line["approved"]))
        else:  # its place is only the guess of the aligner
            end = following["start"] if following else line["start"] + 3
            spans.append((line["start"], min(max(end, line["start"]), line["start"] + 5), False))
    out = []
    for n in notes:
        away = [(max(a - n[0], n[0] - b, 0.0), not approved) for a, b, approved in spans]
        distance, other = min(away)
        out.append(distance <= NEAR and not other)
    return out


def read_run(folder, name):
    """(notes, what the voice says about them or None, changes) of the guide made for a song in that folder."""
    audio = folder / f"{name}.wav"
    path = folder / f"{kar_name(audio)}.kar"
    if not path.exists():
        raise UserError(f"Not converted yet: {path}")
    notes, syllables = metrics.melody_of(path)
    saved = folder / "audio2kar-work" / safe_name(name) / "guide.json"
    if not saved.exists():
        log(f"WARNING: {path.name} in {folder.name} does not say how its guide was made.")
        return notes, syllables, None
    guide = json.loads(saved.read_text(encoding="utf-8"))
    if guide["melody"]:
        raise UserError(f"{path.name} was made with {guide['melody']}. Convert it again with --guide auto.")
    return notes, syllables, guide


def score(answer, notes, syllables, guide=None):
    right, inside = right_notes(answer), counted(notes, answer)
    made = [n for n, ok in zip(notes, inside) if ok]
    kinds, lost = metrics.classify(made, right)
    out = metrics.compare(made, right)
    out["onset_pitch_loose"] = metrics.compare(made, right, 0.15)["onset_pitch"]
    out["kinds"] = {k: kinds.count(k) for k in metrics.KINDS} | {k: lost.count(k) for k in metrics.LOST}
    out["wrong_octave"] = sum(
        made[i][2] != right[j][2]
        for i, j in metrics.pair_up(made, right, lambda m, r: metrics.on_time(m, r) and metrics.same_pitch(m, r))
    )
    out["doubled"] = metrics.doubled(made, right)
    out["not_counted"] = len(notes) - len(made)
    out["lines"] = {
        "scored": sum(line["approved"] for line in answer["lines"]),
        "total": len(answer["lines"]),
    }
    out["squeezed_lines"] = metrics.squeezed_lines(syllables)
    if guide:
        out["changes"], out["notes_before"] = guide["changes"], len(guide["before"])
        if len(guide["notes"]) == len(notes):
            described = [n for n, ok in zip(guide["notes"], inside) if ok]
            out["described"] = [{**n, "kind": k} for n, k in zip(described, kinds)]
    return out


def show(name, runs):
    log(f"\n== {name}")

    def row(label, values):
        log(f"  {label:<30}" + "".join(f"{v:>16}" for v in values))

    def three(d):
        return f"{d['precision']:.0f}/{d['recall']:.0f}/{d['f1']:.0f}"

    def times(d):
        return "/".join("-" if d[q] is None else f"{1000 * d[q]:.0f}" for q in ("median", "p90", "p95"))

    row("notes made / right", [f"{r['notes']['made']}/{r['notes']['right']}" for r in runs])
    row("lines scored / total", [f"{r['lines']['scored']}/{r['lines']['total']}" for r in runs])
    row("notes outside scored lines", [r["not_counted"] for r in runs])
    row("start+pitch   P/R/F1", [three(r["onset_pitch"]) for r in runs])
    row("  up to 0.15 s early or late", [three(r["onset_pitch_loose"]) for r in runs])
    row("start+pitch+end P/R/F1", [three(r["onset_pitch_offset"]) for r in runs])
    row("start error ms 50/90/95", [times(r["onset_error"]) for r in runs])
    row("length error ms 50/90/95", [times(r["duration_error"]) for r in runs])
    row("lost sections", [f"{r['lost_sections']:.0f}%" for r in runs])
    row("worst section", [f"{clock(w['start'])} ({w['f1']:.0f})" for w in (r["worst_section"] for r in runs)])
    row("squeezed lines", [len(r["squeezed_lines"]) for r in runs])
    row("doubled notes", [r["doubled"] for r in runs])
    row("wrong octave", [r["wrong_octave"] for r in runs])
    for k in (*metrics.KINDS, *metrics.LOST):
        row(k, [r["kinds"][k] for r in runs])
    for r in runs:
        if r.get("changes"):
            changes = ", ".join(f"{k}: {v}" for k, v in sorted(r["changes"].items()))
            log(f"  cleaning, whole song ({r['notes_before']} notes before): {changes}")


def diagnose(described):
    """The typical note of each kind, as the voice sees it."""
    log("\n== What each kind of note looks like (medians)")
    log(f"  {'':<13}{'notes':>7}" + "".join(f"{f:>11}" for f in FEATURES))
    for kind in metrics.KINDS:
        some = [n for n in described if n["kind"] == kind]
        values = [[n[f] for n in some if n.get(f) is not None] for f in FEATURES]
        log(f"  {kind:<13}{len(some):>7}" + "".join(f"{np.median(v):>11.2f}" if v else f"{'-':>11}" for v in values))


def run_score(answers, folders, target):
    results = {}
    for answer in read_answers(answers):
        results[answer["song"]] = [score(answer, *read_run(folder, answer["song"])) for folder in folders]
        show(answer["song"], results[answer["song"]])
    log(f"\n== Mean of {len(results)} songs, one column for each folder")
    for label, key in (
        ("start+pitch", "onset_pitch"),
        ("  up to 0.15 s", "onset_pitch_loose"),
        ("start+pitch+end", "onset_pitch_offset"),
    ):
        means = [np.mean([r[i][key]["f1"] for r in results.values()]) for i in range(len(folders))]
        log(f"  {label:<30}" + "".join(f"{m:>16.1f}" for m in means))
    totals = [sum((Counter(r[i]["kinds"]) for r in results.values()), Counter()) for i in range(len(folders))]
    for k in (*metrics.KINDS, *metrics.LOST):
        log(f"  {k:<30}" + "".join(f"{t[k]:>16}" for t in totals))
    log(
        f"  {'doubled notes':<30}"
        + "".join(f"{sum(r[i]['doubled'] for r in results.values()):>16}" for i in range(len(folders)))
    )
    described = [n for r in results.values() for n in r[-1].get("described", [])]
    if described:
        diagnose(described)
    if target:
        target.write_text(json.dumps(results, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


# ---------------------------------------------------------------- blind listening
def run_listen(answers, folders, output, seconds=20.0, clips=3, seed=2026):
    """Writes paired, blinded excerpts; only the answer key reveals which run made each version."""
    import soundfile as sf

    from audio2kar import synth

    if len(folders) < 2:
        raise UserError("Blind listening needs at least two run folders.")
    if seconds <= 0 or clips <= 0:
        raise UserError("--seconds and --clips must be positive.")
    output = Path(output)
    if output.exists():
        raise UserError(f"Listening output already exists; choose a new folder: {output}")
    output.mkdir(parents=True)
    rng = random.Random(seed)
    ratings = {
        "instructions": (
            "Listen without opening answer-key.json. Rate every option from 1 (unusable) to 5 (natural karaoke guide), "
            "choose a winner, and list problems such as wrong pitch, choppy notes, wrong rhythm or bad syllable timing."
        ),
        "scale": [1, 2, 3, 4, 5],
        "clips": [],
    }
    answer_key = {"seed": seed, "clips": []}
    serial = 0
    for answer in read_answers(answers):
        name = answer["song"]
        runs = [read_run(folder, name) for folder in folders]
        results = [score(answer, *run) for run in runs]
        tables = [{s["start"]: s["f1"] for s in result["sections"]} for result in results]
        common = set.intersection(*(set(table) for table in tables)) if tables else set()
        ranked = sorted(common, key=lambda t: (np.mean([table[t] for table in tables]), t))
        starts = ranked[: (clips + 1) // 2]
        remaining = [t for t in ranked if t not in starts]
        rng.shuffle(remaining)
        starts = sorted(starts + remaining[: clips - len(starts)])
        if not starts:
            starts = [0.0]
        audio = folders[0] / f"{name}.wav"
        original = load_audio(audio, synth.SR, True)
        duration = len(original) / synth.SR
        for start in starts:
            start = min(float(start), max(0.0, duration - seconds))
            length = min(float(seconds), duration - start)
            if length < 1:
                continue
            a, b = int(start * synth.SR), int((start + length) * synth.SR)
            voice = synth.level(original[a:b])
            versions = []
            for notes, _, _ in runs:
                excerpt = [
                    [max(0.0, n[0] - start), min(length, n[1] - start), n[2], 96]
                    for n in notes
                    if n[1] > start and n[0] < start + length
                ]
                track = {"name": "Melody", "program": 73, "drums": False, "notes": excerpt}
                versions.append(voice + 0.35 * synth.render([track], length))
            peak = max(float(np.max(np.abs(sound))) for sound in versions)
            gain = min(1.0, 0.95 / max(peak, 1e-9))
            order = list(range(len(folders)))
            rng.shuffle(order)
            serial += 1
            clip_id = f"clip-{serial:03d}"
            labels = [chr(ord("A") + i) for i in range(len(folders))]
            sf.write(output / f"{clip_id}-original.flac", voice * gain, synth.SR)
            key_runs = {}
            for label, index in zip(labels, order):
                filename = f"{clip_id}-{label}.flac"
                sf.write(output / filename, versions[index] * gain, synth.SR)
                key_runs[label] = {
                    "run": str(folders[index]),
                    "backend": (runs[index][2] or {}).get("backend", "pyin"),
                }
            ratings["clips"].append(
                {
                    "id": clip_id,
                    "song": name,
                    "start": round(start, 2),
                    "ratings": {label: None for label in labels},
                    "winner": "",
                    "problems": {label: [] for label in labels},
                    "comment": "",
                }
            )
            answer_key["clips"].append({"id": clip_id, "runs": key_runs})
    if not serial:
        raise UserError("No audio excerpts could be made from these answers and runs.")
    (output / "ratings.json").write_text(json.dumps(ratings, ensure_ascii=False, indent=1), encoding="utf-8")
    (output / "answer-key.json").write_text(json.dumps(answer_key, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"\nBlind listening: {serial} paired excerpts in {output}")
    log("Fill ratings.json before opening answer-key.json. The original excerpt is included only as a reference.")


# ---------------------------------------------------------------- the numbers of the cleaning
GRID = {
    "unsure": (0.0, 0.2, 0.4),
    "sustained": (0.3, 0.45, 0.6),
    "border": (0.0, 0.05, 0.08),
    "breath": (0.04, 0.06, 0.1),
}


def quick_score(notes, answer):
    """(F1 of start and pitch, F1 of start, pitch and end)."""
    made = [n for n, ok in zip(notes, counted(notes, answer)) if ok]
    result = metrics.compare(made, right_notes(answer))
    return result["onset_pitch"]["f1"], result["onset_pitch_offset"]["f1"]


def run_tune(answers, folder):
    from audio2kar.cleanup import Rules, clean
    from audio2kar.guide import measure_pitch
    from audio2kar.voice import Voice

    options = [Rules(**dict(zip(GRID, values))) for values in itertools.product(*GRID.values())]
    before, table = {}, {}
    for answer in read_answers(answers):
        name = answer["song"]
        guide = read_run(folder, name)[2]
        if not guide:
            raise UserError(f"{name}: convert it again, to know how its guide was made.")
        if guide.get("backend", "pyin") != "pyin":
            raise UserError(f"{name}: cleanup tuning only applies to the pyin backend, not {guide['backend']}.")
        work = folder / "audio2kar-work" / safe_name(name)
        voice = Voice(*measure_pitch(work / "vocals.wav", work))

        def result(notes):
            return quick_score([[n["start"], n["end"], n["pitch"]] for n in notes], answer)

        before[name] = result(guide["before"])
        table[name] = [result(clean(guide["before"], voice, rules)[0]) for rules in options]
    if len(table) < 2:
        raise UserError("This needs the answers of at least two songs.")

    def best(names):
        return max(range(len(options)), key=lambda i: np.mean([table[n][i] for n in names]))

    log("F1 of start+pitch / start+pitch+end: without cleaning -> chosen without this song -> numbers in the code")
    now = options.index(Rules()) if Rules() in options else None
    for name in table:
        i = best([n for n in table if n != name])
        shown = [before[name], table[name][i], *([table[name][now]] if now is not None else [])]
        log(f"  {name:<40}" + " -> ".join(f"{a:.1f}/{b:.1f}" for a, b in shown) + f"   {options[i]}")
    log(f"With all of them: {options[best(list(table))]}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    t = commands.add_parser("teach")
    t.add_argument("audio", type=Path)
    t.add_argument("melody", type=Path)
    t.add_argument("answers", type=Path)
    s = commands.add_parser("score")
    s.add_argument("answers", type=Path)
    s.add_argument("runs", type=Path, nargs="+")
    s.add_argument("--json", type=Path)
    listen_parser = commands.add_parser("listen")
    listen_parser.add_argument("answers", type=Path)
    listen_parser.add_argument("runs", type=Path, nargs="+")
    listen_parser.add_argument("--out", type=Path, required=True)
    listen_parser.add_argument("--seconds", type=float, default=20.0)
    listen_parser.add_argument("--clips", type=int, default=3)
    listen_parser.add_argument("--seed", type=int, default=2026)
    u = commands.add_parser("tune")
    u.add_argument("answers", type=Path)
    u.add_argument("run", type=Path)
    a = p.parse_args(argv)
    try:
        if a.command == "teach":
            from audio2kar.devices import one_at_a_time

            with one_at_a_time():
                teach(a.audio.resolve(), a.melody, a.answers)
        elif a.command == "tune":
            run_tune(a.answers, a.run)
        elif a.command == "listen":
            run_listen(a.answers, a.runs, a.out, a.seconds, a.clips, a.seed)
        else:
            run_score(a.answers, a.runs, a.json)
    except UserError as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()

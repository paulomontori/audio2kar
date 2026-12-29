"""Experimental input of note candidates made by an automatic singing transcriber.

The adapter deliberately accepts MIDI, not a ready-made .kar. It is intended for outputs of systems such as ROSVOT or
VOCANO, so they can be compared with the pyin guide without changing the lyrics or the backing between two runs.
"""

import hashlib
from pathlib import Path

from audio2kar.common import UserError
from audio2kar.karfile import clock_of

OVERLAP = 0.08  # small overlaps can come from MIDI tick rounding; larger ones are not a vocal melody
AWAY = 0.25  # a note this far from every syllable probably belongs to an instrumental passage


def read_midi(path):
    """Reads [start, end, pitch] from one monophonic MIDI track, in seconds."""
    path = Path(path)
    if path.suffix.lower() not in (".mid", ".midi"):
        raise UserError("Note candidates must be a .mid or .midi file made by an automatic singing transcriber.")
    if not path.exists():
        raise UserError(f"File not found: {path}")
    import mido

    midi = mido.MidiFile(str(path))
    seconds = clock_of(midi)
    tracks = []
    for track in midi.tracks:
        tick, opened, notes = 0, {}, []
        for message in track:
            tick += message.time
            if message.type == "note_on" and message.velocity and message.channel != 9:
                opened.setdefault((message.channel, message.note), []).append(seconds(tick))
            elif message.type in ("note_on", "note_off") and opened.get((message.channel, message.note)):
                start = opened[message.channel, message.note].pop(0)
                end = seconds(tick)
                if end - start >= 0.03:
                    notes.append([start, end, int(message.note)])
        if notes:
            tracks.append((track.name, sorted(notes)))
    if not tracks:
        raise UserError(f"No notes in {path}")
    named = [notes for name, notes in tracks if name.strip().lower() in ("melody", "vocal", "vocals", "voice")]
    if len(tracks) > 1 and len(named) != 1:
        raise UserError(f"{path} must have one vocal track, or one track named Melody; it has {len(tracks)} tracks.")
    notes = named[0] if named else tracks[0][1]
    for previous, note in zip(notes, notes[1:]):
        overlap = previous[1] - note[0]
        if overlap > OVERLAP:
            raise UserError(f"{path} is not a monophonic vocal melody: notes overlap by {overlap:.3f} s.")
        if overlap > 0:
            previous[1] = note[0]
    return notes


def place(notes, syllables):
    """Associates candidates with syllables for diagnostics, without quantizing their times or pitches."""
    if not syllables:
        raise UserError("There are no syllables to align with the note candidates.")
    placed, counts, covered = [], {}, set()
    for start, end, pitch in notes:
        overlaps = [max(0.0, min(end, s["end"]) - max(start, s["start"])) for s in syllables]
        if max(overlaps) > 0:
            index = max(range(len(syllables)), key=overlaps.__getitem__)
        else:
            distances = [max(s["start"] - end, start - s["end"], 0.0) for s in syllables]
            index = min(range(len(syllables)), key=distances.__getitem__)
            if distances[index] > AWAY:
                continue
        counts[index] = counts.get(index, 0) + 1
        covered.add(index)
        placed.append(
            {
                "start": float(start),
                "end": float(end),
                "pitch": int(pitch),
                "syllable": index,
                "place": counts[index] - 1,
                "sure": syllables[index].get("sure"),
            }
        )
    if not placed:
        raise UserError("None of the MIDI notes coincides with the sung lyrics.")
    return placed, len(covered) / len(syllables)


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path, syllables):
    """Returns notes, measured-syllable share and provenance; no cleanup or scale snapping is applied."""
    path = Path(path)
    notes, measured = place(read_midi(path), syllables)
    source = {"name": path.name, "sha256": fingerprint(path)}
    return notes, measured, source

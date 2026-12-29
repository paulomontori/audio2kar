"""Tests for automatic note-level transcriber output used as an experimental backend."""

import json

import mido
import pytest

from audio2kar import candidates, worker
from audio2kar.common import UserError


def write_midi(path, notes, name="Melody"):
    midi = mido.MidiFile(type=1, ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name=name, time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    events = []
    for start, end, pitch in notes:
        a, b = round(start * 960), round(end * 960)
        events.append((a, 2, mido.Message("note_on", note=pitch, velocity=90)))
        events.append((b, 1, mido.Message("note_off", note=pitch, velocity=0)))
    now = 0
    for tick, _, message in sorted(events, key=lambda event: (event[0], event[1])):
        track.append(message.copy(time=tick - now))
        now = tick
    midi.save(path)
    return path


def test_reads_and_places_neural_notes_without_quantizing(tmp_path):
    path = write_midi(tmp_path / "rosvot.mid", [[1.01, 1.73, 60], [2.02, 2.81, 62], [2.82, 3.1, 64]])
    syllables = [
        {"start": 1.0, "end": 2.0, "sure": 0.7},
        {"start": 2.0, "end": 3.0, "sure": 0.8},
        {"start": 3.2, "end": 4.0, "sure": 0.9},
    ]
    notes, measured, source = candidates.load(path, syllables)
    assert [n["pitch"] for n in notes] == [60, 62, 64]
    assert notes[0]["start"] == pytest.approx(1.01, abs=0.002)
    assert notes[0]["end"] == pytest.approx(1.73, abs=0.002)
    assert [n["syllable"] for n in notes] == [0, 1, 1]
    assert [n["place"] for n in notes] == [0, 0, 1]
    assert measured == pytest.approx(2 / 3)
    assert source["name"] == path.name and len(source["sha256"]) == 64


def test_rejects_reference_kar_and_polyphonic_input(tmp_path):
    with pytest.raises(UserError, match="automatic singing transcriber"):
        candidates.read_midi(tmp_path / "reference.kar")
    path = write_midi(tmp_path / "chords.mid", [[1, 2, 60], [1.5, 2.5, 64]])
    with pytest.raises(UserError, match="monophonic"):
        candidates.read_midi(path)


def test_drops_notes_far_away_from_the_lyrics(tmp_path):
    path = write_midi(tmp_path / "rosvot.mid", [[0, 0.5, 60], [2, 2.5, 62]])
    syllables = [{"start": 2.0, "end": 3.0}]
    notes, measured, _ = candidates.load(path, syllables)
    assert len(notes) == 1 and notes[0]["pitch"] == 62 and measured == 1


def test_worker_runs_rosvot_on_current_vocals_and_records_provenance(tmp_path, monkeypatch):
    repo = tmp_path / "ROSVOT"
    script = repo / "inference" / "rosvot.py"
    script.parent.mkdir(parents=True)
    script.write_text("# test double", encoding="utf-8")
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "vocals.wav").write_bytes(b"current separated voice")
    monkeypatch.setenv("AUDIO2KAR_ROSVOT", str(repo))
    monkeypatch.setenv("AUDIO2KAR_ROSVOT_PYTHON", "rosvot-python")
    calls = []

    def fake_run(command, cwd, env, check):
        calls.append((command, cwd, env, check))
        out = command[command.index("-o") + 1]
        result = folder / "rosvot" / "midi" / "output.mid"
        result.parent.mkdir(parents=True)
        result.write_bytes(b"new automatic notes")
        assert out == str(folder / "rosvot")

    monkeypatch.setattr(worker.subprocess, "run", fake_run)
    worker.rosvot(None, folder, "cuda")
    command, cwd, env, check = calls[0]
    assert command[:2] == ["rosvot-python", str(script)]
    assert command[command.index("-p") + 1] == str(folder / "vocals.wav")
    assert cwd == repo and env["PYTHONPATH"].startswith(str(repo)) and check
    saved = json.loads((folder / "rosvot.json").read_text(encoding="utf-8"))
    assert saved["audio_sha256"] == candidates.fingerprint(folder / "vocals.wav")
    assert saved["midi_sha256"] == candidates.fingerprint(folder / "rosvot" / "midi" / "output.mid")
    with pytest.raises(RuntimeError, match="requires a CUDA/ROCm GPU"):
        worker.rosvot(None, folder, "cpu")

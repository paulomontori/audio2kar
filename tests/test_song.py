"""A whole song made of sine waves. The heavy models are not run: their results are put in the work folder."""

import hashlib
import json
import shutil
import subprocess
import sys

import mido
import numpy as np
import pytest
import soundfile as sf

from audio2kar import cleanup, cli, evaluate
from audio2kar.common import UserError
from audio2kar.karfile import lines_of, read_kar
from audio2kar.reference import Beats

RATE = 44100
MELODY = [60, 62, 64, 65, 67, 65, 64, 62]  # one note per second, starting at 1 s
WORDS = ["la", "mi", "so", "fa", "do", "re", "si", "na"]


def tone(pitch, seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    hz = 440 * 2 ** ((pitch - 69) / 12)
    fade = np.minimum(1, np.minimum(t, seconds - t) / 0.02)
    return 0.3 * fade * sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3))


@pytest.fixture
def song(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIO2KAR_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("audio2kar.lyrics.run_step", lambda *a: False)  # no aligner: Whisper's times stay
    voice, music = np.zeros(11 * RATE), np.zeros(11 * RATE)
    for i, pitch in enumerate(MELODY):
        s = tone(pitch, 0.8)
        voice[(i + 1) * RATE : (i + 1) * RATE + len(s)] = s
    for i in range(22):
        for pitch in (48, 52, 55):
            s = tone(pitch, 0.45)
            music[i * RATE // 2 : i * RATE // 2 + len(s)] += 0.3 * s
    audio = tmp_path / "Someone – Sine Song.wav"
    sf.write(audio, voice + music, RATE)
    work = tmp_path / "audio2kar-work" / audio.stem
    work.mkdir(parents=True)
    sf.write(work / "vocals.wav", voice, RATE)
    sf.write(work / "backing.wav", music, RATE)
    (work / "drums.json").write_text('{"db": -60}')
    words = [{"text": w, "start": i + 1, "end": i + 1.8, "line": i // 4} for i, w in enumerate(WORDS)]
    heard = {"request": [None, "small", "no filter"], "language": "pt", "words": words}
    (work / "words.json").write_text(json.dumps(heard))
    chords = [[i * 0.5, i * 0.5 + 0.45, p, 90] for i in range(22) for p in (48, 52, 55)]
    tracks = [
        {"name": "acoustic piano", "program": 0, "drums": False, "notes": chords},
        {"name": "Drums", "program": 0, "drums": True, "notes": [[1, 1.1, 36, 90]]},
    ]
    (work / "instruments.json").write_text(json.dumps(tracks))
    return audio


def run(*args):
    with pytest.raises(SystemExit) as stop:
        cli.main([str(a) for a in args])
    return stop.value.code


def test_convert_and_check(song, capsys):
    assert run("convert", song) == 0
    kar = song.parent / "Someone - Sine Song.kar"
    tracks, syllables = read_kar(kar)
    by_name = {t["name"]: t for t in tracks}
    assert set(by_name) == {"Melody", "Acoustic Piano"}  # the drums were made up
    assert [n[2] for n in by_name["Melody"]["notes"]] == MELODY
    assert [n[0] for n in by_name["Melody"]["notes"]] == pytest.approx(range(1, 9), abs=0.05)
    assert [[w["text"] for w in line] for line in lines_of(syllables)] == [WORDS[:4], WORDS[4:]]
    assert song.with_suffix(".txt").read_text(encoding="utf-8").split() == WORDS

    assert run("check", kar, "--no-open") == 0
    page = song.parent / "audio2kar-check" / kar.stem / "check.html"
    html = page.read_text(encoding="utf-8")
    assert "/*DATA*/null" not in html
    data = json.JSONDecoder().raw_decode(html.split("const D=")[1])[0]
    scores = {m["id"]: m["value"] for m in data["measures"]}
    assert scores["melody"] > 90 and scores["lyrics"] == 100
    assert "ERROR" not in capsys.readouterr().out


def test_lyrics_file_simple_and_transpose(song):
    lyrics = song.parent / "other.txt"
    lyrics.write_text("Lá mi só fá\n\ndó ré si ná\n", encoding="utf-8")
    assert run("convert", song, "--lyrics", lyrics, "--simple", "--transpose", "-2", "--title", "New") == 0
    tracks, syllables = read_kar(song.parent / "Someone - New.kar")
    by_name = {t["name"]: t for t in tracks}
    assert set(by_name) == {"Melody", "Piano", "Bass"}
    assert [n[2] for n in by_name["Melody"]["notes"]] == [p - 2 for p in MELODY]
    assert "".join(s for _, s in syllables) == "\\Lá mi só fá\\dó ré si ná"


def test_problems_are_explained(song, tmp_path, capsys):
    assert run("convert", tmp_path / "missing.mp3") == 1
    assert "File not found" in capsys.readouterr().out
    assert run("check", song, "--no-open") == 1
    assert "audio2kar convert" in capsys.readouterr().out
    assert "one song at a time" in run("convert", song, song, "--title", "x")


# ---------------------------------------------------------------- the automatic guide and the ready-made melodies
def guide_of(audio):
    return json.loads((audio.parent / "audio2kar-work" / audio.stem / "guide.json").read_text(encoding="utf-8"))


@pytest.fixture
def beats(monkeypatch):
    """The song is too short for its beat to be found, and a ready-made melody needs it."""
    monkeypatch.setattr("audio2kar.reference.find_beats", lambda *a: Beats(np.arange(0, 11, 0.5)))


def automatic_notes(song, folder):
    """A fake automatic transcriber output, deliberately different from the pyin guide."""
    path = folder / "rosvot" / "midi" / "output.mid"
    path.parent.mkdir(parents=True)
    midi = mido.MidiFile(type=1, ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name="Melody", time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    events = []
    for i, pitch in enumerate(MELODY):
        a, b = round((i + 1) * 960), round((i + 1.65) * 960)
        events.append((a, 2, mido.Message("note_on", note=pitch + 1, velocity=90)))
        events.append((b, 1, mido.Message("note_off", note=pitch + 1, velocity=0)))
    now = 0
    for tick, _, message in sorted(events, key=lambda event: (event[0], event[1])):
        track.append(message.copy(time=tick - now))
        now = tick
    midi.save(path)

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    (folder / "rosvot.json").write_text(
        json.dumps(
            {
                "engine": "ROSVOT",
                "audio_sha256": digest(folder / "vocals.wav"),
                "midi_sha256": digest(path),
            }
        ),
        encoding="utf-8",
    )
    return path


def ready_made(song):
    """A .kar whose melody is another one, with the name that audio2kar looks for."""
    assert run("convert", song, "--transpose", "3") == 0
    made = song.parent / "Someone - Sine Song.kar"
    return made.rename(song.with_name(song.stem + " (melody).kar"))


def test_ready_made_melody_is_used_by_default(song, beats, capsys):
    path = ready_made(song)
    assert run("convert", song) == 0
    assert f"Using the melody of: {path.name}" in capsys.readouterr().out
    assert guide_of(song)["melody"] == path.name


def test_automatic_guide_ignores_the_file_in_the_folder(song, monkeypatch, capsys):
    assert run("convert", song, "--guide", "auto") == 0
    kar = song.parent / "Someone - Sine Song.kar"
    alone, alone_guide = kar.read_bytes(), guide_of(song)
    path = ready_made(song)

    def forbidden(*a, **k):
        raise AssertionError("the automatic mode opened a ready-made melody")

    monkeypatch.setattr("audio2kar.convert.fit_reference", forbidden)
    monkeypatch.setattr("audio2kar.reference.Reference.__init__", forbidden)
    monkeypatch.setattr("audio2kar.reference.read_kar", forbidden)
    path.write_bytes(b"not even a MIDI file")
    capsys.readouterr()
    assert run("convert", song, "--guide", "auto") == 0
    assert kar.read_bytes() == alone and guide_of(song) == alone_guide
    assert guide_of(song)["melody"] is None
    assert "Using the melody" not in capsys.readouterr().out


def test_automatic_guide_is_the_same_after_using_a_ready_made_melody(song, beats):
    """What the other mode leaves in the work folder does not reach the automatic one."""
    kar = song.parent / "Someone - Sine Song.kar"
    assert run("convert", song, "--guide", "auto") == 0
    alone, alone_guide = kar.read_bytes(), guide_of(song)
    path = ready_made(song)
    assert run("convert", song) == 0
    assert guide_of(song)["melody"] == path.name
    assert run("convert", song, "--guide", "auto") == 0
    assert kar.read_bytes() == alone and guide_of(song) == alone_guide


def test_automatic_guide_never_opens_the_file(song):
    """Watches every file that Python opens, in a process of its own."""
    path = ready_made(song)
    code = (
        "import sys; opened = []\n"
        "sys.addaudithook(lambda event, args: opened.append(str(args[0])) if event == 'open' else None)\n"
        "from audio2kar import cli, lyrics; lyrics.run_step = lambda *a: False\n"
        "try: cli.main(sys.argv[1:])\n"
        "except SystemExit as stop: assert not stop.code\n"
        "assert any('pitch.npz' in f for f in opened)\n"
        "print([f for f in opened if '(melody)' in f], 'audio2kar.reference' in sys.modules)"
    )
    command = [sys.executable, "-c", code, "convert", str(song), "--guide", "auto"]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stderr
    assert path.exists() and done.stdout.splitlines()[-1] == "[] False"


def test_automatic_guide_and_melody_do_not_go_together(song, capsys):
    assert run("convert", song, "--guide", "auto", "--melody", "x.kar") == 2
    assert "not allowed with" in capsys.readouterr().err


def test_automatic_mode_does_not_even_load_the_code_of_the_other():
    code = (
        "import sys, audio2kar.cli, audio2kar.convert, audio2kar.cleanup; print('audio2kar.reference' in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"


def test_cleaning_changes_only_the_melody(song, monkeypatch):
    kar = song.parent / "Someone - Sine Song.kar"
    assert run("convert", song) == 0
    tracks, syllables = read_kar(kar)
    monkeypatch.setattr(cleanup, "clean", lambda notes, voice: ([dict(n) for n in notes[:3]], {}))
    assert run("convert", song) == 0
    others, same_syllables = read_kar(kar)
    assert [len(t["notes"]) for t in others if t["name"] == "Melody"] == [3]
    assert [t for t in others if t["name"] != "Melody"] == [t for t in tracks if t["name"] != "Melody"]
    assert same_syllables == syllables


def test_guide_file_explains_each_note(song):
    assert run("convert", song) == 0
    guide = guide_of(song)
    assert [n["pitch"] for n in guide["notes"]] == MELODY and len(guide["before"]) == len(MELODY)
    assert [n["syllable"] for n in guide["notes"]] == list(range(8)) and {n["place"] for n in guide["notes"]} == {0}
    assert {"f0", "spread", "voiced", "loudness", "to_attack", "silence", "vibrato", "sure"} <= set(guide["notes"][0])


def test_rosvot_backend_preserves_notes_provenance_and_baseline(song, monkeypatch, capsys):
    baseline = song.parent / "baseline.kar"
    assert run("convert", song, "--guide", "auto", "--output", baseline) == 0
    before = baseline.read_bytes()

    def fake_rosvot(step, audio, folder):
        assert step == "rosvot" and audio == song
        automatic_notes(song, folder)
        return True

    monkeypatch.setattr("audio2kar.convert.run_step", fake_rosvot)
    candidate = song.parent / "candidate.kar"
    arguments = ("convert", song, "--guide", "auto", "--note-backend", "rosvot")
    assert run(*arguments, "--output", candidate) == 0
    tracks, _ = read_kar(candidate)
    notes = next(t["notes"] for t in tracks if t["name"] == "Melody")
    assert [n[2] for n in notes] == [p + 1 for p in MELODY]
    assert [n[1] - n[0] for n in notes] == pytest.approx([0.65] * 8, abs=0.002)
    assert baseline.read_bytes() == before
    saved = guide_of(song)
    assert saved["backend"] == "rosvot" and saved["melody"] is None
    assert saved["source"]["engine"] == "ROSVOT"
    assert len(saved["source"]["audio_sha256"]) == len(saved["source"]["midi_sha256"]) == 64
    assert saved["before"] == saved["notes"] and saved["changes"] == {}
    cached = song.parent / "cached.kar"

    def unexpected_step(*args):
        raise AssertionError("valid ROSVOT provenance should reuse the cache")

    monkeypatch.setattr("audio2kar.convert.run_step", unexpected_step)
    assert run(*arguments, "--output", cached) == 0
    assert "requires --guide auto" in run("convert", song, "--note-backend", "rosvot")
    assert run(*arguments, "--output", candidate) == 1
    assert "already exists" in capsys.readouterr().out


def test_blind_listening_uses_the_same_excerpt_and_exposes_coverage(song, tmp_path):
    kar = song.parent / "Someone - Sine Song.kar"
    assert run("convert", song, "--guide", "auto") == 0
    write_answers(tmp_path / "answers", song.stem, (True, False))
    second = tmp_path / "second"
    second.mkdir()
    shutil.copy(song, second / song.name)
    shutil.copy(kar, second / kar.name)
    shutil.copytree(tmp_path / "audio2kar-work", second / "audio2kar-work")
    out = tmp_path / "blind"
    evaluate.main(
        [
            "listen",
            str(tmp_path / "answers"),
            str(tmp_path),
            str(second),
            "--out",
            str(out),
            "--seconds",
            "4",
            "--clips",
            "1",
        ]
    )
    ratings = json.loads((out / "ratings.json").read_text(encoding="utf-8"))
    key = json.loads((out / "answer-key.json").read_text(encoding="utf-8"))
    assert len(ratings["clips"]) == 1 and ratings["clips"][0]["ratings"] == {"A": None, "B": None}
    assert {v["run"] for v in key["clips"][0]["runs"].values()} == {str(tmp_path), str(second)}
    a, _ = sf.read(out / "clip-001-A.flac")
    b, _ = sf.read(out / "clip-001-B.flac")
    assert np.array_equal(a, b) and np.max(np.abs(a)) > 0
    assert str(second) not in (out / "ratings.json").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        evaluate.main(["listen", str(tmp_path / "answers"), str(tmp_path), str(second), "--out", str(out)])


# ---------------------------------------------------------------- answers and scores
def write_answers(folder, name, approved=(True, True)):
    folder.mkdir(exist_ok=True)
    notes = [[i + 1.0, i + 1.8, p] for i, p in enumerate(MELODY)]
    lines = [
        {"text": "x", "start": part[0][0], "approved": ok, "sung": 1, "margin": 1, "notes": part}
        for part, ok in zip((notes[:4], notes[4:]), approved)
    ]
    data = {"song": name, "reviewed": "by the test", "lines": lines}
    (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def test_score_counts_only_the_approved_lines(song, tmp_path, capsys):
    assert run("convert", song, "--guide", "auto") == 0
    write_answers(tmp_path / "answers", song.stem, (True, False))
    evaluate.main(["score", str(tmp_path / "answers"), str(song.parent), "--json", str(tmp_path / "out.json")])
    result = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))[song.stem][0]
    assert result["notes"] == {"made": 4, "right": 4} and result["not_counted"] == 4
    assert result["lines"] == {"scored": 1, "total": 2}
    assert result["onset_pitch"]["f1"] == pytest.approx(100)
    assert result["kinds"]["correct"] == 4 and result["wrong_octave"] == 0
    assert "WARNING" not in capsys.readouterr().out


def test_score_refuses_a_guide_that_saw_a_melody(song, beats, tmp_path):
    ready_made(song)
    assert run("convert", song) == 0
    write_answers(tmp_path / "answers", song.stem)
    with pytest.raises(SystemExit, match="--guide auto"):
        evaluate.main(["score", str(tmp_path / "answers"), str(song.parent)])


def test_teach_keeps_the_answers_away_from_the_recordings(song, tmp_path):
    with pytest.raises(UserError, match="away from the recordings"):
        evaluate.teach(song, tmp_path / "x.kar", song.parent)


def test_teach_writes_answers_to_review(song, beats, tmp_path, capsys):
    path = ready_made(song)
    target = evaluate.teach(song, path, tmp_path / "answers")
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["song"] == song.stem and data["reviewed"] == "" and len(data["lines"]) == 2
    evaluate.read_answers(tmp_path / "answers")
    assert "nobody has reviewed" in capsys.readouterr().out


def test_tune_measures_each_song_with_the_choice_of_the_others(song, tmp_path, monkeypatch, capsys):
    other = song.with_name("Someone – Other Song.wav")
    shutil.copy(song, other)
    shutil.copytree(song.parent / "audio2kar-work" / song.stem, song.parent / "audio2kar-work" / other.stem)
    assert run("convert", song, other, "--guide", "auto") == 0
    for audio in (song, other):
        write_answers(tmp_path / "answers", audio.stem)
    monkeypatch.setattr(evaluate, "GRID", {"breath": (0.06, 0.1)})
    capsys.readouterr()
    evaluate.main(["tune", str(tmp_path / "answers"), str(song.parent)])
    out = capsys.readouterr().out
    assert out.count("100.0/100.0 -> 100.0/100.0") == 2 and "With all of them: Rules(" in out

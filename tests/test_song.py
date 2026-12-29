"""A whole song made of sine waves. The heavy models are not run: their results are put in the work folder."""

import json

import numpy as np
import pytest
import soundfile as sf

from audio2kar import cli
from audio2kar.karfile import lines_of, read_kar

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

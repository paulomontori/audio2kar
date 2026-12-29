import ast
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from audio2kar import backing, devices, evaluate, guide, lyrics, metrics
from audio2kar.common import HOP, SR, UserError, artist_and_title, collect_songs, frame, kar_name, plain


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Adele - Someone Like You.wav", ("Adele", "Someone Like You")),
        ("Tim Maia – Você.wav", ("Tim Maia", "Você")),
        ("Jay-Z - Song.mp3", ("Jay-Z", "Song")),
        ("Bob - Redemption Song (Official Music Video) [yv5xonFSC4c].wav", ("Bob", "Redemption Song")),
        ("Just a title.mp3", ("", "Just a title")),
    ],
)
def test_artist_and_title(name, expected):
    assert artist_and_title(name) == expected


def test_kar_name_has_no_forbidden_characters(tmp_path):
    assert kar_name(tmp_path / "AC_DC - What?.mp3") == "AC DC - What"


def test_plain():
    assert plain("Você,") == "voce"


def test_collect_songs(tmp_path):
    for name in ("b.mp3", "a.wav", "notes.txt"):
        (tmp_path / name).touch()
    assert [s.name for s in collect_songs([tmp_path])] == ["a.wav", "b.mp3"]
    with pytest.raises(UserError):
        collect_songs([tmp_path / "missing_folder", tmp_path][:0])


def test_read_lyrics(tmp_path):
    path = tmp_path / "song.txt"
    path.write_bytes("Você é linda\nSim !\n\n[Refrão]\nOutra vez".encode("cp1252"))
    words = lyrics.read_lyrics(path)
    assert [w["text"] for w in words] == ["Você", "é", "linda", "Sim !", "Outra", "vez"]
    assert [w["break"] for w in words] == ["\\", "", "", "/", "\\", ""]


def test_fit_places_words_that_were_not_heard():
    heard = [{"text": t, "start": s, "end": s + 0.4} for t, s in (("one", 1), ("two", 2), ("four", 4))]
    words = [{"text": t, "break": ""} for t in ("One", "two", "three", "four")]
    assert lyrics.fit(words, heard) == 0.75
    assert words[0]["start"] == 1 and words[3]["start"] == 4
    assert 2.4 <= words[2]["start"] < words[2]["end"] <= 4


def test_long_lines_are_split_at_the_capital_letter():
    text = "Eu quis dizer você não quis escutar Agora não peça não me faça promessas"
    heard = [{"text": t, "start": i, "end": i + 0.9, "line": 0} for i, t in enumerate(text.split())]
    words = lyrics.lyrics_from_heard(heard)
    assert [w["text"] for w in words if w["break"]] == ["Eu", "Agora"]


def test_hyphenation():
    assert guide.hyphenator("pt")("maluco") == ["ma", "lu", "co"]
    assert "".join(guide.hyphenator("en")("redemption")) == "redemption"


def voice(*notes):
    """Pitch and loudness of a perfect voice: (pitch or None, seconds)..."""
    midi = np.concatenate([np.full(frame(s), np.nan if p is None else float(p)) for p, s in notes])
    return midi, np.where(np.isfinite(midi), 1.0, 0.0)


def test_guide_follows_the_voice():
    midi, loudness = voice((60, 0.5), (62, 0.5), (None, 0.5), (64, 0.3), (65, 0.7))
    syllables = [{"start": 0.0, "end": 0.5}, {"start": 0.5, "end": 1.5}, {"start": 1.5, "end": 2.5}]
    notes, measured = guide.notes_of_syllables(syllables, midi, loudness)
    assert [n["pitch"] for n in notes] == [60, 62, 64, 65]
    assert measured == 1
    assert notes[1]["end"] == pytest.approx(1.0, abs=0.05)  # stops when the voice stops
    assert notes[3]["start"] == pytest.approx(1.8, abs=0.06)


def test_guide_without_voice():
    midi, loudness = voice((None, 2))
    with pytest.raises(UserError):
        guide.notes_of_syllables([{"start": 0.0, "end": 1.0}], midi, loudness + 0.1)


def test_note_between_two_goes_to_the_one_the_instruments_play():
    midi, _ = voice((60.5, 1.0))
    tracks = [{"name": "piano", "drums": False, "notes": [[i * 0.1, i * 0.1 + 0.1, 61, 90] for i in range(250)]}]
    notes = [{"start": 0.0, "end": 1.0, "pitch": 60}]
    assert guide.tune_to_instruments(notes, midi, tracks)
    assert notes[0]["pitch"] == 61


def test_arrange():
    tracks = [
        {"name": "piano", "program": 0, "drums": False, "notes": [[0, 2, 60, 90], [1, 3, 60, 200]]},
        {"name": "voice", "program": 52, "drums": False, "notes": [[0, 1, 70, 90]]},
        {"name": "Drums", "program": 0, "drums": True, "notes": [[0, 1, 36, 90]]},
    ]
    piano, drums = backing.arrange(tracks, transpose=2)
    assert piano["notes"] == [[0, 1, 62, 90], [1, 3, 62, 127]]  # no overlap on the same key
    assert drums["notes"] == [[0, 1, 36, 90]]  # drums are never transposed


def test_quiet_drums_are_made_up(tmp_path):
    measure = tmp_path / "drums.json"
    measure.write_text('{"db": -45.0}')
    assert not backing.has_drums(None, tmp_path)
    measure.write_text('{"db": -10.0}')
    assert backing.has_drums(None, tmp_path)


@pytest.mark.parametrize(
    ("card", "chip"),
    [
        ("AMD Radeon RX 6750 XT", "gfx1031"),
        ("AMD Radeon RX 6800", "gfx1030"),
        ("AMD Radeon RX 7900 XTX", "gfx1100"),
        ("AMD Radeon(TM) Graphics", None),
        ("NVIDIA GeForce RTX 4070", None),
    ],
)
def test_amd_chip(card, chip):
    assert devices.amd_chip([card]) == chip


def test_devices_fall_back_to_the_cpu(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIO2KAR_HOME", str(tmp_path))
    assert devices.devices() == [("CPU", sys.executable, "cpu")]
    settings = tmp_path / "gpu.json"
    settings.write_text("broken")
    assert len(devices.devices()) == 1
    settings.write_text(json.dumps({"python": str(tmp_path / "gone"), "mode": "cuda"}))
    assert len(devices.devices()) == 1
    settings.write_text(json.dumps({"python": sys.executable, "mode": "cuda"}))
    assert [d[0] for d in devices.devices()] == ["GPU", "CPU"]


def test_a_second_run_waits_for_the_first(tmp_path):
    env = dict(os.environ, AUDIO2KAR_HOME=str(tmp_path))
    code = "from audio2kar.devices import one_at_a_time as o\nwith o(): print('in', flush=True); input(); print('out')"
    options = {"env": env, "text": True, "stdin": subprocess.PIPE, "stdout": subprocess.PIPE}
    first = subprocess.Popen([sys.executable, "-c", code], **options)
    assert first.stdout.readline() == "in\n"
    second = subprocess.Popen([sys.executable, "-c", code], **options)
    assert second.stdout.readline().startswith("Another audio2kar is running")
    assert first.communicate("\n", timeout=60)[0] == "out\n"
    assert second.communicate("\n", timeout=60)[0] == "in\nout\n"


def test_worker_does_not_depend_on_the_package():
    tree = ast.parse(devices.WORKER.read_text(encoding="utf-8"))
    imported = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    imported += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [m for m in imported if m.startswith("audio2kar") or not m]


def test_a_failing_step_reports_it(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIO2KAR_HOME", str(tmp_path))
    assert not devices.run_step("instruments", tmp_path / "missing.wav", tmp_path)


def test_frame():
    assert frame(HOP / SR * 10) == 10


def test_repeated_verses_match_the_right_repetition():
    """The longest equal stretch is between other repetitions: taking it first would lose everything around it."""
    verse, chorus = "one two three four".split(), "la li lu le lo".split()
    words = [*verse, *chorus, "five", "six", *chorus, "end"]
    heard = [*verse, *chorus[:3], "xx", "yy", "five", "six", *chorus, "end"]
    pairs = lyrics.match_in_order(words, heard)
    assert [j for i, j in pairs if i < 4] == [0, 1, 2, 3]
    assert dict(pairs)[9] == 9 and dict(pairs)[10] == 10
    assert [dict(pairs)[i] for i in range(11, 17)] == list(range(11, 17))
    assert all(a[0] < b[0] and a[1] < b[1] for a, b in zip(pairs, pairs[1:]))
    assert lyrics.match_in_order([], heard) == [] and lyrics.match_in_order(words, []) == []


def test_two_words_heard_far_away_do_not_condemn_a_line():
    def line(heard):
        words = "never let a single word go by without me".split()
        out = [
            {"text": w, "start": 10 + 0.4 * i, "end": 10.4 + 0.4 * i, "confidence": 0.3} for i, w in enumerate(words)
        ]
        for w in out[-heard:]:
            w["heard"] = w["start"] + 40
        return out

    singing = np.ones(frame(30), dtype=bool)
    far = "far from what was heard"
    assert far not in lyrics.judge_lines([line(2)], singing)[0]
    assert far in lyrics.judge_lines([line(6)], singing)[0]


def test_each_kind_of_mistake_has_its_name():
    right = [[0, 1, 60], [2, 3, 62], [4, 5, 64], [6, 7, 65], [8, 8.5, 67], [8.5, 9, 67], [12, 13, 60], [15, 16, 69]]
    made = [
        [0, 1, 60],
        [2, 3.8, 62],
        [4, 5, 63],
        [6.2, 7, 65],
        [8, 9, 67],
        [10, 10.4, 61],
        [12, 12.4, 60],
        [12.4, 13, 60],
    ]
    of_made, of_right = metrics.classify(made, right)
    assert of_made == ["correct", "long", "wrong pitch", "late", "long", "extra", "short", "fragment"]
    assert of_right == ["correct", "long", "wrong pitch", "late", "long", "fused", "short", "missing"]


def test_notes_of_rejected_lines_do_not_count():
    lines = [
        {"start": 1, "approved": True, "notes": [[1, 2, 60], [2, 3, 62]]},
        {"start": 5, "approved": False, "notes": [[5, 6, 60]]},
        {"start": 8, "approved": False, "notes": []},
        {"start": 20, "approved": True, "notes": [[20, 21, 60]]},
    ]
    notes = [[t, t + 0.5, 60] for t in (0.6, 1, 2.9, 5.2, 9, 15, 19.8, 25)]
    assert evaluate.counted(notes, {"lines": lines}) == [True, True, True, False, False, False, True, False]


def test_doubled_notes_are_counted():
    right = [[0, 1, 60], [2, 2.5, 62], [2.5, 3, 62]]
    assert metrics.doubled([[0, 0.5, 60], [0.5, 1, 61], [2, 2.5, 62], [2.5, 3, 62]], right) == 1
    assert metrics.doubled([[0, 1, 60], [2, 3, 62]], right) == 0
    assert metrics.doubled([[8, 9, 60], [9, 10, 60]], right) == 0

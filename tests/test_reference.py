"""The ready-made melody and the lines the aligner got wrong, with made-up songs."""

import json

import mido
import numpy as np
import pytest

from audio2kar import lyrics, metrics, reference
from audio2kar.common import UserError, frame
from audio2kar.reference import Beats, Line, Voice, choose_shifts, fit_lines

BEAT = 0.5
TUNES = [[60, 62, 64, 65], [67, 65, 64, 60], [62, 66, 69, 71], [59, 64, 61, 68], [70, 63, 67, 60], [65, 61, 66, 72]]


def sing(notes, seconds):
    """A voice that sings exactly these notes: [start, end, pitch]."""
    midi, loudness = np.full(frame(seconds), np.nan), np.zeros(frame(seconds))
    for start, end, pitch in notes:
        midi[frame(start) : frame(end - 0.05)] = pitch
        loudness[frame(start) : frame(end - 0.05)] = 1.0
    return midi, loudness


def song(shifts, estimates=None, tunes=TUNES, apart=8, untrusted=()):
    """Lines of four notes, one per beat, every so many beats; the voice sings each one at its shift."""
    lines, sung = [], []
    for i, shift in enumerate(shifts):
        tune = tunes[i % len(tunes)]
        start = 4 + i * apart
        notes = [[start + k, start + k + 0.9, p] for k, p in enumerate(tune)]
        measured = shift if estimates is None else estimates[i]
        lines.append(Line(notes, [(n[0], n[0] + measured) for n in notes], i not in untrusted))
        sung += [[(a + shift) * BEAT, (b + shift) * BEAT, p] for a, b, p in notes]
    seconds = max(n[1] for n in sung) + 4
    return lines, Beats(np.arange(0, seconds, BEAT)), Voice(*sing(sung, seconds))


def shifts_of(lines):
    return [round(x.shift, 2) for x in lines]


# ---------------------------------------------------------------- shifts
def test_unsure_line_follows_the_voice_and_its_neighbours():
    lines, beats, voice = song([2] * 6, [2, 2, 2, 9, 2, 2], untrusted={3})
    assert fit_lines(lines, beats, voice) == 0
    assert shifts_of(lines) == [2] * 6


def test_three_squeezed_lines_go_back_to_their_places():
    lines, beats, voice = song([2] * 6, [2, 2, -1, -6, -11, 2], untrusted={2, 3, 4})
    fit_lines(lines, beats, voice)
    assert shifts_of(lines) == [2] * 6
    assert all(x.sung == 1 for x in lines)


def test_constant_shift_survives_noisy_estimates():
    noise = [0.1, -0.15, 0.2, 0.05, -0.2, 0.1]
    lines, beats, voice = song([3] * 6, [3 + d for d in noise])
    fit_lines(lines, beats, voice)
    assert shifts_of(lines) == pytest.approx([3] * 6, abs=0.13)
    assert np.ptp(shifts_of(lines)) == 0


def test_a_real_change_is_allowed():
    real = [2, 2, 2, 6, 6, 6]
    lines, beats, voice = song(real)
    fit_lines(lines, beats, voice)
    assert shifts_of(lines) == real


def test_continuity_decides_between_equal_places():
    options, costs = [[0.0, 4.0]] * 3, [[0.0, 1.0], [0.3, 0.3], [0.0, 1.0]]
    shifts, margins = choose_shifts(options, costs)
    assert shifts == [0.0, 0.0, 0.0]
    assert margins[1] > 0.5  # the line alone could not tell, the song can
    # and in a song: the third line is sung in two places, and the estimate points at the wrong one
    lines, beats, voice = song([2] * 6, [2, 2, 6, 2, 2, 2], untrusted={2}, apart=12)
    again = [[(a + 6) * BEAT, (b + 6) * BEAT, p] for a, b, p in lines[2].notes]
    for start, end, pitch in again:
        voice.midi[frame(start) : frame(end - 0.05)] = pitch
        voice.singing[frame(start) : frame(end - 0.05)] = True
    fit_lines(lines, beats, voice)
    assert shifts_of(lines) == [2] * 6


def test_a_repeated_tune_does_not_pull_lines_the_aligner_is_sure_of():
    """The last two lines come back 40 beats later. The same tune is also sung right after the first ones."""
    lines, beats, voice = song([2, 2, 2, 2, 42, 42])
    for x in lines[4:]:
        for a, b, p in x.notes:
            voice.midi[frame((a + 2) * BEAT) : frame((b + 2) * BEAT - 0.05)] = p
            voice.singing[frame((a + 2) * BEAT) : frame((b + 2) * BEAT - 0.05)] = True
    fit_lines(lines, beats, voice)
    assert shifts_of(lines) == [2, 2, 2, 2, 42, 42]


def test_lines_never_go_before_the_one_above():
    spans = [(0, 4), (8, 12)]
    shifts, _ = choose_shifts([[0.0], [-8.0, 1.0]], [[0.0], [0.0, 0.8]], spans)
    assert shifts == [0.0, 1.0]


def test_a_long_solo_between_lines():
    lines, beats, voice = song([2, 2, 2, 34, 34, 34])
    fit_lines(lines, beats, voice)
    assert shifts_of(lines) == [2, 2, 2, 34, 34, 34]


# ---------------------------------------------------------------- the ready-made file
WORDS = [["la", "mi", "so", "fa"], ["do", "re", "si", "na"], ["bo", "ca", "lu", "pe"], ["vi", "to", "za", "gu"]]


def write_song(path, lines=WORDS, first=2, apart=8, up=0, melody=True):
    """A .kar at 120 bpm, one word per beat."""
    midi = mido.MidiFile(ticks_per_beat=480, charset="cp1252")
    words, notes = mido.MidiTrack(), mido.MidiTrack()
    now = [0, 0]

    def add(track, tick, message):
        track.append(message.copy(time=tick - now[track is notes]))
        now[track is notes] = tick

    for i, line in enumerate(lines):
        for k, word in enumerate(line):
            tick = 480 * (first + i * apart + k)
            add(words, tick, mido.MetaMessage("text", text=("/" if k == 0 else " ") + word))
            add(notes, tick, mido.Message("note_on", note=TUNES[i][k] + up, velocity=90))
            add(notes, tick + 200, mido.Message("note_off", note=TUNES[i][k] + up))
    midi.tracks += [words, notes] if melody else [words]
    midi.save(path)


@pytest.fixture
def recording(tmp_path, monkeypatch):
    """The same song, 3 beats later, with the last but one line timed wrong by the aligner."""
    sung = [[(5 + i * 8 + k) * BEAT, (5.9 + i * 8 + k) * BEAT, TUNES[i][k]] for i in range(4) for k in range(4)]
    midi, loudness = sing(sung, 25)
    monkeypatch.setattr(reference, "find_beats", lambda *a: Beats(np.arange(0, 25, BEAT)))
    words = []
    for i, line in enumerate(WORDS):
        for k, text in enumerate(line):
            start = (5 + i * 8 + k) * BEAT if i != 2 else 9.0 + 0.06 * k
            words.append({"text": text, "break": "/" if k == 0 else "", "start": start, "end": start + 0.4})
    write_song(tmp_path / "ready.kar", up=12)
    return tmp_path / "ready.kar", words, [True, True, False, True], midi, loudness


def test_notes_and_words_share_the_same_times(recording):
    path, words, *rest = recording
    ready = reference.Reference(path, words, *rest, None, None)
    ready.time_words()
    guide = ready.guide([])
    assert ready.used == [True] * 4
    assert [w["start"] for w in words] == pytest.approx([(5 + i * 8 + k) * BEAT for i in range(4) for k in range(4)])
    assert [n["start"] for n in guide] == pytest.approx([w["start"] for w in words])


def test_order_and_pitches_are_kept(recording):
    path, words, *rest = recording
    ready = reference.Reference(path, words, *rest, None, None)
    invented = [{"start": 3.1, "end": 3.2, "pitch": 40}]  # the automatic guide does not fill the gaps
    guide = ready.guide(invented)
    assert ready.key == -12
    assert [n["pitch"] for n in guide] == [p for tune in TUNES[:4] for p in tune]
    assert all(a["end"] <= b["start"] for a, b in zip(guide, guide[1:]))
    assert guide[0]["end"] - guide[0]["start"] > 0.4  # held while the voice sings, though the file has 0.2 s


def test_a_line_that_is_not_sung_keeps_the_automatic_notes(recording):
    path, words, trusted, midi, loudness = recording
    a, b = frame(14.4), frame(16.6)  # the last line: the singer does something else there
    midi[a:b] = np.repeat([50.0, 56, 51, 57], (b - a) // 4 + 1)[: b - a]
    ready = reference.Reference(path, words, trusted, midi, loudness, None, None)
    assert ready.used == [True, True, True, False]
    automatic = [{"start": words[12]["start"], "end": words[12]["start"] + 0.3, "pitch": 50}]
    assert [n["pitch"] for n in ready.guide(automatic)][-1] == 50


def test_bad_files_are_explained(recording, tmp_path):
    _, words, *rest = recording
    (tmp_path / "junk.kar").write_bytes(b"not midi at all")
    write_song(tmp_path / "silent.kar", melody=False)
    write_song(tmp_path / "other.kar", [["xx", "yy", "ww", "kk"]] * 4)
    for name, problem in (("junk", "damaged"), ("silent", "melody"), ("other", "too different")):
        with pytest.raises(UserError, match=problem):
            reference.Reference(tmp_path / f"{name}.kar", words, *rest, None, None)


def test_read_words_with_the_space_on_either_side():
    for syllables in (["\\Can", "ta", " co", "mi", "go"], ["\\Can", "ta ", "co", "mi", "go "]):
        words = reference.read_words([(i * 0.5, s) for i, s in enumerate(syllables)])
        assert [(w["text"], w["start"], len(w["letters"])) for w in words] == [("Canta", 0, 5), ("comigo", 1, 6)]


# ---------------------------------------------------------------- lines the aligner got wrong
def aligned_lines(starts, length=2.0, confidence=0.8):
    words = []
    for i, start in enumerate(starts):
        long = length[i] if isinstance(length, list) else length
        for k in range(4):
            t = start + long * k / 4
            word = {"text": "cantar", "break": "/" if k == 0 else "", "start": t, "end": t + long / 4}
            word["letters"] = [t + long / 4 * q / 6 for q in range(6)]
            word["confidence"] = confidence[i] if isinstance(confidence, list) else confidence
            words.append(word)
    return words


def voice_during(spans, seconds):
    singing = np.zeros(frame(seconds), bool)
    for a, b in spans:
        singing[frame(a) : frame(b)] = True
    return singing


def test_good_lines_are_not_rejected():
    words = aligned_lines([0, 3, 6, 9])
    reasons = lyrics.judge_lines(lyrics.lines_of_words(words), voice_during([(0, 12)], 12))
    assert not any(map(lyrics.rejected, reasons))


def test_squeezed_and_unsure_lines_are_rejected():
    words = aligned_lines([0, 3, 6, 6.5, 7, 15], [2, 2, 0.4, 0.4, 0.4, 2], [0.8, 0.9, 0.1, 0.3, 0.1, 0.8])
    reasons = lyrics.judge_lines(lyrics.lines_of_words(words), voice_during([(0, 5), (6, 14.5), (15, 17)], 18))
    assert [lyrics.rejected(r) for r in reasons] == [False, False, True, True, True, False]
    assert "rushed" in reasons[2]


def test_unsure_is_not_the_same_as_misplaced():
    words = aligned_lines([0, 3, 6, 9], confidence=[0.8, 0.8, 0.1, 0.8])
    singing = voice_during([(0, 12)], 12)
    unsure = lyrics.judge_lines(lyrics.lines_of_words(words), singing)[2]
    assert lyrics.rejected(unsure) and not lyrics.misplaced(unsure)
    for w in words[8:12]:  # and if Whisper heard the same words there, the line is right
        w["heard"] = w["start"] + 0.2
    assert not lyrics.judge_lines(lyrics.lines_of_words(words), singing)[2]


def test_repair_only_touches_the_misplaced_lines(tmp_path, monkeypatch):
    words = aligned_lines([0, 3, 6, 6.5, 15], [2, 2, 0.4, 0.4, 2], [0.8, 0.8, 0.1, 0.1, 0.8])
    before = [dict(w) for w in words]
    singing = voice_during([(0, 5), (7, 9), (11, 13), (15, 17)], 18)
    reasons = lyrics.judge_lines(lyrics.lines_of_words(words), singing)

    def aligner(step, audio, folder):  # finds the first rejected line and not the second
        assert step == "realign"
        windows = json.loads((folder / "windows.json").read_text(encoding="utf-8"))
        assert len(windows) == 2 and all(5 < a < b <= 15 for a, b, _ in windows)
        found = [[0.9, [7 + k / 2 + q / 12 for q in range(6)]] for k in range(4)]
        times = [found, [None] * 4]
        (folder / "realigned.json").write_text(json.dumps({"windows": windows, "times": times}), encoding="utf-8")
        return True

    monkeypatch.setattr(lyrics, "run_step", aligner)
    guesses = lyrics.repair(words, reasons, singing, None, tmp_path)
    assert [w["start"] for w in words[:8]] == [w["start"] for w in before[:8]]
    assert [w["start"] for w in words[16:]] == [w["start"] for w in before[16:]]
    assert [w["start"] for w in words[8:12]] == [7, 7.5, 8, 8.5]
    assert len(guesses) == 1 and 10.5 < words[12]["start"] < 12  # spread along the voice, not over the other lines
    assert all(a["start"] < b["start"] for a, b in zip(words, words[1:]))


def test_repair_without_an_aligner_still_undoes_the_squeeze(tmp_path, monkeypatch):
    monkeypatch.setattr(lyrics, "run_step", lambda *a: False)
    words = aligned_lines([0, 3, 6, 6.3, 6.6, 15], [2, 2, 0.2, 0.2, 0.2, 2], [0.8, 0.8, 0.1, 0.1, 0.1, 0.8])
    singing = voice_during([(0, 5), (6, 8), (9, 11), (12, 14), (15, 17)], 18)
    reasons = lyrics.judge_lines(lyrics.lines_of_words(words), singing)
    lyrics.repair(words, reasons, singing, None, tmp_path)
    assert [words[i]["start"] for i in (8, 12, 16)] == pytest.approx([6, 9, 12], abs=0.3)


def test_repair_keeps_a_possible_place_unless_the_new_one_is_better(tmp_path, monkeypatch):
    """The third line is in silence and the aligner was unsure, but it has a normal length."""
    singing = voice_during([(0, 5), (8.5, 10.5), (15, 17)], 18)

    def answer(confidence):
        def aligner(step, audio, folder):
            windows = json.loads((folder / "windows.json").read_text(encoding="utf-8"))
            found = [[confidence, [8.5 + k / 2 + q / 12 for q in range(6)]] for k in range(4)]
            (folder / "realigned.json").write_text(json.dumps({"windows": windows, "times": [found]}), encoding="utf-8")
            return True

        return aligner

    for confidence, start in ((0.2, 6.0), (0.9, 8.5)):
        words = aligned_lines([0, 3, 6, 15], [2, 2, 2, 2], [0.8, 0.8, 0.15, 0.8])
        reasons = lyrics.judge_lines(lyrics.lines_of_words(words), singing)
        assert lyrics.misplaced(reasons[2])
        monkeypatch.setattr(lyrics, "run_step", answer(confidence))
        (tmp_path / "realigned.json").unlink(missing_ok=True)
        assert lyrics.repair(words, reasons, singing, None, tmp_path) == []
        assert words[8]["start"] == start


def test_fit_does_not_trust_other_words():
    ours = [{"text": t, "break": ""} for t in ("agora", "não", "peça", "promessas")]
    heard = [
        {"text": t, "start": float(i), "end": i + 0.5} for i, t in enumerate(("agora", "seus", "peca", "promessa"))
    ]
    assert lyrics.fit(ours, heard) == 0.75
    assert ["heard" in w for w in ours] == [True, False, True, True]
    assert ours[1]["start"] == 1.0  # still a guess, better than nothing


# ---------------------------------------------------------------- metrics
def test_metrics():
    right = [[i, i + 0.8, 60 + i % 5] for i in range(40)]
    perfect = metrics.compare(right, right)
    assert perfect["onset_pitch"]["f1"] == perfect["onset_pitch_offset"]["f1"] == pytest.approx(100)
    assert perfect["extra"] == perfect["missing"] == perfect["merged"] == perfect["lost_sections"] == 0

    late = [[a + (3.3 if 20 <= a < 30 else 0), b + (3.3 if 20 <= a < 30 else 0), p] for a, b, p in right]
    lost = metrics.compare(late, right)
    assert lost["lost_sections"] >= 25 and lost["worst_section"]["start"] == 20

    long = metrics.compare([[0, 2, 60]], [[0, 0.9, 60], [1, 2, 60]])
    assert long["merged"] == 1 and long["missing"] == 1 and long["onset_pitch"]["precision"] == 100
    short = metrics.compare([[0, 0.9, 60], [1, 2, 60]], [[0, 2, 60]])
    assert short["fragmented"] == 1 and short["extra"] == 1 and short["onset_pitch"]["recall"] == 100


def test_squeezed_lines():
    syllables = []
    for i, length in enumerate((2, 2, 0.4, 2)):
        syllables += [(i * 5 + length * k / 4, ("/" if k == 0 else " ") + "la") for k in range(5)]
    assert metrics.squeezed_lines(syllables) == [10]

"""The cleaning of the automatic guide, one situation at a time, with a made-up voice."""

import copy

import numpy as np
import pytest

from audio2kar import guide
from audio2kar.cleanup import Rules, clean
from audio2kar.common import frame
from audio2kar.voice import SECONDS, Voice, describe

LONG = 12.0  # seconds of every made-up voice


def sing(*parts, seconds=LONG):
    """A voice from (start, end, pitch[, "tied"]). The pitch may be a function of the time, or None if there is none.

    Each part attacks and fades in 30 ms, like a syllable. A tied one goes on from the part before without any attack.
    """
    midi, loudness = np.full(frame(seconds), np.nan), np.zeros(frame(seconds))
    tied = {part[0] for part in parts if len(part) == 4}
    for start, end, pitch, *_ in parts:
        a, b = frame(start), frame(end)
        t = np.arange(a, b) * SECONDS
        if pitch is not None:
            midi[a:b] = pitch(t) if callable(pitch) else pitch
        rise = 1 if start in tied else np.clip((t - start + SECONDS) / 0.03, 0, 1)
        fall = 1 if end in tied else np.clip((end - t) / 0.03, 0, 1)
        loudness[a:b] = np.minimum(rise, fall)
    return midi, loudness


def note(start, end, pitch, syllable=0, place=0, sure=0.9):
    return {"start": start, "end": end, "pitch": pitch, "syllable": syllable, "place": place, "sure": sure}


def cleaned(notes, sung, rules=Rules()):
    return clean(notes, Voice(*sung), rules)


def short(notes):
    return [(round(n["start"], 1), round(n["end"], 1), n["pitch"]) for n in notes]


def syllable(start, end, **more):
    return {"text": "la", "break": "", "new_word": True, "sure": 0.9, "start": start, "end": end, **more}


# ---------------------------------------------------------------- extra notes
def wobble(t):
    return 60.5 + 0.8 * np.sin(2 * np.pi * 5.5 * t)


def test_vibrato_does_not_become_several_notes():
    sung = sing((1, 3, wobble))
    assert Voice(*sung).vibrato(1, 3) > 1
    notes, _ = guide.notes_of_syllables([syllable(1, 3)], *sung)
    assert len(clean(notes, Voice(*sung))[0]) == 1
    # even if they had been split: an attack nearby or a long piece does not make a new note out of a vibrato
    notes, changes = cleaned([note(1, 1.6, 60), note(1.6, 2.2, 61, place=1), note(2.2, 3, 60, place=2)], sung)
    assert short(notes) == [(1.0, 3.0, 60)]
    assert changes["joined, same syllable"] == 2


def test_short_weak_ornament_joins_its_syllable():
    sung = sing((1, 1.6, 60), (1.6, 1.85, 62, "tied"), (1.85, 2.4, 60, "tied"))
    notes, _ = cleaned([note(1, 1.6, 60), note(1.6, 1.85, 62, place=1), note(1.85, 2.4, 60, place=2)], sung)
    assert short(notes) == [(1.0, 2.4, 60)]  # and the note that goes on after it is still the same one


def test_short_note_with_an_attack_stays():
    sung = sing((1, 1.6, 60), (1.62, 1.85, 64), (1.87, 2.4, 60))
    given = [note(1, 1.6, 60), note(1.62, 1.85, 64, place=1), note(1.87, 2.4, 60, place=2)]
    notes, changes = cleaned(given, sung)
    assert [n["pitch"] for n in notes] == [60, 64, 60]
    assert not changes["joined, same syllable"]


def test_quick_syllables_are_never_joined_or_dropped():
    pitches = [60, 62, 64, 62, 60, 59]
    sung = sing(*[(1 + 0.12 * i, 1 + 0.12 * (i + 1), p) for i, p in enumerate(pitches)])
    notes, _ = cleaned([note(1 + 0.12 * i, 1 + 0.12 * (i + 1), p, i) for i, p in enumerate(pitches)], sung)
    assert [n["pitch"] for n in notes] == pitches


def test_a_real_second_note_in_the_syllable_stays():
    sung = sing((1, 1.6, 60), (1.6, 2.4, 64, "tied"))
    notes, _ = cleaned([note(1, 1.6, 60), note(1.6, 2.4, 64, place=1)], sung)
    assert short(notes) == [(1.0, 1.6, 60), (1.6, 2.4, 64)]


def test_syllable_without_any_voice_has_no_note():
    sung = sing((1, 1.5, 60), (3, 3.5, 62))
    notes, changes = cleaned([note(1, 1.5, 60, 0), note(2, 2.4, 60, 1), note(3, 3.5, 62, 2)], sung)
    assert short(notes) == [(1.0, 1.5, 60), (3.0, 3.5, 62)]
    assert changes["dropped, no voice"] == 1


# ---------------------------------------------------------------- repeated notes
def test_two_syllables_on_the_same_pitch_stay_apart():
    sung = sing((1, 1.5, 60), (1.5, 2, 60))
    notes, _ = cleaned([note(1, 1.5, 60, 0), note(1.5, 2, 60, 1)], sung)
    assert len(notes) == 2 and notes[1]["start"] == 1.5
    assert 0.05 <= notes[1]["start"] - notes[0]["end"] <= 0.13


def test_quick_repeated_notes_keep_most_of_their_length():
    sung = sing((1, 1.2, 60), (1.2, 1.4, 60))
    notes, _ = cleaned([note(1, 1.2, 60, 0), note(1.2, 1.4, 60, 1)], sung)
    assert notes[0]["end"] - notes[0]["start"] >= 0.15 - 1e-9


def test_held_syllable_is_not_split_when_the_loudness_changes():
    midi, loudness = sing((1, 4, 60))
    t = np.arange(len(loudness)) * SECONDS
    loudness = loudness * (0.75 + 0.25 * np.sin(2 * np.pi * 1.5 * t))
    notes, _ = guide.notes_of_syllables([syllable(1, 4)], midi, loudness)
    assert short(clean(notes, Voice(midi, loudness))[0]) == [(1.0, 4.0, 60)]


# ---------------------------------------------------------------- small changes of the voice
def test_pitch_that_the_voice_only_passes_through_is_not_another_note():
    """The syllable begins two semitones below and goes up to the note, near an attack."""
    sung = sing((1, 1.25, lambda t: 57 + 12 * (t - 1)), (1.25, 2, 60, "tied"))
    notes, changes = cleaned([note(1, 1.25, 58), note(1.25, 2, 60, place=1)], sung)
    assert short(notes) == [(1.0, 2.0, 60)] and changes["joined, same syllable"] == 1


def test_small_step_where_the_voice_settles_twice_stays():
    sung = sing((1, 1.4, 60), (1.4, 2.4, 62, "tied"))
    notes, _ = cleaned([note(1, 1.4, 60), note(1.4, 2.4, 62, place=1)], sung)
    assert [n["pitch"] for n in notes] == [60, 62]


@pytest.mark.parametrize(
    "sung",
    [
        [(1, 1.2, lambda t: 56 + 20 * (t - 1)), (1.2, 2.2, 60, "tied")],  # slides up to the note
        [(1, 1.2, 60), (1.2, 2.2, 60, "tied")],  # "que eu": the same pitch without an attack
        [(1, 1.2, 57), (1.2, 2.2, 60, "tied")],
    ],
)
def test_a_sung_syllable_never_loses_its_note(sung):
    """Joining the syllables that the voice ties was tried, and erased more right notes than doubled ones."""
    pitch = 58 if callable(sung[0][2]) else sung[0][2]
    notes, _ = cleaned([note(1, 1.2, pitch, 0), note(1.2, 2.2, 60, 1)], sing(*sung))
    assert [(n["syllable"], n["pitch"]) for n in notes] == [(0, pitch), (1, 60)]


# ---------------------------------------------------------------- length
def test_note_ends_where_the_voice_stops():
    sung = sing((1, 1.8, 60), (3, 3.5, 62))
    notes, changes = cleaned([note(1, 3, 60, 0), note(3, 3.5, 62, 1)], sung)
    assert notes[0]["end"] == pytest.approx(1.8, abs=0.05)
    assert changes["ended at a silence"] == 1


def test_a_consonant_does_not_end_the_note():
    sung = sing((1, 1.4, 60), (1.5, 2, 60))
    notes, changes = cleaned([note(1, 2, 60)], sung)
    assert short(notes) == [(1.0, 2.0, 60)] and not changes


def test_note_is_held_up_to_the_next_attack_while_the_voice_stays():
    sung = sing((1, 2, 60), (2, 2.5, 64))
    notes, changes = cleaned([note(1, 1.5, 60, 0), note(2, 2.5, 64, 1)], sung)
    assert 1.9 <= notes[0]["end"] <= notes[1]["start"]
    assert changes["held longer"] == 1


def test_note_does_not_cross_an_instrumental_stretch():
    sung = sing((1, 2, 60), (8, 9, 60))
    notes, _ = cleaned([note(1, 1.7, 60, 0), note(8, 9, 60, 1)], sung)
    assert notes[0]["end"] == pytest.approx(2, abs=0.05)
    assert notes[1]["start"] == 8


def test_border_goes_to_where_the_pitch_changes():
    sung = sing((1, 1.5, 60), (1.5, 2, 64, "tied"))
    notes, _ = cleaned([note(1, 1.46, 60, 0), note(1.46, 2, 64, 1)], sung)
    assert notes[1]["start"] == pytest.approx(1.5, abs=0.02)
    assert notes[0]["end"] <= notes[1]["start"]
    far, _ = cleaned([note(1, 1.3, 60, 0), note(1.3, 2, 64, 1)], sung)
    assert far[1]["start"] <= 1.36  # too far: it is not the place of a border that must change


# ---------------------------------------------------------------- pitch
def test_spurious_octave_jump_stays_corrected():
    """The detector took a third of a short note an octave up: the guide, which moved it down, is right."""
    sung = sing((1, 1.5, 60), (1.5, 1.6, 74), (1.6, 1.8, None), (1.8, 2.3, 60))
    notes, _ = cleaned([note(1, 1.5, 60, 0), note(1.5, 1.8, 62, 1), note(1.8, 2.3, 60, 2)], sung)
    assert [n["pitch"] for n in notes] == [60, 62, 60]


def test_a_real_steady_octave_is_kept():
    sung = sing((1, 1.5, 60), (1.5, 2.3, 72), (2.3, 2.8, 70))
    given = [note(1, 1.5, 60, 0), note(1.5, 2.3, 60, 1), note(2.3, 2.8, 70, 2)]  # the guide had brought it down
    notes, changes = cleaned(given, sung)
    assert [n["pitch"] for n in notes] == [60, 72, 70]
    assert changes["octave as sung"] == 1


def test_steady_note_far_from_both_neighbours_is_a_mistake_of_the_detector():
    """The voice after it is only heard for a moment, so that note stays low, and nothing is left near the high one."""
    sung = sing((1, 1.5, 60), (1.5, 2, 79), (2, 2.15, 68), (2.15, 2.5, None))
    notes, changes = cleaned([note(1, 1.5, 60, 0), note(1.5, 2, 55, 1), note(2, 2.5, 59, 2)], sung)
    assert [n["pitch"] for n in notes] == [60, 55, 59] and not changes["octave as sung"]


def test_steady_note_out_of_the_scale_is_not_changed():
    sung = sing((1, 1.5, 60), (1.5, 2.3, 61), (2.3, 2.8, 62))
    given = [note(1, 1.5, 60, 0), note(1.5, 2.3, 61, 1), note(2.3, 2.8, 62, 2)]
    assert [n["pitch"] for n in cleaned(given, sung)[0]] == [60, 61, 62]


# ---------------------------------------------------------------- when in doubt
def test_voice_without_pitch_keeps_one_note_per_syllable():
    """Whispered or hoarse: there is a voice, but no pitch. The notes copied from the neighbours stay."""
    sung = sing((1, 1.5, 60), (1.5, 2, None), (2, 2.5, 62))
    given = [note(1, 1.5, 60, 0), note(1.5, 2, 61, 1), note(2, 2.5, 62, 2)]
    assert [n["pitch"] for n in cleaned(given, sung)[0]] == [60, 61, 62]


def test_unstable_pitch_gets_one_note_per_syllable():
    """The detector jumps all the time: nothing there supports a second note, even near an attack."""
    jumps = np.random.default_rng(0).uniform(57, 63, frame(LONG))
    sung = sing((1, 1.4, lambda t: jumps[: len(t)]), (1.4, 1.8, lambda t: jumps[-len(t) :]), (2, 2.5, 60))
    given = [note(1, 1.4, 59, 0), note(1.4, 1.8, 61, 0, 1), note(2, 2.5, 60, 1)]
    notes, _ = cleaned(given, sung)
    assert [n["syllable"] for n in notes] == [0, 1]


def test_song_without_any_measured_voice_is_left_alone():
    given = [note(1, 1.5, 60, 0), note(1.5, 2, 61, 1)]
    silence = np.full(frame(LONG), np.nan), np.zeros(frame(LONG))
    assert [n["pitch"] for n in cleaned(given, silence)[0]] == [60, 61]
    assert cleaned([], silence)[0] == []


def test_unsure_line_gets_one_note_per_syllable():
    sung = sing((1, 1.6, 60), (1.6, 2.4, 64, "tied"), (2.4, 3, 62))

    def given(sure):
        return [note(1, 1.6, 60, 0, 0, sure), note(1.6, 2.4, 64, 0, 1, sure), note(2.4, 3, 62, 1, 0, sure)]

    notes, _ = cleaned(given(0.05), sung)
    assert short(notes) == [(1.0, 2.4, 64), (2.4, 3.0, 62)]  # the longest of the two
    assert len(cleaned(given(0.9), sung)[0]) == 3
    assert len(cleaned(given(None), sung)[0]) == 3  # no aligner: nothing to be unsure about


def test_clear_song_does_not_change():
    pitches = [60, 62, 64, 65, 67, 65]
    sung = sing(*[(1 + i, 1.8 + i, p) for i, p in enumerate(pitches)])
    given = [note(1 + i, 1.8 + i, p, i) for i, p in enumerate(pitches)]
    original = copy.deepcopy(given)
    notes, changes = cleaned(given, sung)
    assert notes == given == original and not changes


# ---------------------------------------------------------------- features
def test_describe_tells_what_the_voice_does():
    sung = sing((1, 2, 60), (2.5, 3.5, wobble))
    held, shaky = describe([note(1, 2, 60, 0), note(2.5, 3.5, 60, 1)], Voice(*sung))
    assert held["f0"] == 60 and held["spread"] == 0 and held["voiced"] > 0.95 and held["vibrato"] == 0
    assert held["gap"] == pytest.approx(0.5) and held["to_next"] == 0 and held["from_previous"] is None
    assert held["to_attack"] <= 0.03 and held["sure"] == 0.9 and held["syllable"] == 0
    assert shaky["vibrato"] > 1 and shaky["to_next"] is None
    nothing = describe([note(5, 5.5, 60)], Voice(*sung))[0]
    assert nothing["f0"] is None and nothing["voiced"] == 0 and nothing["silence"] == pytest.approx(0.5, abs=0.02)

"""From a recording to a .kar file.

The guide has two modes. The automatic one uses only the recording and the lyrics, and is what every new song needs. The
other one takes the melody of a ready-made .kar: it serves to finish a song that has one, and to make the answers that
the automatic guide is measured against (audio2kar.evaluate). The automatic mode never opens such a file.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audio2kar import backing, cleanup, guide, lyrics
from audio2kar.common import AUDIO_SUFFIXES, UserError, artist_and_title, kar_name, log, plain, safe_name, work_folder
from audio2kar.devices import run_step
from audio2kar.karfile import write_kar
from audio2kar.voice import Voice, describe


def separate(audio, folder):
    vocals, music = folder / "vocals.wav", folder / "backing.wav"
    if vocals.exists() and music.exists():
        log("1/5 Voice already separated, reusing it.")
        return vocals, music
    log("1/5 Separating the voice from the backing...")
    if not run_step("separate", audio, folder):
        raise UserError("Could not separate the voice. See the error message above.")
    return vocals, music


def check_audio(audio):
    if not audio.exists():
        raise UserError(f"File not found: {audio}")
    if audio.suffix.lower() not in AUDIO_SUFFIXES:
        raise UserError("Use a WAV, FLAC, MP3 or OGG file.")


def find_reference(audio, options):
    """The ready-made .kar whose melody to use: the one asked for or "Name (melody).kar" next to the recording.

    With --guide auto there is never one: the folder is not even looked at.
    """
    if options.guide == "auto":
        return None
    path = Path(options.melody) if options.melody else audio.with_name(audio.stem + " (melody).kar")
    if path.exists():
        return path
    if options.melody:
        raise UserError(f"Melody file not found: {path}")
    return None


@dataclass
class Listened:
    """What was found out about a recording before deciding any note. Nothing here comes from a ready-made melody."""

    music: Path
    lyrics_file: Path
    by_ear: bool  # the lyrics were written by audio2kar
    language: str
    heard: list
    words: list
    lines: list  # the same words, by line
    reasons: list  # what is suspicious about the times of each line
    midi: np.ndarray
    loudness: np.ndarray
    singing: np.ndarray


def listen(audio, options, folder):
    """Separates the voice, finds the time of each word and measures the pitch."""
    vocals, music = separate(audio, folder)
    heard, language = lyrics.transcribe(vocals, folder, options.language, options.model)
    lyrics_file = Path(options.lyrics) if options.lyrics else audio.with_suffix(".txt")
    if options.lyrics and not lyrics_file.exists():
        raise UserError(f"Lyrics file not found: {lyrics_file}")
    by_ear = not lyrics_file.exists()
    if by_ear:
        words = lyrics.lyrics_from_heard(heard)
        lyrics.save_draft(words, lyrics_file)
    else:
        words = lyrics.read_lyrics(lyrics_file)
        matched = lyrics.fit(words, heard)
        log(f"    Lyrics: {matched:.0%} of the words placed by what was heard.")
        if matched < 0.6:
            log("    WARNING: poor match. Are these the lyrics of this recording, with every chorus written out?")
    aligned = lyrics.align(words, audio, folder)

    log("3/5 Measuring the note of each syllable...")
    midi, loudness = guide.measure_pitch(vocals, folder)
    singing = np.isfinite(midi) & (loudness > 0.2 * np.percentile(loudness, 90))
    lines = lyrics.lines_of_words(words)
    reasons = lyrics.judge_lines(lines, singing) if aligned else [set() for _ in lines]
    return Listened(music, lyrics_file, by_ear, language, heard, words, lines, reasons, midi, loudness, singing)


def fit_reference(path, song, tracks):
    """The ready-made melody fitted to the recording: the only place where one is ever read."""
    from audio2kar.reference import Reference

    trusted = [not lyrics.rejected(r) for r in song.reasons]
    return Reference(path, song.words, trusted, song.midi, song.loudness, song.music, tracks)


def save_guide(folder, ready_made, before, after, changes, voice):
    """Keeps what the voice says about each note, to find out later why the guide is right or wrong."""
    data = {
        "melody": ready_made.name if ready_made else None,  # None: made only from the voice and the lyrics
        "changes": changes,
        "before": describe(before, voice),
        "notes": describe(after, voice),
    }
    (folder / "guide.json").write_text(json.dumps(data, default=float), encoding="utf-8")


def convert(audio, options):
    """Runs the five steps. The slow ones are kept in the work folder, so fixing the lyrics later is quick."""
    check_audio(audio)
    artist, title = artist_and_title(audio)
    if options.artist is not None:
        artist = options.artist
    title = options.title or title
    folder = work_folder(audio)
    ready_made = find_reference(audio, options)

    song = listen(audio, options, folder)
    words, reasons, midi, loudness, music = song.words, song.reasons, song.midi, song.loudness, song.music
    doubtful = [line for line, r in zip(song.lines, reasons) if lyrics.rejected(r)]
    tracks, reference = None, None
    if ready_made:
        tracks = None if options.simple else backing.transcribe_instruments(audio, folder)
        log(f"    Using the melody of: {ready_made.name}")
        try:
            reference = fit_reference(ready_made, song, tracks)
            reference.time_words()
            reasons = [set() if used else r for used, r in zip(reference.used, reasons)]
        except UserError as e:
            log(f"    {e} The guide will be the automatic one.")
    lyrics.repair(words, reasons, song.singing, audio, folder)
    lyrics.tidy_times(words)
    lyrics.warn_doubtful_lines(doubtful, song.heard)
    for line in song.lines:
        sure = lyrics.how_sure(line)
        for w in line:
            w["sure"] = sure
    for w in words:
        last = w["letters"][-1] if "letters" in w else w["start"] + 0.06 * len(plain(w["text"]))
        w["end"] = guide.end_of_voice(max(w["start"], min(last, w["end"] - 0.05)), w["end"], loudness)
    syllables = guide.make_syllables(words, song.language, midi, loudness)
    if not ready_made and not options.simple:
        tracks = backing.transcribe_instruments(audio, folder)
    voice = Voice(midi, loudness)
    raw, measured = guide.notes_of_syllables(syllables, midi, loudness, tracks)
    notes, changes = cleanup.clean(raw, voice)
    save_guide(folder, ready_made if reference else None, raw, notes, changes, voice)
    if reference:
        notes = reference.guide(notes)
        reference.report()
    if options.simple:
        log("4/5 Finding the chords...")
    bpm, chords = backing.find_chords(music)
    if options.transpose:
        for n in notes:
            n["pitch"] += options.transpose
        for c in chords:
            c["root"] = (c["root"] + options.transpose) % 12
    instruments = backing.arrange(tracks, options.transpose) if tracks else None
    name = safe_name(f"{artist} - {title}" if artist else title) or kar_name(audio)
    target = audio.parent / f"{name}.kar"
    encoding = "utf-8" if options.utf8 else "cp1252"
    write_kar(target, title, artist, song.language, bpm, syllables, notes, chords, instruments, encoding)

    log("5/5 Done!")
    log(f"    File: {target}")
    log(f"    {len(words)} words, {len(syllables)} syllables, {len(notes)} notes, {bpm:.0f} BPM.")
    log(f"    {measured:.0%} of the syllables had their note measured in the voice; the rest copied a neighbour.")
    if instruments:
        log("    Instruments: " + ", ".join(f"{d['name']} ({len(d['notes'])})" for d in instruments) + ".")
    else:
        log("    Simple backing: piano and bass chords.")
    if song.by_ear:
        log(f"    The lyrics were written by ear and may have mistakes. Fix them in: {song.lyrics_file}")
        log("    Then run it again: the slow steps are not repeated.")
    return target

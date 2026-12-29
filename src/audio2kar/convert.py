"""From a recording to a .kar file."""

from pathlib import Path

from audio2kar import backing, guide, lyrics
from audio2kar.common import AUDIO_SUFFIXES, UserError, artist_and_title, kar_name, log, plain, safe_name, work_folder
from audio2kar.devices import run_step
from audio2kar.karfile import write_kar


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


def convert(audio, options):
    """Runs the five steps. The slow ones are kept in the work folder, so fixing the lyrics later is quick."""
    check_audio(audio)
    artist, title = artist_and_title(audio)
    if options.artist is not None:
        artist = options.artist
    title = options.title or title
    folder = work_folder(audio)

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
    lyrics.align(words, audio, folder)
    lyrics.tidy_times(words)

    log("3/5 Measuring the note of each syllable...")
    midi, loudness = guide.measure_pitch(vocals, folder)
    for w in words:
        last = w["letters"][-1] if "letters" in w else w["start"] + 0.06 * len(plain(w["text"]))
        w["end"] = guide.end_of_voice(max(w["start"], min(last, w["end"] - 0.05)), w["end"], loudness)
    syllables = guide.make_syllables(words, language, midi, loudness)
    tracks = None if options.simple else backing.transcribe_instruments(audio, folder)
    notes, measured = guide.notes_of_syllables(syllables, midi, loudness, tracks)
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
    write_kar(target, title, artist, language, bpm, syllables, notes, chords, instruments, encoding)

    log("5/5 Done!")
    log(f"    File: {target}")
    log(f"    {len(words)} words, {len(syllables)} syllables, {len(notes)} notes, {bpm:.0f} BPM.")
    log(f"    {measured:.0%} of the syllables had their note measured in the voice; the rest copied a neighbour.")
    if instruments:
        log("    Instruments: " + ", ".join(f"{d['name']} ({len(d['notes'])})" for d in instruments) + ".")
    else:
        log("    Simple backing: piano and bass chords.")
    if by_ear:
        log(f"    The lyrics were written by ear and may have mistakes. Fix them in: {lyrics_file}")
        log("    Then run it again: the slow steps are not repeated.")
    return target

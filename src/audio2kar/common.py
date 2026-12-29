"""Things every other module uses: constants, errors, messages and file names."""

import re
import unicodedata
from pathlib import Path

SR = 22050  # sample rate for the voice analysis
HOP = 256
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg"}


class UserError(Exception):
    """A problem that can be explained to the user without a traceback."""


def log(message=""):
    print(message, flush=True)


def clock(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def frame(seconds):
    """Index of the analysis frame at a given time."""
    return int(round(seconds * SR / HOP))


def load_audio(path, sr, mono):
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=mono)
    return y


def plain(word):
    """Lower case, without accents or punctuation, to compare words."""
    word = unicodedata.normalize("NFD", word.lower())
    return "".join(c for c in word if c.isalnum())


def artist_and_title(path):
    """Reads "Artist - Title (Official Video) [id].mp3" as ("Artist", "Title")."""
    name = re.sub(r"\s[–—]\s", " - ", Path(path).stem.replace("_", " "))
    extras = r"official|oficial|video|vídeo|clipe|lyric|audio|áudio|remaster|hd"
    name = re.sub(rf"[\(\[][^\)\]]*({extras})[^\)\]]*[\)\]]", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\[[\w-]{11}\]", "", name)  # YouTube id
    name = re.sub(
        r"\s+(official|oficial)\s+(music\s+|lyrics?\s+)?(video|vídeo|audio|áudio|clipe)\b.*$",
        "",
        name,
        flags=re.IGNORECASE,
    )
    name = re.sub(r"\s+", " ", name).strip(" -")
    parts = name.split(" - ", 1)
    return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else ("", name)


def safe_name(text):
    return re.sub(r'[<>:"/\\|?*]', "", text).strip()


def kar_name(audio):
    """Name, without suffix, of the .kar made from this recording."""
    artist, title = artist_and_title(audio)
    return safe_name(f"{artist} - {title}" if artist else title)


def work_folder(audio):
    """Where the slow steps keep their results, next to the recording."""
    folder = audio.parent / "audio2kar-work" / safe_name(audio.stem)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def collect_songs(paths):
    songs = []
    for path in map(Path, paths):
        if path.is_dir():
            songs += sorted(f for f in path.iterdir() if f.suffix.lower() in AUDIO_SUFFIXES)
        else:
            songs.append(path)
    if not songs:
        raise UserError("No audio files found there.")
    return songs

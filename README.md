# audio2kar

Turns a song recording into a `.kar` karaoke file, with the guide melody, synced lyrics and the backing track.
Everything runs on your own computer, on Windows, Linux and macOS.

It is a companion to [PioKe](https://github.com/paulomontori/pioke), but the files work in any player that reads `.kar`.

> **Early version.** The result is a good draft, not a finished product: expect wrong notes in the guide melody and,
> when the lyrics are written by ear, wrong words.

## Install

The only thing you need first is [uv](https://docs.astral.sh/uv/getting-started/installation/). It takes care of Python
and of everything else:

```
uv tool install git+https://github.com/paulomontori/audio2kar
```

Then, if you have a graphics card, let audio2kar find it, test it and use it. This is optional, and only makes it faster:

```
audio2kar setup
```

| Computer | What happens | Tested? |
|---|---|---|
| Any, without a graphics card | Uses the processor | Yes, on Windows |
| Windows with a Radeon | Downloads AMD's preview of PyTorch into a separate environment | RX 6750 XT only |
| Windows or Linux with NVIDIA | Uses CUDA | Not yet |
| Linux with a Radeon | Same as on Windows | Not yet |
| Mac with Apple Silicon | Uses the Apple GPU | Not yet |
| Mac with an Intel processor | Not supported: PyTorch dropped it | – |

Only one audio2kar runs at a time: a second one waits for the first.

If a card fails the test, or fails later in the middle of a song, the processor takes over.
If your Radeon is not recognised, give its chip name: `audio2kar setup --amd-chip gfx1030`.

## Make a .kar

1. Name the recording `Artist - Title.mp3` (WAV, FLAC and OGG work too).
2. Save the lyrics in a text file with the same name, in the same folder: `Artist - Title.txt`. One line per verse line,
   a blank line between stanzas, and every chorus written out.
3. Run:

```
audio2kar convert "Artist - Title.mp3"
```

The `.kar` appears next to the recording. The first song also downloads the models, a few gigabytes in all.

**No lyrics?** audio2kar writes them by ear, with mistakes, and saves the `.txt`. Fix it and run the same command again:
the slow steps are kept in the `audio2kar-work` folder and are not repeated.

**Many songs?** Give it several files or a whole folder. If one fails, it goes on to the next and lists the failures at
the end.

| Option | What it does |
|---|---|
| `--lyrics FILE` | Uses a lyrics file with another name |
| `--melody FILE` | Uses the melody of a ready-made `.kar` of the same song (see below) |
| `--language pt` | Sets the language instead of finding it out |
| `--model medium` | Bigger Whisper model (`small`, `medium`, `large-v3`): fewer wrong words, slower |
| `--transpose -2` | Moves the song up or down, in semitones |
| `--simple` | Piano and bass chords only, without transcribing the instruments |
| `--utf8` | Writes the lyrics in UTF-8 instead of Windows-1252, which most players expect |

If it says **"Check these lines"**, the lyrics may not be what is sung there. It is only a suspicion: sometimes the lyrics
are right and the voice is quiet or slurred.

**Do you have a ready-made `.kar` of the song?** Its melody was written by a person and is much better than the one
measured in the voice. Save it as `Artist - Title (melody).kar` next to the recording, or give it with `--melody`.
audio2kar takes only its melody and the times of its words, and fits them to your recording: it finds the key and, line
by line, where the singer sings. Lines that do not fit keep the automatic notes. It must have a melody track and lyrics
that match your `.txt`.

## Check a .kar against the recording

```
audio2kar check "Artist - Title.kar"
```

It compares the melody, the lyrics and the instruments every 10 seconds, and opens a page where you can hear the
recording and the `.kar`, together or apart, with a list of the suspicious spots.

## How it works

1. [Demucs](https://github.com/adefossez/demucs) separates the voice from the backing.
2. [Whisper](https://github.com/SYSTRAN/faster-whisper) hears the words, and
   [MMS_FA](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.MMS_FA.html) finds the exact time of
   each one. Lines that end up in an impossible place are looked for again, each in its own stretch of the song.
3. The pitch of the voice gives the note of each syllable. If there is a ready-made melody, its notes are used instead,
   with one shift per line, chosen for the whole song at once. The words get the same shift.
4. [dettato](https://github.com/kobimusic/dettato) transcribes the instruments.
5. Everything goes into the `.kar`.

## Development

```
uv sync
uv run pytest
uv run ruff check
```

The heavy steps live in `src/audio2kar/worker.py`, which runs in its own process and must not import the rest of the
package. The guide melody is in `src/audio2kar/guide.py`, and the fitting of a ready-made one in
`src/audio2kar/reference.py`.

To measure a guide against the right melody, already in the time of the recording:

```
uv run python -m audio2kar.metrics made.kar right.kar
```

It shows precision and recall, errors of start and length, extra, missing, merged and split notes, squeezed lines, and
the worst 10 seconds, so that a verse in the wrong place cannot hide behind a good average.

## License

The audio2kar code is licensed under the [GNU AGPL 3.0](LICENSE).

The models it downloads have their own licenses. In particular, **MMS_FA, used to time the lyrics, is
[CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and does not allow commercial use.**

The songs and lyrics you use belong to their owners. Do not publish the files you make without permission.

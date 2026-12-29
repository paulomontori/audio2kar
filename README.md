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
| `--guide auto` | Makes the guide only from the voice and the lyrics, even if there is a ready-made `.kar` in the folder |
| `--note-backend rosvot` | Experimental: replaces pyin note candidates with ROSVOT; requires `--guide auto` and its own GPU setup |
| `--output FILE` | Writes to a new `.kar` path, refusing to overwrite an existing comparison |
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
that match your `.txt`. This is optional: without one, or with `--guide auto`, the guide is made only from the
recording and the lyrics.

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
3. The pitch of the voice gives the note of each syllable. Then the guide is tidied, only where the voice gives a reason
   to: no notes where nobody sings, no second note in a syllable for a vibrato, an ornament or a pitch that the voice only
   passes through, borders where the pitch really changes, a small gap between repeated notes. A syllable that is sung
   never loses its note. If there is a ready-made melody, its notes are used instead, with one shift per line, chosen for
   the whole song at once. The words get the same shift.
4. [dettato](https://github.com/kobimusic/dettato) transcribes the instruments.
5. Everything goes into the `.kar`.

## Development

```
uv sync
uv run pytest
uv run ruff check
```

The heavy steps live in `src/audio2kar/worker.py`, which runs in its own process and must not import the rest of the
package. The guide melody is in `src/audio2kar/guide.py`, its cleaning in `src/audio2kar/cleanup.py`, and the fitting of
a ready-made one in `src/audio2kar/reference.py`.

### Student and teacher

The guide has two modes, and they must not be mixed up:

- **Automatic (the student).** What every new song needs. It uses the recording, the lyrics and nothing else.
  `--guide auto` guarantees it: ready-made files are not looked for, opened or used, and the code that reads them is not
  even loaded. What is kept in `audio2kar-work` by other runs (voice, words, times, pitch) does not come from them either.
- **Ready-made melody (the teacher).** It finishes a song that has a good `.kar`, and makes the answers that the
  automatic guide is measured against. An answer is only as good as its fit to the recording, so it has to be reviewed.

### Comparing note engines (experimental)

The default is still `pyin`. To test note-level transcription instead of only cleaning its output, install
[ROSVOT](https://github.com/RickyL-2000/ROSVOT) and its checkpoints in a separate environment, following that project's
instructions. Its published inference runner requires a CUDA GPU; ROCm and Windows compatibility have not been validated
by audio2kar. Set `AUDIO2KAR_ROSVOT` to the checkout and `AUDIO2KAR_ROSVOT_PYTHON` to that environment's Python, then run:

```
uv run audio2kar convert --guide auto --note-backend rosvot --output rosvot.kar "new/Artist - Title.wav"
```

The worker gives ROSVOT only the current `vocals.wav`. `rosvot.json` records hashes of that audio and the newly produced
MIDI, and a cache is reused only while both match. ROSVOT pitches, onsets and offsets are kept unchanged: the pyin
`cleanup` is not applied to them. Lyrics, backing, synthesis and the other conversion stages stay the same, so two run
folders can be compared. This is an experiment adapter, not evidence that ROSVOT is better for Portuguese.

### Measuring the automatic guide

You need the recordings, their lyrics and a good `.kar` of each. None of them may go into the repository.

1. Put the recordings and the lyrics in a folder, for example `new/`, and the ready-made files in another, `ready/`.
2. Make the answers, one song at a time, in a third folder:

   ```
   uv run python -m audio2kar.evaluate teach "new/Artist - Title.wav" "ready/Artist - Title.kar" answers
   ```

3. Review them. `audio2kar convert --melody` makes a `.kar` with the same notes to listen to. In the `.json`, change
   `approved` to `false` in the lines that are wrong and write in `reviewed` who checked it. The lines that did not fit
   are already out.
4. Convert the songs without the answers. To compare two versions of audio2kar, copy the folder, with its
   `audio2kar-work`, and convert each copy with one version:

   ```
   uv run audio2kar convert --guide auto new
   ```

5. Compare, one column for each folder:

   ```
   uv run python -m audio2kar.evaluate score answers old new
   ```

It shows, song by song, precision and recall, errors of start and length, what kind of mistake each note has, the lost
sections and the worst one, so that a verse in the wrong place cannot hide behind a good average. It also reports lines
scored versus total and generated notes outside those lines: excluding an uncertain answer must not make its difficult
passage disappear silently. A guide that used a ready-made melody is refused. `audio2kar-work/NAME/guide.json` has what
the voice says about each note.

Numbers do not replace listening. Make blinded pairs from the same passages, with the same original recording, fixed
melody instrument and one common gain for all options:

```
uv run python -m audio2kar.evaluate listen answers old new --out listening
```

Fill `ratings.json` (1–5 per option, winner and specific defects) before opening `answer-key.json`. The command selects
the worst common scored sections first and, when `--clips` allows, random remaining sections with the fixed `--seed`.
It includes the original excerpt only as a reference. Do not normalize or rename individual candidates before judging them.

The cleaning has four numbers chosen by comparing with answers (`cleanup.Rules`). Before changing them, see whether the
choice holds for a song it has not seen:

```
uv run python -m audio2kar.evaluate tune answers new
```

To compare just two files that are already in the time of the recording:

```
uv run python -m audio2kar.metrics made.kar right.kar
```

## License

The audio2kar code is licensed under the [GNU AGPL 3.0](LICENSE).

The models it downloads have their own licenses. In particular, **MMS_FA, used to time the lyrics, is
[CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and does not allow commercial use.**

The songs and lyrics you use belong to their owners. Do not publish the files you make without permission.

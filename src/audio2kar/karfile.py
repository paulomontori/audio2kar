"""Reading and writing .kar files (MIDI with lyrics)."""

import bisect

TPQ = 480


# ---------------------------------------------------------------- writing
def write_kar(path, title, artist, language, bpm, syllables, notes, chords, instruments=None, encoding="cp1252"):
    import mido
    from mido import Message, MetaMessage, MidiFile, MidiTrack

    midi = MidiFile(type=1, ticks_per_beat=TPQ, charset=encoding)

    def clean(text):
        return text.encode(encoding, "replace").decode(encoding)

    def tick(seconds):
        return max(0, int(round(seconds * bpm / 60 * TPQ)))

    def add_track(name, events):
        track = MidiTrack()
        track.append(MetaMessage("track_name", name=name, time=0))
        now = 0
        for when, _, message in sorted(events, key=lambda e: (e[0], e[1])):
            track.append(message.copy(time=when - now))
            now = when
        track.append(MetaMessage("end_of_track", time=0))
        midi.tracks.append(track)

    def play(events, channel, pitch, start, end, velocity):
        a, b = tick(start), max(tick(end), tick(start) + 1)
        events.append((a, 2, Message("note_on", channel=channel, note=int(pitch), velocity=velocity)))
        events.append((b, 1, Message("note_off", channel=channel, note=int(pitch), velocity=0)))

    def program(channel, value):
        return (0, 0, Message("program_change", channel=channel, program=value))

    def volume(channel, value):
        return (0, 0, Message("control_change", channel=channel, control=7, value=value))

    tempo = (0, 0, MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    add_track(clean(title or "Karaoke"), [tempo, (0, 0, MetaMessage("time_signature", numerator=4, denominator=4))])
    add_track("Soft karaoke", [(0, 0, MetaMessage("text", text="@KMIDI KARAOKE FILE"))])
    header = ["@L" + {"en": "ENGL", "pt": "PORT", "es": "SPAN", "it": "ITAL"}.get(language, "ENGL"), "@T" + title]
    if artist:
        header.append("@T" + artist)
    lyrics = [(0, i, MetaMessage("text", text=clean(t))) for i, t in enumerate(header)]
    for i, s in enumerate(syllables):
        mark = s["break"] or (" " if s["new_word"] else "")
        lyrics.append((tick(s["start"]), 10 + i, MetaMessage("text", text=clean(mark + s["text"]))))
    add_track("Words", lyrics)

    melody = [program(0, 73), volume(0, 100)]
    for n in notes:
        play(melody, 0, n["pitch"], n["start"], n["end"], 96)
    add_track("Melody", melody)
    if instruments:
        free = iter([c for c in range(1, 16) if c != 9])
        for d in instruments:
            channel = 9 if d["drums"] else next(free)
            events = [volume(channel, 92)]
            if not d["drums"]:
                events.append(program(channel, d["program"]))
            for start, end, pitch, velocity in d["notes"]:
                play(events, channel, pitch, start, end, velocity)
            add_track(d["name"].title(), events)
        midi.save(str(path))
        return
    piano = [program(1, 0), volume(1, 80)]
    bass = [program(2, 32), volume(2, 90)]
    previous = None
    for c in chords:
        new = (c["root"], c["minor"]) != previous
        previous = (c["root"], c["minor"])
        base = 48 + c["root"] if c["root"] > 4 else 60 + c["root"]
        for d in (0, 3 if c["minor"] else 4, 7):
            play(piano, 1, base + d, c["start"], c["end"], 66 if new else 54)
        low = 36 + c["root"] if c["root"] < 8 else 24 + c["root"]
        play(bass, 2, low, c["start"], c["end"], 78 if new else 64)
    add_track("Piano", piano)
    add_track("Bass", bass)
    midi.save(str(path))


# ---------------------------------------------------------------- reading
def clock_of(midi):
    """A function from ticks to seconds, following the tempo changes."""
    import mido

    changes = []
    for t in midi.tracks:
        tick = 0
        for x in t:
            tick += x.time
            if x.type == "set_tempo":
                changes.append((tick, x.tempo))
    tempo_map = [(0, 0.0, 500000)]
    for tick, tempo in sorted(changes, key=lambda z: z[0]):
        t0, s0, v0 = tempo_map[-1]
        tempo_map.append((tick, s0 + mido.tick2second(tick - t0, midi.ticks_per_beat, v0), tempo))
    starts = [x[0] for x in tempo_map]

    def seconds(tick):
        t0, s0, v0 = tempo_map[bisect.bisect_right(starts, tick) - 1]
        return s0 + mido.tick2second(tick - t0, midi.ticks_per_beat, v0)

    return seconds


def read_beats(path):
    """When each beat of the file falls, in seconds."""
    import mido

    midi = mido.MidiFile(str(path), charset="cp1252")
    seconds = clock_of(midi)
    length = max(sum(x.time for x in t) for t in midi.tracks)
    return [seconds(tick) for tick in range(0, length + midi.ticks_per_beat, midi.ticks_per_beat)]


def read_kar(path):
    """Returns (tracks, syllables): notes as [start, end, pitch, velocity] and syllables as (start, text)."""
    import mido

    midi = mido.MidiFile(str(path), charset="cp1252")
    seconds = clock_of(midi)
    tracks, lyrics = [], []
    for t in midi.tracks:
        tick, programs, opened, channels, texts = 0, {}, {}, {}, []
        for x in t:
            tick += x.time
            if x.type in ("text", "lyrics") and x.text and not x.text.startswith("@"):
                texts.append((seconds(tick), x.text))
            elif x.type == "program_change":
                programs[x.channel] = x.program
            elif x.type == "note_on" and x.velocity:
                opened.setdefault((x.channel, x.note), []).append((seconds(tick), x.velocity))
            elif x.type in ("note_on", "note_off") and opened.get((x.channel, x.note)):
                start, velocity = opened[x.channel, x.note].pop(0)
                channels.setdefault(x.channel, []).append([start, seconds(tick), x.note, velocity])
        if texts:
            lyrics.append(texts)
        for channel, notes in channels.items():
            name = t.name or f"Channel {channel + 1}"
            tracks.append(
                {"name": name, "program": programs.get(channel, 0), "drums": channel == 9, "notes": sorted(notes)}
            )
    return tracks, max(lyrics, key=len) if lyrics else []


def lines_of(syllables):
    """Joins syllables into words and lines: [[{text, start, end, syllables}]]."""
    lines = []
    for t, s in syllables:
        new = s[:1] in ("\\", "/")
        if new or not lines:
            lines.append([])
        clean = s.lstrip("\\/")
        if new or not lines[-1] or clean[:1].isspace() or lines[-1][-1]["text"][-1:].isspace():
            lines[-1].append({"text": "", "start": t, "syllables": 0})
        w = lines[-1][-1]
        w["text"] += clean
        w["syllables"] += 1
        w["end"] = t
    for line in lines:
        for w in line:
            w["text"] = w["text"].strip()
    return [line for line in ([w for w in line if w["text"]] for line in lines) if line]

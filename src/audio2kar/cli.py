"""Command line: audio2kar setup | convert | check."""

import argparse
import sys
import traceback
import webbrowser
from pathlib import Path

from audio2kar import __version__
from audio2kar.common import UserError, collect_songs, log
from audio2kar.devices import one_at_a_time, setup


def build_parser():
    p = argparse.ArgumentParser(prog="audio2kar", description="Turns a song recording into a .kar karaoke file.")
    p.add_argument("--version", action="version", version=f"audio2kar {__version__}")
    commands = p.add_subparsers(dest="command", required=True)

    c = commands.add_parser("convert", help="make a .kar from one or more recordings")
    c.add_argument("audio", nargs="+", help="recordings (WAV, FLAC, MP3, OGG) or folders")
    c.add_argument("--lyrics", help="text file with the lyrics; by default, a .txt with the same name as the recording")
    source = c.add_mutually_exclusive_group()
    source.add_argument(
        "--melody",
        help='ready-made .kar of the same song, to use its melody; by default, "NAME (melody).kar", if there is one',
    )
    source.add_argument(
        "--guide",
        choices=["auto"],
        help='auto: make the guide only from the voice and the lyrics, even if there is a "NAME (melody).kar"',
    )
    c.add_argument(
        "--note-backend",
        choices=["pyin", "rosvot"],
        default="pyin",
        help="experimental note engine; rosvot requires --guide auto and its own GPU environment",
    )
    c.add_argument("--output", help="write to this new .kar path instead of replacing the default output")
    c.add_argument("--title")
    c.add_argument("--artist")
    c.add_argument("--language", help="en, pt, es, it... (found automatically if not given)")
    c.add_argument("--model", default="small", help="Whisper size: small (default), medium or large-v3")
    c.add_argument("--transpose", type=int, default=0, metavar="N", help="move the song up or down by N semitones")
    c.add_argument("--simple", action="store_true", help="only piano and bass chords, without transcribing instruments")
    c.add_argument("--utf8", action="store_true", help="write the lyrics in UTF-8 instead of Windows-1252")

    k = commands.add_parser("check", help="compare a .kar with its recording and open a page to hear both")
    k.add_argument("file", nargs="+", help="the recording or the .kar, which must be in the same folder")
    k.add_argument("--kar", help="check this .kar instead of the one next to the recording")
    k.add_argument("--no-open", action="store_true", help="do not open the page at the end")

    s = commands.add_parser("setup", help="find a graphics card and get it ready (optional, makes it faster)")
    s.add_argument("--amd-chip", metavar="GFX", help="chip name of a Radeon that was not recognised, like gfx1030")
    return p


def for_each(items, name, action):
    """Runs the action for every item; one failure does not stop the others. Returns the names that failed."""
    failed = []
    for n, item in enumerate(items, 1):
        if len(items) > 1:
            log(f"\n===== {n} of {len(items)}: {name(item)}")
        try:
            action(item)
        except UserError as e:
            log(f"ERROR: {e}")
            failed.append(name(item))
        except Exception:
            traceback.print_exc()
            failed.append(name(item))
    if len(items) > 1:
        log(f"\n{len(items) - len(failed)} of {len(items)} done.")
        for f in failed:
            log(f"  Failed: {f}")
    return failed


def run_setup(a):
    setup(a.amd_chip)
    return []


def run_convert(a):
    from audio2kar.convert import convert

    songs = collect_songs(a.audio)
    if a.note_backend != "pyin" and a.guide != "auto":
        raise UserError("--note-backend requires --guide auto.")
    if len(songs) > 1 and (a.lyrics or a.melody or a.output or a.title or a.artist):
        raise UserError("--lyrics, --melody, --output, --title and --artist only work for one song at a time.")
    return for_each(songs, lambda s: s.stem, lambda s: convert(s, a))


def run_check(a):
    from audio2kar.check import check, find_pair, report

    if a.kar and len(a.file) > 1:
        raise UserError("--kar only works for one song at a time.")

    def one(path):
        page, measures, problems = check(*find_pair(path.resolve(), a.kar))
        report(measures, problems)
        log(f"\nPage: {page}")
        if not a.no_open:
            webbrowser.open(page.as_uri())

    return for_each([Path(f) for f in a.file], lambda p: p.stem, one)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # song names must not crash a console with an old encoding
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = build_parser().parse_args(argv)
    try:
        with one_at_a_time():
            failed = {"setup": run_setup, "convert": run_convert, "check": run_check}[a.command](a)
    except UserError as e:
        sys.exit(f"ERROR: {e}")
    except KeyboardInterrupt:
        sys.exit("Stopped.")
    sys.exit(1 if failed else 0)

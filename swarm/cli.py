"""The command line: python -m swarm <command>.

  make     turn footage into reels or stories
  learn    record what a posted video brought
  modes    list the formats and modes
  clients  list the client files
  fonts    list the CapCut fonts a client file can name
  doctor   check that this computer is set up
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import learnings, media
from .config import (
    ConfigError, find_capcut_drafts_dir, list_clients, load_client, load_env, load_library, load_settings,
)
from .exporters.capcut import CapCutError
from .llm import LLMError


def _utf8_console() -> None:
    """Windows consoles choke on Arabic and on symbols unless told to use UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m swarm", description="Black Sheep video editing swarm.")
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser("make", help="turn footage into reels or stories")
    make.add_argument("--client", required=True, help="client file name in config/clients, without .yaml")
    make.add_argument("--footage", required=True, nargs="+", help="a folder of clips, or one or more video files")
    make.add_argument("--brief", default="", help="what this video is about and what it should push, in a sentence")
    make.add_argument("--format", default="reel", dest="fmt", help="reel (default) or story")
    make.add_argument("--mode", default="auto", help="auto (default), or one or more modes separated by commas: sales,engagement,brand,news")
    make.add_argument("--variants", type=int, default=1, help="reels only: how many versions with different hooks (1 to 5)")
    make.add_argument("--count", type=int, default=1, help="stories only: how many different stories to cut (1 to 10)")
    make.add_argument("--seconds", type=float, default=None, help="length to aim for. Stories default to 5 and are never over 10")
    make.add_argument("--preview", action="store_true", help="also render a small preview video")
    make.add_argument("--no-capcut", action="store_true", help="do not write a CapCut draft")
    make.add_argument("--offline", action="store_true", help="test the pipeline without Claude (rough cut, placeholder text)")

    learn = commands.add_parser("learn", help="record what a posted video brought")
    learn.add_argument("--client", required=True)
    learn.add_argument("--run", default=None, help="the folder of the edit that was posted, for example output/client/20261111-1010_reel_sales/A")
    learn.add_argument("--format", default="", dest="fmt")
    learn.add_argument("--mode", default="")
    learn.add_argument("--hook", default="")
    learn.add_argument("--cta", default="")
    learn.add_argument("--note", default="", help="anything worth remembering about this video")
    for key, label in learnings.METRICS:
        learn.add_argument(f"--{key.replace('_', '-')}", type=float, default=None, help=label)
    learn.add_argument("--offline", action="store_true", help="do not ask Claude to rewrite the summary")

    commands.add_parser("modes", help="list the formats and modes")
    commands.add_parser("clients", help="list the client files")
    commands.add_parser("fonts", help="list the CapCut fonts a client file can name")
    commands.add_parser("doctor", help="check that this computer is set up")
    return parser


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------

def cmd_make(args) -> int:
    from .orchestrator import make

    results = make(
        client=args.client,
        footage=args.footage,
        brief=args.brief,
        fmt=args.fmt.strip().lower(),
        modes=args.mode.split(","),
        variants=args.variants,
        count=args.count,
        seconds=args.seconds,
        offline=args.offline,
        preview=args.preview,
        capcut=not args.no_capcut,
    )
    print()
    print(f"Done: {len(results)} edit{'s' if len(results) != 1 else ''}.")
    for result in results:
        plan = result.plan
        review = plan.review
        status = "READY" if review is not None and review.passed else "NEEDS A PERSON"
        print()
        print(f"  {plan.name}  [{status}]")
        print(f"    length  {plan.duration:.1f}s, {len(plan.timeline)} pieces")
        print(f"    hook    {plan.hook_text}")
        print(f"    cta     {plan.cta_text}")
        if review is not None:
            for issue in review.blocking:
                problem = " ".join(issue.problem.split())
                print(f"    fix     {issue.where}: {problem}")
        if result.draft_path is not None:
            where = "in CapCut (reopen it if the project is not listed)" if result.in_capcut else f"{result.draft_path}  <- copy into CapCut's project folder"
            print(f"    draft   {where}")
        if result.preview_path is not None:
            print(f"    preview {result.preview_path}")
        print(f"    sheet   {result.sheet_path}")
    return 0


def cmd_learn(args) -> int:
    from .orchestrator import learn

    metrics = {key: getattr(args, key) for key in learnings.METRIC_KEYS}
    path = learn(
        client=args.client,
        metrics=metrics,
        run=Path(args.run) if args.run else None,
        fmt=args.fmt, mode=args.mode, hook=args.hook, cta=args.cta, note=args.note,
        offline=args.offline,
    )
    data = learnings.load(args.client)
    print()
    print(f"Recorded. {len(data['videos'])} videos on file for {args.client}: {path}")
    if data.get("summary"):
        print()
        print(data["summary"])
    return 0


def cmd_modes(_args) -> int:
    library = load_library()
    print("FORMATS  (--format)")
    for fmt in library.formats.values():
        print(f"  {fmt.key:<11} {fmt.label}. {fmt.min_seconds:g} to {fmt.max_seconds:g} seconds, default {fmt.default_seconds:g}.")
    print()
    print("MODES  (--mode)")
    print(f"  {'auto':<11} The strategy agent picks the mode that fits the footage and the client.")
    for mode in library.modes.values():
        print(f"  {mode.key:<11} {mode.label}. {mode.goal}")
        print(f"  {'':<11} Use when: {mode.use_when}")
    print()
    print("Add a mode by copying a block in config/modes.yaml.")
    return 0


def cmd_clients(_args) -> int:
    names = list_clients()
    if not names:
        print("No client files yet. Copy config/clients/_template.yaml to add one.")
        return 0
    for name in names:
        try:
            client = load_client(name)
            print(f"  {name:<18} {client.name}. CTA: {client.cta.text}")
        except ConfigError as error:
            print(f"  {name:<18} PROBLEM: {error}")
    return 0


def cmd_fonts(_args) -> int:
    from .agents.brand import capcut_font_names

    names = capcut_font_names()
    if not names:
        print("pycapcut is not installed. Run: pip install -r requirements.txt")
        return 1
    print("Fonts a client file can name under brand > font:")
    print()
    print(", ".join(sorted(names, key=str.lower)))
    return 0


def cmd_doctor(_args) -> int:
    problems = 0

    def line(ok: bool, label: str, detail: str, needed: bool = True) -> None:
        nonlocal problems
        mark = "OK  " if ok else ("FIX " if needed else "--  ")
        if not ok and needed:
            problems += 1
        print(f"  {mark} {label}: {detail}")

    version = sys.version_info
    line(version >= (3, 10), "Python", f"{version.major}.{version.minor}.{version.micro}" + ("" if version >= (3, 10) else " (3.10 or newer is needed)"))

    try:
        line(True, "ffmpeg", media.ffmpeg_exe())
    except media.MediaError as error:
        line(False, "ffmpeg", str(error))

    try:
        import pycapcut  # noqa: F401

        line(True, "pycapcut", "installed")
    except ImportError:
        line(False, "pycapcut", "missing. Run: pip install -r requirements.txt")

    try:
        import anthropic

        line(True, "anthropic", f"installed ({anthropic.__version__})")
    except ImportError:
        line(False, "anthropic", "missing. Run: pip install -r requirements.txt")

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    line(has_key, "Claude API key", "found" if has_key else "missing. Copy .env.example to .env and paste your key")

    try:
        settings = load_settings()
        line(True, "settings", f"model {settings.model}")
        drafts = find_capcut_drafts_dir(settings)
        if drafts is not None:
            line(True, "CapCut projects folder", str(drafts))
        else:
            line(False, "CapCut projects folder", "not found. Drafts will be written into the output folder for you to copy. "
                 "If CapCut is installed, set capcut_drafts_dir in config/settings.yaml", needed=False)
        library = load_library()
        line(True, "format library", f"{len(library.formats)} formats, {len(library.modes)} modes")
        line(bool(list_clients()), "client files", f"{len(list_clients())} found")
    except ConfigError as error:
        line(False, "config", str(error))

    try:
        import faster_whisper  # noqa: F401

        line(True, "speech captions", "faster-whisper installed")
    except ImportError:
        line(False, "speech captions", "off. Optional: pip install faster-whisper", needed=False)

    print()
    print("Ready." if problems == 0 else f"{problems} thing(s) to fix before the first run.")
    return 0 if problems == 0 else 1


COMMANDS = {
    "make": cmd_make, "learn": cmd_learn, "modes": cmd_modes,
    "clients": cmd_clients, "fonts": cmd_fonts, "doctor": cmd_doctor,
}


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    load_env()
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (ConfigError, media.MediaError, LLMError, CapCutError) as error:
        print()
        print(f"Stopped: {error}")
        return 1
    except KeyboardInterrupt:
        print()
        print("Stopped by you.")
        return 130

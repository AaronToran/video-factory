"""Command line: run the MCP server, check the setup, or make a practice video."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import __version__
from .config import ROOT, load_settings
from .errors import FactoryError


def _serve(args: argparse.Namespace) -> None:
    from .server import mcp

    if not args.http:
        mcp.run(transport="stdio", show_banner=False)
        return
    from fastmcp.server.auth import AccessToken, TokenVerifier

    from .config import read_env_file

    token = os.environ.get("VF_HTTP_TOKEN") or read_env_file(ROOT / ".env").get("VF_HTTP_TOKEN", "")
    if len(token) < 24:
        sys.exit("Set VF_HTTP_TOKEN in .env to a random value of at least 24 characters, for example from: openssl rand -hex 24")

    class OneToken(TokenVerifier):
        async def verify_token(self, given: str) -> AccessToken | None:
            import hmac

            return AccessToken(token=given, client_id="owner", scopes=[]) if hmac.compare_digest(given.encode(), token.encode()) else None

    mcp.auth = OneToken()
    # Only this computer can connect. The token keeps other programs and web pages on it out.
    mcp.run(transport="http", host="127.0.0.1", port=args.port, show_banner=False)


def _check(_: argparse.Namespace) -> None:
    from .server import check_setup

    report = check_setup()
    print("Ready." if report.ready else "Not ready yet.")
    if report.practice_mode:
        print("Practice mode is on (VF_MOCK=1): nothing is bought and pictures are placeholders.")
    print(f"Scripts: {report.script_writer}")
    for name, model in report.video_models.items():
        print(f"Video, {name}: {model}")
    print(f"Your footage: {report.footage_archive}")
    for m in report.missing:
        print(f"Missing: {m.what}. {m.why}. Fix: {m.fix}")


def _practice(args: argparse.Namespace) -> None:
    """The whole path from idea to file with placeholder pictures and sound. Costs nothing."""
    os.environ["VF_MOCK"] = "1"
    from .server import create_video, get_video

    status = create_video(idea=args.idea, duration_seconds=args.seconds, aspect=args.aspect, auto_approve_usd=0)
    while status.status in ("planning", "rendering", "awaiting_approval"):
        print(f"{status.status}: {status.stage} {status.progress_percent}%")
        time.sleep(3)
        status = get_video(status.project_id)
    print(json.dumps(status.model_dump(include={"status", "file", "file_seconds", "error", "warnings"}), indent=2))
    sys.exit(0 if status.status == "done" else 1)


def _index(args: argparse.Namespace) -> None:
    from .archive import Archive

    wide = sys.stdout.isatty()

    def say(text: str) -> None:
        print(f"\r\033[K{text[:110]}" if wide else text, end="" if wide else "\n", flush=True)

    archive = Archive(load_settings())
    try:
        archive.update(describe=args.describe, transcribe=args.transcribe, usd=args.spend, only=args.only, say=say)
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run it again to go on from here.")
    finally:
        print()
    state = archive.status()
    print(f"{state['files']} files, {state['hours']} hours. {state['with_speech']} with speech, {state['described']} with described pictures.")
    if state["unreadable"]:
        print(f"{state['unreadable']} files could not be read and are left out.")


def _search(args: argparse.Namespace) -> None:
    from .archive import Archive

    for hit in Archive(load_settings()).search(args.words, limit=args.limit, within=args.within):
        print(f"{hit.clip.id}  {hit.start:8.1f}s  {hit.clip.path}\n            {hit.text[:160]}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="video-factory", description="Makes videos for an AI over MCP.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the MCP server (stdio unless --http)")
    serve.add_argument("--http", action="store_true")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(run=_serve)
    sub.add_parser("check", help="say what is set up and what is missing").set_defaults(run=_check)
    practice = sub.add_parser("practice", help="make a free placeholder video to test the installation")
    practice.add_argument("--idea", default="A lighthouse keeper befriends a storm")
    practice.add_argument("--seconds", type=float, default=20)
    practice.add_argument("--aspect", choices=["9:16", "16:9", "1:1"], default="9:16")
    practice.set_defaults(run=_practice)
    index = sub.add_parser("index", help="index your own footage (VF_FOOTAGE_DIR), or bring the index up to date")
    index.add_argument("--only", default="", help="only files whose folders or name contain these words")
    index.add_argument("--describe", action="store_true", help="also describe the pictures, so that you can search for what is seen")
    index.add_argument("--transcribe", action="store_true", help="also write down speech where there are no subtitles (ElevenLabs)")
    index.add_argument("--spend", type=float, default=0.0, metavar="USD", help="the most this run may spend on those two")
    index.set_defaults(run=_index)
    search = sub.add_parser("search", help="search the footage index")
    search.add_argument("words")
    search.add_argument("--within", default="", help="only files whose folders or name contain these words")
    search.add_argument("--limit", type=int, default=15)
    search.set_defaults(run=_search)
    args = parser.parse_args()
    try:
        load_settings()
        args.run(args)
    except FactoryError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()

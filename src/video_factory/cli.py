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
    args = parser.parse_args()
    try:
        load_settings()
        args.run(args)
    except FactoryError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()

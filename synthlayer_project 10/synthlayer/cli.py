"""Command-line entrypoint for SynthLayer."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="synthlayer", description="SynthLayer local-first AI analytics proxy")
    sub = parser.add_subparsers(dest="cmd")

    ui_p = sub.add_parser("ui", help="Launch the Streamlit web app")
    ui_p.add_argument("--no-browser", action="store_true", help="Do not automatically open a browser tab")
    ui_p.add_argument("--port", type=int, default=8501, help="Port to bind Streamlit on")

    sub.add_parser("demo", help="Run a quick self-check on the built-in loan dataset")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        from synthlayer import PrivacyLayer
        from synthlayer.demo import make_loans

        df = make_loans(400)
        pl = PrivacyLayer(df, backend="copula")
        fid = pl.fidelity()
        print(f"Built synthetic dataset ({len(pl.synthetic)} rows). Fidelity: {fid['overall']}/100 | Share approved: {pl.share_approved}")
        return 0

    ui_script = Path(__file__).with_name("ui.py")
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(ui_script),
        "--server.address", "127.0.0.1",
        "--server.port", str(getattr(args, "port", 8501)),
    ]
    if getattr(args, "no_browser", False):
        cmd.extend(["--server.headless", "true"])
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())

#!/bin/bash
# Double-click this file to start SynthLayer.
# The first time, it sets itself up (needs internet, a few minutes). After that it starts in seconds.
# Nothing you load into SynthLayer is uploaded anywhere by this script or by the app itself, except the AI
# question text you choose to send (you can preview it first).

cd "$(dirname "$0")" || exit 1
APP_DIR="$(pwd)"
HOME_DIR="${SYNTHLAYER_HOME:-$HOME/.synthlayer}"
VENV="$HOME_DIR/venv"

say()  { printf '\n%s\n' "$*"; }
fail() { say "PROBLEM: $*"; say "Press Return to close this window."; read -r _; exit 1; }

find_python() {
  for p in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      echo "$p"; return 0
    fi
  done
  return 1
}

PY="$(find_python)" || fail "Python 3.10 or newer was not found.
Install it from https://www.python.org/downloads/ (download the macOS installer and open it),
then double-click SynthLayer.command again.
(If a window offered to install 'developer tools', you can click Install instead; it also provides Python.)"

mkdir -p "$HOME_DIR" || fail "Could not create $HOME_DIR"

if [ ! -x "$VENV/bin/python" ]; then
  say "First-time setup: creating a private Python environment..."
  "$PY" -m venv "$VENV" || fail "Could not create the Python environment."
fi

# Reinstall whenever the program files change (so updates just work).
STAMP="$VENV/.installed-$( (cat "$APP_DIR/pyproject.toml"; find "$APP_DIR/synthlayer" -name '*.py' -exec cksum {} + | sort) | cksum | cut -d' ' -f1)"
if [ ! -f "$STAMP" ]; then
  say "Installing SynthLayer (a few minutes the first time, please keep this window open)..."
  "$VENV/bin/python" -m pip install --upgrade pip -q >/dev/null 2>&1
  "$VENV/bin/python" -m pip install -q --upgrade --force-reinstall --no-deps "$APP_DIR" && "$VENV/bin/python" -m pip install -q "$APP_DIR[ui]" || fail "Installation failed. Check your internet connection and try again."
  rm -f "$VENV"/.installed-*
  touch "$STAMP"
fi

say "Starting SynthLayer... your browser will open in a moment."
ARGS=""
[ -n "${SYNTHLAYER_NO_BROWSER:-}" ] && ARGS="--no-browser"
# shellcheck disable=SC2086
exec "$VENV/bin/synthlayer" ui $ARGS

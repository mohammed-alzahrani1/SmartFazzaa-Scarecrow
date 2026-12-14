#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
exec .venv/bin/python -B smartfazzaa_live.py "$@"

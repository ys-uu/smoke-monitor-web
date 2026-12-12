#!/usr/bin/env sh
# smoke-monitor-web 一键启动（Linux / macOS）
set -eu
cd "$(dirname "$0")"
exec python3 utils/bootstrap.py "$@"

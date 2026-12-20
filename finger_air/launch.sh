#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
venv="../.venv"
if [[ ! -x "$venv/bin/python" ]]; then venv=".venv"; fi
py="$venv/bin/python"
if [[ ! -x "$py" ]]; then
  echo '이 폴더의 가상환경이 필요합니다. README.md의 설치 안내를 확인하세요.'
  exit 1
fi
for arg in "$@"; do
  case "$arg" in
    --batch|--video|--charts|--help|-h) exec "$py" run.py "$@" ;;
  esac
done
if [[ "$(uname -s)" == Darwin ]]; then
  exec "$py" "$venv/bin/mjpython" run.py "$@"
fi
exec "$py" run.py "$@"

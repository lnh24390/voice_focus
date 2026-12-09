#!/usr/bin/env bash
set -euo pipefail

venv_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_launcher="$venv_dir/../voice_focus-main/run_av_caption.sh"

if [[ ! -x "$project_launcher" ]]; then
    echo "프로젝트 실행 스크립트를 찾을 수 없습니다. $project_launcher" >&2
    exit 1
fi

export AV_CAPTION_VENV="$venv_dir"
exec "$project_launcher" "$@"

#!/usr/bin/env bash
# Download trusted public checkpoints into shared home storage; no repo build.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_mace_lib.sh"

download() {
    local url="$1" target="$2" tmp
    mkdir -p "$(dirname "$target")"
    if [ ! -s "$target" ]; then
        tmp="${target}.partial.$$"
        trap 'rm -f "$tmp"' RETURN
        if command -v curl >/dev/null 2>&1; then
            curl -fL --retry 3 --retry-delay 5 -o "$tmp" "$url"
        else
            wget --tries=3 --waitretry=5 -O "$tmp" "$url"
        fi
        mv "$tmp" "$target"
        trap - RETURN
    fi
    sha256sum "$target"
}

download "$MACE_OFF24_URL" "$MACE_OFF24_FILE"
download "$MACE_MPA_URL" "$MACE_MPA_FILE"

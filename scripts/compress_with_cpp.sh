#!/usr/bin/env bash
# Compresses every raw clip (*.acl.sjson or *.acl) in a directory with the C++ acl_compressor,
# using the default compression settings. Writes one compressed binary and one stats file per clip.
#
# Usage: scripts/compress_with_cpp.sh <acl_compressor.exe> <clip dir> <output dir> [parallel jobs]
set -euo pipefail
exe="$1"; clips="$2"; out="$3"; jobs="${4:-$(nproc)}"
mkdir -p "$out/compressed" "$out/stats"

to_win() { cygpath -w "$1" 2>/dev/null || echo "$1"; }
export exe out
export -f to_win

find "$clips" -maxdepth 1 \( -name '*.acl.sjson' -o -name '*.acl' \) -print0 | sort -z |
  xargs -0 -P "$jobs" -I{} bash -c '
    name=$(basename "{}"); name=${name%.sjson}; name=${name%.acl}
    [ -f "$out/stats/$name.sjson" ] && exit 0
    "$exe" "-acl=$(to_win "{}")" -stats "-out=$(to_win "$out/compressed/$name.acl")" > "$out/stats/$name.sjson.tmp" 2>&1 \
      && mv "$out/stats/$name.sjson.tmp" "$out/stats/$name.sjson" \
      || { echo "FAILED: {}"; mv "$out/stats/$name.sjson.tmp" "$out/stats/$name.failed" ; }
  '
echo "compressed: $(ls "$out/compressed" | wc -l)  failed: $(ls "$out/stats" | grep -c '\.failed$' || true)"

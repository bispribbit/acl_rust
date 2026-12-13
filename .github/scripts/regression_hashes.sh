#!/usr/bin/env bash
# Compresses every regression clip with every config and prints one line per pair:
#   <config> <clip> <exit code> <sha256 of the compressed output, or "none">
# CI runs it on each architecture and compares the lists: the output must be bit-exact everywhere.
# Usage: regression_hashes.sh <acl_compressor> <clips dir> <configs dir>
set -euo pipefail
exe=$1; clips=$2; configs=$3
out=$(mktemp -d)
export exe out
for cfg in "$configs"/*.config.sjson; do
  for clip in "$clips"/*.acl; do
    echo "$cfg|$clip"
  done
done | xargs -P "$(nproc)" -I{} bash -c '
  cfg=${1%%|*}; clip=${1##*|}; c=$(basename "$cfg" .config.sjson); n=$(basename "$clip")
  rc=0; "$exe" "-acl=$clip" -test "-config=$cfg" "-out=$out/$c.$n" > /dev/null 2>&1 || rc=$?
  if [ -e "$out/$c.$n" ]; then h=$(sha256sum "$out/$c.$n" | cut -d" " -f1); else h=none; fi
  echo "$c $n $rc $h"
' _ {} | sort

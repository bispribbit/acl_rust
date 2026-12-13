#!/usr/bin/env bash
# Compresses every regression clip with every config with the Rust and the C++ acl_compressor, and
# compares the outputs byte for byte. Then decompresses every Rust output with acl_bench and with
# the C++ reference harness and compares the hashes of the decompressed samples.
#
# The C++ outputs of the database configs differ from Rust only by the hash and by the 3 bytes of
# padding of each contributing error entry, which C++ leaves uninitialized: those bytes are masked.
#
# Usage: cpp_parity.sh <rust acl_compressor> <C++ acl_compressor> <acl_bench> <acl_cpp_reference>
#                      <clips dir> <configs dir>
set -uo pipefail
rust=$1; cpp=$2; bench=$3; cpp_ref=$4; clips=$5; configs=$6
work=${PARITY_WORK:-$(mktemp -d)}; mkdir -p "$work/rust" "$work/cpp"
export rust cpp work

masked_equal() {
  [ "$(stat -c %s "$1")" = "$(stat -c %s "$2")" ] || return 1
  cmp -l "$1" "$2" | awk '
    $1 >= 5 && $1 <= 8 { next }
    $3 != 0 { bad = 1; exit }
    { if (first == "") first = $1; if (($1 - first) % 20 > 2) { bad = 1; exit } }
    END { exit bad }'
}
export -f masked_equal

for cfg in "$configs"/*.config.sjson; do
  for clip in "$clips"/*.acl; do echo "$cfg|$clip"; done
done | xargs -P "$(nproc)" -I{} bash -c '
  cfg=${1%%|*}; clip=${1##*|}; c=$(basename "$cfg" .config.sjson); n=$(basename "$clip" .acl)
  "$rust" "-acl=$clip" -test "-config=$cfg" "-out=$work/rust/$c.$n.acl" > /dev/null 2>&1; rr=$?
  "$cpp" "-acl=$clip" -test "-config=$cfg" "-out=$work/cpp/$c.$n.acl" > /dev/null 2>&1; rc=$?
  r=$work/rust/$c.$n.acl; p=$work/cpp/$c.$n.acl
  if [ $rr -ne 0 ] || [ $rc -ne 0 ]; then s="fail(rust=$rr,cpp=$rc)"
  elif [ ! -e "$r" ] && [ ! -e "$p" ]; then s=same_none
  elif [ -e "$r" ] && [ -e "$p" ] && cmp -s "$r" "$p"; then s=same
  elif [ -e "$r" ] && [ -e "$p" ] && [ "${c#uniformly_sampled_database}" != "$c" ] && masked_equal "$p" "$r"; then s=same_masked
  else s=diff; fi
  echo "$s $c $n"
' _ {} | sort -k2 > "$work/compression.txt"

echo "Compression, Rust vs C++:"
awk '{print $1}' "$work/compression.txt" | sort | uniq -c
grep -vE '^(same|same_masked|same_none) ' "$work/compression.txt" | head -50
status=0
grep -qvE '^(same|same_masked|same_none) ' "$work/compression.txt" && status=1

# Decompression: both libraries decompress the same clips, the C++ outputs. The hashes cover
# every sample of every track at several sample times. Database clips cannot be decompressed.
mkdir -p "$work/clips"
for f in "$work"/cpp/*.acl; do
  case $(basename "$f") in uniformly_sampled_database*) ;; *) cp "$f" "$work/clips/" ;; esac
done
"$bench" dump --all "$work/clips" > "$work/dump_rust.txt" 2>&1
"$cpp_ref" dump --all "$work/clips" | tr -d '\r' > "$work/dump_cpp.txt" 2>&1
echo "Decompression, Rust vs C++: $(wc -l < "$work/dump_rust.txt") Rust lines, $(wc -l < "$work/dump_cpp.txt") C++ lines"
if [ "$(wc -l < "$work/dump_rust.txt")" != "$(wc -l < "$work/dump_cpp.txt")" ]; then
  echo "Rust:"; tail -5 "$work/dump_rust.txt"; echo "C++:"; tail -5 "$work/dump_cpp.txt"
fi
if ! diff "$work/dump_cpp.txt" "$work/dump_rust.txt" > "$work/dump.diff"; then
  echo "$(grep -c '^>' "$work/dump.diff") lines differ:"; head -40 "$work/dump.diff"; status=1
fi
exit $status

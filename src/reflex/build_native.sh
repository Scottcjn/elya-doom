#!/bin/bash
# Doom for this PC, without a screen, as a shared library per game copy.
set -euo pipefail
cd "$(dirname "$0")/../.."
dg=third_party/doomgeneric-src/doomgeneric; out=build/native; mkdir -p $out
F="-g -O3 -march=native -fPIC -std=gnu11 -w -fwrapv -fno-strict-aliasing -DNATIVE -DNORMALUNIX -DLINUX -D_DEFAULT_SOURCE -DDOOMGENERIC_RESX=1 -DDOOMGENERIC_RESY=1 -I$dg -Isrc/guest -Isrc/reflex/include"
SRC=$(sed -n '/^SRC="/,/"$/p' src/guest/build.sh | tr -d '"' | sed 's/^SRC=//')
for s in $SRC m_fixed w_file w_file_stdc; do gcc $F -c $dg/$s.c -o $out/$s.o & done
for s in src/reflex/native_platform.c "$@"; do gcc $F -c $s -o $out/$(basename $s .c).o & done
wait
gcc -O3 -march=native -shared -fPIC -o $out/libpool.new src/reflex/pool.c -lpthread -ldl && mv $out/libpool.new $out/libpool.so
gcc -shared -o $out/libarena.new $(ls $out/*.o | grep -v speed_test) -lm && mv $out/libarena.new $out/libarena.so

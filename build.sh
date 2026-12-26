#!/bin/bash
# Build everything: Doom -> RISC-V -> weights -> engine.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
if command -v clang > /dev/null || [ ! -f build/doom.elf ]; then bash src/guest/build.sh; fi # a ready-made build/doom.elf will do as well
[ -f build/doom1.wad ] || cp third_party/wad-deb/x/usr/share/games/doom/doom1.wad build/
# The lab's own cast, story, sounds and rooms go into Doom's data. PLAIN=1 leaves Doom as id made it.
if [ -n "${PLAIN:-}" ]; then WAD=build/doom1.wad; else WAD=build/elya.wad; (cd src/art && python3 build_wad.py ../../build/doom1.wad ../../build/elya.wad); fi
python3 src/compiler/build_weights.py build/doom.elf $WAD build/doom.safetensors $([ -f build/reflex.npz ] && echo build/reflex.npz)
gcc -O2 -w -o build/refrun src/engine/refrun.c
# x86-64-v3 = AVX2; the engine switches to its AVX-512 loop by itself where there is one.
gcc -O3 -march=x86-64-v3 -mtune=native -Wall -Wno-unused-result -o build/netrun src/engine/netrun.c -lm
gcc -O3 -march=x86-64-v3 -mtune=native -shared -fPIC -Wall -Wno-unused-result -Wno-unused-function -o build/libdoom.so src/engine/libdoom.c -lm -lpthread
# Which llama.cpp: LLAMA_DIR has its headers, LLAMA_LIB its libraries (CUDA, ROCm, ...). Both must be the very same version.
LL=${LLAMA_DIR:-$HOME/llama-coder}
LB=${LLAMA_LIB:-$LL/build/bin}
g++ -O2 -Wno-deprecated-declarations -shared -fPIC -o build/liblm.so src/engine/lm.cpp -I$LL/include -I$LL/ggml/include -L$LB -lllama -lggml -lggml-base -Wl,-rpath,$LB
# Her language model with Doom's experts added to the same file.
[ -n "${APART:-}" ] || python3 src/compiler/merge_gguf.py "${ELYA_GGUF:-$HOME/sophianet/training/output/sophiacore-7b-q4_K_M.gguf}" build/doom.safetensors build/elya-doom.gguf

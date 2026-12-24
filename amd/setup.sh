#!/bin/bash
# Elya, with Doom inside, on an all-AMD Linux PC: Doom's weights on the processor, her language half on the Radeon (ROCm).
#
#   amd/setup.sh  your/doom1.wad  your/chat-model.gguf  [options for the game, see elya-doom --help]
#
# The first time it gets everything ready, then it starts the game; later the same line just starts it. It never needs root.
# llama.cpp with ROCm (1.3 GB to fetch, 2 GB unpacked) goes to build/rocm, or to $ROCM_DIR.
# Doom goes into a copy of your chat model. APART=1 saves that copy: each is then read from its own file.
# Her voice comes along (Kokoro, on the processor, 0.5 GB). VOICE=0 leaves it out: then she talks in subtitles.
# So do her ears (hold F8 and talk; on the processor as well, 0.2 GB). EARS=0 leaves them out: then you type.
# BUILD_ONLY=1 stops before anything runs on the Radeon.
set -euo pipefail
die() { printf '%s\n' "$@" >&2; exit 1; }
room() { [ "$(df --output=avail -BG "$1" | tr -dc '0-9\n' | tail -1)" -ge "$2" ] || die "Not enough room in $1: this needs $2 GB."; }
[ $# -ge 2 ] || die "$(sed -n '2,11s/^# \{0,1\}//p' "$0")"
wad=$(realpath -e "$1") gguf=$(realpath -e "$2")
shift 2
cd "$(dirname "$0")/.."
mkdir -p build

# llama.cpp with ROCm inside, from the project AMD's docs point to, 23 Dec 2026. Checksums are from its release page.
rel=b1416 commit=70138320ccbce7c21f6a59cb34c2d01f786dbbbe
package() {
    case $1 in
        gfx103[0124]) echo gfx103X 09d819a4c5e0abb1734e83e64f82e37d37a040070d170d9ec3f6a2fa805b0343 ;;
        gfx110[0123]) echo gfx110X bc1ad359259b9d6134db4b8cfece26c724c0ff4bbb7b5baeb21cadfe8d8a80c7 ;;
        gfx1150) echo "$1" c1537ddcd02326689bc967f5d3ad0d85143f083bd17660a7c5f66307aa112b8b ;;
        gfx1151) echo "$1" fb8247357724a54e90ffac9487c7ed8f17ba59bee76ab3f03bd0e3c91f705b1a ;;
        gfx1152) echo "$1" 06b7c0ef848cee1b1f8814c182899acf9d97463674ebea4325015ae7318ee2dd ;;
        gfx1153) echo "$1" 560a0d2c5cd5600b967f7b4d142715e25ad465fe6cb1b74cb6f7f440af511881 ;;
        gfx120[01]) echo gfx120X a0091b41c1ab1e08a4366ea429600fdd8a172942f8ab23937295feaf5335c50a ;;
    esac
}

# The Radeon: among those with a package, the one with the most compute units. ROCm numbers the cards in this same order.
most=0 n=0 gfx= seen=
for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [ -r "$p" ] || continue
    read -r v simd minor <<< "$(awk '{a[$1] = $2} END {print a["gfx_target_version"], a["simd_count"], a["drm_render_minor"]}' "$p")"
    [ "$v" -gt 0 ] || continue
    g=$(printf 'gfx%d%x%x' $((v / 10000)) $((v / 100 % 100)) $((v % 100)))
    seen="$seen $g"
    if [ -n "$(package "$g")" ] && [ "$simd" -gt "$most" ]; then
        most=$simd card=$n render=$minor gfx=$g
    fi
    n=$((n + 1))
done
[ -n "$seen" ] || die "No Radeon that can compute: the amdgpu driver lists none in /sys/class/kfd."
[ -n "$gfx" ] || die "Your Radeon:$seen. This script has packages for gfx1030-1032, 1034, 1100-1103, 1150-1153, 1200 and 1201."
read -r pkg sum <<< "$(package "$gfx")"
echo "Radeon: $gfx (of$seen) -> llama.cpp $rel for $pkg"

# clang and lld compile Doom's source code. Without them, a ready-made build/doom.elf will do.
need=() tools="g++:g++ curl:curl"
compile=1
[ -f build/doom.elf ] && ! { command -v clang && command -v ld.lld; } > /dev/null && compile=
[ -z "$compile" ] || tools="clang:clang ld.lld:lld git:git $tools"
for t in $tools; do command -v "${t%:*}" > /dev/null || need+=("${t#*:}"); done
[ ${#need[@]} = 0 ] || die "First install: ${need[*]}   (Ubuntu, Debian: sudo apt install ${need[*]})"
[ -z "$compile" ] || [ "$(clang -dumpversion | cut -d. -f1)" -ge 18 ] || die "Doom's source code needs clang 18 or newer, and yours is $(clang -dumpversion)." \
    "Ubuntu 22.04, Debian 12 and the like: https://apt.llvm.org has a newer one. Then: PATH=/usr/lib/llvm-18/bin:\$PATH amd/setup.sh ..."
grep -qw avx2 /proc/cpuinfo || die "The engine needs a processor with AVX2."

# The engine keeps the WAD in 5 MB of the game's memory: doom1.wad fits, the full games do not.
[ "$(head -c 4 "$wad" | tr -d "\0")" = IWAD ] && [ "$(stat -c %s "$wad")" -le $((5 << 20)) ] || die "$wad is not doom1.wad, the shareware game's data (about 4 MB)."
[ "$(head -c 4 "$gguf" | tr -d "\0")" = GGUF ] || die "$gguf is not a GGUF model."
grep -qaF '<|im_start|>' <(head -c 40M "$gguf" 2> /dev/null) || die "$gguf does not know ChatML (<|im_start|>)."

R=$(realpath -m "${ROCM_DIR:-build/rocm}")
lib=$R/llama-$rel-$pkg src=$R/llama.cpp-${commit:0:9} zip=llama-$rel-ubuntu-rocm-$pkg-x64.zip
mkdir -p "$R"
intact() { echo "$sum  $R/$zip" | sha256sum -c > /dev/null 2>&1; }
if [ ! -f "$lib/.ok" ]; then
    room "$R" 4
    intact || curl -fL -C - --retry 5 -o "$R/$zip" "https://github.com/lemonade-sdk/llamacpp-rocm/releases/download/$rel/$zip"
    intact || die "The download is damaged: wrong checksum. Delete $R/$zip and try again."
    python3 "$PWD/amd/unpack.py" "$R/$zip" "$lib"
    touch "$lib/.ok"
    rm "$R/$zip"
fi
if [ ! -d "$src" ]; then # its headers, from exactly the same version
    for h in include/llama.h ggml/include/{ggml,ggml-alloc,ggml-backend,ggml-cpu,ggml-opt,gguf}.h; do
        curl -fsSL --create-dirs -o "$src.part/$h" "https://raw.githubusercontent.com/ggml-org/llama.cpp/$commit/$h"
    done
    mv "$src.part" "$src"
fi

# Doom's source code (GPL) becomes weights, with your WAD in them; then the engine, and one model file.
# All of it again when your files change, or ours after an update.
export PATH=$PWD/build/venv/bin:$PATH
ours=$(find build.sh build/reflex.npz src/{art,compiler,engine,guest,heed,taste} -type f ! -name '*.pyc' -exec sha256sum {} + | LC_ALL=C sort | sha256sum | cut -c1-16 || :)
want="$rel $pkg ${APART:+apart }$ours $(stat -c '%n %s %Y' "$wad" "$gguf" $([ -n "$compile" ] || echo build/doom.elf) | tr '\n' ' ')"
if [ "$(cat build/amd.ok 2> /dev/null)" != "$want" ]; then
    # After APART=1 this name is a link to your own model, and the copy would be written right over it: so away with the old one first.
    [ -L build/elya-doom.gguf ] || [ ! "$gguf" -ef build/elya-doom.gguf ] || die "$gguf is the copy with Doom in it. Name the chat model it was made from."
    rm -f build/elya-doom.gguf
    if [ -n "${APART:-}" ]; then room build 2; else room build $(($(stat -c %s "$gguf") / 1000000000 + 2)); fi
    if [ ! -x build/venv/bin/pip ] && ! python3 -m venv build/venv > /dev/null 2>&1; then # no python3-venv here: fetch pip itself
        python3 -m venv --clear --without-pip build/venv
        curl -fsSL -o build/get-pip.py https://bootstrap.pypa.io/get-pip.py
        build/venv/bin/python3 build/get-pip.py -q
        rm build/get-pip.py
    fi
    build/venv/bin/python3 -m pip install -q numpy scipy pillow 'pygame; python_version<"3.14"' 'pygame-ce; python_version>="3.14"' safetensors
    if [ -n "$compile" ] && [ ! -d third_party/doomgeneric-src/doomgeneric ]; then
        git clone -q https://github.com/ozkl/doomgeneric third_party/doomgeneric-src
        git -C third_party/doomgeneric-src checkout -q e257a09527062bfb986b6e5e0780839b6cbd5b71
    fi
    [ "$wad" -ef build/doom1.wad ] || cp "$wad" build/doom1.wad
    LLAMA_DIR=$src LLAMA_LIB=$lib ELYA_GGUF=$gguf ./build.sh
    [ -z "${APART:-}" ] || ln -sfn "$gguf" build/elya-doom.gguf
    echo "$want" > build/amd.ok
fi
[ -z "${APART:-}" ] || set -- --doom "$PWD/build/doom.safetensors" "$@"

# Her voice and her ears. Nothing about them is worth stopping for.
export ORT_DISABLE_TELEMETRY=1 # onnxruntime, which computes both, reports to Microsoft unless told not to
fetch() { # CHECKSUM FILE URL: prints why not, if it did not come through. Half a file is continued next time
    local name=${2##*/}
    fine() { echo "$1  $2" | sha256sum -c > /dev/null 2>&1; }
    ! fine "$1" "$2" || return 0
    [ ! -e "$2.wrong" ] || { echo "$name came with a wrong checksum, delete ${2%/*} to try again"; return; }
    fine "$1" "$2.part" || curl -fL -C - --retry 5 -o "$2.part" "$3" || { [ $? != 22 ] || rm -f "$2.part"; echo "$name did not come through"; return; }
    fine "$1" "$2.part" || { rm "$2.part"; touch "$2.wrong"; echo "$name came with a wrong checksum, delete ${2%/*} to try again"; return; }
    mv "$2.part" "$2"
}
voice() { # prints why not, if it cannot be
    local k=build/kokoro from=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1 why
    [ ! $k/.ok -nt build/venv/pyvenv.cfg ] || return 0
    mkdir -p $k
    (room $k 2) 2>&1 || return 0
    build/venv/bin/python3 -m pip install -q --ignore-requires-python kokoro-onnx==0.6.1 > $k/log 2>&1 || { echo "pip could not install kokoro-onnx, see $k/log"; return; }
    why=$(fetch bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d $k/voices-v1.0.bin $from/voices-v1.0.bin)
    [ -n "$why" ] || why=$(fetch beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a $k/kokoro-v1.0.onnx $from/kokoro-v1.0.onnx)
    [ -z "$why" ] || { echo "$why"; return; }
    [ "$(echo "Good evening." | timeout 60 build/venv/bin/python3 src/app/voice.py 2>> $k/log | wc -c)" -gt 10000 ] || { echo "it makes no sound on this PC, see $k/log"; return; }
    touch $k/.ok
}
why=
[ "${VOICE:-1}" = 0 ] || why=$(voice)
[ -z "$why" ] || echo "She talks in subtitles this time. Her voice: ${why%.}. (VOICE=0 leaves it out.)"
[ "${VOICE:-1}" != 0 ] && [ -z "$why" ] || set -- --quiet "$@"
ears() { # the same for her ears
    local e=build/ears m=sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8 why
    [ ! $e/.ok -nt build/venv/pyvenv.cfg ] || return 0
    mkdir -p $e/ears-models
    (room $e 1) 2>&1 || return 0
    python3 -c "import ctypes; ctypes.CDLL('libpulse.so.0')" 2> /dev/null || { echo "there is no libpulse here (Ubuntu, Debian: sudo apt install libpulse0)"; return; }
    build/venv/bin/python3 -m pip install -q sherpa-onnx==2.0.4 onnxruntime > $e/log 2>&1 || { echo "pip could not install sherpa-onnx, see $e/log"; return; }
    why=$(fetch 4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2 $e/ears-models/silero_vad_v6.onnx https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.2.1/faster_whisper/assets/silero_vad_v6.onnx)
    if [ -z "$why" ] && [ ! -f $e/ears-models/$m/tokens.txt ]; then
        why=$(fetch f628312e9fdf8686374cb01a69425c41732529d540860311f16f37cbc32cfe9b $e/$m.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$m.tar.bz2)
        [ -n "$why" ] || { python3 -c "import sys, tarfile; tarfile.open(sys.argv[1]).extractall(sys.argv[2], filter='data')" $e/$m.tar.bz2 $e/ears-models 2>> $e/log && rm $e/$m.tar.bz2; } || why="$m.tar.bz2 does not unpack, see $e/log"
    fi
    [ -z "$why" ] || { echo "$why"; return; }
    [ -n "$(timeout 60 build/venv/bin/python3 src/app/ears.py cpu $e/ears-models/$m/test_wavs/0.wav 2>> $e/log)" ] || { echo "they understand nothing on this PC, see $e/log"; return; }
    touch $e/.ok
}
why=
[ "${EARS:-1}" = 0 ] || why=$(ears)
[ -z "$why" ] || echo "You type this time. Her ears: ${why%.}. (EARS=0 leaves them out.)"
[ -z "${BUILD_ONLY:-}" ] || { echo "Ready. Nothing ran on the Radeon. The same line without BUILD_ONLY starts the game."; exit; }

# From here on the Radeon works.
[ -e /dev/kfd ] || die "No /dev/kfd: this kernel's amdgpu driver came without its computing half."
[ -r /dev/kfd ] && [ -w /dev/kfd ] || die "You may not compute on the Radeon yet: sudo usermod -aG $(stat -c %G /dev/kfd /dev/dri/renderD"$render" 2> /dev/null | sort -u | paste -sd,) $USER   and log in again."
export HIP_VISIBLE_DEVICES=$card
unset CUDA_VISIBLE_DEVICES # ROCm reads this one too: set to nothing, it hides the Radeon
export SDL_FRAMEBUFFER_ACCELERATION=0 # or SDL draws the window with OpenGL, on the same Radeon
screen=
grep -qsx connected /sys/class/drm/renderD"$render"/device/drm/card*/card*-*/status && screen=1
# Steps of 512 tokens hung our Radeon 780M, which draws the screen as well; steps of 128 ran. So take short ones there.
[ -z "$screen" ] || export LM_UBATCH=${LM_UBATCH:-64}
# ./elya-doom, started without this script, reads these: the same Radeon, the same care.
printf 'export HIP_VISIBLE_DEVICES=%s SDL_FRAMEBUFFER_ACCELERATION=0%s\nunset CUDA_VISIBLE_DEVICES\n' "$card" "${LM_UBATCH:+ LM_UBATCH=\${LM_UBATCH:-$LM_UBATCH\}}" > build/start.env
if [ ! -f build/radeon.ok ]; then
    if [ -n "$screen" ]; then
        echo "This Radeon also draws your screen. If it hangs, the driver resets it: windows can crash, and the whole PC can freeze."
        echo "That happened on our own laptop. See amd/README.md."
    fi
    read -rp "Save your work, then press Enter to try the Radeon (Ctrl-C: not now). "
    # 3: it works, but its memory is full. She says so herself, and waits for room.
    python3 "$PWD/amd/try.py" "$lib" && touch build/radeon.ok || [ $? = 3 ] || die "ROCm finds no way to use this Radeon with your kernel, $(uname -r)." \
        "Linux 6.12 up to 6.17.8 refuses some of them (gfx1102, gfx1103, gfx115x) a work queue: use 6.17.9 or later (or 6.12.59 or later in that series), on Ubuntu 6.17.0-14 or later. gfx115x: see amd/README.md."
fi
exec ./elya-doom --elya "$@"

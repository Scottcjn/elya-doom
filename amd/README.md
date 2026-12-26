# Elya, with Doom inside, on an all-AMD PC

The real 1993 Doom, turned into the weights of a chat model. While Doom runs, the model writes 75,000 to 110,000 tokens for every picture. A small trained net does the walking and shooting; a 7B language model picks the targets, does what you tell it and talks back, aloud. You hold a key and talk to it, or you type. This is the version for PCs with AMD parts only: no NVIDIA card, no CUDA.

**See it run:** [YouTube](https://youtu.be/45OcvjqTjXI), [BoTTube](https://bottube.ai/watch/Zes7k1mK2Jr).

It works. On a desktop with a Ryzen 9 7900X and a Radeon RX 9060 XT she plays at about 63 pictures a second on average, and she is on her way 0.04 seconds after you have told her something, 0.17 seconds at the slowest inside a level.

## What runs where

| part | runs on | why |
|---|---|---|
| Doom, as compiled weights | the processor, one core | every token needs the one before it, so there is nothing to do side by side |
| her reflexes | the processor | a small net, 17 decisions a second |
| her language half, 7B | the Radeon, through ROCm | llama.cpp b1416, with AMD's ROCm packed inside: nothing to install |
| her voice | the processor | a small speech model, busy only while she makes a sentence |
| her ears | the processor | a small speech recognizer, busy only while you hold the key |

## What you need

- **Linux** on a 64-bit PC. It does not run on Windows.
- **A processor with AVX2.** Zen 2 and Zen 3 are fine; where there is AVX-512 (Zen 4 and later), the engine uses it by itself.
- **A Radeon** with one of these chips: gfx1030, 1031, 1032, 1034 (most of the RX 6000 series), gfx1100 to 1103 (RX 7000, Radeon 780M), gfx1150 to 1153 (Radeon 890M, Strix Halo), gfx1200, 1201 (RX 9000). `setup.sh` finds out what you have; with several cards it takes the biggest one it has a package for. Her model takes 5.1 GB of graphics memory.
- **Your own `doom1.wad`**, the data of the shareware game. We do not ship or download it. The full games do not fit.
- **Your own chat model** as a GGUF file: ours is SophiaCore 7B, our fine-tune of Qwen2.5-7B-Instruct (Apache-2.0), 4.7 GB at Q4_K_M. The two small trained layers in `src/heed/heed.npz` and `src/taste/taste.npz` are tied to that model's layers and width; another ChatML model needs them retrained (`src/heed/train_heed.py`, `src/taste/train_taste.py`).
- **These packages:** `clang lld g++ git curl python3`, with clang 18 or newer (Ubuntu 22.04 and Debian 12 have 14). clang and lld are only there to compile Doom's source code; with a finished `build/doom.elf` you can do without both. Worth having as well: `fonts-ebgaramond-extra`, for the lettering between the levels. Without it a plainer font takes its place.
- **Disk:** 4 GB for llama.cpp with ROCm while it unpacks (2 afterwards), then the size of your chat model and 2 GB more, because Doom goes into a copy of it. With `APART=1` there is no copy, and those 2 GB will do. Her voice takes half a GB more, her ears 0.2 GB.
- **A microphone,** if you want to talk to her, and PulseAudio or PipeWire, which nearly every Linux desktop has. Without them you type.

## How to run it

    git clone https://github.com/Scottcjn/elya-doom  &&  cd elya-doom
    amd/setup.sh  path/to/doom1.wad  path/to/chat-model.gguf

The first time it finds your Radeon, fetches the matching llama.cpp (1.3 GB) and checks its checksum, compiles Doom's source code into weights together with your WAD, builds the engine, adds Doom to a copy of your chat model, and fetches her voice. Then it asks before it tries the Radeon, and starts the game. It never needs root. Later the same line just starts the game, and so does `./elya-doom --elya`; after an update of this folder the long line first builds everything again.

Then hold F8 and say what you want, or type it and press Enter: "grab that shotgun", "shoot the toaster", "find the exit". The panel at the bottom right shows what she is running on. Options for the game go at the end of the line; `./elya-doom --help` lists them. For a video of her (this needs `ffmpeg`, and about 1 MB for every second):

    amd/setup.sh  path/to/doom1.wad  path/to/chat-model.gguf  --record $PWD/show.mp4  --seconds 120  --say "@12 shoot the toaster"

`--say` speaks to her for you, here after 12 seconds. `@E1M4+5` means 5 seconds into the fourth level.

- `BUILD_ONLY=1 amd/setup.sh ...` stops before anything runs on the Radeon.
- `APART=1 amd/setup.sh ...` makes no second copy of your chat model.
- `VOICE=0 amd/setup.sh ...` leaves out her voice: she talks in subtitles.
- `EARS=0 amd/setup.sh ...` leaves out her ears: you type.
- `ROCM_DIR=/big/disk amd/setup.sh ...` puts llama.cpp somewhere else.
- `LM_UBATCH=32 amd/setup.sh ...` gives the Radeon shorter jobs. (It is 64 tokens at a time if the Radeon draws your screen, otherwise 512.)
- After `BUILD_ONLY=1` you can play yourself, without the Radeon: `./elya-doom --play --mute --doom $PWD/build/doom.safetensors`. She needs the Radeon: her goals come from her language half.

## Her voice

She speaks with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), a small open speech model. Its weights are under the Apache License 2.0. It runs on the processor; the Radeon has nothing to do with it.

- **What comes along:** 354 MB of model files from the kokoro-onnx project, checked against their checksums, and some Python packages. Together they take 470 MB on the disk. It needs Python 3.10 to 3.14.
- **What it costs while she plays:** a quarter of a processor thread on average, up to four in a second in which she makes a sentence, and half a GB of memory. The game shows as many pictures as without it.
- **How long you wait:** you hear her about a third of a second after she has chosen her line. A long sentence takes longer: for the 7.8 seconds in which she lists her hardware it was 1.3 s.
- **If something about it fails,** `setup.sh` says so in one line and she plays on with subtitles. If it fails in the middle of a game, too.
- The library that computes it, onnxruntime, reports to Microsoft that it is being used, unless it is told not to. `setup.sh` tells it not to.

## Her ears

Hold F8, talk, let go. The microphone is only open while you hold the key. What you say stays on your PC, and none of it is saved.

- **What comes along:** Parakeet, a small speech recognizer by NVIDIA (110 million weights), in the form [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) made of it, and the Silero voice detector. 130 MB to fetch, 0.2 GB on the disk, checked against their checksums. English only.
- **How quick it is:** it writes along while you talk. When you let go of the key, the text is there within 0.06 s. If you go quiet with the key still down, she does not even wait for that.
- **How well it hears:** 121 of 144 spoken orders came through with every word that matters (84%). Those are 72 sentences, two of our twelve synthetic voices each, with an echo and noise added: 92% of the clean ones, 58% when the noise was nearly as loud as the voice. Coughs, claps and humming never became words. We have not heard a real person at a microphone on this PC yet.
- **What it costs:** one and a half processor threads while you hold the key, nothing otherwise, and 0.3 GB of memory.

## Measured

On that desktop: Ryzen 9 7900X, Radeon RX 9060 XT with 16 GB, Ubuntu 24.04, kernel 6.8 with AMD's own driver (amdgpu-dkms 6.12.12), MES firmware 0x8b. Nothing else was running, and there was no screen: the pictures were counted, not shown. The game rows are from 25 December 2026, with SophiaCore 7B (Qwen2.5-7B, 4.7 GB). Rows that depend on her earlier base, or that test only Doom and her ears, say so.

| what | result | how it was measured |
|---|---|---|
| the whole game | 63 pictures a second on average, median 67 | 120 seconds, her voice on, counted inside the levels. Doom needs 35; 3 of 238 half-seconds were under it |
| her own decisions | 0.04 s, one in ten over 0.08 s | 207 decisions in a four-minute game. The slowest took 0.14 s |
| from your order to her move | 0.04 s, never over 0.17 s inside a level | 26 orders in 150 seconds. Two more came between two levels and took 0.74 and 1.98 s |
| from your order to her voice | about 0.75 s for a short line | 0.44 s after the order her first sentence is ready; 0.31 s for the speech model to say it. A sentence lasting 7.8 s took 1.31 s to make |
| thinking of six lines at once | 174 tokens a second | she writes six answers side by side in the game's own engine, 78 tokens in 0.45 s, and says the best one |
| orders she understands | 99%, 229 of 232 | 232 sentences she had never seen, one try each. 24 of 24 in the full in-game set |
| from letting go of F8 to the words | 0 to 0.06 s | 144 spoken orders, fed in where the microphone's sound would come |
| from letting go of F8 to her move | 0.04 s, one in ten over 0.17 s | 36 spoken orders in one game, by our synthetic voices, half of them with noise. Sometimes she has moved before the key is up; the slowest took 1.9 s. Her voice came after 0.66 s, one in ten over 1.05 s. 28 of the 36 arrived with every word that matters |
| the Radeon | 20% busy, 36 watts, 5.1 GB of graphics memory | the driver's own counters, once a second after the first minute, in a four-minute game |
| the processor | 1.25 of its 24 threads, 1.9 GB of memory | the same game. Highest moment: 4.7 threads, 5.0 GB |
| the language half alone | reads 2,279 tokens a second, writes 61 | llama-server, a prompt of about 500 tokens and 128 written, median of five runs. With MES 0x8b, idle and after work: 2% busy, 31 MHz, 9.0 W, with four queues or one |
| Doom alone, first level | 66 pictures a second, with AVX2 only 68 | earlier runs, engine unchanged: as fast as it goes while she plays, three runs of 2,100 pictures each |
| Doom alone, id Software's own three demos | 81, 88 and 86 pictures a second, 0 errors in 842 million tokens | `src/bench/demos.py`, one core, engine unchanged. id's levels take fewer tokens for a picture than ours. More in [BENCHMARKS.md](../BENCHMARKS.md) |
| is it really Doom? | 55.6 million tokens, 0 mismatches | earlier run, engine unchanged: 500 pictures, compared after every token with a normal computer running the same program: every register, every byte. Once with AVX-512, once with AVX2 |
| getting ready | 1 minute 38 seconds | earlier run with the 8B base: `APART=1 BUILD_ONLY=1 amd/setup.sh` in a fresh copy of this folder: with the downloads and her voice, but with a finished `build/doom.elf` and without a copy of the chat model. It took 2.4 GB of disk |

## What to know before you start

- **We have seen the whole game on one Radeon,** the RX 9060 XT, in a PC without a screen: we watched recordings. For the other chips there is a package, but we have not tried them.
- **A Radeon inside the processor is a risk.** It usually draws your screen as well, and it needs a new kernel: from 6.12 up to 6.17.8 Linux refuses this ROCm a work queue on gfx1103 and gfx115x (and on gfx1102, the RX 7600). The 6.12 series is fine again from 6.12.59 on. For gfx115x AMD asks for [newer kernels still](https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html). We saw that on the 780M; for the others we read it in the kernel's source. On our laptop with a Radeon 780M and such a kernel we got around that, and then three of four tests hung the Radeon. The driver reset it, and a window crashed. We have not tried it there again. `setup.sh` warns you, asks first and gives such a Radeon short jobs. Save your work.
- **A Radeon with nothing to do can stay at full clock.** An RX 9000 with MES firmware older than 0x8b calls itself 100% busy for as long as a program with ROCm holds four hardware queues, and that is the default ([ROCm issue 5706](https://github.com/ROCm/legacy-rocm-build/issues/5706)). Ours had 0x7b: with the 8B chat model of the time loaded and nothing to do it drew 35 to 37 watts at 3,470 MHz, and with one queue 9 watts at 31 MHz. The game asks for one, so you need not do anything; for other programs there is `GPU_MAX_HW_QUEUES=1`. Newer firmware cures it: with 0x8b, out of linux-firmware 20260622, the same PC with the same driver rested at 9.0 W and 31 MHz with all four queues on the 7B model, and read and wrote at the same speed as with one. In that boot she played at 63 pictures a second on average and the kernel said nothing. Linux 7.0 and newer avoids it in the driver; we have not tried that. This shows your version, without root: `cat /sys/class/drm/card*/device/fw_version/mes_fw_version`. If you use AMD's own driver package, the firmware comes with it, in `/lib/firmware/updates`, and a newer `linux-firmware` from your distribution does not replace it. Thanks to Hakob Arzumanyan, who [explained it to us](https://devcommunity.amd.com/t/11318/2).
- **Two small layers were trained on our own language model.** They read its inner state: one hears what you want, the other picks the best of her six lines. They are tied to SophiaCore 7B's layers and width; another model needs them retrained.

## If it does not work

- **"llama.cpp finds no graphics card"** on a Radeon that worked a minute ago, and `journalctl -k | grep PSP` says "PSP create ring failed": the driver puts a Radeon without a screen to sleep after 5 seconds, and it did not wake up. That happened to us once in 157 times, when a game started just as the card was falling asleep. Restart the PC. The kernel option `amdgpu.runpm=0` keeps it awake.
- **"She talks in subtitles this time"**: the same line says what is wrong with her voice, and `build/kokoro/log` often says more. The next start tries again.
- **"You type this time"**: the same line says what is wrong with her ears, and `build/ears/log` often says more. The next start tries again. If the red "listening" appears under the picture but nothing you say does, look which microphone your desktop has chosen, or name one with `EARS_MIC=`.
- **"Her language half does not fit on the graphics card"**: something else has its memory; she needs about 6 GB. Close it, and she wakes up by herself within some seconds. Until then she plays on, without a word and without listening. Meanwhile llama.cpp complains in the terminal every few seconds: that is only her trying again.
- **"The Radeon cannot open a work queue"**: your kernel does not get along with this ROCm. Use 6.17.9 or later, or 6.12.59 or later in the 6.12 series, on Ubuntu 6.17.0-14 or later. For gfx115x see [AMD's list](https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html).
- **"llama.cpp finds no graphics card: her language half runs on the processor"**: then she stays silent; in our test she made no decision in 170 seconds. ROCm also reads `CUDA_VISIBLE_DEVICES`, and set to nothing it hides the Radeon as well. `setup.sh` clears it; do the same if you start the game yourself.
- **The screen freezes for some seconds, windows crash**: the Radeon hung and was reset. `journalctl -k | grep -E "MES failed|GPU reset"` shows it. Stop there and do not just try again: on our laptop such hangs have also frozen the whole machine.

## Whose work this is

Doom's source code is under the GNU General Public License, version 2, and so is what we compiled from it: the weights that hold Doom. The files that `setup.sh` builds also contain data from your `doom1.wad`, so do not pass them on. The chat base in this repository is SophiaCore 7B, our fine-tune of Qwen2.5-7B-Instruct (Apache License 2.0); the rows above marked earlier, and the measurements from 23 and 24 December, used our previous Hermes-3 Llama-3.1 8B base. llama.cpp and ROCm come with licences of their own. So does her voice: Kokoro's weights are under the Apache License 2.0, and eSpeak NG, which tells it how a word is pronounced, is under the GPL, version 3. And so do her ears: [Parakeet](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) is by NVIDIA, under CC BY 4.0, Silero VAD is under the MIT License, sherpa-onnx under the Apache License 2.0.

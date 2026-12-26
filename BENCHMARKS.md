# What we measured, and what others did before us

25 December 2026. Every number of ours can be repeated with the scripts named here. Every number of somebody else has a link.

## In short

- **The complete 1993 Doom runs in the weights of a network, exactly, at 63 to 88 pictures a second on one processor core.** It takes live input.
- **We are not the first to run Doom inside a transformer.** Monty Bichouna's [firebrand](https://nostalgia.dev/posts/running-doom-inside-a-transformer/) did it in October 2026: id Software's first demo from beginning to end, every picture right, in 111 CPU-hours. The same demo takes our network 78 seconds on one core, about 5,000 times less processor time. (His processor was a Ryzen 7 5800X, ours a laptop's Ryzen 7 8845HS. A Ryzen 9 7900X needs 63 seconds.)
- **As far as we have found, it is the only one that runs the complete game exactly and fast enough to play,** and the only one whose own model plays it. We searched until 24 December 2026. If you know another, tell us and we will correct this page.
- **The same file holds SophiaCore 7B, our fine-tune of Qwen2.5-7B-Instruct (Apache-2.0),** unchanged down to the last byte. It picks the targets, understands orders and talks, while a small trained net steers and shoots. Timings below are from SophiaCore 7B unless marked as the earlier base; Doom's own weights and engine are the same.
- It took some special-purpose machinery to get there. See [What this is not](#what-this-is-not).

## Is it really Doom?

The shareware game, version 1.9, brings three recordings of its makers playing. They are the classic test: one wrong bit anywhere, and the player walks into a wall. `src/bench/demos.py path/to/doom1.wad` plays them in the network and compares twice:

1. After every single token with a reference RISC-V processor: each register the network wrote, each byte it stored, the next token.
2. Every picture with Doom's published source code, not a line changed, built for the PC by gcc.

| demo | game steps | pictures | tokens | instructions | errors against the reference | pictures unlike the gcc build |
|---|---|---|---|---|---|---|
| 1 | 5,026 | 5,064 | 390,561,046 | 4,771,362,312 | 0 | 1 |
| 2 | 3,836 | 3,874 | 282,136,343 | 3,517,556,236 | 0 | 0 |
| 3 | 2,134 | 2,172 | 169,390,074 | 2,009,859,464 | 0 | 0 |
| all | 10,996 | 11,110 | 842,087,463 | 10,298,778,012 | 0 | 1 |

We ran all of this on two PCs, with the same result down to the last token.

The one picture differs in one pixel. There Doom reads one byte past the end of a texture and shows whatever lies next to it in memory. That is a slip in the original, and what lies there is up to the computer. It does this in 28 more pictures of the three demos when the data file is read piece by piece, as the published source does it; the table counts the build that keeps the file in memory as one piece, as the network does.

Our engine takes shortcuts, so we also did it the long way:

- **Plain PyTorch,** sharing no code with the engine: dense matrices, ReLU, real softmax attention over all 16,777,216 memory cells, argmax over the whole vocabulary. 960 tokens from nine places in demo 1: every register after every token and every memory cell at the end are identical. (`src/check/torch_check.py`)
- **The next token** chosen by scoring all 16,857 tokens instead of looking it up: 3,476,583 tokens, always the same one. (`netrun ... --argmax`)
- **Break one weight** and the game breaks. (`src/check/break_test.py`)

## How fast?

On one core, in the network:

| | a laptop's Ryzen 7 8845HS | a desktop's Ryzen 9 7900X |
|---|---|---|
| **demo 1**, 5,064 pictures | 77 to 80 s: 63 to 66 pictures a second | 62.8 s: 81 pictures a second |
| demo 2, 3,874 pictures | 54 to 57 s: 68 to 72 | 44.1 s: 88 |
| demo 3, 2,172 pictures | 31 to 33 s: 66 to 70 | 25.3 s: 86 |

(The laptop at full power; when it saves power it is about 50 a second. With AVX2 instead of AVX-512 it takes 73 s for demo 1.)

Demo 1 in other ways, on the laptop:

| | time | pictures a second |
|---|---|---|
| the same machine code on a simple RISC-V emulator | 15.4 s | 330 |
| Doom built by gcc, straight on the PC | 0.9 s | 5,600 |
| the network in plain PyTorch, on its RTX 4070 | 2 to 4 tokens a second | hours for a single one |

So the network costs about five times as much as emulating the same program the ordinary way, and 85 times as much as simply running Doom.

The whole game, with the chat model thinking and talking and the small net playing, runs at 63 pictures a second on average (median 67) on an all-AMD PC: [amd/README.md](amd/README.md).

## Before us

At a glance, as of 25 December 2026:

| | GameNGen | Neural Doom | torchwright | firebrand | Qwenputer and Doom | **this** |
|---|---|---|---|---|---|---|
| the complete game | its looks | yes | the drawing | yes | a small version | **yes** |
| exact | no | yes | 97% | yes | yes | **yes** |
| fast enough to play, in the network | yes | no | no | no | no | **yes** |
| takes live input there | yes | no | no | no, a recording | no | **yes** |
| the model plays it, takes orders, talks | no | no | no | no | no | **yes** |
| in one file with a chat model | no | no | no | no | yes | **yes** |
| other programs without new weights | no | in principle | no | yes | yes | no |
| runs in ordinary LLM software | no | no | yes | no | yes, slowly | no |

And in more detail:

| | what runs in the weights | exact? | how fast | live? | in a chat model? |
|---|---|---|---|---|---|
| [GameNGen](https://arxiv.org/abs/2408.14837) (Google, 2024) | a diffusion model that has learned from watching what Doom looks like | no, and it does not claim to be; it remembers "a little over 3 seconds" | 20 pictures a second on a TPU | yes | no |
| [Neural Doom](https://quazim0t0-neural-doom.hf.space/) (June 2026) | a PC processor made of small trained nets, running Doom | yes, one picture | 102 minutes for that picture; its playable mode runs in an ordinary C program | the playable mode | no |
| [torchwright](https://ood.dev/posts/doom/) (Rob Porter, August 2026) | "Doom's renderer, not the complete game" | 97% of the pixels | 0.0004 pictures a second on a B200 | no | no, but it is a stock Phi-3 checkpoint |
| [firebrand](https://nostalgia.dev/posts/running-doom-inside-a-transformer/) (Monty Bichouna, October 2026) | a RISC-V computer; the complete Doom is its prompt | yes, all 5,064 pictures of demo 1 | 111 CPU-hours for those (2.4 minutes of play) | a recorded demo | no |
| [Qwenputer](https://divagr.com/blog/qwenputer) (Divyansh Agrawal, October 2026) and [Doom on it](https://github.com/Ad1tyaNarayana/qwenputer-doom) (Aditya Narayana) | a RISC-V computer; a Doom for microcontrollers | yes, one picture, 6,342,933 tokens | 24 to 51 minutes for that picture on an RTX 5070 Ti | no | yes, inside the layers of Qwen3.5-4B |
| **this** (December 2026) | the complete Doom, compiled piece by piece | yes, all 11,110 pictures of three demos | 63 to 88 pictures a second on one core | yes: keyboard, the small net, or orders | yes, beside its layers |

Others have shown that programs can be compiled into weights at all, long before anybody tried Doom: [RASP](https://arxiv.org/abs/2106.06981), [Tracr](https://arxiv.org/abs/2301.05062), [looped transformers](https://arxiv.org/abs/2301.13196), [Percepta's transformer-vm](https://github.com/Percepta-Core/transformer-vm). [chipformer](https://github.com/divagr18/chipformer) plays small CHIP-8 games live with the same kind of arithmetic we use.

**Where the speed comes from.** firebrand and ours carry out about the same number of instructions for demo 1: 5.45 and 4.77 billion. firebrand's weights are a computer that reads the program, and write ten tokens for every instruction. In ours the program itself is compiled into the weights: every straight piece of Doom's machine code is one expert, one token runs the whole piece (12 instructions on average), and only that one expert out of 16,857 has to be computed. That makes 0.39 billion tokens instead of 72.6 billion.

**What they can do and ours cannot.**
- firebrand and Qwenputer run any program you give them. Ours is compiled for Doom; another program means compiling again.
- firebrand's memory is an ordinary context that only ever grows. Ours is a table that gets overwritten.
- torchwright's model is a stock checkpoint, and Qwenputer also runs, slowly, in Hugging Face's own code. Ours needs its own engine to be fast.
- GameNGen learned Doom from watching it. Ours needs the source code, and knows nothing beyond it.

## Does she play well?

The small net steers, aims and shoots 17 times a second, in real time: the game never waits. It gets about 140 numbers from the game's memory: what is in line of sight, her own state, and the next steps of a path from the level's map. **It does not look at the picture.** ViZDoom's competitions ruled that out for good reason, so do not compare this with agents that play from pixels.

192 games each, from the level's own start, until the exit, death or three minutes (`src/bench/play.py`):

| level | easiest | normal ("Hurt me plenty") | hard ("Ultra-Violence") |
|---|---|---|---|
| E1M1, the original | 192 of 192, typically 12 s | 192 of 192, typically 12 s | 163 of 192 |
| E1M2 to E1M7, the originals | 0 | 0 | 0 |
| our own four levels | | 768 of 768, typically 11 to 15 s | 729 of 768 |

E1M1 and our own levels were in the net's training, and so were E1M5 and E1M7 at first. Those need a key or a switch on the way, or a walk through slime. The small net alone does not manage that, and in our first tries on E1M2 all of her together did not either.

For orientation, with other inputs and other rules: GPT-4 did not reach the end of E1M1 in any of its games and took [about a minute for every step](https://arxiv.org/abs/2403.05468); in [VideoGameBench](https://arxiv.org/abs/2505.18134) no language model reached the first checkpoint of Doom II; a [simulated fly's wiring](https://github.com/Aur1ety/DOOM-x-Fly) that sees the screen leaves E1M1 in 57% of its games on the easiest setting, and its author's script that knows the map in 98%.

A language model that decides while something faster acts is not our idea either: [doomLaya](https://github.com/azalio/doomLaya) does it in Doom.

## Does she listen?

| | |
|---|---|
| typed orders understood | 229 of 232 on one try: 232 sentences she had not been trained on (`src/check/order_test.py --unseen --quick`, Radeon PC). 24 of 24 in the full in-game set |
| her own decisions | 0.04 s typically, one in ten over 0.08 s; the slowest of 207 in a four-minute game took 0.14 s (Radeon PC) |
| from the order to her move | 0.04 s typically, 0.17 s at most while she is in a level (26 orders in 150 seconds on the Radeon PC; two between levels took 0.74 and 1.98 s) |
| from the order to her voice | about 0.75 s for a short line: 0.44 s to her first sentence, 0.31 s for the speech model; a sentence lasting 7.8 s took 1.31 s to make |
| thinking of six lines at once | 174 tokens a second: 78 tokens in 0.45 s in the game's own engine (`tools/batch7b.py`) |
| spoken orders that came through with every word that matters | 121 of 144: 92% of the clean ones, 58% when the noise was nearly as loud as the voice (`src/check/ears_test.py`, twelve synthetic voices) |
| from letting go of the key to the words | 0.06 s at most, on four threads of the Ryzen 9 7900X |
| from letting go of F8 to her move | 0.04 s typically, one in ten over 0.17 s; her voice after 0.66 s (36 spoken orders in one game, half with noise) |

The sentences, for training and for the test, were written by language models, not by an audience. The two small recognizers for speech, Whisper and Parakeet, are not our work.

## What this is not

- **It is not a chat model that computes Doom with its language layers.** Doom's experts are additional weights in the same file, 0.7% of it, with a vocabulary of their own. Our engine runs them on the processor while llama.cpp runs the language layers on the graphics card. The two meet in a short report that she reads and in the goals that she sets.
- **It is not an ordinary transformer.** Attention reads the memory by address and ReLU units do the arithmetic, but every token brings its own expert, and a write replaces what was there.
- **It is not magic.** It is a compiler whose target happens to be weights. The program outside passes on key presses, shows the finished pictures, keeps the clock and plays the sounds. It draws nothing and decides nothing.
- **The machine code is not quite plain RISC-V.** It uses the bit-manipulation extension and two instructions of our own for Doom's fixed-point numbers, and the two innermost drawing loops are rewritten to do eight pixels at a time. The pictures are the same, see above.
- **It is one lab's measurement,** on one laptop and one desktop PC.

## Who made this

One person and their AI assistants, at Elyan Labs. The AI wrote most of the code and of this page. That is one more reason why everything here is checked by a program and not by eye.

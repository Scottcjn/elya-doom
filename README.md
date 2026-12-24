# Doom inside Elya

The real 1993 Doom, compiled into the weights of a chat model that plays it herself, takes your orders, spoken or typed, and talks back out loud.

![Elya at work in her stables, on a Ryzen 9 7900X and a Radeon RX 9060 XT](amd/elya.jpg)

**Watch her play:** 92 seconds, live, on an all-AMD PC, on [YouTube](https://youtu.be/45OcvjqTjXI) or [BoTTube](https://bottube.ai/watch/Zes7k1mK2Jr).

**And the movie trailer,** on [YouTube](https://youtu.be/QL3eEKw65kU) or [BoTTube](https://bottube.ai/watch/ZedcuVvwGDE). In a world where breakfast was safe, one robot who is totally not Skynet had a plan. (Every game picture in it came out of her weights, but the scenes are staged: we moved the camera and lined up the toasters inside the game.)

[![Rise of the Toasters, the movie trailer](amd/trailer.jpg)](https://youtu.be/QL3eEKw65kU)

- **[amd/README.md](amd/README.md)**: how to run it on a PC with a Radeon, what it needs, what it cannot do yet.
- **[BENCHMARKS.md](BENCHMARKS.md)**: is it really Doom, how fast is it, how well does she play, and what others did before us.
- **src/compiler, src/guest, src/engine**: Doom's source code becomes RISC-V machine code, every piece of it an expert of exact neurons, and a small engine in C runs them.
- **src/reflex**: the small trained net that walks and aims. **src/heed, src/taste**: two trained layers on the chat model's own state, one to hear what you want, one to pick her best line. **src/app**: the game itself.
- **src/art**: our own levels, cast and music. No demons, no blood, robots that shoot toast.

You need your own `doom1.wad` and your own chat model; neither is in here.

Doom's source code is under the GNU General Public License, version 2, and so is the code in here. See [LICENSE](LICENSE). The pictures of the cast (`src/art/pictures`, `amd/elya.jpg`, `amd/trailer.jpg`) and their recorded voices (`src/art/voices.npz`) are the exception: they belong to Elyan Labs and are here so that the game builds, not to be used elsewhere.

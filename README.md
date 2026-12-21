![Magenta RT 3 LoRA: prep stems into tokens, train LoRA adapters on a frozen mrt3_base, export an 8-bit realtime model, play it live with a LoRA strength from 0 to 2](docs/banner.svg)

# Magenta RT 3 LoRA

Fine-tune the audio-to-audio model of [Magenta RealTime 3](https://github.com/magenta/magenta-realtime)
(`mrt3_base`) on your own stems with LoRA, on an Apple Silicon Mac, and play the result in realtime.
The export keeps `mrt3_base`'s inputs and outputs and adds one live control, the LoRA strength:
at 0 it renders byte-identical to `mrt3_base`, at 1 it plays as trained. The LoRA adds about 1 ms per step.
Exports load like `mrt3_base`, in Magenta RT's Python API or in a C++ host built on MLX.

The code is one script, `mrt_lora.py`:

| Command | What it does |
|---|---|
| `prep` | Encodes folders of stems into SpectroStream and MusicCoCa tokens. |
| `train` | Trains LoRA adapters on every attention and feed-forward projection. |
| `export` | Runs the official `mrt mlx export` with `mrt3_base`'s flags, keeping the LoRA as a live side branch. |
| `demo` | Renders `mrt3_base` and your export over the same input, for A/B listening. |
| `check` | Self-test on a tiny random model, a few seconds. |

[docs/how-it-works.md](docs/how-it-works.md) describes the model, what training keeps from MRT3,
the export, and what a realtime host has to do.

## Requirements

- An Apple Silicon Mac. Tested on an M4 Max with 36 GB of memory; training peaks at 14.8 GB.
- Python 3.12 and `magenta-rt` 3.0.0 with the `mlx` extra (MLX 0.32.1, sequence-layers 0.3).
  The script patches a few internals of both, so other versions may need changes
  ([list](docs/how-it-works.md#versions)).
- Disk: 9.5 GB for the fp32 checkpoint, and about 2.7 GB per export.

## Setup

```sh
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "magenta-rt[mlx]==3.0.0"
mrt models init --a2a                      # MusicCoCa and SpectroStream
mrt models download mrt3_base --a2a        # the shipped realtime model; demo compares against it
mrt checkpoints download mrt3_base --a2a   # 9.5 GB fp32 weights to train on
python mrt_lora.py check
```

Downloads and exports go to `~/Documents/Magenta/magenta-rt-v3/` (set `MAGENTA_HOME` to replace
`~/Documents/Magenta`).

## 1. Prepare stems

Put each song in its own folder, with its stems as WAV files. Any sample rate works; stems are
resampled to 48 kHz stereo.

```sh
python mrt_lora.py prep /path/to/songs data/mine --stem '*_no_drum_*=other' --stem '*_drum_*=drums'
```

- `--stem 'GLOB=ROLE'` marks a target the model learns to play. Its input is the sum of the song's other stems.
- `--stem 'GLOB'` without a role is an input only.
- A file goes to the first pattern it matches, so put the more specific pattern first. Here `*_drum_*`
  would also match `*_no_drum_*`.
- Roles: `bass`, `drums`, `other`, `bass+drums`, `bass+other`, `drums+other`, `bass+drums+other`.
- Songs missing a stem are skipped. Running `prep` again only encodes the songs not done yet.

## 2. Train

![How training works: stems become tokens once; each step builds crops where frame t sees the input only up to frame t − 8; the frozen mrt3_base predicts frame t, and only the LoRA adapters receive gradients](docs/training.svg)

```sh
python mrt_lora.py train data/mine runs/mine
```

Defaults: rank 16, alpha 32, 1000 steps of two 16-second crops, learning rate 1e-4 with warmup and
cosine decay. The alphabetically last two songs are held out (`--val-songs`). Every 100 steps the
script prints the held-out NLL (nats per token, per role and for RVQ level 0 alone) and saves
`runs/mine/adapters.safetensors`. With `--sweep` it trains nothing and instead measures which
input-to-target offset the base model expects.

A lower NLL does not guarantee that the model plays. Listen with `demo` too (see
[data rules](docs/how-it-works.md#data-rules)).

## 3. Export

```sh
python mrt_lora.py export runs/mine mine
```

This writes `~/Documents/Magenta/magenta-rt-v3/models/mine/`: `mine.mlxfn`, `mine_state.safetensors`
and `lora.json` (training config and final NLL). To set the strength from a host, see
[realtime hosts](docs/how-it-works.md#realtime-hosts). A host that doesn't know about the strength,
but feeds each step's state back as usual, plays the LoRA at strength 1.

## 4. Listen

```sh
python mrt_lora.py demo mine song/no_drums.wav renders --role drums \
  --prompt "kashmiri folk drums" --reference song/drums.wav --strength 0.5
```

This renders 30 seconds (`--seconds`) from 60 s in (`--start`), once with `mrt3_base` and once with `mine`.
Each render is saved alone and mixed with the input. `--prompt` is a text style prompt; without one,
the style is masked. The script prints how much of the time each render plays. With `--reference`
(the real part over that input) it also prints the MusicCoCa cosine between each render and the
reference.

## Test run

The test data was 21 Kashmiri songs, split by lalal.ai into drum and no-drum stems. Both directions
were trained: drums over the band, and the band over the drums. That gave 9.4 hours of targets,
with 19 songs for training and 2 held out. 1000 steps at rank 16 took 37 minutes on an M4 Max.

Held-out NLL fell from 4.27 to 3.70 nats per token (drums 3.95 → 3.36, band 4.60 → 4.05). These
numbers include the depth decoder's adapters, which the export leaves out (see [limits](#limits)).

Drums over a held-out song, 30 s from 400 s in, with the prompt "kashmiri folk drums", at four strengths:

| Strength | Plays | Cosine to the real drums |
|---|---|---|
| 0 (= `mrt3_base`) | 100% | 0.23 |
| 0.5 | 97% | 0.69 |
| 1 | 70% | 0.53 |
| 1.5 | 33% | 0.41 |

"Plays" is the share of seconds above -40 dBFS. The cosine is the MusicCoCa similarity to what the
real drummer played. Each row is one render, so read the table as a rough guide. Strengths from 0.5
to 1 sounded closest to the real players. Above 1 the style is exaggerated and the model rests more.

Step time in a C++ host built on MLX, on the same machine (budget: 40 ms per frame):

| Models running at once | `mrt3_base` | With the LoRA |
|---|---|---|
| 1 | 24.5 ms | 25 ms |
| 2 | 32 ms | 33–34 ms |

## Limits

- The depth decoder keeps base weights in the export. It picks each frame's 12 RVQ codes one level
  at a time. Its adapters are trained but dropped: live, they added 5 ms per step, and two models
  running at once no longer fit a 40 ms frame. The strength control scales the encoder and temporal
  decoder adapters.
- Without a style prompt, the model sometimes waits silently at the start. Give it a text or audio prompt.
- Apple Silicon only (MLX), and tied to magenta-rt 3.0.0 internals.

## Credits

- Magenta RT 3 LoRA: Moisés Horta Valenzuela, author.
- [Magenta RealTime 3](https://github.com/magenta/magenta-realtime): Google DeepMind. This repo builds on its
  `mrt3_base` model, SpectroStream codec, MusicCoCa and MLX export. Magenta RealTime's code is licensed under
  Apache 2.0 and its model weights under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To cite it,
  use the technical report [Live Music Models](https://arxiv.org/abs/2508.04651) (NeurIPS Creative AI, 2025).

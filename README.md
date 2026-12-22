![Magenta RT 3 LoRA: prep stems into tokens, train LoRA adapters on a frozen mrt3_base, export an 8-bit realtime model, play it live with a LoRA strength from 0 to 2](docs/banner.png)

# Magenta RT 3 LoRA

[Magenta RealTime 3](https://github.com/magenta/magenta-realtime) is an open music model from Google
DeepMind that plays along with music as it happens. Feed it a band without drums and it plays drums
that follow the band, 40 milliseconds at a time.

This repo trains that model on your own recordings so it plays more like them. You give it songs
split into separate parts, it trains a small add-on called a LoRA, and you get a new version of the
model that still runs in real time. The new version has one extra control, the LoRA strength, which
you can change while it plays:

| Strength | What you hear |
|---|---|
| 0 | the original model, exactly |
| between 0 and 1 | a blend of the original and the learned style |
| 1 | the learned style |
| above 1 | the learned style, exaggerated |

Everything runs on an Apple Silicon Mac. On an M4 Max, training on 19 songs took 37 minutes.

## What is a LoRA?

The model is made of 2.4 billion numbers, its weights. Training all of them takes a lot of memory
and data. A LoRA (low-rank adaptation) keeps the original weights frozen and adds small extra
matrices next to them: 19 million numbers here, under 1% of the model. Only these are trained.
Since the original weights never change, turning the strength down to 0 gives back the original model.

## How it works

Training needs songs split into stems: separate audio files for the drums, the bass, the rest of the
band, and so on. For each part you pick, the model hears the other stems and learns to play that
part. `mrt_lora.py` does this in four steps:

1. `prep` converts the stems into tokens, the compressed code the model reads and writes.
2. `train` shows the model 16-second excerpts of your songs, with the other stems as input and the
   real part as the answer, and adjusts the LoRA so the real part becomes more likely.
3. `export` builds a realtime model with the LoRA and the strength control.
4. `demo` has the original model and yours play over the same input, so you can compare them.

## What you need

- A Mac with Apple Silicon (M1 or newer). Training uses about 15 GB of memory, so 32 GB or more is
  recommended. Tested on an M4 Max with 36 GB.
- About 15 GB of free disk space, plus 2.8 GB for each model you export.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), a Python installer
  (`brew install uv` if you use Homebrew). It installs Python 3.12 for you if needed.
- Songs split into stems, as WAV files. If you only have full mixes, a stem separator such as
  [Demucs](https://github.com/facebookresearch/demucs) or lalal.ai can split them. You need at least
  3 songs, because 2 are held out to measure progress. The test run used 21.

## Install

In Terminal:

```sh
git clone https://github.com/moiseshorta/Magenta-RT-3-LoRA.git
cd Magenta-RT-3-LoRA
uv venv --python 3.12                     # a Python environment inside this folder
source .venv/bin/activate                 # use it (again in every new Terminal window)
uv pip install "magenta-rt[mlx]==3.0.0" "sequence-layers==0.3"
mrt models init --a2a                     # style and audio codecs (MusicCoCa, SpectroStream)
mrt models download mrt3_base --a2a       # the original realtime model, for comparison
mrt checkpoints download mrt3_base --a2a  # the full-precision weights training starts from (9.5 GB)
python mrt_lora.py check                  # self-test, a few seconds
```

The self-test ends with `check OK`. Lines starting with `WARNING:root:` about dtypes come from
Magenta RT itself and are harmless.

Models are stored in `~/Documents/Magenta/magenta-rt-v3/`. To use another folder, set
`MAGENTA_HOME` to replace `~/Documents/Magenta`.

Keep these exact versions. The script depends on internal parts of magenta-rt 3.0.0, MLX 0.32.1 and
sequence-layers 0.3 that may change in later releases.

## 1. Prepare your stems

Put each song in its own folder:

```
songs/
  first_song/
    first_song_drums.wav
    first_song_band.wav
  second_song/
    second_song_drums.wav
    second_song_band.wav
```

Then say which file is which part:

```sh
python mrt_lora.py prep songs data/mine --stem '*_drums.wav=drums' --stem '*_band.wav=other'
```

Each `--stem` is a file name pattern, where `*` matches anything, followed by `=` and a role.

- A stem with a role is a part the model learns to play. Its input is the sum of the song's other
  stems. The example trains two directions: drums over the band, and the band over the drums.
- A stem without a role, such as `--stem '*_vocals.wav'`, is only used as input.
- Roles: `drums`, `bass`, `other` (everything else), or a combination: `bass+drums`, `bass+other`,
  `drums+other`, `bass+drums+other`.
- A file goes to the first pattern it matches, so put more specific patterns first.
- Songs missing a stem are skipped.
- File names must end in `.wav` in lowercase. Any sample rate works.
- Running `prep` again only processes new songs, so you can add songs later.

The result goes to `data/mine`.

## 2. Train

```sh
python mrt_lora.py train data/mine runs/mine
```

This runs 1000 training steps, about 40 minutes on an M4 Max, and saves the LoRA to
`runs/mine/adapters.safetensors`. The two songs that come last in alphabetical order are kept out of
training and used to measure progress.

Every 100 steps the script prints `val NLL`, the loss on those held-out songs. It measures how
surprised the model is by the real parts, so lower is better. A lower loss does not guarantee that
the model plays well, so listen to the result too (step 4).

| Option | Default | What it does |
|---|---|---|
| `--steps` | 1000 | Number of training steps. In the test run, 300 steps gave most of the improvement. |
| `--rank` | 16 | Size of the LoRA. A bigger one can learn more but needs more data. |
| `--val-songs` | 2 | Number of songs held out to measure progress. |

## 3. Export

```sh
python mrt_lora.py export runs/mine mine
```

This writes the realtime model `mine` to `~/Documents/Magenta/magenta-rt-v3/models/mine/`. It loads
anywhere `mrt3_base` loads: Magenta RT's Python API, or a C++ program built on MLX. To change the
strength from your own code, see [realtime hosts](docs/how-it-works.md#realtime-hosts).

## 4. Listen

```sh
python mrt_lora.py demo mine songs/second_song/second_song_band.wav renders --role drums --prompt "folk drums"
```

This takes 30 seconds of the input, starting 60 seconds in, and has both models play drums over it.
`renders/` gets each result alone (`mrt3_base.wav`, `mine.wav`) and mixed with the input
(`mrt3_base_mix.wav`, `mine_mix.wav`). The script also prints how much of the time each one played.
Use a held-out song to hear how the model handles music it did not train on.

| Option | What it does |
|---|---|
| `--role` | The part to play. Default `drums`. |
| `--prompt` | A text description of the style. Without one, the model sometimes stays silent at first. |
| `--strength` | LoRA strength. Default 1. |
| `--reference` | The real part over the same input. Prints a style similarity score (MusicCoCa, higher is closer). |
| `--start`, `--seconds` | Which stretch of the input to use. Default: 30 seconds from 60 s in. |

## Test run

The test data was 21 Kashmiri songs, each split by lalal.ai into two stems: the drums, and the rest
of the band. The LoRA learned both directions. 19 songs were used for training and 2 were held out.
1000 steps took 37 minutes on an M4 Max.

Loss on the held-out songs for the exported model at each strength (lower is better):

| Strength | 0 (original) | 0.25 | 0.5 | 0.75 | 1 | 1.5 | 2 |
|---|---|---|---|---|---|---|---|
| Loss | 4.27 | 3.97 | 3.91 | 3.89 | 3.90 | 3.96 | 4.08 |

The loss is lowest between 0.5 and 1. During training it reached 3.70, but the export leaves out
part of the LoRA (see [limits](#limits)).

Drums played over one held-out song, 30 seconds from 400 s in, with the prompt "kashmiri folk drums":

| Strength | Plays | Similarity to the real drums |
|---|---|---|
| 0 (original) | 100% | 0.23 |
| 0.5 | 97% | 0.69 |
| 1 | 70% | 0.53 |
| 1.5 | 33% | 0.41 |

"Plays" is the share of seconds in which the drums are audible (above -40 dBFS). "Similarity" is the
MusicCoCa style similarity between the generated drums and what the real drummer played. Each row is
a single render, so treat the table as a rough guide. Strengths from 0.5 to 1 sounded closest to the
real players. Above 1 the style is exaggerated and the model plays less.

To play in real time, the model has to compute each 40 ms slice of audio in under 40 ms. Time per
slice in a C++ program built on MLX, on the same Mac:

| Models playing at once | Original | With the LoRA |
|---|---|---|
| 1 | 24.5 ms | 25 ms |
| 2 | 32 ms | 33–34 ms |

## Limits

- The export leaves out part of the LoRA: the adapters on the depth decoder, the part of the model
  that fills in the fine detail of each slice. They made each slice 5 ms slower, too slow for two
  models at once. Without them, the test run's held-out loss is 3.90 instead of 3.70.
- Without a style prompt, the model sometimes stays silent at the start. Give it a text or audio prompt.
- Apple Silicon Macs only, and tied to magenta-rt 3.0.0.
- Tested on one collection of 21 songs.

## More detail

[docs/how-it-works.md](docs/how-it-works.md) explains the model, what training keeps from Magenta
RT's own training, the export, and what a realtime host has to do.

## Credits

- Magenta RT 3 LoRA: Moisés Horta Valenzuela, author.
- [Magenta RealTime 3](https://github.com/magenta/magenta-realtime): Google DeepMind. This repo builds on its
  `mrt3_base` model, SpectroStream codec, MusicCoCa and MLX export. Magenta RealTime's code is licensed under
  Apache 2.0 and its model weights under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To cite it,
  use the technical report [Live Music Models](https://arxiv.org/abs/2508.04651) (NeurIPS Creative AI, 2025).

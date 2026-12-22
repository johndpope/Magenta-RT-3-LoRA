# How it works

Written against magenta-rt 3.0.0 (MLX). Function names refer to `mrt_lora.py` unless a module is named.

## The model

`mrt3_base` is a Depthformer that runs at 25 frames per second. One frame is 40 ms, or 1920 samples at 48 kHz.

| Stack | Size | Runs |
|---|---|---|
| Encoder | 10 layers, width 3072 (24 heads × 128, FFN 8192) | once per frame, over the conditioning |
| Temporal decoder | 10 layers, width 3072; self-attention plus streaming cross-attention to the encoder | once per frame |
| Depth decoder | 6 layers, width 1024 (8 heads × 128, FFN 4096) | 12 times per frame, once per RVQ level |

With the SpectroStream codec (52 M), the model loads about 2.36 B parameters.

### Conditioning

The encoder reads 24 integer channels per frame. Ids 0–5 are reserved and 6 is the mask, which token
dropout also writes. Raw tokens are shifted up by 7.

| Channels | Content |
|---|---|
| 0–11 | MusicCoCa style tokens. Levels 6–11 are always masked. |
| 12–19 | The first 8 SpectroStream RVQ levels of the input audio |
| 20 | Role, an index into `bass, drums, other, bass+drums, bass+other, drums+other, bass+drums+other` |
| 21–23 | CFG-scale tokens for style, audio and role; 16 means scale 1.0 |

### Targets

The targets are the 12 SpectroStream RVQ levels of the part the model plays. The decoder id for level
q and code c is 6 + 1024·q + c, giving a vocabulary of 12,294. The loss is cross-entropy within each
level's own 1024-id window, after the decoder's tanh soft cap at 30, so it only compares the codes
that sampling picks from.

### Teacher-forced forward

`forward()` is the parallel form of the realtime step:

1. The encoder runs over the conditioning.
2. The temporal decoder runs over the mean of the previous frame's 12 token embeddings and cross-attends to the encoder.
3. The depth decoder runs over the temporal output followed by the embeddings of levels 0–10 of the
   current frame, and predicts levels 0–11.

The MLX port's `MultivariateDecoder.layer_with_emits` is meant to do this but crashes
("'Serial' object is not callable"), so `forward()` calls each block's `.layer()` itself.

## What training keeps from MRT3

A LoRA trained differently from the base can lower NLL and still fail in realtime. Training keeps
these parts of how `mrt3_base` was trained:

- Input offset 8. Target frame t sees input frames up to t−8 (320 ms earlier). Realtime playback
  depends on that anticipation; Magenta RT's `hello_a2a` example is built around the same 8 frames
  (`kTokenContentLeadFrames`). Crop starts don't depend on the offset, so `train --sweep` compares
  offsets on the same targets. On the base model, held-out level-0 NLL is lowest at 8:

  | Offset | 0 | 4 | 6 | 7 | **8** | 9 | 10 | 12 | 16 |
  |---|---|---|---|---|---|---|---|---|---|
  | Level-0 NLL | 4.22 | 4.17 | 4.22 | 4.08 | **3.94** | 4.08 | 4.21 | 4.15 | 4.27 |

- Distance-aware dropout in the temporal decoder's self-attention (α = 0.9), where the drop rate grows
  with the distance between query and key frames. The MLX port only has the inference branch, so
  `_patch()` adds the stochastic training branch. Evaluation passes `dad_alpha` = 1.0, the default in
  Magenta RT's `hello_a2a` example.
- Token dropout per example: style 15%, input audio 15%, role 20%. Dropped conditions become the
  dropout token, which keeps the model able to predict without them, as classifier-free guidance requires.
- Style levels 6–11 masked, as at inference.
- CFG tokens fixed at 1.0. The model takes its guidance scales as input tokens. At 1.0 the guided
  distribution is the plain conditional one, the only scale where real stems are the right target.

## Data rules

Two rules keep the model playing:

1. A crop is skipped if its target plays in fewer than 75% of its 1-second blocks (`MIN_ACTIVE`). A
   block counts as playing above an RMS of 0.01, about −40 dBFS.
2. A crop's style tokens come from a random playing 10-second clip of the same stem, usually not the
   one being predicted, so they describe how the part sounds and not what it plays next.

The first run used neither rule. Its held-out NLL improved, but in free-running renders the drums
played only 0–20% of the time. Two causes:

- Separated stems rest a lot (the test drum stems play 78% of the time), so the model learned silence as a habit.
- Style tokens taken from the exact target clip told it what to play.

With both rules and a style prompt, the model plays 70–100% of the time at strength 1. To compare
LoRAs, use `demo` (how much each one plays, and its cosine to a reference) along with NLL.

## Where the LoRA sits

Every projection inside the three transformers gets an adapter:

- self-attention q and kv
- cross-attention q and kv
- attention output
- both feed-forward layers

In `mrt3_base` that is 160 projections: 50 in the encoder, 80 in the temporal decoder and 30 in the
depth decoder. Rank 16 gives 19.2 M trainable parameters. Each adapter adds `scale · (x A) B`, with
`scale = alpha / rank` (32 / 16 = 2). A starts uniform in ±1/√in and B starts at zero, so a new
adapter is the identity.

sequence-layers reads attention weights directly, so the adapters are added without forking the library:

- In feed-forward `sl.Dense` layers, `linear` is replaced by `LoRALinear`. That class does not
  subclass `nn.Linear`, so `sl.Dense` calls it instead of reading its `.weight`. It repeats
  `sl.Dense`'s arithmetic, so the identity at init is exact.
- `_patch()` wraps `sequence_layers.mlx._src.attention._project_array` (q and kv) and
  `sequence_layers.mlx._src.utils.einsum_project` (output projection). Both look up the weight's `id()`
  in `_OWN` and add the adapter. Weights without an adapter pass through unchanged.

### Gradients

`nn.value_and_grad(net, loss_fn)` needs a `loss_fn` that closes over `net`. If the model is passed as
an argument, MLX traces copies of the frozen weights, the `id()` lookup misses, and the attention
adapters get zero gradient without any error. `check` asserts that every adapter gets a gradient.

### Memory

The base weights stay frozen in bf16. `_lean_loader()` memory-maps the fp32 checkpoint and skips a
diagnostic that kept a second, random copy of the model alive while loading. Loading peaks at about
14 GB instead of 30.

## Export

`export` runs `magenta_rt.mlx.export.main` with the flags of the shipped `mrt3_base`:

- 8-bit weights (group 64)
- CFG tokens with logit guidance (`num_cfgs=0`, `logit_guidance`)
- a `dad_alpha` input
- token outputs

The graph therefore has `mrt3_base`'s inputs and outputs. Two hooks change what goes into it:

1. After the weights load, the adapters are attached and loaded. Loading is strict: the adapters must
   match the model. The depth decoder's adapters are zeroed and merged, which drops them.
2. After 8-bit quantization, `live_lora()` attaches the adapters to the quantized projections as an
   unmerged bf16 side branch. `live_strength()` wraps the step with one more state array, the strength.
   Each projection becomes `y = x·Q8(W) + strength · scale · (x·A)·B`.

Finally, `lora_strength_state: "0"` is added to the metadata of `<name>_state.safetensors`, and
`lora.json` (training config and final NLL) is written next to the model, marking the folder as a
LoRA export.

### Strength 0 is the base model

The branch is computed in the projection's dtype (bf16). An fp32 branch promoted q, k, v and
everything after them to fp32, which changed the base model's numbers even at strength 0. With the
branch in bf16, strength 0 renders byte-identical to `mrt3_base`. `check` asserts this bit for bit on
a bf16 tiny model, and fails if the branch is computed in fp32.

### Speed

Each branch sits on the step's critical path at batch 1. Three changes bring its cost to about 1 ms per step:

- A is stored transposed. `x @ A`, with A of shape (in, 16), runs as a matrix-vector product with 16
  outputs, which barely parallelizes on Metal (~30 µs). With A stored transposed and used as a view
  (`x @ At.T`), MLX picks its row-parallel kernel (~7 µs).
- In self-attention, q and kv share one down-projection (their A matrices concatenated).
  Zero-padded up-projections keep q, k and v contiguous.
- The depth decoder has no branches. It runs 12 times per frame, so its adapters would add 360 small
  branches per frame (6 layers × 5 projections × 12). Live, that cost 5 ms per step, and two models
  running at once took 40.7 ms, over the 40 ms frame. Leaving them out costs part of the gain: on the
  test run's held-out songs, NLL is 3.70 with the depth adapters and 3.90 without (base 4.27), and
  the lowest NLL without them is at strength 0.75. Coarse RVQ levels keep most of their gain (level 0:
  4.00 to 2.64, 2.42 as trained) and fine levels lose most of theirs (level 10: 4.97 to 4.81, 4.47 as
  trained).

## Realtime hosts

`<name>_state.safetensors` holds the step's initial state, as it does for `mrt3_base`. When its
metadata has `lora_strength_state`, the value is the index of one extra state array: float32, shape
(1,), initially 1.0, holding the strength. The step passes that array through unchanged, so a host
that feeds each step's state back plays the LoRA at strength 1. To change the strength while playing,
overwrite that array before each step.

C++ (MLX):

```cpp
// When loading the model:
const auto lora = meta.find("lora_strength_state");
int loraState = lora == meta.end() ? -1 : std::stoi(lora->second);

// Every step, before appending the state to the step's inputs:
if (loraState >= 0) state[(size_t) loraState] = mx::array({strength});
```

Python, with Magenta RT's `MagentaRTSystemA2AMlxfn`, at a fixed strength for a whole render (as `demo` does):

```python
m = MagentaRTSystemA2AMlxfn(size='mrt3_base', mlxfn_name='mine')
m._initial_state[int(m.metadata['lora_strength_state'])] = mx.array([0.5], mx.float32)
```

## The self-test

`python mrt_lora.py check` takes a few seconds. It checks:

- Data alignment: target frame f sees input frame f−8, style levels 6–11 are masked, and the role and
  CFG tokens are in place.
- LoRA math, on a tiny A2A model with `mrt3_base`'s structure (2 layers per stack, 36 projections):
  a new adapter is the identity, a trained adapter changes the output, every adapter gets a gradient,
  and the merged model matches the unmerged one.
- Live strength, on a bf16 tiny model after 8-bit quantization: strength 0 equals the 8-bit base bit
  for bit, and strength 1 stays within 25% of the full-precision LoRA effect (3.6% measured).

Run it after changing the LoRA code or upgrading magenta-rt.

## Versions

Tested with magenta-rt 3.0.0, MLX 0.32.1 and sequence-layers 0.3, on Python 3.12. The script patches
these internals, so check them first after an upgrade:

- `sequence_layers.mlx._src.attention._project_array` and `sequence_layers.mlx._src.utils.einsum_project`
- `magenta_rt.mlx.transformer.DistanceAwareDropout.apply_dropout`
- `magenta_rt.mlx.load_weights._load_jax_params` and `_collect_all_params`
- `magenta_rt.mlx.export.load_weights` and `quantize_model`
- `_project_qkv`, `_project_q` and `_project_kv` on the quantized attention modules, `layer` on the
  output projections, and `step` and `get_initial_state` on the sampler's first layer

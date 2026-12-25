"""LoRA fine-tuning for Magenta RealTime 3 (mrt3_base) that exports back to the
realtime .mlxfn with a live strength control, at about base-model speed.

  prep    stem folders -> SpectroStream + MusicCoCa tokens (one .npz per target stem)
  train   LoRA on every attention (q, kv, out) and FFN projection of the encoder,
          temporal decoder and depth decoder, teacher-forced the way the base was trained
  export  the official `mrt mlx export` path with mrt3_base's flags; the LoRA stays a side
          branch whose strength the host sets every step -> models/<name>/<name>.mlxfn
  demo    base vs LoRA renders of an input stem, for A/B listening
  check   seconds-long self-test of the LoRA math, merge, live strength and data alignment

Needs magenta-rt 3.0 with the mlx extra (see README.md).
"""

import argparse
import fnmatch
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

SR, FRAME = 48_000, 1920  # 25 Hz frames
CLIP = 250           # MusicCoCa clip: 10 s = 250 frames
IO_OFFSET = 8        # trained anticipation: target frame t sees input frames <= t-8
                     # (hello_a2a kTokenContentLeadFrames; `train --sweep` re-measures it)
EDGE = 2             # frames skipped at file edges (codec edge artifacts)
MAX_OFFSET = 16      # largest offset a sweep tries
MIN_ACTIVE = 0.75    # train only on crops/style clips where the target plays >= 75% of seconds
STYLE_LEVELS = 6     # style RVQ levels kept, rest masked (as in Magenta RT's A2A inference)
MASK, TOK = 6, 7     # conditioning: mask row, raw-token offset (reserved 6 + dropout 1)
CFG_ONE = 16         # cfg-scale token for 1.0 on all three scales (bin 10 + offset 6)
DROP = dict(style=0.15, audio=0.15, role=0.2)  # MRT3 token dropout probs, per example


def slug(name):
  return re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')[:60]


# --------------------------------------------------------------------------- prep

def _song_stems(root, specs):
  """{song_dir: [file per spec]}; each wav goes to the first pattern it matches."""
  songs = {}
  for d in sorted({p.parent for p in Path(root).rglob('*.wav')}):
    got = {}
    for f in sorted(d.glob('*.wav')):
      i = next((i for i, (pat, _) in enumerate(specs) if fnmatch.fnmatch(f.name, pat)), None)
      if i is not None:
        got.setdefault(i, f)
    if len(got) == len(specs):
      songs[d] = [got[i] for i in range(len(specs))]
  return songs


def _prep_song(job):
  d, files, roles, out = job
  from magenta_rt import audio, musiccoca
  from magenta_rt.config import ROLE_NAMES
  from magenta_rt.mlx.spectrostream import encode as E
  g = globals()
  if '_ENC' not in g:  # once per worker process
    g['_ENC'], g['_MC'] = E.load_step_encoder(), musiccoca.MusicCoCa()
  wavs = [E.load_audio(f) for f in files]
  n = min(len(w) for w in wavs)
  wavs = [w[:n] for w in wavs]
  toks = {}

  def tokens(idx):  # SpectroStream tokens of the sum of stems `idx` (step encoder = realtime path)
    if idx not in toks:
      toks[idx] = E.encode_audio(sum(wavs[i] for i in idx), *g['_ENC']).astype(np.int16)
    return toks[idx]

  for i, role in enumerate(roles):
    if role is None:
      continue
    f = out / f'{slug(d.name)}__{role}.npz'
    act = np.sqrt((wavs[i][:n // FRAME * FRAME].reshape(-1, FRAME, 2) ** 2).mean((1, 2))).astype(np.float16)
    if f.exists():  # tokens from an older prep: only add the loudness
      z = dict(np.load(f))
      z['act'] = act[:len(z['tgt'])]
      np.savez(f, **z)
      continue
    emb = g['_MC'].embed_batch_audio([audio.Waveform(wavs[i], SR)], pool_across_time=False)[0]
    tgt = tokens((i,))
    np.savez(f, tgt=tgt,
             inp=tokens(tuple(j for j in range(len(wavs)) if j != i))[:, :8],
             sty=g['_MC'].tokenize(emb).astype(np.int16),
             role=ROLE_NAMES.index(role),
             act=act[:len(tgt)])  # per-frame RMS of the target: crops where it rests are skipped
  return slug(d.name), n / SR


def prep(a):
  import multiprocessing as mp
  from magenta_rt.config import ROLE_NAMES
  specs = []
  for s in a.stem:
    pat, _, role = s.partition('=')
    if role and role not in ROLE_NAMES:
      sys.exit(f'unknown role {role!r}; one of {ROLE_NAMES}')
    specs.append((pat, role or None))
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  roles = [r for _, r in specs]
  songs = _song_stems(a.root, specs)
  done = lambda p: p.exists() and 'act' in np.load(p).files
  jobs = [(d, f, roles, out) for d, f in songs.items()
          if not all(done(out / f'{slug(d.name)}__{r}.npz') for r in roles if r)]
  print(f'{len(songs)} songs with all stems, {len(jobs)} to encode -> {out}', flush=True)
  t0, total = time.time(), 0.0
  with mp.get_context('spawn').Pool(min(a.workers, max(1, len(jobs)))) as pool:
    for k, (name, sec) in enumerate(pool.imap_unordered(_prep_song, jobs), 1):
      total += sec
      print(f'  [{k}/{len(jobs)}] {name} {sec/60:.1f} min  ({time.time()-t0:.0f}s)', flush=True)
  print(f'done: {total/3600:.2f} h of audio')


# --------------------------------------------------------------------------- data

def active(act, a, b):
  """Share of the 1 s blocks in frames [a, b) where the stem plays (RMS above -40 dBFS)."""
  if act is None:
    return 1.0
  x = act[a:b].astype(np.float32)
  x = x[:len(x) // 25 * 25].reshape(-1, 25)
  return float(np.mean(np.sqrt((x ** 2).mean(1)) > 0.01)) if len(x) else 0.0


def album_key(song: str) -> str:
  """Extract album group key from a song id (everything before '__', or whole stem)."""
  return song.split('__', 1)[0] if '__' in song else song


def split_examples(ex, val_count, val_by_album=False):
  """Split loaded examples into (train, val) by song or by whole album."""
  if val_by_album:
    albums = sorted({album_key(e['song']) for e in ex})
    val_albums = set(albums[max(0, len(albums) - val_count):])
    return (
        [e for e in ex if album_key(e['song']) not in val_albums],
        [e for e in ex if album_key(e['song']) in val_albums],
    )
  songs = sorted({e['song'] for e in ex})
  val = set(songs[max(0, len(songs) - val_count):])
  return [e for e in ex if e['song'] not in val], [e for e in ex if e['song'] in val]


def load_data(folder, val_songs=2, val_by_album=False):
  ex = []
  for f in sorted(Path(folder).glob('*.npz')):
    z = np.load(f)
    act = z['act'] if 'act' in z.files else None
    ex.append(dict(song=f.stem.rsplit('__', 1)[0], role=int(z['role']), act=act,
                   tgt=z['tgt'].astype(np.int32), inp=z['inp'].astype(np.int32),
                   sty=z['sty'].astype(np.int32),
                   clips=[c for c in range(len(z['sty'])) if active(act, c * CLIP, (c + 1) * CLIP) >= MIN_ACTIVE]))
  return split_examples(ex, val_songs, val_by_album=val_by_album)


def make_batch(examples, B, T, rng, offset=IO_OFFSET, dropout=True):
  """Encoder conditioning (B,T,24) and decoder targets (B,T,12), int32.

  Target frame s+t is conditioned on input frame s+t-offset, so the model keeps
  the anticipation realtime playback relies on.
  """
  assert offset <= MAX_OFFSET
  w = np.maximum(0, [len(e['tgt']) - T - MAX_OFFSET - 2 * EDGE for e in examples]).astype(np.float64)
  cond = np.empty((B, T, 24), np.int32)
  tgt = np.empty((B, T, 12), np.int32)
  for b in range(B):  # crop start independent of offset: a sweep compares the same targets
    for _ in range(20):  # skip crops where the target mostly rests, or silence becomes the habit
      e = examples[rng.choice(len(examples), p=w / w.sum())]
      s = rng.integers(MAX_OFFSET + EDGE, len(e['tgt']) - T - EDGE)
      if active(e.get('act'), s, s + T) >= MIN_ACTIVE:
        break
    # Style from another playing clip of the same stem: what it sounds like, not the answer.
    clips = e.get('clips') or [min((s + T // 2) // CLIP, len(e['sty']) - 1)]
    sty = e['sty'][clips[rng.integers(len(clips))]] + TOK
    sty[STYLE_LEVELS:] = MASK
    drop = {k: dropout and rng.random() < p for k, p in DROP.items()}
    cond[b, :, :12] = MASK if drop['style'] else sty
    cond[b, :, 12:20] = MASK if drop['audio'] else e['inp'][s - offset:s - offset + T] + TOK
    cond[b, :, 20] = MASK if drop['role'] else e['role'] + TOK
    cond[b, :, 21:] = CFG_ONE  # train at CFG 1.0, where real data is the target
    tgt[b] = e['tgt'][s:s + T]
  return cond, tgt


# --------------------------------------------------------------------------- model

class Net(nn.Module):
  """Encoder + decoder of a Depthformer, without the sampler's duplicate references."""

  def __init__(self, df):
    super().__init__()
    self.encoder, self.decoder = df.encoder, df.decoder


def _lean_loader():
  """The official checkpoint loader minus two full copies of the weights it keeps
  alive while loading (a 9.5 GB jax read and the 9.2 GB random init it holds for an
  'unloaded params' diagnostic): ~30 GB -> ~14 GB peak. Same values. The base model's
  val NLL (step 0 of train) is the load check instead."""
  import struct
  import flax.traverse_util as flaxtu
  from magenta_rt.mlx import load_weights as LW

  def mmap_params(path):
    with open(path, 'rb') as f:
      n = struct.unpack('<Q', f.read(8))[0]
      head = json.loads(f.read(n))
    mm = np.memmap(path, np.uint8, 'r', offset=8 + n)
    flat = {}
    for k, v in head.items():
      if k == '__metadata__':
        continue
      assert v['dtype'] == 'F32', f'{k}: {v["dtype"]}'
      a, b = v['data_offsets']
      flat[tuple(k.split('/'))] = mm[a:b].view(np.float32).reshape(v['shape'])
    return flaxtu.unflatten_dict(flat)

  LW._load_jax_params = mmap_params
  LW._collect_all_params = lambda module: {}


def load_net(tiny=False, compute=mx.float32):
  """mrt3_base encoder/decoder with checkpoint weights (bf16), or a tiny random one."""
  import sequence_layers.mlx as sl
  from magenta_rt import paths
  from magenta_rt.mlx import model as M
  if tiny:
    from magenta_rt.config import XS

    class Tiny(M.MagentaRTA2A):  # fp32: `check` compares math, not bf16 rounding
      encoder_size = decoder_temporal_size = decoder_depth_size = XS
      compute_dtype = compute
    df = Tiny().depthformer_config().make()
    forward(Net(df), np.full((1, 4, 24), MASK, np.int32), np.zeros((1, 4, 12), np.int32))  # build
    return Net(df)
  from magenta_rt.mlx import spectrostream, system
  from magenta_rt.mlx.load_weights import load_weights
  _lean_loader()
  exp = M.MagentaRTA2A()
  sampler = system.MagentaRTSampler.Config(
      depthformer=exp.depthformer_config(),
      spectrostream=spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
          rvq_truncation_level=exp.spectrostream.rvq_truncation_level, use_unique_codes=False),
      int16_outputs=False).make()
  load_weights(sampler, paths.resolve_checkpoint('mrt3_base.safetensors'),
               num_input_channels=exp.input_num_channels)
  return Net(sampler.depthformer)


def forward(net, cond, tgt, training=False, dad_alpha=None):
  """Teacher-forced logits (B,T,12,V): the parallel form of the realtime step.

  Same as MultivariateDecoder.layer_with_emits, whose MLX port calls the depth
  body as a function and crashes; this calls .layer().
  """
  import sequence_layers.mlx as sl
  from magenta_rt.mlx import depthformer as DF
  from magenta_rt.mlx.transformer import DROPOUT_ALPHA_CONSTANT
  enc = net.encoder.body.layer(sl.Sequence.from_values(mx.array(cond)), training=training)
  dec = net.decoder
  x = sl.Sequence.from_values(mx.array(tgt + 6 + 1024 * np.arange(12), mx.int32))
  x = x.pad_time(pad_left=1, pad_right=0, valid=True, pad_value=dec.config.sos_id)
  emb = dec.embedder.layer(x, training=training)
  consts = {'source': enc}
  if dad_alpha is not None:
    consts[DROPOUT_ALPHA_CONSTANT] = mx.array([dad_alpha], mx.float32)
  tout = dec.temporal_body.layer(emb.apply_values(DF._mean_in_f32, axis=-2)[:, :-1],
                                 training=training, constants=consts)
  din = mx.concatenate([tout.values[..., None, :], emb.values[:, 1:, :-1]], axis=-2)
  B, T, Q, D = din.shape
  h = dec.depth_body.layer(sl.Sequence.from_values(din.reshape(B * T, Q, D)), training=training)
  return h.values.reshape(B, T, Q, -1)


def nll(logits, tgt):
  """CE (B,T,12) over each RVQ level's own 1024-token window (what sampling sees)."""
  win = mx.stack([logits[:, :, q, 6 + 1024 * q:6 + 1024 * (q + 1)] for q in range(12)], axis=2)
  win = mx.tanh(win.astype(mx.float32) / 30.0) * 30.0  # MultivariateDecoder soft cap
  return nn.losses.cross_entropy(win, mx.array(tgt), reduction='none')


# --------------------------------------------------------------------------- LoRA

_KNOB = [None]  # live LoRA strength (a traced array) while exporting; None = 1


def _knob(scale):
  return scale if _KNOB[0] is None else _KNOB[0] * scale


class LoRALinear(nn.Module):
  """nn.Linear + scale * x A B. Not an nn.Linear subclass on purpose: sl.Dense then
  calls it instead of reading .weight."""

  def __init__(self, base, rank, scale):
    super().__init__()
    out_f, in_f = base.weight.shape
    self.base, self.scale = base, scale
    self.lora_a = mx.random.uniform(-1, 1, (in_f, rank)) / math.sqrt(in_f)
    self.lora_b = mx.zeros((rank, out_f))

  def __call__(self, x):  # x is already in compute dtype; same arithmetic as sl.Dense
    if isinstance(self.base, nn.Linear):
      w = self.base.weight.astype(x.dtype).T
      y = mx.addmm(self.base.bias.astype(x.dtype), x, w) if 'bias' in self.base else x @ w
    else:  # 8-bit base in a live-strength export
      y = self.base(x)
    a = self['lora_at'].T if 'lora_at' in self else self.lora_a  # see live_lora
    return y + (x @ a.astype(x.dtype)) @ self.lora_b.astype(x.dtype) * _knob(self.scale)


_OWN = {}  # id(frozen base array) -> (owner module, attr): patched projections add LoRA


def _patch():
  """Route sequence_layers' attention projections through LoRA, and give the
  temporal decoder's distance-aware dropout its training-time (stochastic) branch,
  which the MLX port leaves out. Both are no-ops for weights without LoRA / eval."""
  from sequence_layers.mlx._src import attention as att, utils as slu
  from magenta_rt.mlx import transformer as TR
  if getattr(att, '_lora', False):
    return
  project, einsum, dad = att._project_array, slu.einsum_project, TR.DistanceAwareDropout.apply_dropout

  def delta(v, own, dtype):  # v (..., in) -> (..., out)
    m, name = own
    a, b = getattr(m, name + '_lora_a'), getattr(m, name + '_lora_b')
    return (v.astype(dtype) @ a.astype(dtype)) @ b.astype(dtype) * _knob(m.lora_scale)

  def project_lora(values, weight, bias, *, dtype):
    y = project(values, weight, bias, dtype=dtype)
    own = _OWN.get(id(weight))
    return y if own is None else y + delta(values, own, dtype)

  def einsum_lora(values, kernel, bias, **kw):  # output projection '...nh,dnh->...d'
    y = einsum(values, kernel, bias, **kw)
    own = _OWN.get(id(kernel))
    return y if own is None else y + delta(values.reshape(*values.shape[:-2], -1), own, kw['dtype'])

  def dad_train(self, x, training=False, constants=None):
    if not training:
      return dad(self, x, training=training, constants=constants)
    keep = self._compute_keep_prob(x.shape[-2], x.shape[-1], self.config.alpha)
    return x * (mx.floor(keep + mx.random.uniform(shape=x.shape)) / keep).astype(x.dtype)

  att._project_array, slu.einsum_project = project_lora, einsum_lora
  TR.DistanceAwareDropout.apply_dropout = dad_train
  att._lora = True


def lora_targets(net):
  """(module, attr) for every projection inside the three SLTransformers."""
  import sequence_layers.mlx as sl
  from magenta_rt.mlx.transformer import SLTransformer
  seen, out = set(), []
  for _, t in net.named_modules():
    if not isinstance(t, SLTransformer):
      continue
    for _, m in t.named_modules():
      if id(m) in seen:
        continue
      seen.add(id(m))
      if isinstance(m, sl.Dense) and isinstance(m.linear, (nn.Linear, LoRALinear)):
        out.append((m, 'linear'))
      elif isinstance(m, sl.EinsumDense) and m.kernel is not None and m.kernel.ndim == 3:
        out.append((m, 'kernel'))
      else:
        out += [(m, k) for k in ('q_proj', 'kv_proj', 'qkv_proj') if getattr(m, k, None) is not None]
  return out


def add_lora(net, rank, scale):
  _patch()
  net.freeze()
  for m, k in lora_targets(net):
    if k == 'linear':
      m.linear = LoRALinear(m.linear, rank, scale)
      continue
    w = getattr(m, k)
    in_f, out_f = (w.shape[1] * w.shape[2], w.shape[0]) if k == 'kernel' else w.shape
    setattr(m, k + '_lora_a', mx.random.uniform(-1, 1, (in_f, rank)) / math.sqrt(in_f))
    setattr(m, k + '_lora_b', mx.zeros((rank, out_f)))
    m.lora_scale = scale
    _OWN[id(w)] = (m, k)
  net.unfreeze(keys=['lora_a', 'lora_b'] + [k + s for k in ('q_proj', 'kv_proj', 'qkv_proj', 'kernel')
                                            for s in ('_lora_a', '_lora_b')], strict=False)


def merge_lora(net):
  """Fold scale*A@B into the base weights and drop the LoRA params (zero runtime cost)."""
  for m, k in lora_targets(net):
    if k == 'linear':
      if isinstance(m.linear, LoRALinear):
        l = m.linear
        d = (l.lora_a @ l.lora_b * l.scale).T
        l.base.weight = (l.base.weight.astype(mx.float32) + d).astype(l.base.weight.dtype)
        m.linear = l.base
      continue
    if not hasattr(m, k + '_lora_a'):
      continue
    w = getattr(m, k)
    d = getattr(m, k + '_lora_a') @ getattr(m, k + '_lora_b') * m.lora_scale
    d = d.T.reshape(w.shape) if k == 'kernel' else d
    _OWN.pop(id(w), None)
    setattr(m, k, (w.astype(mx.float32) + d).astype(w.dtype))
    del m[k + '_lora_a'], m[k + '_lora_b']


def lora_params(net):
  return dict(tree_flatten(net.trainable_parameters()))


def live_lora(net):
  """After 8-bit quantization: hang the unmerged LoRA branches on the quantized
  projection methods (which bypass the training-time patches), scaled by _KNOB."""
  import sequence_layers.mlx as sl

  # The branch sits on the step's critical path at batch 1. x @ A with A (in, r) runs as a
  # 16-32 output matvec that barely parallelizes (~30 us); with A stored transposed and
  # used as a view (x @ At.T) MLX picks the row-parallel kernel (~7 us). q and kv share
  # one down-projection; zero-padded up-projections keep q, k, v contiguous (no copies).
  def add(s, h, b, m):  # in the projection's dtype: an fp32 branch would promote q/k/v (and
    # everything after them) to fp32 and change the base model's numerics, even at strength 0
    return sl.Sequence(s.values + ((h.astype(s.dtype) @ b) * _knob(m.lora_scale)).astype(s.dtype).reshape(s.values.shape), s.mask)

  def pad(b, lo, width):  # rows [lo, lo + r) of a (width, out) zero matrix hold b
    z = mx.zeros((width, b.shape[1]), b.dtype)
    return mx.concatenate([z[:lo], b, z[lo + b.shape[0]:]])

  t = lambda a: mx.contiguous(a.T)  # stored (r, in); used as .T
  seen, n = set(), 0
  for _, m in net.named_modules():
    if id(m) in seen:
      continue
    seen.add(id(m))
    if isinstance(m, LoRALinear):
      m.lora_at = t(m.lora_a)
      continue
    if not any(k.endswith('_lora_a') for k in m):
      continue
    n += 1
    if 'kernel_lora_a' in m:  # attention output projection (EinsumDense)
      m.lora_out_at = t(m['kernel_lora_a'])

      def layer(x, *a, f=m.layer, m=m, **kw):
        y = f(x, *a, **kw)
        return add(y, x.values.reshape(*x.values.shape[:-2], -1) @ m['lora_out_at'].T, m['kernel_lora_b'], m)
      m.layer = layer
      continue
    r, (bk, bv) = m['q_proj_lora_b'].shape[0], mx.split(m['kv_proj_lora_b'], 2, axis=-1)
    if 'qkv_proj_qw' in m:  # self-attention: one fused 8-bit q|kv matmul, one shared LoRA input
      m.lora_qkv_at = t(mx.concatenate([m['q_proj_lora_a'], m['kv_proj_lora_a']], axis=-1))
      m.lora_q_b, m.lora_k_b, m.lora_v_b = pad(m['q_proj_lora_b'], 0, 2 * r), pad(bk, r, 2 * r), pad(bv, r, 2 * r)

      def qkv(x, f=m._project_qkv, m=m):
        q, k, v = f(x)
        h = x.values @ m['lora_qkv_at'].T
        return add(q, h, m['lora_q_b'], m), add(k, h, m['lora_k_b'], m), add(v, h, m['lora_v_b'], m)
      m._project_qkv = qkv
    else:  # streaming cross-attention: q from the decoder, kv from the encoder output
      m.lora_q_at, m.lora_kv_at, m.lora_k_b, m.lora_v_b = t(m['q_proj_lora_a']), t(m['kv_proj_lora_a']), bk, bv

      def q(x, f=m._project_q, m=m):
        return add(f(x), x.values @ m['lora_q_at'].T, m['q_proj_lora_b'], m)

      def kv(source, f=m._project_kv, m=m):
        k, v = f(source)
        h = source.values @ m['lora_kv_at'].T
        return add(k, h, m['lora_k_b'], m), add(v, h, m['lora_v_b'], m)
      m._project_q, m._project_kv = q, kv
  return n


def live_strength(sampler):
  """Strength as a state array wrapped around the depthformer's state: the exported
  step keeps its inputs, the host overwrites state[0] every step."""
  L0 = sampler.layers[0]
  init, step = L0.get_initial_state, L0.step

  def stepf(x, state, **kw):
    _KNOB[0] = state[0].astype(mx.bfloat16)  # once per step, so branch math stays bf16
    y, s = step(x, state[1], **kw)
    return y, (state[0], s)

  L0.get_initial_state = lambda *a, **kw: (mx.array([1.0], mx.float32), init(*a, **kw))
  L0.step = stepf


# --------------------------------------------------------------------------- train

def evaluate(net, batches, alpha):
  """Val NLL (nats/token) per role, overall, and on RVQ level 0 alone (the coarse
  level, where rhythm and the input's influence show most)."""
  from magenta_rt.config import ROLE_NAMES
  tot, lvl0 = {}, []
  for cond, tgt, roles in batches:
    l = nll(forward(net, cond, tgt, training=False, dad_alpha=alpha), tgt).mean(axis=1)  # (B,12)
    mx.eval(l)
    l_np = np.array(l)
    del l
    lvl0 += list(l_np[:, 0])
    for r, v in zip(roles, l_np.mean(-1)):
      tot.setdefault(ROLE_NAMES[int(r)], []).append(float(v))
  mx.clear_cache()
  out = {r: round(float(np.mean(v)), 4) for r, v in sorted(tot.items())}
  out['all'] = round(float(np.mean([x for v in tot.values() for x in v])), 4)
  out['level0'] = round(float(np.mean(lvl0)), 4)
  return out


def val_batches(val, n, B, T, offset=IO_OFFSET):
  """Fixed, dropout-free validation crops (same every eval)."""
  rng = np.random.default_rng(0)
  out = []
  for _ in range(n):
    rr = np.random.default_rng(rng.integers(1 << 31))
    ex = [val[rr.integers(len(val))]]
    cond, tgt = make_batch(ex * B, B, T, rr, offset=offset, dropout=False)
    out.append((cond, tgt, [ex[0]['role']] * B))
  return out


def train(a):
  import mlx.optimizers as optim
  if hasattr(mx, 'set_cache_limit'):
    mx.set_cache_limit(2 * 1024**3)
  train_ex, val_ex = load_data(a.data, a.val_songs, val_by_album=getattr(a, 'val_by_album', False))
  print(f'train: {len(train_ex)} streams, {sum(len(e["tgt"]) for e in train_ex)/25/3600:.2f} h | '
        f'val: {len(val_ex)} streams ({", ".join(sorted({e["song"][:24] for e in val_ex}))})', flush=True)
  net = load_net()
  _patch()
  if a.sweep:  # which input/target offset does the base model expect? (lowest NLL wins)
    for off in (0, 4, 6, 7, 8, 9, 10, 12, 16):
      print(f'offset {off:2d}: base val NLL {evaluate(net, val_batches(val_ex, a.val_batches, a.B, a.T, off), a.dad_alpha)}', flush=True)
    return
  add_lora(net, a.rank, a.alpha / a.rank)
  if getattr(a, 'init_adapters', ''):
    init_p = Path(a.init_adapters)
    init_w = {k: v for k, v in mx.load(str(init_p)).items()}
    net.update(tree_unflatten(list(init_w.items())))
    mx.eval(net.trainable_parameters())
    print(f'Warm-started LoRA adapters from {init_p} ({len(init_w)} tensors)', flush=True)
  params = lora_params(net)
  print(f'LoRA rank {a.rank}: {sum(v.size for v in params.values())/1e6:.1f} M trainable params '
        f'on {len(lora_targets(net))} projections', flush=True)
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  sched = optim.join_schedules([optim.linear_schedule(1e-7, a.lr, a.warmup),
                                optim.cosine_decay(a.lr, max(1, a.steps - a.warmup), a.lr * 0.1)],
                               [a.warmup])
  opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
  vb = val_batches(val_ex, a.val_batches, a.B, a.T)

  def loss_fn(cond, tgt):  # closes over net: passing the model as an argument makes MLX
    return nll(forward(net, cond, tgt, training=True), tgt).mean()  # trace copies of frozen weights

  step_fn = nn.value_and_grad(net, loss_fn)
  acc = max(1, int(getattr(a, 'grad_accum', 1)))
  rng = np.random.default_rng(a.seed)
  mx.random.seed(a.seed)
  log, ema, t0 = [], None, time.time()
  for step in range(a.steps + 1):
    if step % a.eval_every == 0 or step == a.steps:
      v = evaluate(net, vb, a.dad_alpha)
      log.append(dict(step=step, val=v, train=ema))
      print(f'step {step:5d}  val NLL {v}  train {ema}', flush=True)
      mx.save_safetensors(str(out / 'adapters.safetensors'), lora_params(net))
      (out / 'config.json').write_text(json.dumps(
          dict(base='mrt3_base', rank=a.rank, alpha=a.alpha, io_offset=IO_OFFSET, data=str(a.data),
               init_adapters=str(getattr(a, 'init_adapters', '') or ''),
               steps=step, B=a.B, grad_accum=acc, T=a.T, lr=a.lr, log=log), indent=1))
      mx.clear_cache()
    if step == a.steps:
      break
    if acc == 1:
      cond, tgt = make_batch(train_ex, a.B, a.T, rng)
      loss, grads = step_fn(cond, tgt)
      grads, _ = optim.clip_grad_norm(grads, 1.0)
      opt.update(net, grads)
      mx.eval(net.trainable_parameters(), opt.state, loss)
      loss_val = float(loss)
      del cond, tgt, grads, loss
      mx.clear_cache()
    else:
      acc_grads = None
      loss_val = 0.0
      for _ in range(acc):
        cond, tgt = make_batch(train_ex, a.B, a.T, rng)
        l_i, g_i = step_fn(cond, tgt)
        acc_grads = g_i if acc_grads is None else tree_map(lambda x, y: x + y, acc_grads, g_i)
        mx.eval(acc_grads, l_i)
        loss_val += float(l_i) / acc
        del cond, tgt, l_i, g_i
        mx.clear_cache()
      acc_grads = tree_map(lambda x: x / acc, acc_grads)
      acc_grads, _ = optim.clip_grad_norm(acc_grads, 1.0)
      opt.update(net, acc_grads)
      mx.eval(net.trainable_parameters(), opt.state)
      del acc_grads
      mx.clear_cache()
    if not math.isfinite(loss_val):  # stop before the next save overwrites good adapters
      sys.exit(f'loss is {loss_val} at step {step}; last good adapters in {out}')
    ema = loss_val if ema is None else 0.98 * ema + 0.02 * loss_val
    if step % 10 == 0:
      dt = time.time() - t0
      print(f'  {step:5d} loss {loss_val:.4f} ema {ema:.4f} lr {float(sched(step)):.1e} '
            f'{(step + 1) * a.B * acc * a.T / dt:.0f} frames/s peak {mx.get_peak_memory()/1e9:.1f} GB',
            flush=True)
  print(f'adapters -> {out / "adapters.safetensors"}')


# --------------------------------------------------------------------------- export

def export(a):
  """Official mrt3_base export (same flags, same 8-bit base weights) with the LoRA kept
  as a bf16 side branch whose strength is live: state[0], set by the host each step."""
  from magenta_rt import paths
  from magenta_rt.mlx import export as X
  cfg = json.loads((Path(a.run) / 'config.json').read_text())
  adapters = {k: v.astype(mx.bfloat16) for k, v in mx.load(str(Path(a.run) / 'adapters.safetensors')).items()}
  load, quantize = X.load_weights, X.quantize_model

  def load_with_lora(sampler, *args, **kw):
    load(sampler, *args, **kw)
    net = Net(sampler.depthformer)
    add_lora(net, cfg['rank'], cfg['alpha'] / cfg['rank'])
    net.update(tree_unflatten(list(adapters.items())))  # strict: adapters must match the model
    # ponytail: depth decoder keeps base weights. Live, its 360 small branches per frame cost
    # ~5 ms more per step (two models at once went over 40 ms); merged, strength 0 stopped being
    # the base model. The knob scales the encoder + temporal decoder LoRA: 0 = mrt3_base exactly.
    depth = net.decoder.depth_body
    depth.update(tree_unflatten([(k, v * 0) for k, v in tree_flatten(depth.trainable_parameters())]))
    merge_lora(depth)  # adds zeros: drops the depth LoRA, weights unchanged

  def quantize_then_lora(sampler, **kw):
    quantize(sampler, **kw)  # LoRALinear's base goes 8-bit with the rest; adapters stay bf16
    n = live_lora(Net(sampler.depthformer))
    live_strength(sampler)
    print(f'{len(adapters) // 2} LoRA adapters from {a.run} live on {n} quantized projections')

  X.load_weights, X.quantize_model = load_with_lora, quantize_then_lora
  _lean_loader()
  # Same flags as the shipped mrt3_base (its _state.safetensors metadata):
  # 8-bit, CFG-token model (num_cfgs=0) + logit guidance, dad_alpha input, token output.
  X.main(restore=True, model_name='mrt3_base', bits=8, num_cfgs=0, logit_guidance=True,
         dad_alpha=True, output_tokens=True, output_name=a.name, output_dir=str(paths.models_dir()))
  d = paths.models_dir() / a.name
  p = str(d / f'{a.name}_state.safetensors')
  arrays, meta = mx.load(p, return_metadata=True)
  mx.eval(arrays)  # mx.load is lazy: read everything before the file is replaced
  assert arrays['state_0'].shape == (1,) and arrays['state_0'].item() == 1.0, 'strength not at state_0'
  tmp = p.replace('.safetensors', '.tmp.safetensors')
  mx.save_safetensors(tmp, arrays, metadata={**meta, 'lora_strength_state': '0'})
  Path(tmp).replace(p)
  (d / 'lora.json').write_text(json.dumps(dict(cfg, log=cfg['log'][-1:]), indent=1))
  print(f'exported {d}')


def demo(a):
  """A/B renders of an input stem through the exported realtime graphs (base vs LoRA)."""
  import soundfile as sf
  from magenta_rt import audio
  from magenta_rt.mlx.spectrostream.encode import FRAME_SAMPLES, load_audio
  from magenta_rt.mlx.system import MagentaRTSystemA2AMlxfn
  window = slice(int(a.start * SR), int((a.start + a.seconds) * SR))
  x = load_audio(a.input)[window]
  ref = load_audio(a.reference)[window] if a.reference else None
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  for name in ('mrt3_base', a.name):
    m = MagentaRTSystemA2AMlxfn(size='mrt3_base', mlxfn_name=name, temperature=1.0, top_k=30,
                                cfg_scales={'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}, dad_alpha=1.0)
    style = m.embed_style(a.prompt, use_mapper=True) if a.prompt else None
    if 'lora_strength_state' in m.metadata:  # live-strength export: the strength rides in the state
      m._initial_state[int(m.metadata['lora_strength_state'])] = mx.array([a.strength], mx.float32)
    t0 = time.time()
    y, _ = m.generate(audio.Waveform(x, SR), style=style, role=a.role)
    ms = (time.time() - t0) * 1000 / (len(x) // FRAME_SAMPLES)
    y = np.concatenate([np.zeros((6 * FRAME_SAMPLES, 2), np.float32), y.samples])[:len(x)]  # 6-frame lead
    sf.write(out / f'{name}.wav', y, SR)
    sf.write(out / f'{name}_mix.wav', np.clip(0.7 * x[:len(y)] + y, -1, 1), SR)
    active = lambda w: np.mean([np.sqrt((w[i:i + SR] ** 2).mean()) > 0.01 for i in range(0, len(w) - SR + 1, SR)])
    msg = f'{name}: {ms:.1f} ms/frame (python loop + encoder), plays {active(y):.0%} of seconds'
    if ref is not None:  # style distance to what the real player played over this input
      emb = lambda w: m._style_model.embed(audio.Waveform(w, SR))
      msg += f', MusicCoCa cos to reference {float(emb(ref) @ emb(y)):.3f} (reference plays {active(ref):.0%})'
    print(msg, flush=True)


# --------------------------------------------------------------------------- check

def check(_):
  """LoRA identity at init, merge == unmerged, live strength on the 8-bit base, data alignment."""
  mx.random.seed(0)
  # data: frame index coded in the tokens -> target frame f must see input frame f-IO_OFFSET
  n = 3000
  f = np.arange(n)
  e = dict(song='s', role=1, tgt=np.stack([f % 1024, f // 1024] + [f % 7] * 10, 1),
           inp=np.stack([f % 1024, f // 1024] + [f % 5] * 6, 1), sty=np.arange(13 * 12).reshape(13, 12) % 1024)
  cond, tgt = make_batch([e], 4, 50, np.random.default_rng(1), dropout=False)
  for b in range(4):
    tf = tgt[b, :, 0] + 1024 * tgt[b, :, 1]
    inf = cond[b, :, 12] - TOK + 1024 * (cond[b, :, 13] - TOK)
    assert (inf == tf - IO_OFFSET).all() and (np.diff(tf) == 1).all()
    assert (cond[b, :, :STYLE_LEVELS] != MASK).all() and (cond[b, :, STYLE_LEVELS:12] == MASK).all()
    assert (cond[b, :, 20] == 1 + TOK).all() and (cond[b, :, 21:] == CFG_ONE).all()
  # model: tiny A2A with mrt3_base's module structure (2 layers per stack)
  net = load_net(tiny=True)
  c, t = make_batch([e], 2, 12, np.random.default_rng(2), dropout=False)
  base = forward(net, c, t)
  add_lora(net, 4, 2.0)
  n_t = len(lora_targets(net))
  assert n_t == 2 * 5 + 2 * 8 + 2 * 5, n_t  # enc (q,kv,out,ffn x2), temporal (+cross q,kv,out), depth
  assert mx.array_equal(forward(net, c, t), base), 'LoRA with B=0 must be the identity'
  net.update(tree_unflatten([(k, mx.random.normal(v.shape) * 0.05 if k.endswith('_b') else v)
                             for k, v in lora_params(net).items()]))
  lora = forward(net, c, t)
  assert not mx.allclose(lora, base), 'LoRA had no effect'
  g = nn.value_and_grad(net, lambda: nll(forward(net, c, t, training=True), t).mean())()[1]
  assert all(float(mx.abs(v).sum()) > 0 for v in dict(tree_flatten(g)).values()), 'dead LoRA grads'
  merge_lora(net)
  assert not lora_params(net), 'merge left LoRA params'
  merged = forward(net, c, t)
  err = float(mx.abs(merged - lora).max())
  assert err < 1e-3 * float(mx.abs(lora).max()) + 1e-4, f'merged != LoRA ({err})'
  # Live strength (the export path): 8-bit base + unquantized LoRA branch scaled by _KNOB.
  from mlx.utils import tree_map
  from magenta_rt.mlx.quantize import quantize_model
  base = load_net(tiny=True, compute=mx.bfloat16)  # bf16 like mrt3_base: catches dtype promotion
  live = load_net(tiny=True, compute=mx.bfloat16)
  live.update(tree_map(lambda x: x * 1, base.parameters()))  # same weights, own arrays
  ref_base = forward(base, c, t)
  add_lora(live, 4, 2.0)
  live.update(tree_unflatten([(k, mx.random.normal(v.shape) * 0.05 if k.endswith('_b') else v)
                              for k, v in lora_params(live).items()]))
  ref = forward(live, c, t)
  for m in (base, live):
    quantize_model(m, group_size=64, bits=8)
  wrapped = live_lora(live)
  assert wrapped == 2 * 2 + 2 * 4 + 2 * 2, wrapped  # attention + out-projection modules per stack
  q0 = forward(base, c, t)
  _KNOB[0] = mx.array([0.0])
  assert mx.array_equal(forward(live, c, t), q0), 'strength 0 must be the 8-bit base, bit for bit'
  _KNOB[0] = mx.array([1.0])
  q1 = forward(live, c, t)
  _KNOB[0] = None
  effect, qerr = float(mx.abs(ref - ref_base).max()), float(mx.abs(q1 - ref).max())
  assert qerr < 0.25 * effect, f'8-bit live LoRA drifted: {qerr:.3g} vs LoRA effect {effect:.3g}'
  print(f'check OK: {n_t} LoRA projections, identity at init, merge error {err:.1e}, '
        f'live strength 0 = base exactly, 1 within {qerr / effect:.1%} of the LoRA effect')


# --------------------------------------------------------------------------- cli

def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest='cmd', required=True)
  s = sub.add_parser('prep', help='encode stem folders to training tokens')
  s.add_argument('root', help='folder of song folders, each holding the stems')
  s.add_argument('out', help='token folder to write')
  s.add_argument('--stem', action='append', required=True,
                 help="'GLOB=ROLE' (target role) or 'GLOB' (input only). A file goes to the "
                      'first GLOB it matches. Input of each target = sum of the other stems.')
  s.add_argument('--workers', type=int, default=6)
  s.set_defaults(fn=prep)
  s = sub.add_parser('train', help='train LoRA adapters')
  s.add_argument('data', help='token folder from prep')
  s.add_argument('out', help='run folder (adapters.safetensors, config.json)')
  s.add_argument('--steps', type=int, default=1000)
  s.add_argument('--B', type=int, default=2, help='crops per step')
  s.add_argument('--grad-accum', type=int, default=1, help='micro-batches accumulated per optimizer step')
  s.add_argument('--T', type=int, default=400, help='frames per crop (25 per second)')
  s.add_argument('--rank', type=int, default=16)
  s.add_argument('--alpha', type=float, default=32.0, help='LoRA scale = alpha / rank')
  s.add_argument('--lr', type=float, default=1e-4)
  s.add_argument('--warmup', type=int, default=50)
  s.add_argument('--val-songs', type=int, default=2)
  s.add_argument('--val-by-album', action='store_true',
                 help='hold out the last --val-songs entire albums (prevents room-reverb leakage)')
  s.add_argument('--val-batches', type=int, default=12)
  s.add_argument('--eval-every', type=int, default=100)
  s.add_argument('--dad-alpha', type=float, default=1.0, help='eval temporal dropout alpha (hello_a2a default: 1.0)')
  s.add_argument('--seed', type=int, default=0)
  s.add_argument('--init-adapters', default='', help='optional adapters.safetensors to warm-start LoRA weights from')
  s.add_argument('--sweep', action='store_true', help='only measure base NLL vs input offset')
  s.set_defaults(fn=train)
  s = sub.add_parser('export', help='export a realtime .mlxfn with live LoRA strength')
  s.add_argument('run', help='run folder from train')
  s.add_argument('name', help='model name -> ~/Documents/Magenta/magenta-rt-v3/models/<name>')
  s.set_defaults(fn=export)
  s = sub.add_parser('demo', help='render base vs LoRA accompaniment of an input stem')
  s.add_argument('name', help='exported model name')
  s.add_argument('input', help='input stem (wav) the model accompanies')
  s.add_argument('out', help='folder for <model>.wav and <model>_mix.wav')
  s.add_argument('--role', default='drums')
  s.add_argument('--prompt', default='', help='text style prompt (default: none, style masked)')
  s.add_argument('--reference', default='', help='the real target stem: prints MusicCoCa cosine to it')
  s.add_argument('--strength', type=float, default=1.0, help='LoRA strength (0 = base model, 2 = double)')
  s.add_argument('--start', type=float, default=60.0)
  s.add_argument('--seconds', type=float, default=30.0)
  s.set_defaults(fn=demo)
  sub.add_parser('check', help='self-test').set_defaults(fn=check)
  a = p.parse_args()
  a.fn(a)


if __name__ == '__main__':
  main()

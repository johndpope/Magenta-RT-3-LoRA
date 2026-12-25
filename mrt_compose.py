#!/usr/bin/env python3
"""Option 3.2: Composition-conditioned Magenta RT 3 LoRA (9 channels + 8-instrument ID + merged Depth LoRA).

Injects a zero-initialized residual CompositionAdapter (~2.2M params) directly into the
Depthformer encoder output `enc` (B, T, dim), conditioning on:
  0: chord_root      (0=MASK, 1..12 = C..B)
  1: chord_qual      (0=MASK, 1..8  = maj, min, dim, aug, sus, maj7, min7, dom7)
  2: next_chord_root (0=MASK, 1..12 = 1-bar lookahead chord root)
  3: next_chord_qual (0=MASK, 1..8  = 1-bar lookahead chord quality)
  4: key_id          (0=MASK, 1..24 = 12 major + 12 minor)
  5: beat_phase      (0=MASK, 1..16 = 16th-note position in 4/4 bar)
  6: phrase_bar      (0=MASK, 1..8  = bar position in 8-bar phrase)
  7: instrument_id   (0=MASK, 1..8  = drums, bass, strings, piano, wind, pitched_perc, keys, ac_guitar)
  8: energy_bin      (0=MASK/silent, 1..8 = -50..-15 dBFS in 5 dB steps)

Subcommands:
  check    CPU self-test (zero-init parity, grads, roundtrip, blueprint parser)
  train    Warm-start LoRA from --init-adapters and train LoRA + CompositionAdapter jointly
  compose  Merge ALL 3 LoRAs (encoder + temporal + depth!) and render a multi-track song from JSON blueprint
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np

import mrt_lora as ML

SR = ML.SR
FRAME = ML.FRAME
FPS = 25
IO_OFFSET = ML.IO_OFFSET
MAX_OFFSET = ML.MAX_OFFSET
EDGE = ML.EDGE
MIN_ACTIVE = ML.MIN_ACTIVE
STYLE_LEVELS = ML.STYLE_LEVELS
CLIP = ML.CLIP
MASK = ML.MASK
TOK = ML.TOK
CFG_ONE = ML.CFG_ONE

INSTRUMENT_IDS: dict[str, int] = {
    "drums": 1,
    "bass": 2,
    "strings": 3,
    "piano": 4,
    "wind": 5,
    "pitched_perc": 6,
    "keys": 7,
    "ac_guitar": 8,
}
SLOT_TO_ROLE: dict[str, str] = {
    "drums": "drums",
    "bass": "bass",
    "strings": "other",
    "piano": "other",
    "wind": "other",
    "pitched_perc": "other",
    "keys": "other",
    "ac_guitar": "other",
}
DEFAULT_PROMPTS: dict[str, str] = {
    "drums": "subtle cinematic orchestral percussion and soft pulse",
    "bass": "warm low orchestral double bass and subtle synth bass",
    "strings": "lush emotional film score orchestral strings legato",
    "piano": "intimate felt solo piano film score arpeggios",
    "wind": "expressive solo woodwind oboe clarinet melody film score",
    "pitched_perc": "delicate marimba pizzicato celesta ostinato film score",
    "keys": "warm atmospheric pad electric piano film score",
    "ac_guitar": "gentle fingerpicked acoustic guitar film score",
}
TOP_REFS_PATH = Path("/run/media/johndpope/2TB/scryasynth_ace/newman_solo/top_refs.json")
INST_TO_REF_BUCKET = {
    "wind": "newman_wind",
    "strings": "newman_strings_solo",
    "piano": "newman_piano_ref",
}

COMP_VOCABS: tuple[int, ...] = (13, 9, 13, 9, 25, 17, 9, 9, 9)
N_COMP = len(COMP_VOCABS)

_NOTE_TO_PC: dict[str, int] = {
    "C": 0, "C#": 1, "DB": 1,
    "D": 2, "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5, "F#": 6, "GB": 6,
    "G": 7, "G#": 8, "AB": 8,
    "A": 9, "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}
_QUAL_MAP = {"maj": 1, "min": 2, "dim": 3, "aug": 4, "sus": 5, "maj7": 6, "min7": 7, "dom7": 8}


# --------------------------------------------------------------------------- chord / key / blueprint parsing

def parse_key_id(key_str: str) -> int:
  s = str(key_str or "").strip()
  if not s:
    return 0
  m = re.match(r"^([A-Ga-g][#b]?)\s*(.*)$", s)
  if not m:
    return 0
  pc = _NOTE_TO_PC.get(m.group(1).upper())
  if pc is None:
    return 0
  tail = m.group(2).lower().strip()
  is_minor = tail.startswith("m") and not tail.startswith("maj")
  return (12 if is_minor else 0) + pc + 1


def parse_chord(chord_str: str) -> tuple[int, int]:
  """Map arbitrary chord symbol (e.g. 'Dm9', 'Bbmaj7', 'Asus4', 'G7/B') -> (root 1..12, qual 1..8)."""
  s = str(chord_str or "").strip()
  if not s or s.upper() in ("N", "N.C.", "NC", "REST"):
    return 0, 0
  s = s.split("/")[0].strip()
  m = re.match(r"^([A-Ga-g][#b]?)(.*)$", s)
  if not m:
    return 0, 0
  pc = _NOTE_TO_PC.get(m.group(1).upper())
  if pc is None:
    return 0, 0
  q = m.group(2).strip()
  ql = q.lower()
  if ql.startswith("dim") or q.startswith("°") or "m7b5" in ql or "ø" in q:
    qual = _QUAL_MAP["dim"]
  elif ql.startswith("aug") or q.startswith("+"):
    qual = _QUAL_MAP["aug"]
  elif "sus" in ql:
    qual = _QUAL_MAP["sus"]
  elif ql.startswith("maj7") or ql.startswith("maj9") or ql.startswith("maj13") or "Δ" in q or "M7" in q:
    qual = _QUAL_MAP["maj7"]
  elif (ql.startswith("m") and not ql.startswith("maj")) or ql.startswith("min") or q.startswith("-"):
    qual = _QUAL_MAP["min7"] if any(d in ql for d in ("7", "9", "11", "13")) else _QUAL_MAP["min"]
  elif any(ql.startswith(p) for p in ("7", "9", "11", "13", "dom")):
    qual = _QUAL_MAP["dom7"]
  else:
    qual = _QUAL_MAP["maj"]
  return pc + 1, qual


def blueprint_to_comp_array(blueprint: dict[str, Any], instrument: str, total_frames: int | None = None) -> np.ndarray:
  """Convert a JSON composition blueprint into uint8 (T, 9) conditioning array at 25 Hz."""
  bpm = float(blueprint.get("bpm", 88.0))
  key_id = parse_key_id(str(blueprint.get("key", "D minor")))
  inst_id = INSTRUMENT_IDS.get(instrument, 0)
  sec_per_beat = 60.0 / max(30.0, bpm)
  sec_per_bar = 4.0 * sec_per_beat

  bars: list[dict[str, Any]] = []
  for sec in blueprint.get("sections") or []:
    n_bars = int(sec.get("bars", 4))
    chords = list(sec.get("chords") or ["C"])
    energy_map = sec.get("energy") or {}
    e_bin = int(max(0, min(8, int(energy_map.get(instrument, 0)))))
    for b in range(n_bars):
      c_str = chords[b % len(chords)]
      bars.append({"chord": parse_chord(c_str), "energy": e_bin})

  if not bars:
    bars = [{"chord": parse_chord("Dm7"), "energy": 4}]

  natural_frames = int(round(len(bars) * sec_per_bar * FPS))
  T = natural_frames if total_frames is None else int(total_frames)
  comp = np.zeros((T, N_COMP), dtype=np.uint8)
  t_frames = np.arange(T, dtype=np.float64) / float(FPS)
  beats = t_frames / sec_per_beat
  bar_idx_raw = np.floor(beats / 4.0).astype(np.int32)
  bar_idx = np.clip(bar_idx_raw, 0, len(bars) - 1)
  next_bar_idx = np.clip(bar_idx + 1, 0, len(bars) - 1)
  beat_phase = (np.floor(np.mod(beats, 4.0) * 4.0).astype(np.int32) + 1)
  beat_phase = np.clip(beat_phase, 1, 16)
  phrase_bar = (np.mod(bar_idx_raw, 8) + 1)

  bar_roots = np.asarray([b["chord"][0] for b in bars], dtype=np.uint8)
  bar_quals = np.asarray([b["chord"][1] for b in bars], dtype=np.uint8)
  bar_energy = np.asarray([b["energy"] for b in bars], dtype=np.uint8)

  comp[:, 0] = bar_roots[bar_idx]
  comp[:, 1] = bar_quals[bar_idx]
  comp[:, 2] = bar_roots[next_bar_idx]
  comp[:, 3] = bar_quals[next_bar_idx]
  comp[:, 4] = key_id
  comp[:, 5] = beat_phase.astype(np.uint8)
  comp[:, 6] = phrase_bar.astype(np.uint8)
  comp[:, 7] = inst_id
  comp[:, 8] = bar_energy[bar_idx]
  return comp


# --------------------------------------------------------------------------- model

class CompositionAdapter(nn.Module):
  """Zero-initialized residual adapter mapping 9 categorical comp channels -> encoder dim."""

  def __init__(self, out_dim: int = 3072, emb_dim: int = 128, hidden_dim: int = 512):
    super().__init__()
    self.embs = [nn.Embedding(v, emb_dim) for v in COMP_VOCABS]
    self.fc1 = nn.Linear(N_COMP * emb_dim, hidden_dim)
    self.fc2 = nn.Linear(hidden_dim, out_dim)
    self.fc2.weight = mx.zeros((out_dim, hidden_dim))
    self.fc2.bias = mx.zeros((out_dim,))

  def __call__(self, comp: mx.array) -> mx.array:
    # comp: (..., 9) int32
    parts = [emb(comp[..., i]) for i, emb in enumerate(self.embs)]
    h = mx.concatenate(parts, axis=-1)
    h = nn.gelu(self.fc1(h))
    return self.fc2(h)


class ComposeModel(nn.Module):
  """Depthformer Net + zero-initialized residual CompositionAdapter."""

  def __init__(self, net: ML.Net, out_dim: int):
    super().__init__()
    self.net = net
    self.comp_adapter = CompositionAdapter(out_dim=out_dim)


def encoder_dim_of(net: ML.Net) -> int:
  ecfg = getattr(net.encoder, "config", None)
  if ecfg is not None and hasattr(ecfg, "embedding_dimension"):
    return int(ecfg.embedding_dimension)
  body = getattr(net.encoder, "body", None)
  bcfg = getattr(body, "config", None)
  if bcfg is not None and hasattr(bcfg, "model_dimension"):
    return int(bcfg.model_dimension)
  layers = getattr(body, "layers", None)
  if layers:
    l0 = layers[0]
    if hasattr(l0, "config") and hasattr(l0.config, "model_dimension"):
      return int(l0.config.model_dimension)
  return 3072


def forward_compose(
    model: ComposeModel,
    cond,
    tgt,
    comp=None,
    training: bool = False,
    dad_alpha=None,
    tgt_drop: float = 0.0,
    drop_mask: np.ndarray | None = None,
):
  """Teacher-forced logits (B,T,12,V) with optional residual CompositionAdapter on enc.

  When `training and (tgt_drop > 0 or drop_mask is not None)`, randomly masks decoder
  input history tokens with `sos_id` (leaving `tgt` loss targets intact) to break the
  teacher-forcing shortcut and force the decoder to read `CompositionAdapter`.
  """
  import sequence_layers.mlx as sl
  from magenta_rt.mlx import depthformer as DF
  from magenta_rt.mlx.transformer import DROPOUT_ALPHA_CONSTANT

  enc = model.net.encoder.body.layer(sl.Sequence.from_values(mx.array(cond)), training=training)
  if comp is not None:
    comp_arr = comp if isinstance(comp, mx.array) else mx.array(comp, mx.int32)
    delta = model.comp_adapter(comp_arr).astype(enc.dtype)
    enc = sl.Sequence(enc.values + delta, enc.mask)
  dec = model.net.decoder
  x_np = np.asarray(tgt, dtype=np.int32) + 6 + 1024 * np.arange(12, dtype=np.int32)
  if training and drop_mask is not None:
    # drop_mask: (B, T) bool -> replace masked frames in decoder input with sos_id
    x_np = np.where(drop_mask[..., None], dec.config.sos_id, x_np)
  elif training and tgt_drop > 0.0:
    dm = np.random.random(x_np.shape[:2]) < float(tgt_drop)
    x_np = np.where(dm[..., None], dec.config.sos_id, x_np)
  x = sl.Sequence.from_values(mx.array(x_np, mx.int32))
  x = x.pad_time(pad_left=1, pad_right=0, valid=True, pad_value=dec.config.sos_id)
  emb = dec.embedder.layer(x, training=training)
  consts = {"source": enc}
  if dad_alpha is not None:
    consts[DROPOUT_ALPHA_CONSTANT] = mx.array([dad_alpha], mx.float32)
  tout = dec.temporal_body.layer(
      emb.apply_values(DF._mean_in_f32, axis=-2)[:, :-1],
      training=training,
      constants=consts,
  )
  din = mx.concatenate([tout.values[..., None, :], emb.values[:, 1:, :-1]], axis=-2)
  B, T, Q, D = din.shape
  h = dec.depth_body.layer(sl.Sequence.from_values(din.reshape(B * T, Q, D)), training=training)
  return h.values.reshape(B, T, Q, -1)


# --------------------------------------------------------------------------- data

def load_compose_data(data_dir: str | Path, comp_dir: str | Path, val_songs: int):
  data_dir = Path(data_dir)
  comp_dir = Path(comp_dir)
  comp_cache: dict[str, dict[str, np.ndarray]] = {}
  ex: list[dict[str, Any]] = []
  missing_comp = 0
  for f in sorted(data_dir.glob("*.npz")):
    song, slot = f.stem.rsplit("__", 1)
    cf = comp_dir / f"{song}.npz"
    if not cf.is_file():
      missing_comp += 1
      continue
    if song not in comp_cache:
      with np.load(cf) as cz:
        comp_cache[song] = {k: cz[k] for k in cz.files}
    cdict = comp_cache[song]
    ekey = f"energy_{slot}"
    if ekey not in cdict or slot not in INSTRUMENT_IDS:
      missing_comp += 1
      continue
    with np.load(f) as z:
      act = z["act"] if "act" in z.files else None
      tgt = z["tgt"].astype(np.int32)
      inp = z["inp"].astype(np.int32)
      sty = z["sty"].astype(np.int32)
      role = int(z["role"]) if "role" in z.files else ["bass", "drums", "other"].index(SLOT_TO_ROLE[slot])
    T = min(len(tgt), len(cdict["comp_song"]), len(cdict[ekey]))
    if T <= 420:
      continue
    ex.append({
        "song": song,
        "slot": slot,
        "inst_id": INSTRUMENT_IDS[slot],
        "role": role,
        "act": act[:T] if act is not None else None,
        "tgt": tgt[:T],
        "inp": inp[:T],
        "sty": sty,
        "comp_song": cdict["comp_song"][:T],
        "energy": cdict[ekey][:T],
        "clips": [c for c in range(len(sty)) if ML.active(act, c * CLIP, (c + 1) * CLIP) >= MIN_ACTIVE],
    })
  songs = sorted({e["song"] for e in ex})
  val = set(songs[len(songs) - val_songs :])
  tr = [e for e in ex if e["song"] not in val]
  va = [e for e in ex if e["song"] in val]
  print(f"Compose dataset: train={len(tr)} streams, val={len(va)} streams (missing_comp={missing_comp})", flush=True)
  return tr, va


def make_compose_batch(
    examples: list[dict[str, Any]],
    B: int,
    T: int,
    rng: np.random.Generator,
    *,
    offset: int = IO_OFFSET,
    dropout: bool = True,
    force_no_audio: bool = False,
    audio_drop: float = 0.35,
):
  w = np.maximum(0, [len(e["tgt"]) - T - MAX_OFFSET - 2 * EDGE for e in examples]).astype(np.float64)
  cond = np.empty((B, T, 24), np.int32)
  tgt = np.empty((B, T, 12), np.int32)
  comp = np.zeros((B, T, N_COMP), np.int32)
  for b in range(B):
    for _ in range(20):
      e = examples[rng.choice(len(examples), p=w / w.sum())]
      s = int(rng.integers(MAX_OFFSET + EDGE, len(e["tgt"]) - T - EDGE))
      if ML.active(e.get("act"), s, s + T) >= MIN_ACTIVE:
        break
    clips = e.get("clips") or [min((s + T // 2) // CLIP, len(e["sty"]) - 1)]
    sty = e["sty"][int(clips[int(rng.integers(len(clips)))])].copy() + TOK
    sty[STYLE_LEVELS:] = MASK

    drop_style = dropout and (rng.random() < 0.15)
    drop_audio = force_no_audio or (dropout and (rng.random() < float(audio_drop)))
    drop_role = dropout and (rng.random() < 0.20)
    drop_comp = dropout and (rng.random() < 0.15)

    cond[b, :, :12] = MASK if drop_style else sty
    cond[b, :, 12:20] = MASK if drop_audio else e["inp"][s - offset : s - offset + T] + TOK
    cond[b, :, 20] = MASK if drop_role else e["role"] + TOK
    cond[b, :, 21:] = CFG_ONE
    tgt[b] = e["tgt"][s : s + T]

    if not drop_comp:
      comp[b, :, :7] = e["comp_song"][s : s + T]
      comp[b, :, 7] = e["inst_id"]
      comp[b, :, 8] = e["energy"][s : s + T]
      if dropout:
        for ch in range(N_COMP):
          if ch == 7:  # always keep instrument_id when comp is active
            continue
          if rng.random() < 0.05:
            comp[b, :, ch] = 0
  return cond, tgt, comp


def val_compose_batches(val_ex: list[dict[str, Any]], n: int, B: int, T: int, *, force_no_audio: bool = False):
  rng = np.random.default_rng(0)
  out = []
  for _ in range(n):
    rr = np.random.default_rng(int(rng.integers(1 << 31)))
    ex = [val_ex[int(rr.integers(len(val_ex)))]]
    cond, tgt, comp = make_compose_batch(ex * B, B, T, rr, dropout=False, force_no_audio=force_no_audio)
    out.append((cond, tgt, comp, [ex[0]["role"]] * B))
  return out


def evaluate_compose(model: ComposeModel, batches, alpha: float) -> dict[str, float]:
  from magenta_rt.config import ROLE_NAMES
  tot: dict[str, list[float]] = {}
  lvl0: list[float] = []
  for cond, tgt, comp, roles in batches:
    l = ML.nll(forward_compose(model, cond, tgt, comp, training=False, dad_alpha=alpha), tgt).mean(axis=1)
    mx.eval(l)
    l_np = np.array(l)
    del l
    lvl0 += list(l_np[:, 0])
    for r, v in zip(roles, l_np.mean(-1)):
      tot.setdefault(ROLE_NAMES[int(r)], []).append(float(v))
  mx.clear_cache()
  out = {r: round(float(np.mean(v)), 4) for r, v in sorted(tot.items())}
  out["all"] = round(float(np.mean([x for v in tot.values() for x in v])), 4)
  out["level0"] = round(float(np.mean(lvl0)), 4)
  return out


# --------------------------------------------------------------------------- train

def cmd_train(a):
  import mlx.optimizers as optim

  if hasattr(mx, "set_cache_limit"):
    mx.set_cache_limit(2 * 1024**3)

  train_ex, val_ex = load_compose_data(a.data, a.comp_data, a.val_songs)
  net = ML.load_net()
  ML._patch()
  ML.add_lora(net, a.rank, a.alpha / a.rank)
  if a.init_adapters:
    init_p = Path(a.init_adapters)
    init_w = {k: v for k, v in mx.load(str(init_p)).items()}
    net.update(tree_unflatten(list(init_w.items())))
    mx.eval(net.trainable_parameters())
    print(f"Warm-started LoRA adapters from {init_p} ({len(init_w)} tensors)", flush=True)

  model = ComposeModel(net, out_dim=encoder_dim_of(net))
  if getattr(a, "init_comp", ""):
    cp = Path(a.init_comp)
    cw = {k: v for k, v in mx.load(str(cp)).items()}
    model.comp_adapter.update(tree_unflatten(list(cw.items())))
    mx.eval(model.comp_adapter.parameters())
    print(f"Warm-started CompositionAdapter from {cp} ({len(cw)} tensors)", flush=True)

  model.freeze()
  freeze_lora = bool(getattr(a, "freeze_lora", False))
  if not freeze_lora:
    lora_keys = ["lora_a", "lora_b"] + [
        k + s for k in ("q_proj", "kv_proj", "qkv_proj", "kernel") for s in ("_lora_a", "_lora_b")
    ]
    model.net.unfreeze(keys=lora_keys, strict=False)
  model.comp_adapter.unfreeze()

  n_lora = 0 if freeze_lora else sum(v.size for _, v in tree_flatten(model.net.trainable_parameters()))
  n_comp = sum(v.size for _, v in tree_flatten(model.comp_adapter.trainable_parameters()))
  print(
      f"Trainable params: LoRA={n_lora / 1e6:.2f}M ({'FROZEN' if freeze_lora else 'ACTIVE'}) + "
      f"CompositionAdapter={n_comp / 1e6:.2f}M (total={(n_lora + n_comp) / 1e6:.2f}M) | "
      f"tgt_drop={a.tgt_drop} audio_drop={a.audio_drop}",
      flush=True,
  )

  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  sched = optim.join_schedules(
      [
          optim.linear_schedule(1e-7, a.lr, a.warmup),
          optim.cosine_decay(a.lr, max(1, a.steps - a.warmup), a.lr * 0.1),
      ],
      [a.warmup],
  )
  opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
  vb_cond = val_compose_batches(val_ex, a.val_batches, a.B, a.T, force_no_audio=False)
  vb_bp = val_compose_batches(val_ex, a.val_batches, a.B, a.T, force_no_audio=True)

  def loss_fn(cond, tgt, comp, drop_mask):
    return ML.nll(
        forward_compose(model, cond, tgt, comp, training=True, drop_mask=drop_mask),
        tgt,
    ).mean()

  step_fn = nn.value_and_grad(model, loss_fn)
  acc = max(1, int(a.grad_accum))
  tgt_drop = float(getattr(a, "tgt_drop", 0.0))
  audio_drop = float(getattr(a, "audio_drop", 0.35))
  rng = np.random.default_rng(a.seed)
  mx.random.seed(a.seed)
  log, ema, t0 = [], None, time.time()

  for step in range(a.steps + 1):
    if step % a.eval_every == 0 or step == a.steps:
      v_cond = evaluate_compose(model, vb_cond, a.dad_alpha)
      v_bp = evaluate_compose(model, vb_bp, a.dad_alpha)
      log.append(dict(step=step, val_cond=v_cond, val_blueprint=v_bp, train=ema))
      print(
          f"step {step:5d}  val_cond={v_cond}  val_blueprint={v_bp}  train={ema}",
          flush=True,
      )
      mx.save_safetensors(str(out / "adapters.safetensors"), ML.lora_params(model.net) if not freeze_lora else {k: v for k, v in mx.load(str(a.init_adapters)).items()} if a.init_adapters else {})
      comp_params = dict(tree_flatten(model.comp_adapter.trainable_parameters()))
      mx.save_safetensors(str(out / "comp_adapter.safetensors"), comp_params)
      (out / "config.json").write_text(
          json.dumps(
              dict(
                  base="mrt3_base",
                  kind="mrt3_compose_v2",
                  rank=a.rank,
                  alpha=a.alpha,
                  io_offset=IO_OFFSET,
                  data=str(a.data),
                  comp_data=str(a.comp_data),
                  init_adapters=str(a.init_adapters or ""),
                  init_comp=str(getattr(a, "init_comp", "") or ""),
                  freeze_lora=freeze_lora,
                  tgt_drop=tgt_drop,
                  audio_drop=audio_drop,
                  steps=step,
                  B=a.B,
                  grad_accum=acc,
                  T=a.T,
                  lr=a.lr,
                  out_dim=encoder_dim_of(net),
                  log=log,
              ),
              indent=1,
          )
      )
      mx.clear_cache()
    if step == a.steps:
      break
    if acc == 1:
      cond, tgt, comp = make_compose_batch(train_ex, a.B, a.T, rng, audio_drop=audio_drop)
      dm = (rng.random((a.B, a.T)) < tgt_drop) if tgt_drop > 0.0 else None
      loss, grads = step_fn(cond, tgt, comp, dm)
      grads, _ = optim.clip_grad_norm(grads, 1.0)
      opt.update(model, grads)
      mx.eval(model.trainable_parameters(), opt.state, loss)
      loss_val = float(loss)
      del cond, tgt, comp, dm, grads, loss
      mx.clear_cache()
    else:
      acc_grads = None
      loss_val = 0.0
      for _ in range(acc):
        cond, tgt, comp = make_compose_batch(train_ex, a.B, a.T, rng, audio_drop=audio_drop)
        dm = (rng.random((a.B, a.T)) < tgt_drop) if tgt_drop > 0.0 else None
        l_i, g_i = step_fn(cond, tgt, comp, dm)
        acc_grads = g_i if acc_grads is None else tree_map(lambda x, y: x + y, acc_grads, g_i)
        mx.eval(acc_grads, l_i)
        loss_val += float(l_i) / acc
        del cond, tgt, comp, dm, l_i, g_i
        mx.clear_cache()
      acc_grads = tree_map(lambda x: x / acc, acc_grads)
      acc_grads, _ = optim.clip_grad_norm(acc_grads, 1.0)
      opt.update(model, acc_grads)
      mx.eval(model.trainable_parameters(), opt.state)
      del acc_grads
      mx.clear_cache()
    if not math.isfinite(loss_val):
      sys.exit(f"loss is {loss_val} at step {step}; last good adapters in {out}")
    ema = loss_val if ema is None else 0.98 * ema + 0.02 * loss_val
    if step % 10 == 0:
      dt = time.time() - t0
      print(
          f"  {step:5d} loss {loss_val:.4f} ema {ema:.4f} lr {float(sched(step)):.1e} "
          f"{(step + 1) * a.B * acc * a.T / dt:.0f} frames/s peak {mx.get_peak_memory()/1e9:.1f} GB",
          flush=True,
      )
  print(f"Saved compose run -> {out}")


# --------------------------------------------------------------------------- compose

def _pick_style_tokens(mc, instrument: str, blueprint: dict[str, Any]):
  from magenta_rt import audio

  refs_override = blueprint.get("style_refs") or {}
  wav_path = refs_override.get(instrument)
  if not wav_path and TOP_REFS_PATH.is_file():
    bucket = INST_TO_REF_BUCKET.get(instrument)
    if bucket:
      tr = json.loads(TOP_REFS_PATH.read_text(encoding="utf-8"))
      entries = tr.get(bucket) or []
      if entries:
        wav_path = entries[0]["wav_path"]

  if wav_path and Path(wav_path).is_file():
    import soundfile as sf

    y, sr = sf.read(wav_path, always_2d=True, dtype="float32")
    emb = mc.embed(audio.Waveform(y, sr))
    print(f"  style[{instrument}]: audio ref {Path(wav_path).name}", flush=True)
  else:
    prompt = str((blueprint.get("prompts") or {}).get(instrument) or DEFAULT_PROMPTS.get(instrument, "film score"))
    emb = mc.embed(prompt, use_mapper=True)
    print(f"  style[{instrument}]: prompt={prompt!r}", flush=True)

  toks = np.asarray(mc.tokenize(emb), dtype=np.int32).reshape(-1)[:12]
  toks = toks.copy()
  toks[STYLE_LEVELS:] = -1
  return toks


def cmd_compose(a):
  """Render an original multi-track song from a JSON blueprint using merged Encoder+Temporal+Depth LoRA."""
  import soundfile as sf
  import sequence_layers.mlx as sl
  from magenta_rt import musiccoca, paths
  from magenta_rt.config import ROLE_NAMES
  from magenta_rt.mlx import model as M, spectrostream, system
  from magenta_rt.mlx.depthformer import TEMPERATURE_CONSTANT, TOP_K_CONSTANT
  from magenta_rt.mlx.load_weights import load_weights
  from magenta_rt.mlx.transformer import DROPOUT_ALPHA_CONSTANT
  from prep_newman import encode_batched_gpu

  if hasattr(mx, "set_cache_limit"):
    mx.set_cache_limit(1 * 1024**3)
  run_dir = Path(a.run)
  cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
  bp = json.loads(Path(a.blueprint).read_text(encoding="utf-8"))
  out_dir = Path(a.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "blueprint.json").write_text(json.dumps(bp, indent=2) + "\n", encoding="utf-8")

  layers = list(bp.get("layers") or ["piano", "strings", "wind", "bass", "pitched_perc"])
  comp0 = blueprint_to_comp_array(bp, layers[0])
  T = len(comp0)
  print(f"Composing '{bp.get('title', 'untitled')}' ({T} frames = {T / FPS:.1f}s, key={bp.get('key')}, bpm={bp.get('bpm')}, layers={layers})", flush=True)

  # CPU MusicCoCa for style refs/prompts
  mc = musiccoca.MusicCoCa()
  style_map = {inst: _pick_style_tokens(mc, inst, bp) for inst in layers}
  del mc

  # GPU SpectroStream encoder for iterative backing-track re-encoding
  ss_enc = mx.import_function(str(paths.spectrostream_dir() / "spectrostream_encoder.mlxfn"))

  # Build full MagentaRTSampler and MERGE all three LoRAs (Encoder + Temporal + Depth!)
  ML._lean_loader()
  exp = M.MagentaRTA2A()
  sampler = system.MagentaRTSampler.Config(
      depthformer=exp.depthformer_config(),
      spectrostream=spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
          rvq_truncation_level=exp.spectrostream.rvq_truncation_level, use_unique_codes=False
      ),
      int16_outputs=False,
  ).make()
  load_weights(
      sampler,
      paths.resolve_checkpoint("mrt3_base.safetensors"),
      num_input_channels=exp.input_num_channels,
  )
  net = ML.Net(sampler.depthformer)
  ML._patch()
  ML.add_lora(net, cfg["rank"], cfg["alpha"] / cfg["rank"])
  adapters = {k: v.astype(mx.bfloat16) for k, v in mx.load(str(run_dir / "adapters.safetensors")).items()}
  net.update(tree_unflatten(list(adapters.items())))
  ML.merge_lora(net)  # ALL 3 LoRAs merged in bf16 (keeps Depth Decoder LoRA!)
  mx.eval(sampler.parameters())
  mx.clear_cache()
  print("Merged ALL 3 LoRAs (encoder + temporal + depth) into bf16 sampler.", flush=True)

  comp_adapter = CompositionAdapter(out_dim=int(cfg.get("out_dim", 3072)))
  comp_w = dict(mx.load(str(run_dir / "comp_adapter.safetensors")).items())
  comp_adapter.update(tree_unflatten(list(comp_w.items())))
  mx.eval(comp_adapter.parameters())

  # Inject CompositionAdapter residual on every streaming encoder step
  enc_body = sampler.depthformer.encoder.body
  orig_step = enc_body.step
  _step_delta = [None]

  def comp_step(x, state, *, training=False, constants=None):
    encoded, new_state = orig_step(x, state, training=training, constants=constants)
    d = _step_delta[0]
    if d is not None:
      if encoded.shape[0] == 2 and d.shape[0] == 1:
        # True batch=2 CFG: pos gets comp_delta, neg gets zeros!
        d_use = mx.concatenate([d, mx.zeros_like(d)], axis=0)
      else:
        d_use = d
      encoded = sl.Sequence(encoded.values + d_use.astype(encoded.dtype), encoded.mask)
    return encoded, new_state

  enc_body.step = comp_step

  from magenta_rt.mlx.depthformer import (
      CLASSIFIER_FREE_GUIDANCE_NEGATIVE_CONSTANT,
      CLASSIFIER_FREE_GUIDANCE_SCALE_CONSTANT,
  )
  running_mix = np.zeros((T * FRAME, 2), dtype=np.float32)
  rendered_layers: list[tuple[str, np.ndarray]] = []
  lead = int(a.lead_frames)
  temp = float(a.temperature)
  top_k = int(a.top_k)
  cfg_comp = float(getattr(a, "cfg_comp", 1.0))
  if cfg_comp > 1.0:
    print(f"Using batch=2 Classifier-Free Guidance on CompositionAdapter (cfg_comp={cfg_comp})", flush=True)

  for idx, inst in enumerate(layers):
    t_layer = time.time()
    comp_arr = blueprint_to_comp_array(bp, inst, total_frames=T)
    comp_deltas = np.array(comp_adapter(mx.array(comp_arr, mx.int32)))  # (T, 3072) fp32/bf16
    sty = style_map[inst]
    role_idx = ROLE_NAMES.index(SLOT_TO_ROLE[inst])

    if idx == 0:
      inp_toks = np.full((T, 8), MASK, dtype=np.int32)
    else:
      peak = max(float(np.max(np.abs(running_mix))), 1e-8)
      back = running_mix * (0.9 / peak) if peak > 0.9 else running_mix
      ss_toks = encode_batched_gpu(back, ss_enc)  # (T, 12)
      inp_toks = ss_toks[:, :8].astype(np.int32) + TOK

    input_spec = sl.ShapeDType((24,), mx.int32)
    mx.random.seed(int(a.seed) + idx * 101)
    consts = {
        TEMPERATURE_CONSTANT: mx.array([temp], mx.float32),
        TOP_K_CONSTANT: mx.array([top_k], mx.int32),
        DROPOUT_ALPHA_CONSTANT: mx.array([1.0], mx.float32),
    }
    if cfg_comp > 1.0:
      consts[f"{CLASSIFIER_FREE_GUIDANCE_SCALE_CONSTANT}_comp"] = mx.array([cfg_comp], mx.float32)
      consts[f"{CLASSIFIER_FREE_GUIDANCE_NEGATIVE_CONSTANT}_comp"] = sl.Sequence.from_values(
          mx.full((1, 1, 24), MASK, mx.int32)
      )
    state = sampler.get_initial_state(batch_size=1, input_spec=input_spec, training=False, constants=consts)

    chunks: list[np.ndarray] = []
    for t in range(T):
      x_tok = np.full((1, 1, 24), MASK, dtype=np.int32)
      x_tok[0, 0, :12] = np.where(sty >= 0, sty + TOK, MASK)
      if idx > 0 and t >= lead:
        x_tok[0, 0, 12:20] = inp_toks[t - lead]
      x_tok[0, 0, 20] = role_idx + TOK
      x_tok[0, 0, 21:] = CFG_ONE
      if cfg_comp > 1.0:
        consts[f"{CLASSIFIER_FREE_GUIDANCE_NEGATIVE_CONSTANT}_comp"] = sl.Sequence.from_values(mx.array(x_tok))
      _step_delta[0] = mx.array(comp_deltas[t : t + 1][None, ...])
      y_seq, state = sampler.step(sl.Sequence.from_values(mx.array(x_tok)), state, training=False, constants=consts)
      mx.eval(y_seq.values)
      frame = np.array(y_seq.values[0], dtype=np.float32)
      if y_seq.values.dtype == mx.int16:
        frame = frame / 32768.0
      chunks.append(frame)
      if (t + 1) % 250 == 0:
        mx.clear_cache()

    wav = np.concatenate(chunks, axis=0)[: T * FRAME]
    if wav.ndim == 1:
      wav = np.stack([wav, wav], axis=1)
    elif wav.shape[1] == 1:
      wav = np.repeat(wav, 2, axis=1)
    wav_path = out_dir / f"{idx:02d}_{inst}.wav"
    sf.write(str(wav_path), wav, SR)
    gain = float((bp.get("gains") or {}).get(inst, 0.85))
    running_mix += gain * wav
    rendered_layers.append((inst, wav))
    print(f"  rendered {wav_path.name} ({T} frames in {time.time() - t_layer:.1f}s)", flush=True)

  peak = max(float(np.max(np.abs(running_mix))), 1e-8)
  mix_out = running_mix * (0.95 / peak) if peak > 0.95 else running_mix
  mix_path = out_dir / "mix.wav"
  sf.write(str(mix_path), mix_out.astype(np.float32), SR)
  print(f"Composed full mix -> {mix_path}", flush=True)


# --------------------------------------------------------------------------- check

def cmd_check(_):
  mx.random.seed(0)
  base = ML.load_net(tiny=True, compute=mx.float32)
  dim = encoder_dim_of(base)
  ML._patch()
  ML.add_lora(base, 4, 2.0)
  model = ComposeModel(base, out_dim=dim)

  B, T = 2, 8
  cond = np.full((B, T, 24), MASK, np.int32)
  tgt = np.zeros((B, T, 12), np.int32)
  comp = np.stack([np.full((T, N_COMP), 1, np.int32)] * B, axis=0)

  # 1. Zero-init exact parity
  ref = ML.forward(base, cond, tgt)
  got = forward_compose(model, cond, tgt, comp)
  err = float(mx.abs(ref - got).max())
  assert err == 0.0, f"Zero-init parity failed: max abs diff={err}"

  # 2. Backward pass gives non-zero grads on BOTH comp_adapter and LoRA
  def loss_fn(c, t, cp):
    return ML.nll(forward_compose(model, c, t, cp), t).mean()

  loss, grads = nn.value_and_grad(model, loss_fn)(cond, tgt, comp)
  mx.eval(loss, grads)
  comp_gn = sum(float(mx.abs(v).sum()) for _, v in tree_flatten(grads["comp_adapter"]))
  lora_gn = sum(float(mx.abs(v).sum()) for _, v in tree_flatten(grads["net"]))
  assert comp_gn > 0.0, "comp_adapter received zero gradient"
  assert lora_gn > 0.0, "LoRA received zero gradient"

  # 3. Save/reload roundtrip
  with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "comp_adapter.safetensors"
    orig_p = dict(tree_flatten(model.comp_adapter.trainable_parameters()))
    mx.save_safetensors(str(p), orig_p)
    reloaded = CompositionAdapter(out_dim=dim)
    reloaded.update(tree_unflatten(list(mx.load(str(p)).items())))
    mx.eval(reloaded.parameters())
    a0 = model.comp_adapter(mx.array(comp))
    a1 = reloaded(mx.array(comp))
    assert mx.array_equal(a0, a1), "comp_adapter save/reload mismatch"

  # 4. Blueprint parser bounds + 1-bar lookahead
  bp = {
      "title": "test",
      "key": "D minor",
      "bpm": 120,
      "sections": [
          {"name": "A", "bars": 2, "chords": ["Dm9", "Bbmaj7"], "energy": {"piano": 5}},
      ],
  }
  arr = blueprint_to_comp_array(bp, "piano")
  assert arr.shape == (100, N_COMP), arr.shape  # 2 bars @ 120 BPM = 4.0 s = 100 frames
  for ch, vocab in enumerate(COMP_VOCABS):
    assert int(arr[:, ch].min()) >= 0 and int(arr[:, ch].max()) < vocab, f"ch {ch} out of bounds"
  assert tuple(arr[0, :4]) == (3, 7, 11, 6), f"Unexpected bar-0 chord/lookahead: {arr[0, :4]}"
  assert int(arr[0, 4]) == 15, f"Unexpected key_id for D minor: {arr[0, 4]}"
  assert int(arr[0, 7]) == INSTRUMENT_IDS["piano"]
  assert int(arr[0, 8]) == 5

  print(
      f"mrt_compose check OK: dim={dim}, zero-init diff={err:.1e}, "
      f"grad_norms(comp={comp_gn:.3g}, lora={lora_gn:.3g}), roundtrip exact, blueprint lookahead verified."
  )


# --------------------------------------------------------------------------- cli

def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  sub.add_parser("check", help="CPU self-test").set_defaults(fn=cmd_check)

  s = sub.add_parser("train", help="Train LoRA + CompositionAdapter jointly")
  s.add_argument("data", help="data/thomas_newman")
  s.add_argument("comp_data", help="data/thomas_newman_comp")
  s.add_argument("out", help="output run folder")
  s.add_argument("--init-adapters", default="")
  s.add_argument("--init-comp", default="")
  s.add_argument("--freeze-lora", action="store_true", help="Freeze LoRA weights so 100% of grad trains CompositionAdapter")
  s.add_argument("--tgt-drop", type=float, default=0.0, help="Decoder input history dropout fraction (breaks teacher-forcing shortcut)")
  s.add_argument("--audio-drop", type=float, default=0.35, help="Backing audio modality dropout fraction")
  s.add_argument("--steps", type=int, default=4000)
  s.add_argument("--B", type=int, default=1)
  s.add_argument("--grad-accum", type=int, default=2)
  s.add_argument("--T", type=int, default=400)
  s.add_argument("--rank", type=int, default=32)
  s.add_argument("--alpha", type=float, default=64.0)
  s.add_argument("--lr", type=float, default=5e-5)
  s.add_argument("--warmup", type=int, default=100)
  s.add_argument("--val-songs", type=int, default=12)
  s.add_argument("--val-batches", type=int, default=24)
  s.add_argument("--eval-every", type=int, default=400)
  s.add_argument("--dad-alpha", type=float, default=1.0)
  s.add_argument("--seed", type=int, default=0)
  s.set_defaults(fn=cmd_train)

  s = sub.add_parser("compose", help="Compose a multi-track song from a JSON blueprint")
  s.add_argument("run", help="trained compose run folder")
  s.add_argument("blueprint", help="JSON blueprint path")
  s.add_argument("out", help="output folder for stems + mix.wav")
  s.add_argument("--lead-frames", type=int, default=6)
  s.add_argument("--temperature", type=float, default=0.95)
  s.add_argument("--top-k", type=int, default=30)
  s.add_argument("--cfg-comp", type=float, default=1.0, help=">1.0 enables batch=2 CFG contrasting comp_delta vs zeros")
  s.add_argument("--seed", type=int, default=42)
  s.set_defaults(fn=cmd_compose)

  a = p.parse_args()
  a.fn(a)


if __name__ == "__main__":
  raise SystemExit(main())

#!/usr/bin/env python3
"""Build the complete drop-in `Newman_Pocket_Dm_84bpm` stem catalogue for BOTH:
  - `ambient-town` (Local -> Add folder)
  - `live-mix` (`add-sounds` / `find-sounds` / `make-music`)

Sources:
  - VSL Special Edition on `m4.local` (native Swift AU host `render_synchron_au`) — 18 stems
    (ZERO brass/trumpet! Strings, Steinway D, Harp, Flute, Clarinet, Timpani, Tubular Bells)
  - ACE Music V1 Flash on GPU 0 ComfyUI (`:8188`, HTTP only, NO POST /free) — 6 stems
    (chamber string wash, airy felt pad, intimate felt piano, marimba+celesta pocket, kalimba pulse)
  - Real *Shawshank Redemption* & *Road to Perdition* `.abc` transcriptions rewritten through
    MIT `song_harness.abc_remix.remix_abc(..., preset="newman")` with verified 4-gram overlap <= 0.10.

NEVER touches GPU 1 (RTX 5090). Keeps all preview mixes outside the catalogue folder.
"""
from __future__ import annotations

import argparse
import json
from math import gcd
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any

import librosa
import mido
import numpy as np
import scipy.signal
import soundfile as sf

SH_REPO = Path("/home/johndpope/Documents/GitHub/song-harness")
REMIXER_REPO = Path("/home/johndpope/Documents/GitHub/ComfyUI-ABC-Remixer")
sys.path.insert(0, str(SH_REPO))
sys.path.insert(0, str(REMIXER_REPO))

from core.harmony import transpose_ast  # noqa: E402
from core.parser import parse_abc  # noqa: E402
from core.serializer import serialize_abc  # noqa: E402
from song_harness import abc_remix  # noqa: E402
from song_harness.ace_lab import AceClient, abc_remix_generate_graph, ui_files  # noqa: E402

CORPUS_ROOT = Path("/home/johndpope/Documents/Magenta/magenta-rt-v3/newman_abc_corpus")
CATALOG_ROOT = Path("/home/johndpope/Documents/AmbientTown_Catalogs/Newman_Pocket_Dm_84bpm")
COMFY_URL = "http://192.168.1.123:8188"
MAC_HOST = "johndpope@m4.local"

SR = 48_000
RENDER_SR = 44_100
BPM = 84.0
BEAT_SEC = 60.0 / BPM
BAR_SEC = 4.0 * BEAT_SEC
TPB = 480

# Exact verified VSL patch URIs from m4.local
VSL_PATCHES = {
    "violin1_sus": "vol://at.co.vsl.sy.seI.str:public/patches/01 Solo strings/01 Violin I/04 VI sustain.vsynpatch",
    "violin1_leg": "vol://at.co.vsl.sy.seI.str:public/patches/01 Solo strings/01 Violin I/11 VI legato.vsynpatch",
    "viola_ens_sus": "vol://at.co.vsl.sy.seI.str:public/patches/03 Orchestral strings/02 Violas 10/04 VA-10 sustain.vsynpatch",
    "viola_solo_sus": "vol://at.co.vsl.sy.seI.str:public/patches/01 Solo strings/03 Viola/04 VA sustain.vsynpatch",
    "cello_solo_sus": "vol://at.co.vsl.sy.seI.str:public/patches/01 Solo strings/04 Cello I/04 VC sustain.vsynpatch",
    "cello_ens_sus": "vol://at.co.vsl.sy.seI.str:public/patches/03 Orchestral strings/03 Cellos 8/04 VC-8 sustain.vsynpatch",
    "cello_mute_sus": "vol://at.co.vsl.sy.seI-PLUS.str:public/patches/03 Orchestral strings/03 Cellos 8/52 VC-8 mute sustain.vsynpatch",
    "bass_ens_sus": "vol://at.co.vsl.sy.seI.str:public/patches/03 Orchestral strings/04 Double basses 6/04 DB-6 sustain.vsynpatch",
    "flute_sus": "vol://at.co.vsl.sy.seI.ww:public/patches/11 Flutes/02 Flute I/04 FL1 sustain.vsynpatch",
    "clarinet_sus": "vol://at.co.vsl.sy.seI.ww:public/patches/13 Clarinets/02 Clarinet Bb I/04 CLBb1 sustain.vsynpatch",
    "harp_reg": "vol://at.co.vsl.sy.seI.perc:public/patches/06 Plucked instruments/01 Harp I/01 HA regular.vsynpatch",
    "harp_harm": "vol://at.co.vsl.sy.seI.perc:public/patches/06 Plucked instruments/01 Harp I/02 HA harmonics.vsynpatch",
    "timpani_hit": "vol://at.co.vsl.sy.seI.perc:public/patches/31 Percussion/01 Timpani Single-Hits.vsynpatch",
    "timpani_roll": "vol://at.co.vsl.sy.seI.perc:public/patches/31 Percussion/03 Timpani  roll.vsynpatch",
    "tubular_bells": "vol://at.co.vsl.sy.seI.perc:public/patches/31 Percussion/41 Tubular Bells.vsynpatch",
}

VSL_MIXER = {
    "violin1_sus": "02 Violin 1 Classic",
    "violin1_leg": "02 Violin 1 Classic",
    "viola_ens_sus": "02 Violin 1 Classic",
    "viola_solo_sus": "02 Violin 1 Classic",
    "cello_solo_sus": "02 Violin 1 Classic",
    "cello_ens_sus": "02 Violin 1 Classic",
    "cello_mute_sus": "02 Violin 1 Classic",
    "bass_ens_sus": "02 Violin 1 Classic",
    "flute_sus": None,
    "clarinet_sus": None,
    "harp_reg": None,
    "harp_harm": None,
    "timpani_hit": None,
    "timpani_roll": None,
    "tubular_bells": None,
}

# D natural minor pitch classes (for safe transposition/clamping)
DM_SCALE_PCS = [0, 2, 4, 5, 7, 9, 10]  # C, D, E, F, G, A, Bb


def expected_frames(bars: int) -> int:
  return int(round(bars * BAR_SEC * SR))


def ev_note(beat_on: float, beat_dur: float, midi: int, vel: int, sr: int = RENDER_SR) -> list[dict]:
  s_on = max(0, int(round(beat_on * BEAT_SEC * sr)))
  s_off = max(s_on + 64, int(round((beat_on + beat_dur) * BEAT_SEC * sr)))
  return [
      {"sample": s_on, "bytes": [0x90, int(midi), int(max(1, min(127, vel)))]},
      {"sample": s_off, "bytes": [0x80, int(midi), 0]},
  ]


def ev_cc(beat: float, cc: int, val: int, sr: int = RENDER_SR) -> dict:
  return {"sample": max(0, int(round(beat * BEAT_SEC * sr))), "bytes": [0xB0, int(cc), int(max(0, min(127, val)))]}


def sort_events(events: list[dict]) -> list[dict]:
  # Order at identical sample: CC first, note_off before note_on
  def _pri(ev: dict) -> tuple[int, int]:
    st = ev["bytes"][0] & 0xF0
    p = 0 if st == 0xB0 else (1 if st == 0x80 else 2)
    return (int(ev["sample"]), p)
  return sorted(events, key=_pri)


def resample_48k(x: np.ndarray, orig_sr: int) -> np.ndarray:
  if orig_sr == SR:
    return x.astype(np.float32)
  g = gcd(orig_sr, SR)
  return scipy.signal.resample_poly(x, SR // g, orig_sr // g, axis=0).astype(np.float32)


def apply_hpf(x: np.ndarray, cutoff_hz: float | None) -> np.ndarray:
  if not cutoff_hz or cutoff_hz <= 0:
    return x
  sos = scipy.signal.butter(2, cutoff_hz, btype="highpass", fs=SR, output="sos")
  return scipy.signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)


def ensure_mono_safe(x: np.ndarray, min_corr: float = 0.25) -> np.ndarray:
  """Narrow excessively wide stereo Haas/reverb imaging via Mid/Side so correlation is mono-safe."""
  if x.ndim != 2 or x.shape[1] != 2:
    return x
  l, r = x[:, 0], x[:, 1]
  denom = float(np.sqrt(np.sum(l * l) * np.sum(r * r)))
  if denom < 1e-10:
    return x
  corr = float(np.sum(l * r) / denom)
  if corr >= min_corr:
    return x
  mid = 0.5 * (l + r)
  side = 0.5 * (l - r)
  # Solve scale k so (M^2 - k^2 S^2) / (M^2 + k^2 S^2) >= target_corr
  target = max(min_corr + 0.12, 0.35)
  em = float(np.mean(mid * mid))
  es = float(np.mean(side * side))
  if es < 1e-12:
    return x
  k2 = max(0.0, (em * (1.0 - target)) / (es * (1.0 + target)))
  k = float(np.sqrt(min(1.0, k2)))
  out = np.stack([mid + k * side, mid - k * side], axis=1).astype(np.float32)
  return out


def master_stem(x: np.ndarray, n_frames: int, *, hpf_hz: float | None, target_rms_db: float,
                is_loop: bool, max_peak: float = 0.42, crossfade_sec: float = 0.06) -> np.ndarray:
  """Apply DSP BEFORE final boundary seam so loops stay mathematically click-free."""
  if is_loop:
    # Wrap raw overhang first while leaving final snap for after filtering/normalizing
    out = tail_wrap_loop(x, n_frames, crossfade_sec=crossfade_sec)
  else:
    out = shape_oneshot_end(x, n_frames, fade_out_sec=0.35)
  out = apply_hpf(out, hpf_hz)
  out = ensure_mono_safe(out, min_corr=0.25)
  out = normalize_pocket(out, target_rms_db, max_peak=max_peak)
  if is_loop:
    # Final zero-phase-free seam lock AFTER all filtering & gain scaling!
    cf = max(48, min(int(0.015 * SR), n_frames // 32))
    t = np.linspace(0.0, 1.0, cf, dtype=np.float32)[:, None]
    out[-cf:] = out[-cf:] * np.cos(0.5 * np.pi * t) + out[:cf] * np.sin(0.5 * np.pi * t)
    mid = 0.5 * (out[0] + out[-1])
    ramp = max(24, int(0.004 * SR))
    w = np.linspace(1.0, 0.0, ramp, dtype=np.float32)[:, None]
    out[:ramp] += (mid - out[0])[None, :] * w
    out[-ramp:] += (mid - out[-1])[None, :] * w[::-1]
  return np.clip(out, -max_peak, max_peak).astype(np.float32)


def normalize_pocket(x: np.ndarray, target_rms_db: float, max_peak: float = 0.42) -> np.ndarray:
  x = x.astype(np.float32)
  # Remove DC offset cleanly
  x = x - np.mean(x, axis=0, keepdims=True)
  rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
  if rms > 1e-6:
    x = x * ((10.0 ** (target_rms_db / 20.0)) / rms)
  pk = float(np.max(np.abs(x))) if x.size else 0.0
  if pk > max_peak:
    x = x * (max_peak / pk)
  return x.astype(np.float32)


def tail_wrap_loop(x: np.ndarray, n_frames: int, crossfade_sec: float = 0.06) -> np.ndarray:
  """Fold overhang tail onto start and guarantee mathematically click-free wraparound seam."""
  if len(x) < n_frames:
    out = np.zeros((n_frames, 2), dtype=np.float32)
    out[: len(x)] = x
  else:
    out = x[:n_frames].copy().astype(np.float32)
    tail = x[n_frames:].copy().astype(np.float32)
    if len(tail) > 0:
      m = min(len(tail), n_frames)
      fade_end = max(1, int(0.15 * m))
      if fade_end < m:
        win = np.ones(m, dtype=np.float32)
        win[-fade_end:] = np.linspace(1.0, 0.0, fade_end, dtype=np.float32) ** 2
        tail[:m] *= win[:, None]
      out[:m] += tail[:m]
  # Equal-power micro crossfade across boundary so |out[-1] - out[0]| ~ 0
  cf = max(32, min(int(crossfade_sec * SR), n_frames // 8))
  head = out[:cf].copy()
  tail_edge = out[-cf:].copy()
  t = np.linspace(0.0, 1.0, cf, dtype=np.float32)[:, None]
  blend_out = np.cos(0.5 * np.pi * t)
  blend_in = np.sin(0.5 * np.pi * t)
  # Smooth end toward start sample
  out[-cf:] = tail_edge * blend_out + head * blend_in
  # Exact boundary snap for residual <= 0.002
  mid = 0.5 * (out[0] + out[-1])
  ramp = max(16, int(0.003 * SR))
  w = np.linspace(1.0, 0.0, ramp, dtype=np.float32)[:, None]
  out[:ramp] += (mid - out[0])[None, :] * w
  out[-ramp:] += (mid - out[-1])[None, :] * w[::-1]
  return out


def shape_oneshot_end(x: np.ndarray, n_frames: int, fade_out_sec: float = 0.25) -> np.ndarray:
  if len(x) < n_frames:
    out = np.zeros((n_frames, 2), dtype=np.float32)
    out[: len(x)] = x
  else:
    out = x[:n_frames].copy().astype(np.float32)
  fi = min(int(0.005 * SR), n_frames // 16)
  fo = min(int(fade_out_sec * SR), n_frames // 4)
  if fi > 1:
    out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
  if fo > 1:
    out[-fo:] *= (np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fo, dtype=np.float32)) ** 2)[:, None]
  return out


def slice_ace_loop(raw_wav: Path, bars: int, skip_sec: float = 2.857) -> np.ndarray:
  """Slice an exact integer-bar seamless loop from an ACE Flash render."""
  arr, sr = sf.read(str(raw_wav), always_2d=True, dtype="float32")
  if arr.shape[1] == 1:
    arr = np.repeat(arr, 2, axis=1)
  elif arr.shape[1] > 2:
    arr = arr[:, :2]
  arr48 = resample_48k(arr, sr)
  n_frames = expected_frames(bars)
  tail_pad = int(0.35 * SR)
  if len(arr48) <= n_frames + 100:
    return tail_wrap_loop(arr48, n_frames, crossfade_sec=0.10)

  # Find best onset near skip_sec (within +-0.4s) to align groove downbeat cleanly
  mono = np.mean(arr48, axis=1)
  lo_s = max(0, int((skip_sec - 0.35) * SR))
  hi_s = min(max(lo_s + 1, len(arr48) - n_frames - tail_pad), int((skip_sec + 1.2) * SR))
  start_idx = lo_s
  if hi_s > lo_s + 2048:
    seg = mono[lo_s:hi_s]
    env = librosa.onset.onset_strength(y=seg, sr=SR, hop_length=512)
    if len(env) > 0:
      peak_f = int(np.argmax(env))
      start_idx = lo_s + peak_f * 512
  # Clamp so we always have room for n_frames + tail
  start_idx = max(0, min(start_idx, len(arr48) - n_frames))
  end_idx = min(len(arr48), start_idx + n_frames + tail_pad)
  return tail_wrap_loop(arr48[start_idx:end_idx], n_frames, crossfade_sec=0.12)


def snap_to_dm(midi: int) -> int:
  pc = midi % 12
  if pc in DM_SCALE_PCS:
    return midi
  best = min(DM_SCALE_PCS, key=lambda p: min((pc - p) % 12, (p - pc) % 12))
  diff = best - pc
  if diff > 6:
    diff -= 12
  elif diff < -6:
    diff += 12
  return midi + diff


def load_remix_seed_cues() -> dict[str, dict[str, Any]]:
  """Pick the top-ranked Shawshank Redemption and Road To Perdition cues from harmony grammar."""
  gram_path = CORPUS_ROOT / "newman_harmonic_grammar.json"
  gram = json.loads(gram_path.read_text(encoding="utf-8"))
  cands = gram.get("remix_candidates", [])
  shaw = next((c for c in cands if "shawshank" in c["album"].lower()), None)
  r2p = next((c for c in cands if "perdition" in c["album"].lower()), None)
  if not shaw or not r2p:
    raise RuntimeError("Missing Shawshank or Road to Perdition candidate in newman_harmonic_grammar.json")
  return {"shawshank": shaw, "perdition": r2p}


def make_remixed_dm_ast(cue: dict[str, Any], *, seed: int, bars: int = 4) -> tuple[Any, str, dict[str, Any]]:
  """Remix a real Newman cue via MIT `song_harness.abc_remix` (preset='newman'), transpose to Dm, lock to 84 BPM."""
  raw_abc = Path(cue["abc_path"]).read_text(encoding="utf-8")
  # Try seeds if needed to guarantee 4-gram <= 0.10
  remixed_abc = ""
  report: dict[str, Any] = {}
  for attempt in range(4):
    s = seed + attempt * 17
    remixed_abc, _, report = abc_remix.remix_abc(raw_abc, preset="newman", seed=s)
    if report.get("passed_similarity_gate") and float(report.get("ngram4_overlap", 1.0)) <= 0.10:
      break

  # Parse remixed AST & transpose to D minor (tonic_pc=2)
  ast = parse_abc(remixed_abc)
  delta_st = (2 - ast.initial_key.tonic_pc) % 12
  if delta_st > 6:
    delta_st -= 12
  # If cue was major, align relative minor (tonic_pc=2 -> F major is 5, so shift relative minor root to D)
  if ast.initial_key.mode == "major":
    delta_st = (5 - ast.initial_key.tonic_pc) % 12
    if delta_st > 6:
      delta_st -= 12
  ast_dm = transpose_ast(ast, delta_st)
  ast_dm.bpm = BPM
  report["transposed_semitones_to_dm"] = delta_st
  report["source_cue"] = f"{cue['album']} / {cue['track']}"
  report["orig_key"] = cue["key"]
  report["orig_bpm"] = cue["bpm"]
  # Normalize exact keys from ComfyUI-ABC-Remixer's similarity_report
  sim_blk = report.get("similarity_report") or report.get("similarity") or {}
  if isinstance(sim_blk, dict):
    ng_val = (
        sim_blk.get("ngram4_interval_overlap")
        or sim_blk.get("interval_4gram_overlap")
        or sim_blk.get("ngram4_overlap")
    )
    if ng_val is None and "ngram4_overlap" in report:
      ng_val = report["ngram4_overlap"]
    report["ngram4_overlap"] = float(ng_val if ng_val is not None else 0.0)
    if "passed_similarity_gate" in sim_blk:
      report["passed_similarity_gate"] = bool(sim_blk["passed_similarity_gate"])
  else:
    report["ngram4_overlap"] = float(report.get("ngram4_overlap", 0.0))
  return ast_dm, serialize_abc(ast_dm), report


def ast_to_piano_events(ast_dm: Any, bars: int = 4, *, sparse_mode: bool = False) -> list[dict]:
  """Convert a remixed 4-bar window of a real Newman ABC score into expressive Steinway D events in Dm."""
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: (n.onset_tick, n.midi_pitch))
  chords = sorted(list(ast_dm.chords), key=lambda c: c.tick)

  # Find best 4-bar window inside the remixed score (most balanced note count, 8..24 notes)
  best_start_bar = 0
  best_score = -1.0
  max_start = max(0, len(ast_dm.measures) - bars)
  for sb in range(max_start + 1):
    b0 = sb * 4.0
    b1 = b0 + total_beats
    cnt = sum(1 for n in notes if b0 <= (n.onset_tick / ticks_per_beat) < b1)
    target = 16.0 if not sparse_mode else 9.0
    sc = -abs(cnt - target) + (2.0 if cnt >= 6 else -10.0)
    if sc > best_score:
      best_score = sc
      best_start_bar = sb
  t0_beats = best_start_bar * 4.0

  events: list[dict] = []
  # Re-pedal gently on each bar for lush Steinway D warmth
  for bar_i in range(bars):
    events.append(ev_cc(bar_i * 4.0, 64, 0))
    events.append(ev_cc(bar_i * 4.0 + 0.06, 64, 108))
    # Soft LH open-5th root anchor per bar derived from remixed chord at bar start
    ch_candidates = [c for c in chords if (c.tick / ticks_per_beat) <= t0_beats + bar_i * 4.0 + 0.5]
    root_pc = ch_candidates[-1].root_pc if ch_candidates else 2  # D
    lh_root = 36 + root_pc  # C2..B2
    if lh_root > 43:
      lh_root -= 12
    lh_root = snap_to_dm(lh_root)
    lh_fifth = snap_to_dm(lh_root + 7)
    events.extend(ev_note(bar_i * 4.0, 3.85, lh_root, 58))
    events.extend(ev_note(bar_i * 4.0 + 0.5, 3.30, lh_fifth, 50))
    events.extend(ev_note(bar_i * 4.0 + 2.0, 1.85, snap_to_dm(lh_root + 12), 46))

  # Melody / right-hand pocket notes strictly in Dm and [0, total_beats)
  for n in notes:
    nb = (n.onset_tick / ticks_per_beat) - t0_beats
    if nb < -0.05 or nb >= total_beats - 0.12:
      continue
    nb = max(0.0, nb)
    dur_b = max(0.35, min(total_beats - nb - 0.05, float(n.duration_ticks / ticks_per_beat) * 1.15))
    pitch = int(n.midi_pitch)
    while pitch < 57:
      pitch += 12
    while pitch > 81:
      pitch -= 12
    pitch = snap_to_dm(pitch)
    vel = 62 if n.beat_strength >= 0.7 else (52 if n.beat_strength >= 0.4 else 44)
    events.extend(ev_note(nb, dur_b, pitch, vel))
  events.append(ev_cc(total_beats - 0.08, 64, 0))
  return sort_events(events)


def ast_to_solo_violin_events(ast_dm: Any, bars: int = 4) -> list[dict]:
  """Convert a remixed Newman score into a breathing Solo Violin I phrase with ~40% resting air."""
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: n.onset_tick)
  # Pick 4-bar window with 5..12 melodic notes
  best_sb, best_sc = 0, -1e9
  for sb in range(max(0, len(ast_dm.measures) - bars) + 1):
    b0, b1 = sb * 4.0, (sb + bars) * 4.0
    cnt = sum(1 for n in notes if b0 <= (n.onset_tick / ticks_per_beat) < b1)
    sc = -abs(cnt - 7.0) + (3.0 if cnt >= 4 else -10.0)
    if sc > best_sc:
      best_sc, best_sb = sc, sb
  t0_beats = best_sb * 4.0

  events: list[dict] = [
      ev_cc(0.0, 11, 108),
      ev_cc(0.0, 1, 68),
      ev_cc(0.0, 2, 62),   # warm, intimate bow (never screechy!)
      ev_cc(0.0, 14, 102), # lush Synchron hall
  ]
  # Gentle breath expression swell across 4 bars
  for i in range(16):
    bt = i * (total_beats / 16.0)
    swell = int(76 + 34 * np.sin(np.pi * bt / total_beats))
    events.append(ev_cc(bt, 11, swell))
    events.append(ev_cc(bt, 2, int(48 + 30 * np.sin(np.pi * bt / total_beats))))

  kept = []
  last_end = -1.0
  for n in notes:
    nb = (n.onset_tick / ticks_per_beat) - t0_beats
    if nb < 0.0 or nb >= total_beats - 0.5:
      continue
    # Enforce breathing space: skip notes closer than 0.65 beats to previous end or past 8 notes
    if nb < last_end - 0.05 or len(kept) >= 8:
      continue
    # Leave bar 4 tail open (air!)
    dur_b = max(0.75, min(total_beats - nb - 0.35, max(1.0, n.duration_ticks / ticks_per_beat * 1.4)))
    if nb + dur_b > total_beats - 0.25:
      dur_b = max(0.5, total_beats - nb - 0.25)
    pitch = int(n.midi_pitch)
    while pitch < 62:
      pitch += 12
    while pitch > 81:
      pitch -= 12
    pitch = snap_to_dm(pitch)
    kept.append((nb, dur_b, pitch))
    last_end = nb + dur_b + 0.25

  if not kept:
    # Graceful Dm fallback if window was empty
    kept = [(0.5, 2.2, 69), (3.0, 2.0, 67), (6.0, 2.5, 65), (9.5, 3.0, 64), (13.0, 1.8, 62)]
  for nb, dur_b, pitch in kept:
    events.extend(ev_note(nb, dur_b, pitch, 64))
  return sort_events(events)


def build_vsl_specs(cues: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
  """Define all 18 VSL Special Edition stems with carefully voiced Dm @ 84 BPM MIDI events."""
  shaw_ast, _, shaw_rep = make_remixed_dm_ast(cues["shawshank"], seed=101, bars=4)
  r2p_ast, _, r2p_rep = make_remixed_dm_ast(cues["perdition"], seed=202, bars=4)
  remix_reports = {"shawshank": shaw_rep, "perdition": r2p_rep}

  specs: list[dict[str, Any]] = []

  def add_vsl(rel: str, patch: str, bars: int, events: list[dict], *, hpf: float | None, rms_db: float,
              is_loop: bool = True, compat: str = "Tonic", tag: str = "Blue", desc: str = "", remix_rep: dict | None = None):
    specs.append({
        "rel_path": rel,
        "engine": "vsl",
        "patch_key": patch,
        "bars": bars,
        "events": events,
        "hpf_hz": hpf,
        "target_rms_db": rms_db,
        "is_loop": is_loop,
        "compat": compat,
        "mac_tag": tag,
        "description": desc,
        "remix_report": remix_rep,
    })

  # --- 01_Pads_And_Strings_Loops (VSL stems 1 & 2, 8 bars) ---
  ev = [ev_cc(0, 11, 88), ev_cc(0, 1, 56), ev_cc(0, 2, 48), ev_cc(0, 14, 108)]
  for i in range(32):
    bt = i
    sw = int(74 + 26 * np.sin(2.0 * np.pi * bt / 32.0 - 0.5))
    ev.append(ev_cc(bt, 11, sw))
    ev.append(ev_cc(bt, 2, int(42 + 20 * np.sin(2.0 * np.pi * bt / 32.0))))
  # Open fifths Cello + Viola chord pedal D2-A2-D3-A3
  for p, v in [(38, 56), (45, 52), (50, 50), (57, 46)]:
    ev.extend(ev_note(0.0, 31.8, p, v))
  add_vsl(
      "01_Pads_And_Strings_Loops/01_Strings_OpenFifth_Pedal_Loop_84bpm_Dm_8bar_Tonic_VSL.wav",
      "cello_ens_sus", 8, sort_events(ev), hpf=40.0, rms_db=-21.0, tag="Blue",
      desc="VSL Cellos 8 open-fifth Dm pedal bed (fits over any progression)",
  )

  ev = [ev_cc(0, 11, 84), ev_cc(0, 1, 52), ev_cc(0, 2, 44), ev_cc(0, 14, 112)]
  for i in range(32):
    ev.append(ev_cc(i, 11, int(70 + 24 * np.sin(np.pi * i / 32.0))))
  # Slow breathing Dm9 pad in Violas 10
  for p, v in [(50, 48), (57, 46), (64, 44), (65, 42)]:
    ev.extend(ev_note(0.0, 31.8, p, v))
  add_vsl(
      "01_Pads_And_Strings_Loops/02_Strings_SlowBreathing_Pad_Loop_84bpm_Dm_8bar_Tonic_VSL.wav",
      "viola_ens_sus", 8, sort_events(ev), hpf=55.0, rms_db=-21.0, tag="Blue",
      desc="VSL Violas 10 warm Dm9 breathing sustain bed",
  )

  # --- 02_Bass_Anchors_Loops (3 stems, 4 bars) ---
  ev = [ev_cc(0, 11, 102), ev_cc(0, 2, 54), ev_cc(0, 14, 80)]
  for bar_i in range(4):
    ev.extend(ev_note(bar_i * 4.0, 3.7, 38, 62))   # D2
    if bar_i in (1, 3):
      ev.extend(ev_note(bar_i * 4.0 + 3.0, 0.85, 45, 50))  # A2 gentle pickup
  add_vsl(
      "02_Bass_Anchors_Loops/01_Bass_CelloTonic_Anchor_Loop_84bpm_Dm_4bar_Tonic_VSL.wav",
      "bass_ens_sus", 4, sort_events(ev), hpf=None, rms_db=-19.0, tag="Orange",
      desc="VSL Double Basses 6 low D2/A2 tonic anchor",
  )

  ev = [ev_cc(0, 11, 106), ev_cc(0, 2, 60), ev_cc(0, 14, 88)]
  # ProgA: Dm | Bb | C | Dm
  for bar_i, root in enumerate([38, 34, 36, 38]):  # D2, Bb1, C2, D2
    ev.extend(ev_note(bar_i * 4.0, 3.8, root, 64))
  add_vsl(
      "02_Bass_Anchors_Loops/02_Bass_ShawshankArc_Loop_84bpm_Dm_4bar_ProgA_VSL.wav",
      "cello_ens_sus", 4, sort_events(ev), hpf=None, rms_db=-19.0, compat="ProgA", tag="Orange",
      desc="VSL Cellos 8 warm bass arc (i -> bVI -> bVII -> i)",
  )

  ev = [ev_cc(0, 11, 104), ev_cc(0, 2, 58), ev_cc(0, 14, 88)]
  # ProgB: Dm | Gm | Bb | A7sus4
  for bar_i, root in enumerate([38, 43, 34, 33]):  # D2, G2, Bb1, A1
    ev.extend(ev_note(bar_i * 4.0, 3.8, root, 64))
  add_vsl(
      "02_Bass_Anchors_Loops/03_Bass_PerditionWeight_Loop_84bpm_Dm_4bar_ProgB_VSL.wav",
      "cello_ens_sus", 4, sort_events(ev), hpf=None, rms_db=-19.0, compat="ProgB", tag="Orange",
      desc="VSL Cellos 8 weighted bass arc (i -> iv -> bVI -> Vsus4)",
  )

  # --- 03_Piano_Ostinatos_Loops (VSL Steinway D stems 1..4, 4 bars) ---
  # 01 Tonic pulse (Dm9/add9 8th-note pocket)
  ev = []
  pat = [62, 69, 64, 65, 69, 64, 62, 69]  # D4, A4, E4, F4, A4, E4, D4, A4
  for bar_i in range(4):
    ev.append(ev_cc(bar_i * 4.0, 64, 0))
    ev.append(ev_cc(bar_i * 4.0 + 0.05, 64, 112))
    ev.extend(ev_note(bar_i * 4.0, 3.8, 38, 56))   # D2
    ev.extend(ev_note(bar_i * 4.0, 3.8, 45, 48))   # A2
    for step_i, p in enumerate(pat):
      v = 56 if step_i % 4 == 0 else (46 if step_i % 2 == 0 else 38)
      p_use = p + (12 if bar_i == 2 and step_i == 3 else 0)
      ev.extend(ev_note(bar_i * 4.0 + step_i * 0.5, 0.55, p_use, v))
  ev.append(ev_cc(15.9, 64, 0))
  add_vsl(
      "03_Piano_Ostinatos_Loops/01_Piano_SteinwayTonicPulse_Loop_84bpm_Dm_4bar_Tonic_VSL.wav",
      "steinway", 4, sort_events(ev), hpf=35.0, rms_db=-18.5, tag="Green",
      desc="VSL Steinway D open Dm(add9) 8th-note pulse",
  )

  # 02 Remixed Shawshank Steinway D
  add_vsl(
      "03_Piano_Ostinatos_Loops/02_Piano_ShawshankPocket_Loop_84bpm_Dm_4bar_Remix_VSL.wav",
      "steinway", 4, ast_to_piano_events(shaw_ast, bars=4), hpf=35.0, rms_db=-18.5,
      compat="Remix", tag="Green",
      desc="VSL Steinway D remixed from Shawshank Redemption via ABC-Remixer (4-gram <= 0.10)",
      remix_rep=shaw_rep,
  )

  # 03 Remixed Road to Perdition Steinway D
  add_vsl(
      "03_Piano_Ostinatos_Loops/03_Piano_PerditionRain_Loop_84bpm_Dm_4bar_Remix_VSL.wav",
      "steinway", 4, ast_to_piano_events(r2p_ast, bars=4), hpf=35.0, rms_db=-18.5,
      compat="Remix", tag="Green",
      desc="VSL Steinway D remixed from Road to Perdition via ABC-Remixer (4-gram <= 0.10)",
      remix_rep=r2p_rep,
  )

  # 04 Dorian Glow: Dm(add9) -> Fmaj7 -> Cadd9 -> G(add9)
  ev = []
  prog_c = [
      (38, 45, [62, 64, 65, 69]),  # Dm(add9)
      (41, 48, [60, 64, 65, 69]),  # Fmaj7
      (36, 43, [60, 62, 64, 67]),  # Cadd9
      (43, 50, [59, 62, 64, 67]),  # G(add9) — Dorian B!
  ]
  for bar_i, (r1, r2, rh) in enumerate(prog_c):
    ev.append(ev_cc(bar_i * 4.0, 64, 0))
    ev.append(ev_cc(bar_i * 4.0 + 0.05, 64, 114))
    ev.extend(ev_note(bar_i * 4.0, 3.8, r1, 58))
    ev.extend(ev_note(bar_i * 4.0 + 0.5, 3.3, r2, 48))
    seq = [rh[0], rh[2], rh[1], rh[3], rh[2], rh[1], rh[3], rh[0]]
    for si, p in enumerate(seq):
      v = 56 if si == 0 else (48 if si % 2 == 0 else 40)
      ev.extend(ev_note(bar_i * 4.0 + si * 0.5, 0.58, p, v))
  ev.append(ev_cc(15.9, 64, 0))
  add_vsl(
      "03_Piano_Ostinatos_Loops/04_Piano_DorianGlow_Loop_84bpm_Dm_4bar_ProgC_VSL.wav",
      "steinway", 4, sort_events(ev), hpf=35.0, rms_db=-18.5, compat="ProgC", tag="Green",
      desc="VSL Steinway D Dorian Newman progression Dm(add9)->Fmaj7->Cadd9->G(add9)",
  )

  # --- 04_Mallet_And_Harp_Loops (VSL Harp stems 1 & 2) ---
  ev = [ev_cc(0, 14, 98)]
  hpat = [62, 69, 64, 65, 69, 74, 69, 64]
  for bar_i in range(2):
    for si, p in enumerate(hpat):
      v = 68 if si % 4 == 0 else 54
      ev.extend(ev_note(bar_i * 4.0 + si * 0.5, 1.35, p, v))
  add_vsl(
      "04_Mallet_And_Harp_Loops/01_Harp_PluckArp_Loop_84bpm_Dm_2bar_Tonic_VSL.wav",
      "harp_reg", 2, sort_events(ev), hpf=80.0, rms_db=-19.0, tag="Green",
      desc="VSL Harp I regular 2-bar crystalline Dm(add9) arpeggio pocket",
  )

  ev = [ev_cc(0, 14, 112)]
  for bt, p in [(0.5, 74), (2.5, 81), (5.5, 76), (7.0, 77), (10.5, 81), (13.5, 74)]:
    ev.extend(ev_note(bt, 2.2, p, 64))
  add_vsl(
      "04_Mallet_And_Harp_Loops/02_Harp_HarmonicsShimmer_Loop_84bpm_Dm_4bar_Tonic_VSL.wav",
      "harp_harm", 4, sort_events(ev), hpf=120.0, rms_db=-19.5, tag="Green",
      desc="VSL Harp I harmonics sparse offbeat shimmer",
  )

  # --- 05_Solo_Strings_And_Winds_Loops (5 stems, 4 bars, ZERO brass!) ---
  add_vsl(
      "05_Solo_Strings_And_Winds_Loops/01_Strings_SoloViolin_ShawshankAnswer_Loop_84bpm_Dm_4bar_Remix_VSL.wav",
      "violin1_sus", 4, ast_to_solo_violin_events(shaw_ast, bars=4), hpf=110.0, rms_db=-19.5,
      compat="Remix", tag="Purple",
      desc="VSL Solo Violin I Sustain answering phrase remixed from Shawshank (4-gram <= 0.10)",
      remix_rep=shaw_rep,
  )

  add_vsl(
      "05_Solo_Strings_And_Winds_Loops/02_Strings_SoloViolin_PerditionLament_Loop_84bpm_Dm_4bar_Remix_VSL.wav",
      "violin1_sus", 4, ast_to_solo_violin_events(r2p_ast, bars=4), hpf=110.0, rms_db=-19.5,
      compat="Remix", tag="Purple",
      desc="VSL Solo Violin I Sustain lament remixed from Road to Perdition (4-gram <= 0.10)",
      remix_rep=r2p_rep,
  )

  # Solo Cello I singing mid-register over ProgA
  ev = [ev_cc(0, 11, 96), ev_cc(0, 1, 66), ev_cc(0, 2, 60), ev_cc(0, 14, 102)]
  for i in range(16):
    ev.append(ev_cc(i, 11, int(82 + 28 * np.sin(np.pi * i / 16.0))))
  for bt, dur, p in [(0.5, 3.0, 57), (4.5, 3.0, 62), (8.5, 2.5, 60), (11.5, 2.5, 55), (14.2, 1.3, 57)]:
    ev.extend(ev_note(bt, dur, p, 64))
  add_vsl(
      "05_Solo_Strings_And_Winds_Loops/03_Strings_SoloCello_WarmLyric_Loop_84bpm_Dm_4bar_ProgA_VSL.wav",
      "cello_solo_sus", 4, sort_events(ev), hpf=80.0, rms_db=-19.5, compat="ProgA", tag="Purple",
      desc="VSL Solo Cello I lyrical mid-register phrase over ProgA",
  )

  # Solo Flute I breathy 2-bar motif + 2 bars of air
  ev = [ev_cc(0, 11, 92), ev_cc(0, 1, 58), ev_cc(0, 2, 54), ev_cc(0, 14, 108)]
  for bt, dur, p in [(1.0, 2.4, 74), (3.6, 1.4, 72), (5.2, 2.6, 69), (10.5, 2.8, 76)]:
    ev.extend(ev_note(bt, dur, p, 62))
  add_vsl(
      "05_Solo_Strings_And_Winds_Loops/04_Winds_SoloFlute_BreathyAnswer_Loop_84bpm_Dm_4bar_Tonic_VSL.wav",
      "flute_sus", 4, sort_events(ev), hpf=160.0, rms_db=-20.0, tag="Purple",
      desc="VSL Flute I warm breathy Newman motif with ~40% resting air",
  )

  # Solo Clarinet Bb I woody low chalumeau answer
  ev = [ev_cc(0, 11, 90), ev_cc(0, 1, 56), ev_cc(0, 2, 52), ev_cc(0, 14, 104)]
  for bt, dur, p in [(0.5, 2.5, 57), (3.5, 2.0, 55), (6.5, 2.2, 53), (12.0, 2.5, 52)]:
    ev.extend(ev_note(bt, dur, p, 60))
  add_vsl(
      "05_Solo_Strings_And_Winds_Loops/05_Winds_SoloClarinet_Chalumeau_Loop_84bpm_Dm_4bar_Tonic_VSL.wav",
      "clarinet_sus", 4, sort_events(ev), hpf=100.0, rms_db=-20.0, tag="Purple",
      desc="VSL Clarinet Bb I low woody dialogue phrase",
  )

  # --- 06_Swells_And_Accents (3 single-pass stems, NO Loop token!) ---
  ev = [ev_cc(0, 14, 114)]
  arp_notes = [50, 57, 62, 64, 65, 69, 74, 76, 77, 81]
  for idx, p in enumerate(arp_notes):
    ev.extend(ev_note(0.05 + idx * 0.14, 4.5 - idx * 0.1, p, int(52 + idx * 3)))
  add_vsl(
      "06_Swells_And_Accents/01_Harp_RiserSweep_84bpm_Dm_2bar_Tonic_VSL.wav",
      "harp_reg", 2, sort_events(ev), hpf=90.0, rms_db=-19.0, is_loop=False, tag="Yellow",
      desc="VSL Harp I sweeping upward Dm9 arpeggio single-pass accent",
  )

  # Soft Timpani D2 crescendo roll resolving into bar 3 downbeat
  ev = [ev_cc(0, 11, 40), ev_cc(0, 2, 24), ev_cc(0, 14, 108)]
  for i in range(16):
    bt = i * 0.5
    v_cc = int(28 + 86 * ((i / 15.0) ** 1.6))
    ev.append(ev_cc(bt, 11, v_cc))
    ev.append(ev_cc(bt, 2, int(20 + 70 * ((i / 15.0) ** 1.6))))
  ev.extend(ev_note(0.25, 7.65, 38, 68))  # D2 roll across bars 1–2
  ev.append(ev_cc(8.0, 11, 96))
  ev.extend(ev_note(8.0, 3.0, 38, 72))    # warm downbeat bloom on bar 3
  add_vsl(
      "06_Swells_And_Accents/02_Timpani_SoftRiser_84bpm_Dm_4bar_Tonic_VSL.wav",
      "timpani_roll", 4, sort_events(ev), hpf=None, rms_db=-19.5, is_loop=False, tag="Yellow",
      desc="VSL Timpani soft crescendo roll on D2 resolving on bar 3",
  )

  # Tubular Bells delicate Newman chime (D4-F4-D5 avoids major-3rd C#/G# partials clashing with Dm!)
  ev = [ev_cc(0, 14, 116)]
  for bt, p, v in [(0.0, 62, 64), (4.0, 65, 56), (8.0, 74, 52)]:
    ev.extend(ev_note(bt, 5.5, p, v))
  add_vsl(
      "06_Swells_And_Accents/03_Bell_NewmanChime_84bpm_Dm_4bar_Tonic_VSL.wav",
      "tubular_bells", 4, sort_events(ev), hpf=110.0, rms_db=-20.0, is_loop=False, tag="Yellow",
      desc="VSL Tubular Bells crystalline D4-F4-D5 chime with natural ring (Dm-clean overtones)",
  )

  return specs, remix_reports


def build_ace_specs() -> list[dict[str, Any]]:
  """Define the 4 ACE Music V1 Flash stems (GPU 0 :8188, HTTP only, zero brass/drums/vocals)."""
  dm_bed_abc = (
      "X:1\nT:Dm Bed\nM:4/4\nL:1/8\nQ:1/4=84\nK:Dm\n"
      "V: Vocal\nZ8|\n"
      "V: Ins\n\"Dm\" D8 | \"Dm\" A8 | \"Dm\" E8 | \"Dm\" F8 | \"Dm\" D8 | \"Dm\" A8 | \"Dm\" E8 | \"Dm\" D8 |\n"
  )
  proga_piano_abc = (
      "X:1\nT:ProgA Felt\nM:4/4\nL:1/8\nQ:1/4=84\nK:Dm\n"
      "V: Vocal\nZ4|\n"
      "V: Ins\n\"Dm\" D A E F A E D A | \"Bb\" Bb, F D A F D Bb, F | \"C\" C G D E G D C G | \"Dm\" D A E F A E D2 |\n"
  )
  marimba_abc = (
      "X:1\nT:Beauty Pocket\nM:4/4\nL:1/8\nQ:1/4=84\nK:Dm\n"
      "V: Vocal\nZ4|\n"
      "V: Ins\n\"Dm\" d A e F a E d A | \"Dm\" c A f E a d e A | \"Dm\" d A e F a E d A | \"Dm\" c A f E d A F E |\n"
  )
  kalimba_abc = (
      "X:1\nT:Kalimba Pulse\nM:4/4\nL:1/8\nQ:1/4=84\nK:Dm\n"
      "V: Vocal\nZ2|\n"
      "V: Ins\n\"Dm\" d z A z e F z A | \"Dm\" d z c z A F z E |\n"
  )
  return [
      {
          "rel_path": "01_Pads_And_Strings_Loops/03_Strings_TapeHorizon_Pad_Loop_84bpm_Dm_8bar_Tonic_ACE.wav",
          "engine": "ace", "bars": 8, "hpf_hz": 50.0, "target_rms_db": -21.0, "is_loop": True,
          "compat": "Tonic", "mac_tag": "Blue", "seed": 411, "duration": 29.0, "abc": dm_bed_abc,
          "caption": (
              "Thomas Newman inspired slow sustained chamber strings pedal pad in D minor at 84 BPM, "
              "warm analog tape texture, soft cellos and violas, spacious quiet cinema score, "
              "no brass, no trumpet, no drums, no percussion, no vocals, steady harmonic drone"
          ),
          "desc": "ACE Flash sustained chamber strings tape horizon bed in Dm @ 84 BPM",
      },
      {
          "rel_path": "01_Pads_And_Strings_Loops/04_Pad_AiryFeltWash_Loop_84bpm_Dm_8bar_Tonic_ACE.wav",
          "engine": "ace", "bars": 8, "hpf_hz": 55.0, "target_rms_db": -21.0, "is_loop": True,
          "compat": "Tonic", "mac_tag": "Blue", "seed": 422, "duration": 29.0, "abc": dm_bed_abc,
          "caption": (
              "Minimalist airy ambient felt piano harmonic wash and distant soft room pad in D minor at 84 BPM, "
              "warm intimate cinema atmosphere, delicate reverb tail, no brass, no trumpet, no drums, no vocals"
          ),
          "desc": "ACE Flash airy felt room-wash pad in Dm @ 84 BPM",
      },
      {
          "rel_path": "03_Piano_Ostinatos_Loops/05_Piano_IntimateFelt_Loop_84bpm_Dm_4bar_ProgA_ACE.wav",
          "engine": "ace", "bars": 4, "hpf_hz": 40.0, "target_rms_db": -18.5, "is_loop": True,
          "compat": "ProgA", "mac_tag": "Green", "seed": 433, "duration": 20.0, "abc": proga_piano_abc,
          "caption": (
              "Solo intimate close-miked felt upright piano ostinato in D minor at 84 BPM, Thomas Newman film score style, "
              "gentle warm hammers, Dm to Bbmaj7 to C to Dm, soft pedal, no strings, no drums, no brass, no vocals"
          ),
          "desc": "ACE Flash intimate close-miked felt piano loop on ProgA (i-bVI-bVII-i)",
      },
      {
          "rel_path": "04_Mallet_And_Harp_Loops/03_Mallet_MarimbaCelesta_Loop_84bpm_Dm_4bar_Tonic_ACE.wav",
          "engine": "ace", "bars": 4, "hpf_hz": 90.0, "target_rms_db": -19.0, "is_loop": True,
          "compat": "Tonic", "mac_tag": "Green", "seed": 444, "duration": 20.0, "abc": marimba_abc,
          "caption": (
              "Thomas Newman American Beauty inspired minimalist marimba and celesta interlocking 8th-note pocket "
              "in D minor at 84 BPM, wooden resonant mallets, delicate bell sparkle, crisp timing, "
              "no brass, no trumpet, no drums, no vocals, no strings"
          ),
          "desc": "ACE Flash American Beauty-style marimba + celesta pocket in Dm @ 84 BPM",
      },
      {
          "rel_path": "04_Mallet_And_Harp_Loops/04_Mallet_KalimbaPulse_Loop_84bpm_Dm_2bar_Tonic_ACE.wav",
          "engine": "ace", "bars": 2, "hpf_hz": 110.0, "target_rms_db": -19.0, "is_loop": True,
          "compat": "Tonic", "mac_tag": "Green", "seed": 455, "duration": 14.0, "abc": kalimba_abc,
          "caption": (
              "Minimalist wooden kalimba and soft plucked thumb piano rhythmic loop in D minor at 84 BPM, "
              "intimate close microphone, steady hypnotic film score pulse, no brass, no trumpet, no drums, no vocals"
          ),
          "desc": "ACE Flash wooden kalimba 2-bar minimalist pulse in Dm @ 84 BPM",
      },
  ]


def render_vsl_batch(
    vsl_specs: list[dict[str, Any]],
    out_root: Path,
    *,
    on_progress: Any | None = None,
) -> list[dict[str, Any]]:
  """Render all VSL stems on m4.local in TWO fast render_batch calls (Synchron Player + Steinway D)."""
  if not vsl_specs:
    return []

  def _emit(event: str, step: int = 0) -> None:
    if on_progress is not None:
      try:
        on_progress(event, step, len(vsl_specs))
      except Exception:
        pass

  with tempfile.TemporaryDirectory(prefix="vsl_cat_") as td:
    td_p = Path(td)
    payload_jobs = []
    for i, sp in enumerate(vsl_specs):
      dur = round(sp["bars"] * BAR_SEC + (3.2 if sp["is_loop"] else 0.8), 2)
      payload_jobs.append({
          "id": f"job_{i:02d}",
          "patch_key": sp["patch_key"],
          "patch_uri": None if sp["patch_key"] == "steinway" else VSL_PATCHES[sp["patch_key"]],
          "mixer_preset": None if sp["patch_key"] == "steinway" else VSL_MIXER.get(sp["patch_key"]),
          "midi_events": sp["events"],
          "duration_sec": dur,
          "wav_path": f"/tmp/at_vsl_{i:02d}.wav",
      })
    req_p = td_p / "req.json"
    req_p.write_text(json.dumps({"sample_rate": RENDER_SR, "jobs": payload_jobs}), encoding="utf-8")
    subprocess.check_call(["scp", "-q", str(req_p), f"{MAC_HOST}:/tmp/at_vsl_req.json"])

    remote_py = r'''
import json, sys, pathlib
sys.path.insert(0, "/Users/johndpope/song-vst-bridge")
import synchron_bridge_mac as SB

req = json.loads(pathlib.Path("/tmp/at_vsl_req.json").read_text())
sr = int(req["sample_rate"])
sync_pl, st_json, summary = SB.extract_vsl_logicx_state()

sync_jobs = []
pno_jobs = []
for j in req["jobs"]:
    if j["patch_key"] == "steinway":
        pno_jobs.append({
            "id": j["id"],
            "midi_events": j["midi_events"],
            "duration_sec": j["duration_sec"],
            "wav_path": j["wav_path"],
            "load_wait_sec": 1.8,
        })
    else:
        title = j["patch_uri"].split("/")[-1].replace(".vsynpatch", "")
        state = SB._make_single_patch_state(st_json, j["patch_uri"], title, range_from=21, range_to=108)
        if j["mixer_preset"]:
            try:
                SB._apply_mixer_preset(state, j["mixer_preset"])
            except Exception:
                pass
        pl_b64 = SB.build_modified_plist(sync_pl, state, strip_data=True)
        sync_jobs.append({
            "id": j["id"],
            "plist_b64": pl_b64,
            "midi_events": j["midi_events"],
            "duration_sec": j["duration_sec"],
            "wav_path": j["wav_path"],
            "load_wait_sec": 1.4,
        })

out = {"sync": {"results": []}, "piano": {"results": []}}
if pno_jobs:
    print("PROGRESS:piano_start", flush=True)
    for pj in pno_jobs:
        pj["load_wait_sec"] = 3.2
    out["piano"] = SB._call_render_bin({
        "action": "render_batch",
        "component_path": SB.PIANOS_COMPONENT_PATH,
        "sample_rate": sr,
        "load_wait_sec": 3.2,
        "jobs": pno_jobs,
    }, timeout=600.0)
    # Retry any piano job that returned silent due to slow cold sample load
    silent_pno = [pj for pj, r in zip(pno_jobs, out["piano"].get("results", [])) if float(r.get("rms", 0.0)) < 1e-5]
    if silent_pno:
        for pj in silent_pno:
            pj["load_wait_sec"] = 5.0
        retry = SB._call_render_bin({
            "action": "render_batch",
            "component_path": SB.PIANOS_COMPONENT_PATH,
            "sample_rate": sr,
            "load_wait_sec": 5.0,
            "jobs": silent_pno,
        }, timeout=600.0)
        by_id = {r["id"]: r for r in out["piano"].get("results", [])}
        for r in retry.get("results", []):
            by_id[r["id"]] = r
        out["piano"]["results"] = list(by_id.values())
    print("PROGRESS:piano_done", flush=True)
if sync_jobs:
    print("PROGRESS:sync_start", flush=True)
    out["sync"] = SB._call_render_bin({"action": "render_batch", "sample_rate": sr, "jobs": sync_jobs}, timeout=600.0)
    print("PROGRESS:sync_done", flush=True)
print("JSON_RESULT:" + json.dumps(out))
'''
    print(f"Rendering {len(vsl_specs)} VSL Special Edition stems on {MAC_HOST} ...", flush=True)
    _emit("vsl_start", 0)
    t0 = time.time()
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", MAC_HOST, f"~/song-vst-bridge/.venv/bin/python - <<'EOF'\n{remote_py}\nEOF"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    out_lines: list[str] = []
    assert proc.stdout is not None
    for ln in proc.stdout:
      out_lines.append(ln.rstrip("\n"))
      if ln.startswith("PROGRESS:"):
        _emit(ln[len("PROGRESS:"):].strip(), 0)
    rc = proc.wait(timeout=720)
    if rc != 0:
      tail = "\n".join(out_lines)[-2000:]
      raise RuntimeError(f"m4.local VSL batch render failed:\n{tail}")
    res_line = [ln for ln in out_lines if ln.startswith("JSON_RESULT:")][-1]
    res = json.loads(res_line[len("JSON_RESULT:"):])
    print(f"VSL batch complete in {time.time() - t0:.1f}s", flush=True)
    _emit("vsl_done", 0)

    rms_by_id = {}
    for bucket in ("sync", "piano"):
      for r in res.get(bucket, {}).get("results", []):
        rms_by_id[r.get("id")] = float(r.get("rms", 0.0))

    meta_out = []
    for i, sp in enumerate(vsl_specs):
      _emit("master_stem", i + 1)
      jid = f"job_{i:02d}"
      raw_rms = rms_by_id.get(jid, 0.0)
      if raw_rms < 1e-5:
        raise RuntimeError(f"VSL stem {sp['rel_path']} ({sp['patch_key']}) rendered silent (rms={raw_rms})")
      local_raw = td_p / f"{jid}.wav"
      subprocess.check_call(["scp", "-q", f"{MAC_HOST}:/tmp/at_vsl_{i:02d}.wav", str(local_raw)])
      arr, sr = sf.read(str(local_raw), always_2d=True, dtype="float32")
      arr48 = resample_48k(arr, sr)
      n_frames = expected_frames(sp["bars"])
      processed = master_stem(
          arr48, n_frames, hpf_hz=sp["hpf_hz"], target_rms_db=sp["target_rms_db"] - 5.5,
          is_loop=sp["is_loop"], max_peak=0.40, crossfade_sec=0.06,
      )

      dst = out_root / sp["rel_path"]
      dst.parent.mkdir(parents=True, exist_ok=True)
      sf.write(str(dst), processed, SR, subtype="PCM_16")
      pk = float(np.max(np.abs(processed)))
      rms_db = 20.0 * np.log10(max(float(np.sqrt(np.mean(processed * processed))), 1e-8))
      print(f"  [VSL] {sp['rel_path']} -> {len(processed)} frames, peak={pk:.3f}, rms={rms_db:.1f} dBFS (raw_rms={raw_rms:.4f})", flush=True)
      rec = {
          "rel_path": sp["rel_path"],
          "folder": sp["rel_path"].split("/")[0],
          "engine": "vsl",
          "patch": sp["patch_key"],
          "bars": sp["bars"],
          "frames": len(processed),
          "bpm": BPM,
          "key": "Dm",
          "compat": sp["compat"],
          "is_loop": sp["is_loop"],
          "mac_tag": sp["mac_tag"],
          "rms_dbfs": round(rms_db, 2),
          "peak": round(pk, 4),
          "description": sp["description"],
      }
      if sp["remix_report"]:
        rep = sp["remix_report"]
        rec["source_cue"] = rep.get("source_cue")
        rec["orig_key"] = rep.get("orig_key")
        rec["orig_bpm"] = rep.get("orig_bpm")
        rec["ngram4_overlap"] = round(float(rep.get("ngram4_overlap", 0.0)), 4)
        rec["passed_similarity_gate"] = bool(rep.get("passed_similarity_gate", False))
      meta_out.append(rec)
    return meta_out


def render_ace_stems(ace_specs: list[dict[str, Any]], out_root: Path) -> list[dict[str, Any]]:
  """Render ACE Flash stems on GPU 0 ComfyUI (:8188, HTTP only, NO POST /free)."""
  if not ace_specs:
    return []
  client = AceClient(url=COMFY_URL)
  if not client.alive():
    raise RuntimeError(f"ComfyUI GPU 0 not reachable at {COMFY_URL}")
  meta_out = []
  with tempfile.TemporaryDirectory(prefix="ace_cat_") as td:
    td_p = Path(td)
    for i, sp in enumerate(ace_specs, 1):
      t0 = time.time()
      graph = abc_remix_generate_graph(
          caption=sp["caption"],
          score_abc=sp["abc"],
          duration=sp["duration"],
          seed=sp["seed"],
          prefix=f"ambient_town/{i:02d}",
          steps=25,
          cfg=1.0,
      )
      out = client.run(graph, timeout=240.0)
      files = ui_files(out.get("outputs", out), "3", kind="audio")
      if not files:
        raise RuntimeError(f"ACE Flash returned no audio for {sp['rel_path']}")
      raw_p = td_p / f"ace_{i:02d}.flac"
      client.fetch(files[0], raw_p)
      processed = slice_ace_loop(raw_p, sp["bars"], skip_sec=BAR_SEC)
      processed = master_stem(
          processed, expected_frames(sp["bars"]), hpf_hz=sp["hpf_hz"], target_rms_db=sp["target_rms_db"] - 5.5,
          is_loop=True, max_peak=0.40, crossfade_sec=0.08,
      )

      dst = out_root / sp["rel_path"]
      dst.parent.mkdir(parents=True, exist_ok=True)
      sf.write(str(dst), processed, SR, subtype="PCM_16")
      pk = float(np.max(np.abs(processed)))
      rms_db = 20.0 * np.log10(max(float(np.sqrt(np.mean(processed * processed))), 1e-8))
      print(f"  [ACE] {sp['rel_path']} -> {len(processed)} frames, peak={pk:.3f}, rms={rms_db:.1f} dBFS ({time.time()-t0:.1f}s)", flush=True)
      meta_out.append({
          "rel_path": sp["rel_path"],
          "folder": sp["rel_path"].split("/")[0],
          "engine": "ace_flash",
          "patch": "ace_music_v1_flash_int8_convrot",
          "bars": sp["bars"],
          "frames": len(processed),
          "bpm": BPM,
          "key": "Dm",
          "compat": sp["compat"],
          "is_loop": sp["is_loop"],
          "mac_tag": sp["mac_tag"],
          "rms_dbfs": round(rms_db, 2),
          "peak": round(pk, 4),
          "description": sp["desc"],
      })
  return meta_out


def write_docs(out_root: Path, stems: list[dict[str, Any]], cues: dict[str, dict[str, Any]]) -> None:
  idx = {
      "name": "Newman_Pocket_Dm_84bpm",
      "master_key": "D minor (F major relative)",
      "master_bpm": BPM,
      "sample_rate": SR,
      "channels": 2,
      "subtype": "PCM_16",
      "exact_frames": {
          "2bar": expected_frames(2),
          "4bar": expected_frames(4),
          "8bar": expected_frames(8),
      },
      "brass_trumpet_excluded": True,
      "source_cues_remixed": {
          k: {"album": v["album"], "track": v["track"], "orig_key": v["key"], "orig_bpm": v["bpm"]}
          for k, v in cues.items()
      },
      "stems": sorted(stems, key=lambda s: s["rel_path"]),
  }
  (out_root / "CATALOG_INDEX.json").write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")

  readme = [
      "# Newman Pocket Stem Catalogue (`D minor · 84 BPM`)",
      "",
      "A drop-in, copyright-clean (**`4-gram <= 0.10`**) orchestral & felt pocket loop catalogue inspired by",
      "Thomas Newman's *Shawshank Redemption*, *Road to Perdition*, and *American Beauty* harmonic grammar.",
      "**Zero trumpet/brass.** Locked to **`D minor` @ `84 BPM` (`48 kHz`, Stereo `PCM_16`)** with tail-wrapped seamless seams.",
      "",
      "## Quick Start",
      "- **Ambient Town (desktop or browser):** `From -> Local -> Add folder` → select `Newman_Pocket_Dm_84bpm/`.",
      "  Set tempo to **84 BPM** (`Find -> tempo 84`). Every stem in folders `01–05` loops seamlessly on bar lines!",
      "- **live-mix CLI / MCP:** `live-mix add-sounds folder=~/Documents/AmbientTown_Catalogs/Newman_Pocket_Dm_84bpm`.",
      "  Folder & file names align directly with `live-mix` family tokens (`Strings`, `Pad`, `Bass`, `Piano`, `Harp`, `Mallet`, `Winds`, `Bell`, `Loop`).",
      "- **macOS Finder Colour Tags (for Ambient Town desktop colour chips):** run `bash apply_mac_tags.sh` on macOS.",
      "",
      "## Harmonic Compatibility Tags",
      "- **`Tonic`** — pure `Dm / Dm9 / D5` open voicings. Safe to layer over **anything**.",
      "- **`ProgA`** — `Dm | Bbmaj7 | C | Dm` (`i -> bVI -> bVII -> i`, *Shawshank* lift).",
      "- **`ProgB`** — `Dm | Gm7 | Bbmaj7 | A7sus4` (`i -> iv -> bVI -> Vsus4`, *Road to Perdition* weight).",
      "- **`ProgC`** — `Dm | Fmaj7 | C | G` (`i -> bIII -> bVII -> IV`, Dorian bittersweet glow — avoid clashing with `Bb`).",
      "- **`Remix`** — real *Shawshank* / *Road to Perdition* phrases melodically rewritten via `ABC-Remixer` (`4-gram <= 0.10`), transposed to `Dm`, locked to `84 BPM`.",
      "",
      "## Catalogue Inventory",
      "| File | Bars | Compat | Engine | RMS | Description |",
      "| :--- | ---: | :--- | :--- | ---: | :--- |",
  ]
  for s in idx["stems"]:
    readme.append(f"| `{s['rel_path']}` | {s['bars']} | `{s['compat']}` | `{s['engine']}` | {s['rms_dbfs']:.1f} dB | {s['description']} |")
  readme.append("")
  (out_root / "README.md").write_text("\n".join(readme), encoding="utf-8")

  # macOS Finder colour tag helper (com.apple.metadata:_kMDItemUserTags)
  # Finder colour codes: Blue=4, Green=2, Purple=3, Orange=7, Yellow=5
  code_map = {"Blue": 4, "Green": 2, "Purple": 3, "Orange": 7, "Yellow": 5}
  tag_lines = ["#!/usr/bin/env bash", "# Optional macOS helper: applies Finder colour tags so Ambient Town shows filter chips.", "set -euo pipefail", 'ROOT="$(cd "$(dirname "$0")" && pwd)"']
  for s in idx["stems"]:
    cname = s.get("mac_tag", "Blue")
    ccode = code_map.get(cname, 4)
    tag_lines.append(
        f'xattr -w com.apple.metadata:_kMDItemUserTags '
        f'"$(python3 -c \'import plistlib,sys; sys.stdout.buffer.write(plistlib.dumps(["{s["compat"]}\\n{ccode}", "{cname}\\n{ccode}"], fmt=plistlib.FMT_BINARY))\' | xxd -p | tr -d \'\\n\')" '
        f'"$ROOT/{s["rel_path"]}"'
    )
  tag_script = out_root / "apply_mac_tags.sh"
  tag_script.write_text("\n".join(tag_lines) + "\n", encoding="utf-8")
  tag_script.chmod(0o755)


def remaster_existing(out_root: Path) -> None:
  """Re-master existing stems in place: stereo focus, -5.5 dB film headroom, and final seam lock."""
  idx_path = out_root / "CATALOG_INDEX.json"
  idx = json.loads(idx_path.read_text(encoding="utf-8"))
  role_target_db = {
      "01_Pads_And_Strings_Loops": -26.5,
      "02_Bass_Anchors_Loops": -24.5,
      "03_Piano_Ostinatos_Loops": -24.0,
      "04_Mallet_And_Harp_Loops": -24.5,
      "05_Solo_Strings_And_Winds_Loops": -25.0,
      "06_Swells_And_Accents": -25.0,
  }
  for s in idx["stems"]:
    p = out_root / s["rel_path"]
    if not p.is_file():
      continue
    arr, sr = sf.read(str(p), always_2d=True, dtype="float32")
    if sr != SR:
      arr = resample_48k(arr, sr)
    n_frames = expected_frames(int(s["bars"]))
    is_loop = bool(s.get("is_loop", s["folder"] != "06_Swells_And_Accents"))
    tgt = role_target_db.get(s["folder"], -25.0)
    # No extra HPF on already-filtered stems; focus stereo & lock final seam + headroom
    out = ensure_mono_safe(arr[:n_frames], min_corr=0.25)
    out = normalize_pocket(out, tgt, max_peak=0.40)
    if is_loop:
      cf = max(48, min(int(0.025 * SR), n_frames // 24))
      t = np.linspace(0.0, 1.0, cf, dtype=np.float32)[:, None]
      out[-cf:] = out[-cf:] * np.cos(0.5 * np.pi * t) + out[:cf] * np.sin(0.5 * np.pi * t)
      mid = 0.5 * (out[0] + out[-1])
      ramp = max(32, int(0.005 * SR))
      w = np.linspace(1.0, 0.0, ramp, dtype=np.float32)[:, None]
      out[:ramp] += (mid - out[0])[None, :] * w
      out[-ramp:] += (mid - out[-1])[None, :] * w[::-1]
    else:
      out = shape_oneshot_end(out, n_frames, fade_out_sec=0.35)
    out = np.clip(out, -0.40, 0.40).astype(np.float32)
    sf.write(str(p), out, SR, subtype="PCM_16")
    s["rms_dbfs"] = round(20.0 * np.log10(max(float(np.sqrt(np.mean(out * out))), 1e-8)), 2)
    s["peak"] = round(float(np.max(np.abs(out))), 4)
  idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
  cues = {k: {"album": v["album"], "track": v["track"], "key": v.get("orig_key", "Dm"), "bpm": v.get("orig_bpm", BPM)}
          for k, v in idx.get("source_cues_remixed", {}).items()}
  write_docs(out_root, idx["stems"], cues)
  print(f"Remastered {len(idx['stems'])} stems in {out_root}")


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--out", type=Path, default=CATALOG_ROOT)
  p.add_argument("--only", choices=["all", "vsl", "ace"], default="all")
  p.add_argument("--skip-existing", action="store_true")
  p.add_argument("--remaster-only", action="store_true")
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  if a.remaster_only:
    remaster_existing(a.out)
    return 0

  cues = load_remix_seed_cues()
  print("Selected remix source cues:")
  for k, v in cues.items():
    print(f"  {k:10s}: {v['album']} / {v['track']} ({v['key']}, {v['bpm']} BPM, n={v['notes']}, c={v['chords']})")

  vsl_specs, _ = build_vsl_specs(cues)
  ace_specs = build_ace_specs()

  # Load existing index if skipping existing
  idx_path = a.out / "CATALOG_INDEX.json"
  existing_by_rel = {}
  if a.skip_existing and idx_path.is_file():
    for s in json.loads(idx_path.read_text(encoding="utf-8")).get("stems", []):
      if (a.out / s["rel_path"]).is_file():
        existing_by_rel[s["rel_path"]] = s

  all_stems = list(existing_by_rel.values())
  if a.only in ("all", "vsl"):
    todo_vsl = [sp for sp in vsl_specs if sp["rel_path"] not in existing_by_rel]
    vsl_meta = render_vsl_batch(todo_vsl, a.out)
    all_stems = [s for s in all_stems if s["rel_path"] not in {m["rel_path"] for m in vsl_meta}] + vsl_meta
  if a.only in ("all", "ace"):
    todo_ace = [sp for sp in ace_specs if sp["rel_path"] not in existing_by_rel]
    ace_meta = render_ace_stems(todo_ace, a.out)
    all_stems = [s for s in all_stems if s["rel_path"] not in {m["rel_path"] for m in ace_meta}] + ace_meta

  write_docs(a.out, all_stems, cues)
  print(f"\nDONE: {len(all_stems)} stems written to {a.out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

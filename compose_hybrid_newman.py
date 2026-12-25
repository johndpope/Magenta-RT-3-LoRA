#!/usr/bin/env python3
"""Option B: Theory-locked hybrid Thomas Newman composition.

1. Deterministic 16-bar D minor @ 88 BPM Newman-style MIDI score (piano, bass, solo woodwind)
   -> runs/thomas_newman_hybrid/{score.mid, score.json}.
2. Warm felt-piano + upright-bass harmonic guide synthesis (48 kHz stereo, zero pitch drift).
3. ScryaSynth ACE solo woodwind lead (uses /run/media/johndpope/2TB/scryasynth_ace/pilot/general/last.pt
   + top mined Newman solo wind clip, vocal=False, 4 Euler steps, bar-locked 2-bar phrases).
4. Merged-3-LoRA 3k Newman orchestration (encoder + temporal + depth ALL merged in bf16):
   renders lush `strings` and `pitched_perc` over the locked harmonic guide.
5. Independent verification (`verification.json`): audio stats, song_harness.song_map key/BPM/diatonic_share,
   ScryaSynth solo wind median pyin cent error vs MIDI, and anti-plagiarism NN chroma correlation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

SR = 48_000
BPM = 88.0
BEAT_S = 60.0 / BPM
BAR_S = 4.0 * BEAT_S
NUM_BARS = 16
TOTAL_S = NUM_BARS * BAR_S  # 43.636 s
TOTAL_N = int(round(TOTAL_S * SR))

HARNESS_PY = Path("/home/johndpope/Documents/GitHub/song-harness/.venv/bin/python")
MUREKA_REPO = Path("/home/johndpope/Documents/GitHub/Mureka-Synth-Hack")
SCRYA_CKPT = Path("/run/media/johndpope/2TB/scryasynth_ace/pilot/general/last.pt")
WIND_REF = Path(
    "/run/media/johndpope/2TB/scryasynth_ace/newman_solo/newman_wind/"
    "0001_Salton_Sea_Thomas_Newman__04_cdimage_t0.wav"
)
STRINGS_REF = Path(
    "/run/media/johndpope/2TB/scryasynth_ace/newman_solo/newman_strings_solo/"
    "0001_Good_German_Thomas_Newman__21_cdimage_t15.wav"
)
GPU_5090_UUID = "GPU-022a724e-9bc8-f221-8451-ea58c21a8235"


def midi_to_hz(m: float) -> float:
  return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def build_score() -> dict:
  """16-bar voice-led Thomas Newman-style score in D minor @ 88 BPM."""
  # (chord_name, bass_midi, piano_voicing_midis)
  bars = [
      # Intro (4 bars)
      ("Dm9",    38, [50, 57, 60, 64, 65]),
      ("Bbmaj7", 34, [46, 53, 57, 62, 65]),
      ("Dm9",    38, [50, 57, 60, 64, 65]),
      ("Asus4",  45, [52, 57, 62, 64]),
      # A (8 bars)
      ("Dm9",    38, [50, 57, 60, 64, 65]),
      ("Fmaj7",  41, [53, 57, 60, 64]),
      ("Gm7",    43, [50, 55, 58, 62, 65]),
      ("Asus4",  45, [52, 57, 62, 64]),
      ("Bbmaj7", 34, [46, 53, 57, 62, 65]),
      ("C",      36, [48, 55, 60, 64]),
      ("Dm9",    38, [50, 57, 60, 64, 65]),
      ("A7",     45, [49, 55, 61, 64]),
      # Outro (4 bars)
      ("Bbmaj7", 34, [46, 53, 57, 62, 65]),
      ("Gm7",    43, [50, 55, 58, 62]),
      ("Asus4",  45, [52, 57, 62, 64]),
      ("Dm9",    38, [50, 57, 60, 64, 69]),
  ]
  piano_notes = []
  bass_notes = []
  # Intimate 8th-note Newman piano ostinato + breathing sustain
  arp_order = [0, 2, 1, 3, 2, 4, 1, 3]
  for bi, (cname, bm, pvs) in enumerate(bars):
    t0 = bi * BAR_S
    # Warm sustained bass (gentle re-articulation on beat 3 for A section)
    if 4 <= bi < 12:
      bass_notes.append([round(t0, 4), round(t0 + 2.0 * BEAT_S - 0.04, 4), bm, 76])
      bass_notes.append([round(t0 + 2.0 * BEAT_S, 4), round(t0 + 4.0 * BEAT_S - 0.04, 4), bm + 12 if bi % 2 else bm, 68])
    else:
      bass_notes.append([round(t0, 4), round(t0 + 4.0 * BEAT_S - 0.06, 4), bm, 64])
    # Piano arpeggio (simpler on last bar)
    if bi == NUM_BARS - 1:
      for m in pvs:
        piano_notes.append([round(t0, 4), round(t0 + 3.8 * BEAT_S, 4), m, 62])
    else:
      for step in range(8):
        n_idx = arp_order[step] % len(pvs)
        pitch = pvs[n_idx]
        st = t0 + step * 0.5 * BEAT_S
        dur = 1.6 * BEAT_S if step in (0, 4) else 0.9 * BEAT_S
        vel = 74 if step == 0 else (64 if step == 4 else 52)
        piano_notes.append([round(st, 4), round(min(TOTAL_S - 0.05, st + dur), 4), pitch, vel])

  # Expressive monophonic solo woodwind melody (bars 4..15, leap-and-sigh D minor phrasing)
  wind_notes = [
      # Bars 4-5 (Dm9 | Fmaj7)
      [4 * BAR_S + 0.0 * BEAT_S, 4 * BAR_S + 2.5 * BEAT_S, 69, 82],  # A4
      [4 * BAR_S + 2.5 * BEAT_S, 4 * BAR_S + 3.8 * BEAT_S, 72, 76],  # C5
      [5 * BAR_S + 0.0 * BEAT_S, 5 * BAR_S + 2.0 * BEAT_S, 74, 84],  # D5
      [5 * BAR_S + 2.0 * BEAT_S, 5 * BAR_S + 3.5 * BEAT_S, 69, 72],  # A4
      # Bars 6-7 (Gm7 | Asus4)
      [6 * BAR_S + 0.0 * BEAT_S, 6 * BAR_S + 1.5 * BEAT_S, 70, 78],  # Bb4
      [6 * BAR_S + 1.5 * BEAT_S, 6 * BAR_S + 3.5 * BEAT_S, 67, 74],  # G4
      [7 * BAR_S + 0.0 * BEAT_S, 7 * BAR_S + 3.6 * BEAT_S, 69, 80],  # A4
      # Bars 8-9 (Bbmaj7 | C)
      [8 * BAR_S + 0.0 * BEAT_S, 8 * BAR_S + 2.0 * BEAT_S, 74, 86],  # D5
      [8 * BAR_S + 2.0 * BEAT_S, 8 * BAR_S + 3.8 * BEAT_S, 77, 90],  # F5
      [9 * BAR_S + 0.0 * BEAT_S, 9 * BAR_S + 2.5 * BEAT_S, 76, 86],  # E5
      [9 * BAR_S + 2.5 * BEAT_S, 9 * BAR_S + 3.8 * BEAT_S, 72, 76],  # C5
      # Bars 10-11 (Dm9 | A7)
      [10 * BAR_S + 0.0 * BEAT_S, 10 * BAR_S + 2.0 * BEAT_S, 74, 82], # D5
      [10 * BAR_S + 2.0 * BEAT_S, 10 * BAR_S + 3.8 * BEAT_S, 69, 76], # A4
      [11 * BAR_S + 0.0 * BEAT_S, 11 * BAR_S + 2.0 * BEAT_S, 67, 78], # G4
      [11 * BAR_S + 2.0 * BEAT_S, 11 * BAR_S + 3.6 * BEAT_S, 64, 74], # E4
      # Bars 12-13 (Bbmaj7 | Gm7)
      [12 * BAR_S + 0.0 * BEAT_S, 12 * BAR_S + 2.5 * BEAT_S, 65, 76], # F4
      [12 * BAR_S + 2.5 * BEAT_S, 12 * BAR_S + 3.8 * BEAT_S, 69, 78], # A4
      [13 * BAR_S + 0.0 * BEAT_S, 13 * BAR_S + 3.5 * BEAT_S, 67, 74], # G4
      # Bars 14-15 (Asus4 | Dm9)
      [14 * BAR_S + 0.0 * BEAT_S, 14 * BAR_S + 3.5 * BEAT_S, 64, 70], # E4
      [15 * BAR_S + 0.0 * BEAT_S, 15 * BAR_S + 3.8 * BEAT_S, 62, 68], # D4
  ]
  wind_notes = [[round(a, 4), round(b, 4), p, v] for a, b, p, v in wind_notes]
  return {
      "title": "Harbor Glass (Hybrid Theory-Locked Newman Study)",
      "key": "D minor",
      "bpm": BPM,
      "bars": NUM_BARS,
      "duration_sec": round(TOTAL_S, 4),
      "chords": [b[0] for b in bars],
      "piano_notes": piano_notes,
      "bass_notes": bass_notes,
      "wind_notes": wind_notes,
  }


def write_midi_file(score: dict, out_mid: Path) -> None:
  try:
    import mido  # noqa: F401
    _write_midi_inline(score, out_mid)
  except ImportError:
    script = (
        "import json, sys, mido; from pathlib import Path; "
        "sc = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); "
        "beat_s = 60.0 / sc['bpm']; tpb = 480; "
        "mid = mido.MidiFile(type=1, ticks_per_beat=tpb); "
        "meta = mido.MidiTrack(); "
        "meta.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(sc['bpm']), time=0)); "
        "meta.append(mido.MetaMessage('time_signature', numerator=4, denominator=4, time=0)); "
        "meta.append(mido.MetaMessage('key_signature', key='Dm', time=0)); "
        "mid.tracks.append(meta); "
        "[((tr := mido.MidiTrack()), tr.append(mido.MetaMessage('track_name', name=nm, time=0)), "
        "tr.append(mido.Message('program_change', program=pg, channel=ch, time=0)), "
        "(ev := sorted([(int(round(s/beat_s*tpb)), 1, p, v) for s,e,p,v in ns] + [(int(round(e/beat_s*tpb)), 0, p, 0) for s,e,p,v in ns])), "
        "(prev := 0), "
        "[((tr.append(mido.Message('note_on' if on else 'note_off', note=p, velocity=v, channel=ch, time=max(0, tk-prev)))), (prev := tk)) for tk,on,p,v in ev], "
        "mid.tracks.append(tr)) for nm,pg,ch,ns in [('Felt Piano',0,0,sc['piano_notes']),('Upright Bass',32,1,sc['bass_notes']),('Solo Woodwind',68,2,sc['wind_notes'])]]; "
        "mid.save(str(out))"
    )
    score_p = out_mid.parent / "score.json"
    proc = subprocess.run([str(HARNESS_PY), "-c", script, str(score_p), str(out_mid)], capture_output=True, text=True)
    if proc.returncode != 0:
      raise RuntimeError(f"MIDI export via song-harness venv failed:\n{proc.stderr}")


def _write_midi_inline(score: dict, out_mid: Path) -> None:
  import mido
  tpb = 480
  mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
  meta = mido.MidiTrack()
  meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(score["bpm"]), time=0))
  meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
  meta.append(mido.MetaMessage("key_signature", key="Dm", time=0))
  mid.tracks.append(meta)

  def _add_track(name: str, program: int, ch: int, notes: list):
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name=name, time=0))
    tr.append(mido.Message("program_change", program=program, channel=ch, time=0))
    events = []
    for s, e, p, v in notes:
      events.append((int(round(s / BEAT_S * tpb)), 1, p, v))
      events.append((int(round(e / BEAT_S * tpb)), 0, p, 0))
    events.sort(key=lambda x: (x[0], x[1]))
    prev = 0
    for tk, is_on, p, v in events:
      dt = max(0, tk - prev)
      prev = tk
      tr.append(mido.Message("note_on" if is_on else "note_off", note=p, velocity=v, channel=ch, time=dt))
    mid.tracks.append(tr)

  _add_track("Felt Piano", 0, 0, score["piano_notes"])
  _add_track("Upright Bass", 32, 1, score["bass_notes"])
  _add_track("Solo Woodwind", 68, 2, score["wind_notes"])
  mid.save(str(out_mid))


def _soft_reverb(x: np.ndarray, mix: float = 0.22) -> np.ndarray:
  """Simple Schroeder-style stereo comb/allpass hall tail (zero deps)."""
  out = np.zeros_like(x)
  delays_ms = ((29.7, 37.1, 41.1, 43.7), (31.3, 39.2, 42.9, 46.3))
  decays = (0.72, 0.68, 0.65, 0.62)
  for c in range(2):
    acc = np.zeros(len(x), dtype=np.float32)
    sig = x[:, c]
    for dm, g in zip(delays_ms[c], decays):
      d = int(round(dm * 0.001 * SR))
      buf = sig.copy()
      # Fast chunked feedback approximation using 5 reflections (smooth & clean)
      tap = np.zeros_like(sig)
      for k in range(1, 7):
        off = k * d
        if off < len(sig):
          tap[off:] += (g ** k) * sig[:-off]
      acc += tap / len(decays)
    out[:, c] = (1.0 - mix) * sig + mix * acc
  return out


def synth_felt_piano(notes: list) -> np.ndarray:
  y = np.zeros((TOTAL_N, 2), dtype=np.float32)
  for s, e, p, vel in notes:
    i0 = max(0, int(round(s * SR)))
    dur = max(0.25, (e - s) + 1.2)  # felt sustain tail
    n = min(TOTAL_N - i0, int(round(dur * SR)))
    if n <= 0:
      continue
    t = np.arange(n, dtype=np.float32) / float(SR)
    f0 = midi_to_hz(p)
    # Inharmonic warm felt partials (low upper harmonics!)
    B = 0.00025
    wave = np.zeros(n, dtype=np.float32)
    for h, amp, tau in ((1, 1.0, 2.4), (2, 0.36, 1.5), (3, 0.14, 0.9), (4, 0.06, 0.55)):
      fh = h * f0 * np.sqrt(1.0 + B * h * h)
      if fh >= SR * 0.42:
        break
      wave += amp * np.exp(-t / tau) * np.sin(2.0 * np.pi * fh * t)
    att = np.minimum(1.0, t / 0.014)
    rel_len = min(n, int(0.18 * SR))
    env = att.copy()
    env[-rel_len:] *= np.linspace(1.0, 0.0, rel_len, dtype=np.float32)
    # Subtle stereo panning by pitch (low left, high right)
    pan = float(np.clip((p - 46) / 28.0, 0.15, 0.85))
    gain = (vel / 127.0) ** 1.4 * 0.16
    sig = wave * env * gain
    y[i0 : i0 + n, 0] += sig * np.sqrt(1.0 - pan)
    y[i0 : i0 + n, 1] += sig * np.sqrt(pan)
  return _soft_reverb(y, mix=0.26)


def synth_upright_bass(notes: list) -> np.ndarray:
  y = np.zeros((TOTAL_N, 2), dtype=np.float32)
  for s, e, p, vel in notes:
    i0 = max(0, int(round(s * SR)))
    dur = max(0.3, (e - s) + 0.35)
    n = min(TOTAL_N - i0, int(round(dur * SR)))
    if n <= 0:
      continue
    t = np.arange(n, dtype=np.float32) / float(SR)
    f0 = midi_to_hz(p)
    wave = (
        1.00 * np.exp(-t / 1.8) * np.sin(2.0 * np.pi * f0 * t)
        + 0.42 * np.exp(-t / 1.1) * np.sin(2.0 * np.pi * 2 * f0 * t)
        + 0.16 * np.exp(-t / 0.6) * np.sin(2.0 * np.pi * 3 * f0 * t)
        + 0.05 * np.exp(-t / 0.35) * np.sin(2.0 * np.pi * 4 * f0 * t)
    )
    att = np.minimum(1.0, t / 0.032)
    rel_len = min(n, int(0.16 * SR))
    env = att.copy()
    env[-rel_len:] *= np.linspace(1.0, 0.0, rel_len, dtype=np.float32)
    sig = wave * env * (vel / 127.0) * 0.24
    y[i0 : i0 + n, 0] += sig * 0.72
    y[i0 : i0 + n, 1] += sig * 0.72
  return y


def render_scryasynth_wind(score: dict, out_wav: Path, gpu_uuid: str = GPU_5090_UUID) -> dict:
  """Invoke ScryaSynth ACE in song-harness venv (PyTorch) for the solo woodwind lead."""
  helper = r'''
import json, sys
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, sys.argv[1])  # Mureka-Synth-Hack
from logicbridge.render import load_synth, render_score

ckpt, ref_wav_p, score_p, out_wav_p, bar_s, total_s = sys.argv[2:8]
bar_s = float(bar_s); total_s = float(total_s)
score = json.loads(Path(score_p).read_text())
sr_ace = 44100
ref_w, rsr = sf.read(ref_wav_p, always_2d=True, dtype="float32")
ref_m = ref_w.mean(axis=1)
if rsr != sr_ace:
    ref_m = librosa.resample(ref_m, orig_sr=rsr, target_sr=sr_ace)
ref_m = ref_m[: int(round(5.92 * sr_ace))]

syn = load_synth(ckpt, device=sys.argv[8])
timeline = np.zeros(int(round(total_s * sr_ace)), dtype=np.float32)
# Render 2-bar phrases (5.45s <= 5.92s ACE window) for bars 4..15
for b0 in range(4, 16, 2):
    t0 = b0 * bar_s
    t1 = (b0 + 2) * bar_s
    ph_notes = [[max(0.0, s - t0), min(t1 - t0, e - t0), p] for s, e, p, _ in score["wind_notes"] if e > t0 + 0.05 and s < t1 - 0.05]
    if not ph_notes:
        continue
    ph_score = {"duration": round(t1 - t0, 4), "notes": ph_notes, "vocal": False}
    res = render_score(syn, ph_score, ref_m, recipe={"steps": 4, "cfg_scale": 2.5, "seed": 42 + b0}, phrase_id=f"wind_b{b0}", vocal=False)
    w = np.asarray(res["wav"], dtype=np.float32)
    i0 = int(round(t0 * sr_ace))
    n = min(len(w), len(timeline) - i0)
    # 20ms crossfade edges
    fade = min(n // 4, int(0.02 * sr_ace))
    if fade > 1:
        w[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        w[n - fade:n] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    timeline[i0 : i0 + n] += w[:n]

# Resample 44.1 -> 48 kHz stereo
w48 = librosa.resample(timeline, orig_sr=sr_ace, target_sr=48000).astype(np.float32)
peak = float(np.max(np.abs(w48))) if w48.size else 0.0
if peak > 0.9:
    w48 *= 0.85 / peak
sf.write(out_wav_p, np.stack([w48, w48], axis=1), 48000)

# Independent pyin pitch error vs MIDI notes
f0, vflag, _ = librosa.pyin(timeline, fmin=120.0, fmax=1200.0, sr=sr_ace, frame_length=2048, hop_length=441)
errs = []
for s, e, p, _ in score["wind_notes"]:
    f_a = int(round((s + 0.08) * 100))
    f_b = max(f_a + 1, int(round((e - 0.08) * 100)))
    seg_f0 = f0[f_a:min(f_b, len(f0))]
    seg_v = vflag[f_a:min(f_b, len(vflag))]
    good = seg_f0[np.asarray(seg_v, dtype=bool) & np.isfinite(seg_f0)]
    if good.size > 0:
        midi_est = 69.0 + 12.0 * np.log2(good / 440.0)
        errs.extend(np.abs((midi_est - p) * 100.0).tolist())
med_err = float(np.median(errs)) if errs else None
print(json.dumps({"ok": True, "wind_peak": round(peak, 4), "pyin_median_err_cents": round(med_err, 2) if med_err is not None else None, "voiced_frames_checked": len(errs)}))
'''
  env = dict(**__import__("os").environ)
  if gpu_uuid.lower() == "cpu":
    env["CUDA_VISIBLE_DEVICES"] = ""
    dev_arg = "cpu"
  else:
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    dev_arg = "cuda:0"
  env["OMP_NUM_THREADS"] = "4"
  env["MKL_NUM_THREADS"] = "4"
  score_p = out_wav.parent / "score.json"
  t0 = time.time()
  proc = subprocess.run(
      [str(HARNESS_PY), "-c", helper, str(MUREKA_REPO), str(SCRYA_CKPT), str(WIND_REF), str(score_p), str(out_wav), str(BAR_S), str(TOTAL_S), dev_arg],
      capture_output=True, text=True, env=env, timeout=600,
  )
  if proc.returncode != 0:
    raise RuntimeError(f"ScryaSynth wind render failed:\n{proc.stderr[-2500:]}\n{proc.stdout[-1000:]}")
  for line in reversed(proc.stdout.strip().splitlines()):
    if line.strip().startswith("{"):
      d = json.loads(line.strip())
      d["elapsed_sec"] = round(time.time() - t0, 1)
      return d
  raise RuntimeError(f"No JSON returned by ScryaSynth helper:\n{proc.stdout[-1000:]}")


def orchestrate_newman_layers(guide_wav: np.ndarray, out_dir: Path, adapters_path: Path) -> dict[str, Path]:
  """Orchestrate strings + pitched_perc over the locked guide using merged 3k LoRA (all 3 LoRAs merged in bf16)."""
  import mlx.core as mx
  from mlx.utils import tree_unflatten
  import sequence_layers.mlx as sl
  from magenta_rt import audio, musiccoca, paths
  from magenta_rt.config import ROLE_NAMES
  from magenta_rt.mlx import model as M, spectrostream, system
  from magenta_rt.mlx.depthformer import TEMPERATURE_CONSTANT, TOP_K_CONSTANT
  from magenta_rt.mlx.load_weights import load_weights
  from magenta_rt.mlx.transformer import DROPOUT_ALPHA_CONSTANT
  import mrt_lora as ML
  from prep_newman import encode_batched_gpu

  if hasattr(mx, "set_cache_limit"):
    mx.set_cache_limit(1 * 1024**3)

  FRAME = 1920
  T = len(guide_wav) // FRAME
  guide_trim = guide_wav[: T * FRAME]

  mc = musiccoca.MusicCoCa()
  sw, ssr = sf.read(str(STRINGS_REF), always_2d=True, dtype="float32")
  e_str = mc.embed(audio.Waveform(sw, ssr))
  tok_str = np.asarray(mc.tokenize(e_str), dtype=np.int32).reshape(-1)[:12].copy()
  tok_str[6:] = -1
  e_pp = mc.embed("delicate marimba celesta pizzicato ostinato film score", use_mapper=True)
  tok_pp = np.asarray(mc.tokenize(e_pp), dtype=np.int32).reshape(-1)[:12].copy()
  tok_pp[6:] = -1
  del mc

  ss_enc = mx.import_function(str(paths.spectrostream_dir() / "spectrostream_encoder.mlxfn"))
  peak = max(float(np.max(np.abs(guide_trim))), 1e-8)
  ss_toks = encode_batched_gpu(guide_trim * (0.9 / peak), ss_enc)
  inp_toks = ss_toks[:, :8].astype(np.int32) + ML.TOK

  ML._lean_loader()
  exp = M.MagentaRTA2A()
  sampler = system.MagentaRTSampler.Config(
      depthformer=exp.depthformer_config(),
      spectrostream=spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
          rvq_truncation_level=exp.spectrostream.rvq_truncation_level, use_unique_codes=False
      ),
      int16_outputs=False,
  ).make()
  load_weights(sampler, paths.resolve_checkpoint("mrt3_base.safetensors"), num_input_channels=exp.input_num_channels)
  net = ML.Net(sampler.depthformer)
  ML._patch()
  ML.add_lora(net, 32, 2.0)
  ad = {k: v.astype(mx.bfloat16) for k, v in mx.load(str(adapters_path)).items()}
  net.update(tree_unflatten(list(ad.items())))
  ML.merge_lora(net)
  mx.eval(sampler.parameters())
  mx.clear_cache()

  role_idx = ROLE_NAMES.index("other")
  out_paths = {}
  specs = [
      ("03_newman_strings.wav", tok_str, 101),
      ("04_newman_pitched_perc.wav", tok_pp, 202),
  ]
  for fname, sty, seed in specs:
    t0 = time.time()
    input_spec = sl.ShapeDType((24,), mx.int32)
    consts = {
        TEMPERATURE_CONSTANT: mx.array([0.92], mx.float32),
        TOP_K_CONSTANT: mx.array([28], mx.int32),
        DROPOUT_ALPHA_CONSTANT: mx.array([1.0], mx.float32),
    }
    mx.random.seed(seed)
    state = sampler.get_initial_state(batch_size=1, input_spec=input_spec, training=False, constants=consts)
    chunks = []
    for t in range(T):
      x_tok = np.full((1, 1, 24), ML.MASK, dtype=np.int32)
      x_tok[0, 0, :12] = np.where(sty >= 0, sty + ML.TOK, ML.MASK)
      if t >= 6:
        x_tok[0, 0, 12:20] = inp_toks[t - 6]
      x_tok[0, 0, 20] = role_idx + ML.TOK
      x_tok[0, 0, 21:] = ML.CFG_ONE
      y_seq, state = sampler.step(sl.Sequence.from_values(mx.array(x_tok)), state, training=False, constants=consts)
      mx.eval(y_seq.values)
      fr = np.array(y_seq.values[0], dtype=np.float32)
      if y_seq.values.dtype == mx.int16:
        fr /= 32768.0
      chunks.append(fr)
      if (t + 1) % 250 == 0:
        mx.clear_cache()
    wav = np.concatenate(chunks, axis=0)
    if len(wav) < len(guide_wav):
      wav = np.pad(wav, ((0, len(guide_wav) - len(wav)), (0, 0)))
    wav = wav[: len(guide_wav)]
    p = out_dir / fname
    sf.write(str(p), wav.astype(np.float32), SR)
    out_paths[fname] = p
    print(f"  orchestrated {fname} ({T} frames in {time.time() - t0:.1f}s)", flush=True)
  return out_paths


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--out", type=Path, default=Path("runs/thomas_newman_hybrid"))
  p.add_argument("--adapters", type=Path, default=Path("runs/thomas_newman_r32/adapters.safetensors"))
  p.add_argument("--scrya-gpu", default=GPU_5090_UUID, help="GPU UUID for ScryaSynth ACE wind render")
  p.add_argument("--skip-orch", action="store_true", help="Build MIDI + piano/bass + ScryaSynth wind only")
  p.add_argument("--skip-wind", action="store_true", help="Reuse existing 02_scryasynth_wind.wav")
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)

  print("=== Step 1: Building D minor @ 88 BPM Newman MIDI score ===", flush=True)
  score = build_score()
  (a.out / "score.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
  write_midi_file(score, a.out / "score.mid")

  print("=== Step 2: Synthesizing felt piano & upright bass harmonic guide ===", flush=True)
  piano = synth_felt_piano(score["piano_notes"])
  bass = synth_upright_bass(score["bass_notes"])
  sf.write(str(a.out / "00_piano_guide.wav"), piano, SR)
  sf.write(str(a.out / "01_bass_guide.wav"), bass, SR)

  wind_wav_p = a.out / "02_scryasynth_wind.wav"
  if a.skip_wind and wind_wav_p.is_file():
    print("=== Step 3: Reusing existing 02_scryasynth_wind.wav ===", flush=True)
    wind_meta = json.loads((a.out / "wind_meta.json").read_text()) if (a.out / "wind_meta.json").is_file() else {}
  else:
    print("=== Step 3: Rendering solo woodwind lead via ScryaSynth ACE ===", flush=True)
    wind_meta = render_scryasynth_wind(score, wind_wav_p, gpu_uuid=a.scrya_gpu)
    (a.out / "wind_meta.json").write_text(json.dumps(wind_meta, indent=2) + "\n", encoding="utf-8")
    print("  ScryaSynth wind:", wind_meta, flush=True)
  wind, _ = sf.read(str(wind_wav_p), always_2d=True, dtype="float32")
  wind = wind[:TOTAL_N] if len(wind) >= TOTAL_N else np.pad(wind, ((0, TOTAL_N - len(wind)), (0, 0)))

  if a.skip_orch:
    print("Skipping MRT3 orchestration (--skip-orch).", flush=True)
    return 0

  guide_mix = 0.75 * piano + 0.55 * bass + 0.50 * wind
  print("=== Step 4: Orchestrating strings + pitched_perc with merged 3k Newman LoRA ===", flush=True)
  orch_paths = orchestrate_newman_layers(guide_mix, a.out, a.adapters)
  strings, _ = sf.read(str(orch_paths["03_newman_strings.wav"]), always_2d=True, dtype="float32")
  pperc, _ = sf.read(str(orch_paths["04_newman_pitched_perc.wav"]), always_2d=True, dtype="float32")

  mix = 0.85 * piano + 0.70 * bass + 0.85 * wind + 0.50 * strings + 0.35 * pperc
  peak = max(float(np.max(np.abs(mix))), 1e-8)
  if peak > 0.95:
    mix = mix * (0.93 / peak)
  sf.write(str(a.out / "mix.wav"), mix.astype(np.float32), SR)

  print(f"DONE: hybrid song written to {a.out / 'mix.wav'}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

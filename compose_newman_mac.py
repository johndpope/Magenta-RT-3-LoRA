#!/usr/bin/env python3
"""Mac-native theory-locked Thomas Newman composer (Apple Silicon MLX Metal, NO ScryaSynth/PyTorch).

1. Deterministic voice-led D minor Newman-style score ("Harbor Glass", configurable --bars / --bpm)
   -> <out>/score.json and <out>/score.mid (if `mido` is installed).
2. Pure-NumPy warm felt piano + upright bass harmonic guide (48 kHz stereo, exact pitch/tempo grid).
3. Magenta RT 3 LoRA orchestration (`thomas_newman_merged_4bit` by default, or live-strength
   `thomas_newman_4bit` with `--strength`) over the locked guide:
   - newman_strings.wav       (role=other, Newman solo strings ref or text prompt fallback)
   - newman_pitched_perc.wav  (role=other, marimba/kalimba/celesta text prompt)
   - newman_wind.wav          (optional, default on; role=other, Newman solo wind ref over guide+strings)
4. Peak-safe stereo mix_master.wav (<= 0.92 peak, zero clipping) + render_report.json.
"""
from __future__ import annotations

import argparse
import json
from math import gcd
from pathlib import Path
import time

import numpy as np
import scipy.signal
import soundfile as sf

SR = 48_000
FRAME_SAMPLES = 1920
LEAD_FRAMES = 6

# Base 16-bar voice-led D minor progression (cycled cleanly if --bars > 16 or sliced if < 16).
BASE_BARS = [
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


def midi_to_hz(m: float) -> float:
  return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def _resample_stereo(x: np.ndarray, orig_sr: int, target_sr: int = SR) -> np.ndarray:
  x = np.asarray(x, dtype=np.float32)
  if x.ndim == 1:
    x = np.stack([x, x], axis=1)
  elif x.shape[1] == 1:
    x = np.repeat(x, 2, axis=1)
  elif x.shape[1] > 2:
    x = x[:, :2]
  if orig_sr == target_sr:
    return x
  g = gcd(orig_sr, target_sr)
  return scipy.signal.resample_poly(x, target_sr // g, orig_sr // g, axis=0).astype(np.float32)


def _find_ref(category: str) -> Path | None:
  from magenta_rt import paths
  refs_dir = paths.models_dir().parent / "newman_refs" / category
  matches = sorted(refs_dir.glob("0001_*.wav"))
  if not matches:
    matches = sorted(refs_dir.glob("*.wav"))
  return matches[0] if matches else None


def build_score(num_bars: int = 16, bpm: float = 88.0) -> dict:
  beat_s = 60.0 / bpm
  bar_s = 4.0 * beat_s
  total_s = num_bars * bar_s

  bars = [BASE_BARS[i % len(BASE_BARS)] for i in range(num_bars)]
  piano_notes = []
  bass_notes = []
  arp_order = [0, 2, 1, 3, 2, 4, 1, 3]

  for bi, (cname, bm, pvs) in enumerate(bars):
    t0 = bi * bar_s
    if 4 <= bi < max(4, num_bars - 4):
      bass_notes.append([round(t0, 4), round(t0 + 2.0 * beat_s - 0.04, 4), bm, 76])
      bass_notes.append([round(t0 + 2.0 * beat_s, 4), round(t0 + 4.0 * beat_s - 0.04, 4), bm + 12 if bi % 2 else bm, 68])
    else:
      bass_notes.append([round(t0, 4), round(t0 + 4.0 * beat_s - 0.06, 4), bm, 64])

    if bi == num_bars - 1:
      for m in pvs:
        piano_notes.append([round(t0, 4), round(t0 + 3.8 * beat_s, 4), m, 62])
    else:
      for step in range(8):
        pitch = pvs[arp_order[step] % len(pvs)]
        st = t0 + step * 0.5 * beat_s
        dur = 1.6 * beat_s if step in (0, 4) else 0.9 * beat_s
        vel = 74 if step == 0 else (64 if step == 4 else 52)
        piano_notes.append([round(st, 4), round(min(total_s - 0.05, st + dur), 4), pitch, vel])

  # Melodic motif (in beat offsets relative to bar 4 on 16-bar piece, or from bar 0 if short).
  start_bar = 4 if num_bars >= 8 else 0
  motif = [
      (0, 0.0, 2.5, 69, 82), (0, 2.5, 3.8, 72, 76),
      (1, 0.0, 2.0, 74, 84), (1, 2.0, 3.5, 69, 72),
      (2, 0.0, 1.5, 70, 78), (2, 1.5, 3.5, 67, 74),
      (3, 0.0, 3.6, 69, 80),
      (4, 0.0, 2.0, 74, 86), (4, 2.0, 3.8, 77, 90),
      (5, 0.0, 2.5, 76, 86), (5, 2.5, 3.8, 72, 76),
      (6, 0.0, 2.0, 74, 82), (6, 2.0, 3.8, 69, 76),
      (7, 0.0, 2.0, 67, 78), (7, 2.0, 3.6, 64, 74),
      (8, 0.0, 2.5, 65, 76), (8, 2.5, 3.8, 69, 78),
      (9, 0.0, 3.5, 67, 74),
      (10, 0.0, 3.5, 64, 70),
      (11, 0.0, 3.8, 62, 68),
  ]
  wind_notes = []
  for rel_bar, b0, b1, pitch, vel in motif:
    bi = start_bar + rel_bar
    if bi >= num_bars:
      break
    wind_notes.append([
        round(bi * bar_s + b0 * beat_s, 4),
        round(bi * bar_s + b1 * beat_s, 4),
        pitch,
        vel,
    ])

  return {
      "title": "Harbor Glass (Mac-Native Newman MLX Study)",
      "key": "D minor",
      "bpm": bpm,
      "bars": num_bars,
      "duration_sec": round(total_s, 4),
      "chords": [b[0] for b in bars],
      "piano_notes": piano_notes,
      "bass_notes": bass_notes,
      "wind_notes": wind_notes,
  }



def write_midi_file(score: dict, out_mid: Path) -> bool:
  try:
    import mido
  except ImportError:
    print("Warning: mido not installed; skipping score.mid export", flush=True)
    return False

  beat_s = 60.0 / score["bpm"]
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
      events.append((int(round(s / beat_s * tpb)), 1, p, v))
      events.append((int(round(e / beat_s * tpb)), 0, p, 0))
    events.sort(key=lambda x: (x[0], x[1]))
    prev = 0
    for tk, is_on, p, v in events:
      dt = max(0, tk - prev)
      prev = tk
      tr.append(mido.Message("note_on" if is_on else "note_off", note=p, velocity=v, channel=ch, time=dt))
    mid.tracks.append(tr)

  _add_track("Felt Piano", 0, 0, score["piano_notes"])
  _add_track("Upright Bass", 32, 1, score["bass_notes"])
  _add_track("Chamber Wind Guide", 68, 2, score["wind_notes"])
  mid.save(str(out_mid))
  return True


def _soft_reverb(x: np.ndarray, mix: float = 0.24) -> np.ndarray:
  out = np.zeros_like(x)
  delays_ms = ((29.7, 37.1, 41.1, 43.7), (31.3, 39.2, 42.9, 46.3))
  decays = (0.72, 0.68, 0.65, 0.62)
  for c in range(2):
    acc = np.zeros(len(x), dtype=np.float32)
    sig = x[:, c]
    for dm, g in zip(delays_ms[c], decays):
      d = int(round(dm * 0.001 * SR))
      tap = np.zeros_like(sig)
      for k in range(1, 7):
        off = k * d
        if off < len(sig):
          tap[off:] += (g ** k) * sig[:-off]
      acc += tap / len(decays)
    out[:, c] = (1.0 - mix) * sig + mix * acc
  return out


def synth_felt_piano(notes: list, total_n: int) -> np.ndarray:
  y = np.zeros((total_n, 2), dtype=np.float32)
  for s, e, p, vel in notes:
    i0 = max(0, int(round(s * SR)))
    dur = max(0.25, (e - s) + 1.2)
    n = min(total_n - i0, int(round(dur * SR)))
    if n <= 0:
      continue
    t = np.arange(n, dtype=np.float32) / float(SR)
    f0 = midi_to_hz(p)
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
    pan = float(np.clip((p - 46) / 28.0, 0.15, 0.85))
    gain = (vel / 127.0) ** 1.4 * 0.16
    sig = wave * env * gain
    y[i0 : i0 + n, 0] += sig * np.sqrt(1.0 - pan)
    y[i0 : i0 + n, 1] += sig * np.sqrt(pan)
  return _soft_reverb(y, mix=0.26)


def synth_upright_bass(notes: list, total_n: int) -> np.ndarray:
  y = np.zeros((total_n, 2), dtype=np.float32)
  for s, e, p, vel in notes:
    i0 = max(0, int(round(s * SR)))
    dur = max(0.3, (e - s) + 0.35)
    n = min(total_n - i0, int(round(dur * SR)))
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


def align_and_fade(y: np.ndarray, total_n: int) -> np.ndarray:
  y = np.asarray(y, dtype=np.float32)
  pad = np.zeros((LEAD_FRAMES * FRAME_SAMPLES, 2), dtype=np.float32)
  out = np.concatenate([pad, y], axis=0)
  if len(out) < total_n:
    out = np.pad(out, ((0, total_n - len(out)), (0, 0)))
  out = out[:total_n].copy()
  fi = min(total_n // 10, int(0.08 * SR))
  fo = min(total_n // 6, int(0.45 * SR))
  if fi > 1:
    out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
  if fo > 1:
    out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
  return out


def stem_stats(w: np.ndarray) -> dict:
  w = np.asarray(w, dtype=np.float32)
  peak = float(np.max(np.abs(w))) if w.size else 0.0
  rms = float(np.sqrt(np.mean(w * w))) if w.size else 0.0
  rms_db = float(20.0 * np.log10(max(rms, 1e-8)))
  return {
      "peak": round(peak, 4),
      "rms_db": round(rms_db, 2),
      "finite": bool(np.all(np.isfinite(w))),
  }


def main() -> int:
  import mlx.core as mx
  from magenta_rt import audio
  from magenta_rt.mlx.system import MagentaRTSystemA2AMlxfn

  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--model", default="thomas_newman_merged_4bit", help="Exported model name (default: merged 4-bit)")
  p.add_argument("--strength", type=float, default=0.85, help="Live strength (used only if model is live-strength)")
  p.add_argument("--bars", type=int, default=16, help="Number of 4/4 bars (default: 16)")
  p.add_argument("--bpm", type=float, default=88.0, help="Tempo in BPM (default: 88)")
  p.add_argument("--temperature", type=float, default=0.92)
  p.add_argument("--top-k", type=int, default=28)
  p.add_argument("--cfg-style", type=float, default=1.6)
  p.add_argument("--cfg-audio", type=float, default=0.85)
  p.add_argument("--cfg-role", type=float, default=3.6)
  p.add_argument("--dad-alpha", type=float, default=1.0)
  p.add_argument("--with-wind", action=argparse.BooleanOptionalAction, default=False, help="Render optional soft woodwind layer via MLX (off by default)")
  p.add_argument("--seed", type=int, default=101)
  p.add_argument("--out", type=Path, default=Path("renders/harbor_glass_mac"))
  a = p.parse_args()

  a.out.mkdir(parents=True, exist_ok=True)
  dev = str(mx.default_device())
  print(f"Device: {dev} | MLX: {mx.__version__} | model: {a.model}", flush=True)

  print(f"=== Step 1: Building D minor @ {a.bpm:.1f} BPM score ({a.bars} bars) ===", flush=True)
  score = build_score(num_bars=a.bars, bpm=a.bpm)
  (a.out / "score.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
  midi_written = write_midi_file(score, a.out / "score.mid")

  total_n = int(round(score["duration_sec"] * SR))
  # Trim guide to exact multiple of FRAME_SAMPLES for clean Magenta stepping
  n_frames = max(1, total_n // FRAME_SAMPLES)
  gen_n = n_frames * FRAME_SAMPLES

  print("=== Step 2: Synthesizing felt piano & upright bass harmonic guide ===", flush=True)
  piano = synth_felt_piano(score["piano_notes"], total_n)
  bass = synth_upright_bass(score["bass_notes"], total_n)
  guide = 0.78 * piano + 0.58 * bass
  sf.write(str(a.out / "felt_piano.wav"), piano, SR)
  sf.write(str(a.out / "upright_bass.wav"), bass, SR)
  sf.write(str(a.out / "guide.wav"), guide, SR)

  print(f"=== Step 3: Loading {a.model} on Apple Silicon Metal ===", flush=True)
  t_load = time.time()
  m = MagentaRTSystemA2AMlxfn(
      size="mrt3_base",
      mlxfn_name=a.model,
      temperature=a.temperature,
      top_k=a.top_k,
      cfg_scales={
          "musiccoca": a.cfg_style,
          "audio": a.cfg_audio,
          "role": a.cfg_role,
      },
      dad_alpha=a.dad_alpha,
  )
  load_sec = round(time.time() - t_load, 2)
  if "lora_strength_state" in m.metadata:
    m._initial_state[int(m.metadata["lora_strength_state"])] = mx.array([a.strength], mx.float32)
    print(f"Loaded in {load_sec}s (live strength={a.strength:.3f})", flush=True)
  else:
    print(f"Loaded in {load_sec}s (merged strength={m.metadata.get('lora_merged_strength', 'n/a')})", flush=True)

  def _style_from_ref_or_prompt(category: str, fallback_prompt: str):
    ref_p = _find_ref(category)
    if ref_p is not None:
      rw, rsr = sf.read(str(ref_p), always_2d=True, dtype="float32")
      rw = _resample_stereo(rw, rsr, SR)
      return m.embed_style(audio.Waveform(rw, SR), use_mapper=False), f"ref:{ref_p.name}"
    return m.embed_style(fallback_prompt, use_mapper=True), f"prompt:{fallback_prompt}"

  layer_timings = {}
  stems = {
      "felt_piano.wav": stem_stats(piano),
      "upright_bass.wav": stem_stats(bass),
      "guide.wav": stem_stats(guide),
  }

  def _render_layer(fname: str, inp: np.ndarray, style_emb, style_src: str, seed: int) -> np.ndarray:
    print(f"  Rendering {fname} ({style_src}, seed={seed}, {n_frames} frames)...", flush=True)
    mx.random.seed(seed)
    t0 = time.time()
    y_wf, _ = m.generate(input_audio=audio.Waveform(inp[:gen_n], SR), style=style_emb, role="other")
    el = time.time() - t0
    ms_f = (el * 1000.0) / n_frames
    layer = align_and_fade(y_wf.samples, total_n)
    sf.write(str(a.out / fname), layer, SR)
    layer_timings[fname] = {
        "elapsed_sec": round(el, 2),
        "ms_per_frame": round(ms_f, 1),
        "rt_ratio_vs_40ms": round(ms_f / 40.0, 2),
        "style": style_src,
    }
    stems[fname] = stem_stats(layer)
    print(f"    -> {el:.1f}s ({ms_f:.1f} ms/frame) peak={stems[fname]['peak']} rms={stems[fname]['rms_db']} dBFS", flush=True)
    return layer

  print("=== Step 4: Orchestrating Newman layers ===", flush=True)
  e_str, s_str = _style_from_ref_or_prompt("strings", "warm intimate Thomas Newman orchestral strings legatos")
  strings = _render_layer("newman_strings.wav", guide, e_str, s_str, a.seed)

  e_pp = m.embed_style("delicate Thomas Newman marimba kalimba celesta rhythmic ostinato", use_mapper=True)
  pperc = _render_layer("newman_pitched_perc.wav", guide, e_pp, "prompt:marimba/kalimba/celesta", a.seed + 101)

  wind = np.zeros_like(guide)
  if a.with_wind:
    e_wind, s_wind = _style_from_ref_or_prompt("wind", "soft breathy solo flute and warm clarinet legato, no brass, no trumpet")
    wind_inp = guide + 0.35 * strings
    wind = _render_layer("newman_wind.wav", wind_inp, e_wind, s_wind, a.seed + 202)

  mix = 0.85 * piano + 0.68 * bass + 0.52 * strings + 0.34 * pperc + (0.48 * wind if a.with_wind else 0.0)
  peak = max(float(np.max(np.abs(mix))), 1e-8)
  if peak > 0.92:
    mix = mix * (0.90 / peak)
  sf.write(str(a.out / "mix_master.wav"), mix.astype(np.float32), SR)
  stems["mix_master.wav"] = stem_stats(mix)

  report = {
      "device": dev,
      "mlx_version": mx.__version__,
      "model": a.model,
      "load_sec": load_sec,
      "bars": a.bars,
      "bpm": a.bpm,
      "duration_sec": round(total_n / SR, 3),
      "n_frames": n_frames,
      "midi_written": midi_written,
      "with_wind": a.with_wind,
      "layers": layer_timings,
      "stems": stems,
  }
  (a.out / "render_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print(f"DONE: {a.out / 'mix_master.wav'} (peak={stems['mix_master.wav']['peak']}, rms={stems['mix_master.wav']['rms_db']} dBFS)", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

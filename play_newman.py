#!/usr/bin/env python3
"""Mac-native (MLX Metal, zero-PyTorch/zero-ScryaSynth) Thomas Newman player for Magenta RT 3 LoRA.

Accompanies any audio file (.wav/.flac/.mp3/.m4a) OR generates standalone audio using a
4-bit or 8-bit exported `.mlxfn` model (`thomas_newman_4bit`, `thomas_newman_merged_4bit`, etc.).
"""
from __future__ import annotations

import argparse
from math import gcd
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import scipy.signal
import soundfile as sf

SR = 48_000
FRAME_SAMPLES = 1920  # 40 ms @ 48 kHz
LEAD_FRAMES = 6
DEFAULT_PROMPT = "intimate Thomas Newman orchestral strings and felt piano"


def _to_stereo(x: np.ndarray) -> np.ndarray:
  x = np.asarray(x, dtype=np.float32)
  if x.ndim == 1:
    return np.stack([x, x], axis=1)
  if x.shape[1] == 1:
    return np.repeat(x, 2, axis=1)
  if x.shape[1] > 2:
    return x[:, :2]
  return x


def _resample_audio(x: np.ndarray, orig_sr: int, target_sr: int = SR) -> np.ndarray:
  if orig_sr == target_sr:
    return x
  g = gcd(orig_sr, target_sr)
  up, down = target_sr // g, orig_sr // g
  return scipy.signal.resample_poly(x, up, down, axis=0).astype(np.float32)


def load_midi_as_guide_48k(path: Path, max_seconds: float | None = None) -> np.ndarray:
  """Render a .mid/.midi file into a warm 48 kHz stereo felt-piano + upright-bass guide."""
  import mido
  import compose_newman_mac as CN

  mid = mido.MidiFile(str(path))
  active: dict[tuple[int, int], list[tuple[float, int]]] = {}
  piano_notes: list[list[float]] = []
  bass_notes: list[list[float]] = []
  t = 0.0
  max_end = 0.0

  for msg in mid:
    t += float(msg.time)
    if max_seconds is not None and t > max_seconds + 2.0:
      break
    if msg.type == "note_on" and msg.velocity > 0:
      ch = getattr(msg, "channel", 0)
      active.setdefault((ch, msg.note), []).append((t, msg.velocity))
    elif msg.type in ("note_off", "note_on"):
      ch = getattr(msg, "channel", 0)
      stack = active.get((ch, msg.note))
      if stack:
        st, vel = stack.pop(0)
        end = max(st + 0.08, t)
        if max_seconds is None or st < max_seconds:
          entry = [st, min(end, max_seconds) if max_seconds is not None else end, int(msg.note), int(vel)]
          if msg.note < 48:
            bass_notes.append(entry)
          else:
            piano_notes.append(entry)
          max_end = max(max_end, entry[1])

  # Close any hanging notes
  for (_, note), stack in active.items():
    for st, vel in stack:
      end = max(st + 0.5, max_end if max_end > st else st + 1.0)
      if max_seconds is not None:
        end = min(end, max_seconds)
      if end > st:
        entry = [st, end, int(note), int(vel)]
        if note < 48:
          bass_notes.append(entry)
        else:
          piano_notes.append(entry)
        max_end = max(max_end, end)

  if not piano_notes and not bass_notes:
    raise ValueError(f"MIDI file has no playable notes: {path}")

  dur = max(1.0, max_end + 0.8)
  if max_seconds is not None:
    dur = min(dur, max_seconds)
  total_n = int(round(dur * SR))
  piano = CN.synth_felt_piano(piano_notes, total_n) if piano_notes else np.zeros((total_n, 2), dtype=np.float32)
  bass = CN.synth_upright_bass(bass_notes, total_n) if bass_notes else np.zeros((total_n, 2), dtype=np.float32)
  mix = 0.82 * piano + 0.62 * bass
  peak = float(np.max(np.abs(mix))) if mix.size else 0.0
  if peak > 0.92:
    mix *= 0.88 / peak
  return mix.astype(np.float32)


def load_audio_48k(path: Path) -> np.ndarray:
  """Load WAV/FLAC/MP3/M4A (or .mid/.midi) as 48 kHz stereo float32; falls back to ffmpeg."""
  if path.suffix.lower() in (".mid", ".midi"):
    return load_midi_as_guide_48k(path)
  try:
    x, sr = sf.read(str(path), always_2d=True, dtype="float32")
    return _resample_audio(_to_stereo(x), sr, SR)
  except Exception:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
      proc = subprocess.run(
          [
              "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
              "-i", str(path), "-ar", str(SR), "-ac", "2", "-f", "wav", tmp.name,
          ],
          capture_output=True,
          text=True,
      )
      if proc.returncode != 0:
        raise RuntimeError(f"Failed to decode {path} via soundfile or ffmpeg:\n{proc.stderr}")
      x, sr = sf.read(tmp.name, always_2d=True, dtype="float32")
      return _resample_audio(_to_stereo(x), sr, SR)


def resolve_style_ref(spec: str | None) -> Path | None:
  """Resolve a literal path, solo shortcut ('piano'|'strings'|'wind'), or album preset slug."""
  if not spec:
    return None
  p = Path(spec).expanduser()
  if p.is_file():
    return p
  from magenta_rt import paths
  refs_root = paths.models_dir().parent / "newman_refs"
  if spec in ("piano", "strings", "wind"):
    matches = sorted((refs_root / spec).glob("0001_*.wav"))
    if not matches:
      matches = sorted((refs_root / spec).glob("*.wav"))
    if matches:
      return matches[0]
  album_wav = refs_root / "albums" / f"{spec}.wav"
  if album_wav.is_file():
    return album_wav
  return None


def audio_stats(w: np.ndarray) -> dict[str, float]:
  w = np.asarray(w, dtype=np.float32)
  peak = float(np.max(np.abs(w))) if w.size else 0.0
  rms = float(np.sqrt(np.mean(w * w))) if w.size else 0.0
  rms_db = 20.0 * np.log10(max(rms, 1e-8))
  secs = [
      float(np.sqrt(np.mean(w[i : i + SR] ** 2))) > 0.01
      for i in range(0, max(0, len(w) - SR + 1), SR)
  ]
  active_pct = (100.0 * float(np.mean(secs))) if secs else (100.0 if rms > 0.01 else 0.0)
  return {
      "peak": peak,
      "rms_db": float(rms_db),
      "active_pct": active_pct,
      "finite": float(np.all(np.isfinite(w))),
  }


def align_lead(y: np.ndarray, target_len: int) -> np.ndarray:
  y = np.asarray(y, dtype=np.float32)
  pad = np.zeros((LEAD_FRAMES * FRAME_SAMPLES, 2), dtype=np.float32)
  aligned = np.concatenate([pad, y], axis=0)
  if len(aligned) < target_len:
    aligned = np.pad(aligned, ((0, target_len - len(aligned)), (0, 0)))
  return aligned[:target_len]


def resolve_output_paths(out: Path, model_name: str) -> tuple[Path, Path]:
  if out.suffix.lower() == ".wav":
    out.parent.mkdir(parents=True, exist_ok=True)
    stem_wav = out
    mix_wav = out.with_name(f"{out.stem}_mix.wav")
  else:
    out.mkdir(parents=True, exist_ok=True)
    stem_wav = out / f"{model_name}.wav"
    mix_wav = out / f"{model_name}_mix.wav"
  return stem_wav, mix_wav


def main() -> int:
  import mlx.core as mx
  from magenta_rt import audio
  from magenta_rt.config import ROLE_NAMES
  from magenta_rt.mlx.system import MagentaRTSystemA2AMlxfn

  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--model", default="thomas_newman_4bit", help="Exported model name in ~/Documents/Magenta/magenta-rt-v3/models/")
  p.add_argument("--input", type=Path, default=None, help="Optional audio file to accompany (.wav/.flac/.mp3/.m4a)")
  p.add_argument("--start", type=float, default=0.0, help="Start offset in seconds (with --input)")
  p.add_argument("--seconds", type=float, default=16.0, help="Duration to generate in seconds")
  p.add_argument("--out", type=Path, default=Path("renders/play_newman"), help="Output directory or .wav path")
  p.add_argument("--role", default="other", choices=list(ROLE_NAMES), help="Magenta RT 3 target role")
  p.add_argument("--strength", type=float, default=0.75, help="Live LoRA strength (0..2, ignored on merged models)")
  p.add_argument("--prompt", default=None, help="Optional style text prompt")
  p.add_argument("--style-ref", default=None, help="Optional reference WAV path or shortcut: piano|strings|wind")
  p.add_argument("--temperature", type=float, default=1.0)
  p.add_argument("--top-k", type=int, default=30)
  p.add_argument("--cfg-style", type=float, default=1.6)
  p.add_argument("--cfg-audio", type=float, default=0.8)
  p.add_argument("--cfg-role", type=float, default=3.6)
  p.add_argument("--dad-alpha", type=float, default=1.0)
  p.add_argument("--seed", type=int, default=0)
  a = p.parse_args()

  print(f"Device: {mx.default_device()} | MLX: {mx.__version__}", flush=True)
  print(f"Loading model: {a.model}", flush=True)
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
  print(f"Loaded in {time.time() - t_load:.1f}s", flush=True)

  if "lora_strength_state" in m.metadata:
    idx = int(m.metadata["lora_strength_state"])
    m._initial_state[idx] = mx.array([a.strength], mx.float32)
    print(f"Live LoRA strength set to {a.strength:.3f} (state_{idx})", flush=True)
  else:
    merged_s = m.metadata.get("lora_merged_strength", "n/a")
    print(f"Model is merged (lora_merged_strength={merged_s}); --strength ignored", flush=True)

  # Resolve style conditioning: explicit --style-ref > explicit --prompt > default strings ref > default prompt
  style = None
  style_desc = ""
  ref_path = resolve_style_ref(a.style_ref)
  if a.style_ref and ref_path is None:
    raise FileNotFoundError(f"Could not resolve --style-ref: {a.style_ref}")
  if ref_path is not None:
    ref_wav = load_audio_48k(ref_path)
    style = m.embed_style(audio.Waveform(ref_wav, SR), use_mapper=False)
    style_desc = f"ref={ref_path.name}"
  elif a.prompt:
    style = m.embed_style(a.prompt, use_mapper=True)
    style_desc = f"prompt={a.prompt!r}"
  else:
    default_ref = resolve_style_ref("strings")
    if default_ref is not None:
      ref_wav = load_audio_48k(default_ref)
      style = m.embed_style(audio.Waveform(ref_wav, SR), use_mapper=False)
      style_desc = f"default_ref={default_ref.name}"
    else:
      style = m.embed_style(DEFAULT_PROMPT, use_mapper=True)
      style_desc = f"default_prompt={DEFAULT_PROMPT!r}"
  print(f"Style conditioning: {style_desc} | role={a.role} | seed={a.seed}", flush=True)

  x = None
  if a.input is not None:
    full = load_audio_48k(a.input)
    i0 = max(0, int(round(a.start * SR)))
    i1 = min(len(full), i0 + int(round(a.seconds * SR)))
    if i1 <= i0:
      raise ValueError(f"Empty audio slice [{a.start}, {a.start + a.seconds}] for {a.input} ({len(full)/SR:.2f}s)")
    x = full[i0:i1]
    n_frames = len(x) // FRAME_SAMPLES
    if n_frames <= 0:
      raise ValueError(f"Input slice shorter than 1 frame (40 ms): {len(x)} samples")
    x = x[: n_frames * FRAME_SAMPLES]
    gen_input = audio.Waveform(x, SR)
    gen_frames = None
  else:
    n_frames = max(1, int(round(a.seconds * SR / FRAME_SAMPLES)))
    gen_input = None
    gen_frames = n_frames

  mx.random.seed(a.seed)
  t0 = time.time()
  y_wf, _ = m.generate(input_audio=gen_input, style=style, role=a.role, frames=gen_frames)
  elapsed = time.time() - t0
  ms_per_frame = (elapsed * 1000.0) / n_frames
  rt_ratio = ms_per_frame / 40.0

  target_len = n_frames * FRAME_SAMPLES
  y = align_lead(y_wf.samples, target_len)
  st = audio_stats(y)

  stem_wav, mix_wav = resolve_output_paths(a.out, a.model)
  sf.write(str(stem_wav), y, SR)
  print(
      f"Generated {target_len / SR:.2f}s ({n_frames} frames) in {elapsed:.1f}s "
      f"-> {ms_per_frame:.1f} ms/frame ({rt_ratio:.2f}x realtime budget @ 40 ms)",
      flush=True,
  )
  print(
      f"Stats [{stem_wav.name}]: peak={st['peak']:.4f} rms={st['rms_db']:.2f} dBFS "
      f"active={st['active_pct']:.0f}% finite={bool(st['finite'])}",
      flush=True,
  )
  if x is not None:
    mix = 0.7 * x[: len(y)] + y
    mpeak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if mpeak > 0.95:
      mix *= 0.92 / mpeak
    sf.write(str(mix_wav), mix.astype(np.float32), SR)
    print(f"Wrote mix: {mix_wav}", flush=True)
  print(f"Wrote stem: {stem_wav}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

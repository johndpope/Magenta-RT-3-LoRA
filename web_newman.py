#!/usr/bin/env python3
"""Lightweight local browser UI for Thomas Newman Magenta RT 3 LoRA.

Zero extra dependencies (Python stdlib ThreadingHTTPServer + single-file dark-studio UI).
No PyTorch, no ScryaSynth. Reuses play_newman.py and compose_newman_mac.py directly.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import queue
import re
import threading
import time
import urllib.parse
import uuid
import webbrowser

import numpy as np
import soundfile as sf

import compose_newman_mac as CN
import play_newman as PN

REPO_DIR = Path(__file__).resolve().parent
RENDERS_DIR = (REPO_DIR / "renders").resolve()
UPLOADS_DIR = (RENDERS_DIR / "_uploads").resolve()
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB

_STATE_LOCK = threading.Lock()
_CACHE: dict[str, object] = {"model_name": None, "system": None}
_MLX_QUEUE: "queue.Queue[tuple[Future, object, tuple, dict]]" = queue.Queue()
_MLX_THREAD_STARTED = False
_MLX_THREAD_INIT_LOCK = threading.Lock()


def _mlx_worker_loop() -> None:
  while True:
    fut, fn, args, kwargs = _MLX_QUEUE.get()
    if fut.cancelled():
      continue
    try:
      fut.set_result(fn(*args, **kwargs))
    except BaseException as exc:
      fut.set_exception(exc)


def _run_on_mlx_thread(fn, *args, **kwargs):
  """Execute all MLX operations on one dedicated OS thread to preserve MLX stream affinity."""
  global _MLX_THREAD_STARTED
  with _MLX_THREAD_INIT_LOCK:
    if not _MLX_THREAD_STARTED:
      t = threading.Thread(target=_mlx_worker_loop, name="mlx-worker", daemon=True)
      t.start()
      _MLX_THREAD_STARTED = True
  fut: Future = Future()
  _MLX_QUEUE.put((fut, fn, args, kwargs))
  return fut.result()


def _safe_filename(name: str) -> str:
  base = Path(name).name
  cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
  return cleaned or "upload.wav"


def _discover_models() -> list[dict]:
  from magenta_rt import paths
  mdir = paths.models_dir()
  if not mdir.is_dir():
    return []
  items = []
  for d in sorted(mdir.iterdir()):
    if not d.is_dir():
      continue
    if not (d / f"{d.name}.mlxfn").is_file() or not (d / f"{d.name}_state.safetensors").is_file():
      continue
    mode = "unknown"
    merged_strength = None
    lora_json = d / "lora.json"
    if lora_json.is_file():
      try:
        meta = json.loads(lora_json.read_text(encoding="utf-8"))
        mode = str(meta.get("export_mode", "unknown"))
        merged_strength = meta.get("lora_merged_strength")
      except Exception:
        pass
    # Fallback: check safetensors metadata header
    state_p = d / f"{d.name}_state.safetensors"
    if mode == "unknown" and state_p.is_file():
      try:
        from safetensors import safe_open
        with safe_open(str(state_p), framework="np") as f:
          sm = f.metadata() or {}
        if "lora_strength_state" in sm:
          mode = "live"
        elif "lora_merged_strength" in sm:
          mode = "merged"
          merged_strength = sm.get("lora_merged_strength")
        elif d.name == "mrt3_base":
          mode = "base"
      except Exception:
        pass
    items.append({
        "name": d.name,
        "mode": mode,
        "merged_strength": merged_strength,
    })
  # Put merged 4-bit first (best fidelity), then live 4-bit
  order = {
      "thomas_newman_merged_4bit": 0,
      "thomas_newman_4bit": 1,
      "thomas_newman": 2,
      "thomas_newman_9k": 3,
      "mrt3_base": 4,
  }
  items.sort(key=lambda x: (order.get(x["name"], 99), x["name"]))
  return items


def _refs_root() -> Path:
  from magenta_rt import paths
  return (paths.models_dir().parent / "newman_refs").resolve()


def _available_refs() -> list[str]:
  refs = []
  for cat in ("strings", "piano", "wind"):
    if PN.resolve_style_ref(cat) is not None:
      refs.append(cat)
  return refs


def _available_albums() -> list[dict]:
  albums_dir = _refs_root() / "albums"
  meta_path = albums_dir / "albums.json"
  if not meta_path.is_file():
    return []
  try:
    items = json.loads(meta_path.read_text(encoding="utf-8"))
  except Exception:
    return []
  out = []
  for it in items:
    fname = str(it.get("file") or f"{it.get('slug', '')}.wav")
    if (albums_dir / fname).is_file():
      out.append({
          **it,
          "preview_url": f"/refs/albums/{fname}",
      })
  return out


def _recent_renders(limit: int = 8) -> list[dict]:
  if not RENDERS_DIR.is_dir():
    return []
  dirs = [
      d for d in RENDERS_DIR.iterdir()
      if d.is_dir() and not d.name.startswith("_") and (d / "report.json").is_file()
  ]
  dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
  out = []
  for d in dirs[:limit]:
    try:
      data = json.loads((d / "report.json").read_text(encoding="utf-8"))
      out.append(data)
    except Exception:
      pass
  return out


def _get_model(model_name: str, temperature: float, top_k: int, cfg_style: float, cfg_audio: float, cfg_role: float, dad_alpha: float):
  """Load/reuse a single MagentaRTSystemA2AMlxfn instance (caller holds _STATE_LOCK)."""
  import mlx.core as mx
  from magenta_rt.mlx.system import MagentaRTSystemA2AMlxfn

  if _CACHE["model_name"] == model_name and _CACHE["system"] is not None:
    m = _CACHE["system"]
    # Update runtime sampling parameters if changed
    m.temperature = float(temperature)
    m.top_k = int(top_k)
    m.cfg_scales = {
        "musiccoca": float(cfg_style),
        "audio": float(cfg_audio),
        "role": float(cfg_role),
    }
    m.dad_alpha = float(dad_alpha)
    return m, 0.0

  if _CACHE["system"] is not None:
    _CACHE["system"] = None
    _CACHE["model_name"] = None
    if hasattr(mx, "clear_cache"):
      mx.clear_cache()

  t0 = time.time()
  m = MagentaRTSystemA2AMlxfn(
      size="mrt3_base",
      mlxfn_name=model_name,
      temperature=float(temperature),
      top_k=int(top_k),
      cfg_scales={
          "musiccoca": float(cfg_style),
          "audio": float(cfg_audio),
          "role": float(cfg_role),
      },
      dad_alpha=float(dad_alpha),
  )
  _CACHE["model_name"] = model_name
  _CACHE["system"] = m
  return m, round(time.time() - t0, 2)


def _apply_strength(m, strength: float) -> tuple[bool, str]:
  import mlx.core as mx
  if "lora_strength_state" in m.metadata:
    idx = int(m.metadata["lora_strength_state"])
    m._initial_state[idx] = mx.array([float(strength)], mx.float32)
    return True, f"live:{strength:.2f}"
  ms = m.metadata.get("lora_merged_strength")
  if ms is not None:
    return False, f"merged:{ms}"
  return False, "base"


def _run_generate(payload: dict) -> dict:
  import mlx.core as mx
  from magenta_rt import audio
  from magenta_rt.config import ROLE_NAMES

  model_name = str(payload.get("model") or "thomas_newman_merged_4bit")
  strength = float(payload.get("strength", 0.75))
  role = str(payload.get("role") or "other")
  if role not in ROLE_NAMES:
    raise ValueError(f"Invalid role {role!r}; valid: {ROLE_NAMES}")
  seconds = float(np.clip(float(payload.get("seconds", 8.0)), 2.0, 32.0))
  start = max(0.0, float(payload.get("start", 0.0)))
  temperature = float(np.clip(float(payload.get("temperature", 1.0)), 0.1, 2.0))
  top_k = int(np.clip(int(payload.get("top_k", 30)), 1, 200))
  cfg_style = float(payload.get("cfg_style", 1.6))
  cfg_audio = float(payload.get("cfg_audio", 0.8))
  cfg_role = float(payload.get("cfg_role", 3.6))
  dad_alpha = float(payload.get("dad_alpha", 1.0))
  seed = int(payload.get("seed", 0))

  style_mode = str(payload.get("style_mode") or "prompt")
  style_ref = payload.get("style_ref")
  style_upload_id = payload.get("style_upload_id")
  prompt = (payload.get("prompt") or "").strip()

  input_ref = payload.get("input_ref")
  upload_id = payload.get("upload_id")

  # Prepare input audio if requested
  x = None
  input_label = "standalone"
  if upload_id:
    safe_id = Path(str(upload_id)).name
    in_path = (UPLOADS_DIR / safe_id).resolve()
    if not in_path.is_relative_to(UPLOADS_DIR) or not in_path.is_file():
      raise FileNotFoundError(f"Upload not found: {safe_id}")
    full = PN.load_audio_48k(in_path)
    i0 = min(len(full), int(round(start * PN.SR)))
    i1 = min(len(full), i0 + int(round(seconds * PN.SR)))
    if i1 - i0 < PN.FRAME_SAMPLES:
      raise ValueError("Uploaded audio slice is shorter than 1 frame (40 ms).")
    x = full[i0:i1]
    input_label = safe_id
  elif input_ref == "felt_chords":
    bpm = 88.0
    bar_s = 4.0 * 60.0 / bpm
    num_bars = max(4, int(np.ceil((seconds + 0.5) / bar_s)))
    sc = CN.build_score(num_bars=num_bars, bpm=bpm)
    full_n = int(round(sc["duration_sec"] * CN.SR))
    piano = CN.synth_felt_piano(sc["piano_notes"], full_n)
    bass = CN.synth_upright_bass(sc["bass_notes"], full_n)
    full = 0.78 * piano + 0.58 * bass
    target_n = int(round(seconds * PN.SR))
    x = full[:target_n]
    input_label = "felt_chords"
  elif input_ref:
    ref_in = PN.resolve_style_ref(str(input_ref))
    if ref_in is None:
      raise FileNotFoundError(f"Input ref not found: {input_ref}")
    full = PN.load_audio_48k(ref_in)
    target_n = int(round(seconds * PN.SR))
    if len(full) < target_n:
      reps = int(np.ceil(target_n / max(1, len(full))))
      full = np.tile(full, (reps, 1))
    x = full[:target_n]
    input_label = f"ref:{input_ref}"

  if x is not None:
    n_frames = len(x) // PN.FRAME_SAMPLES
    x = x[: n_frames * PN.FRAME_SAMPLES]
    gen_input = audio.Waveform(x, PN.SR)
    gen_frames = None
  else:
    n_frames = max(1, int(round(seconds * PN.SR / PN.FRAME_SAMPLES)))
    gen_input = None
    gen_frames = n_frames

  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  job_id = f"web_{stamp}_{uuid.uuid4().hex[:6]}"
  out_dir = RENDERS_DIR / job_id
  out_dir.mkdir(parents=True, exist_ok=True)

  with _STATE_LOCK:
    m, load_sec = _get_model(model_name, temperature, top_k, cfg_style, cfg_audio, cfg_role, dad_alpha)
    is_live, strength_desc = _apply_strength(m, strength)

    if style_mode == "upload" and style_upload_id:
      safe_sid = Path(str(style_upload_id)).name
      sp = (UPLOADS_DIR / safe_sid).resolve()
      if not sp.is_relative_to(UPLOADS_DIR) or not sp.is_file():
        raise FileNotFoundError(f"Style upload not found: {safe_sid}")
      rw = PN.load_audio_48k(sp)
      style = m.embed_style(audio.Waveform(rw, PN.SR), use_mapper=False)
      style_desc = f"style_upload:{safe_sid}"
    elif style_mode == "ref" and style_ref:
      rp = PN.resolve_style_ref(str(style_ref))
      if rp is None:
        raise FileNotFoundError(f"Style ref not found: {style_ref}")
      rw = PN.load_audio_48k(rp)
      style = m.embed_style(audio.Waveform(rw, PN.SR), use_mapper=False)
      style_desc = f"ref:{style_ref}"
    elif prompt:
      style = m.embed_style(prompt, use_mapper=True)
      style_desc = f"prompt:{prompt}"
    else:
      default_ref = PN.resolve_style_ref("strings")
      if default_ref is not None:
        rw = PN.load_audio_48k(default_ref)
        style = m.embed_style(audio.Waveform(rw, PN.SR), use_mapper=False)
        style_desc = f"default_ref:strings"
      else:
        style = m.embed_style(PN.DEFAULT_PROMPT, use_mapper=True)
        style_desc = f"default_prompt:{PN.DEFAULT_PROMPT}"

    mx.random.seed(seed)
    t0 = time.time()
    y_wf, _ = m.generate(input_audio=gen_input, style=style, role=role, frames=gen_frames)
    elapsed = time.time() - t0
    dev_str = str(mx.default_device())
    mlx_ver = mx.__version__

  ms_per_frame = (elapsed * 1000.0) / n_frames
  target_len = n_frames * PN.FRAME_SAMPLES
  y = PN.align_lead(y_wf.samples, target_len)
  st = PN.audio_stats(y)

  stem_name = f"{model_name}.wav"
  sf.write(str(out_dir / stem_name), y, PN.SR)
  stem_url = f"/renders/{job_id}/{stem_name}"
  mix_url = None
  if x is not None:
    mix = 0.7 * x[: len(y)] + y
    mpeak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if mpeak > 0.95:
      mix *= 0.92 / mpeak
    mix_name = f"{model_name}_mix.wav"
    sf.write(str(out_dir / mix_name), mix.astype(np.float32), PN.SR)
    mix_url = f"/renders/{job_id}/{mix_name}"

  report = {
      "kind": "generate",
      "job_id": job_id,
      "model": model_name,
      "is_live": is_live,
      "strength": strength_desc,
      "role": role,
      "style": style_desc,
      "input": input_label,
      "duration_sec": round(target_len / PN.SR, 2),
      "n_frames": n_frames,
      "load_sec": load_sec,
      "elapsed_sec": round(elapsed, 2),
      "ms_per_frame": round(ms_per_frame, 1),
      "rt_ratio": round(ms_per_frame / 40.0, 2),
      "peak": round(st["peak"], 4),
      "rms_db": round(st["rms_db"], 2),
      "active_pct": round(st["active_pct"], 0),
      "finite": bool(st["finite"]),
      "device": dev_str,
      "mlx_version": mlx_ver,
      "stem_url": stem_url,
      "mix_url": mix_url,
      "seed": seed,
  }
  (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  return report


def _run_compose(payload: dict) -> dict:
  import mlx.core as mx
  from magenta_rt import audio

  model_name = str(payload.get("model") or "thomas_newman_merged_4bit")
  strength = float(payload.get("strength", 0.85))
  bars = int(np.clip(int(payload.get("bars", 8)), 4, 16))
  bpm = float(np.clip(float(payload.get("bpm", 88.0)), 60.0, 120.0))
  with_wind = bool(payload.get("with_wind", False))
  album_style = (payload.get("album_style") or "").strip() or None
  seed = int(payload.get("seed", 101))
  temperature = float(np.clip(float(payload.get("temperature", 0.92)), 0.1, 2.0))
  top_k = int(np.clip(int(payload.get("top_k", 28)), 1, 200))

  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  job_id = f"compose_{stamp}_{uuid.uuid4().hex[:6]}"
  out_dir = RENDERS_DIR / job_id
  out_dir.mkdir(parents=True, exist_ok=True)

  score = CN.build_score(num_bars=bars, bpm=bpm)
  (out_dir / "score.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
  midi_written = CN.write_midi_file(score, out_dir / "score.mid")

  total_n = int(round(score["duration_sec"] * CN.SR))
  n_frames = max(1, total_n // CN.FRAME_SAMPLES)
  gen_n = n_frames * CN.FRAME_SAMPLES

  piano = CN.synth_felt_piano(score["piano_notes"], total_n)
  bass = CN.synth_upright_bass(score["bass_notes"], total_n)
  guide = 0.78 * piano + 0.58 * bass
  sf.write(str(out_dir / "felt_piano.wav"), piano, CN.SR)
  sf.write(str(out_dir / "upright_bass.wav"), bass, CN.SR)
  sf.write(str(out_dir / "guide.wav"), guide, CN.SR)

  layer_timings: dict[str, dict] = {}
  stems_meta: list[dict] = [
      {"name": "Felt Piano", "file": "felt_piano.wav", "url": f"/renders/{job_id}/felt_piano.wav", **CN.stem_stats(piano)},
      {"name": "Upright Bass", "file": "upright_bass.wav", "url": f"/renders/{job_id}/upright_bass.wav", **CN.stem_stats(bass)},
  ]

  with _STATE_LOCK:
    m, load_sec = _get_model(model_name, temperature, top_k, 1.6, 0.85, 3.6, 1.0)
    is_live, strength_desc = _apply_strength(m, strength)
    dev_str = str(mx.default_device())
    mlx_ver = mx.__version__

    def _style(category: str, fallback: str):
      rp = CN._find_ref(category)
      if rp is not None:
        rw, rsr = sf.read(str(rp), always_2d=True, dtype="float32")
        rw = CN._resample_stereo(rw, rsr, CN.SR)
        return m.embed_style(audio.Waveform(rw, CN.SR), use_mapper=False), f"ref:{category}"
      return m.embed_style(fallback, use_mapper=True), f"prompt:{fallback}"

    def _layer(label: str, fname: str, inp: np.ndarray, emb, style_src: str, s: int) -> np.ndarray:
      mx.random.seed(s)
      t0 = time.time()
      ywf, _ = m.generate(input_audio=audio.Waveform(inp[:gen_n], CN.SR), style=emb, role="other")
      el = time.time() - t0
      ms_f = (el * 1000.0) / n_frames
      arr = CN.align_and_fade(ywf.samples, total_n)
      sf.write(str(out_dir / fname), arr, CN.SR)
      layer_timings[fname] = {
          "elapsed_sec": round(el, 2),
          "ms_per_frame": round(ms_f, 1),
          "rt_ratio": round(ms_f / 40.0, 2),
          "style": style_src,
      }
      stems_meta.append({
          "name": label,
          "file": fname,
          "url": f"/renders/{job_id}/{fname}",
          **CN.stem_stats(arr),
      })
      return arr

    if album_style:
      arp = PN.resolve_style_ref(album_style)
      if arp is None:
        raise FileNotFoundError(f"Album preset not found: {album_style}")
      arw = PN.load_audio_48k(arp)
      e_str = m.embed_style(audio.Waveform(arw, CN.SR), use_mapper=False)
      s_str = f"album:{album_style}"
    else:
      e_str, s_str = _style("strings", "warm intimate Thomas Newman orchestral strings legatos")
    strings = _layer("Newman Strings", "newman_strings.wav", guide, e_str, s_str, seed)

    e_pp = m.embed_style("delicate Thomas Newman marimba kalimba celesta rhythmic ostinato", use_mapper=True)
    pperc = _layer("Newman Pitched Perc", "newman_pitched_perc.wav", guide, e_pp, "prompt:marimba/celesta", seed + 101)

    wind = np.zeros_like(guide)
    if with_wind:
      e_wind, s_wind = _style("wind", "soft breathy solo flute and warm clarinet legato, no brass, no trumpet")
      wind = _layer("Newman Woodwind", "newman_wind.wav", guide + 0.35 * strings, e_wind, s_wind, seed + 202)

  mix = 0.85 * piano + 0.68 * bass + 0.52 * strings + 0.34 * pperc + (0.48 * wind if with_wind else 0.0)
  peak = max(float(np.max(np.abs(mix))), 1e-8)
  if peak > 0.92:
    mix = mix * (0.90 / peak)
  sf.write(str(out_dir / "mix_master.wav"), mix.astype(np.float32), CN.SR)
  mix_stats = CN.stem_stats(mix)

  avg_ms = float(np.mean([v["ms_per_frame"] for v in layer_timings.values()])) if layer_timings else 0.0
  report = {
      "kind": "compose",
      "job_id": job_id,
      "model": model_name,
      "is_live": is_live,
      "strength": strength_desc,
      "bars": bars,
      "bpm": bpm,
      "with_wind": with_wind,
      "album_style": album_style,
      "duration_sec": round(total_n / CN.SR, 2),
      "n_frames": n_frames,
      "load_sec": load_sec,
      "ms_per_frame": round(avg_ms, 1),
      "rt_ratio": round(avg_ms / 40.0, 2),
      "device": dev_str,
      "mlx_version": mlx_ver,
      "mix_url": f"/renders/{job_id}/mix_master.wav",
      "mix_stats": mix_stats,
      "midi_url": f"/renders/{job_id}/score.mid" if midi_written else None,
      "layers": layer_timings,
      "stems": stems_meta,
      "seed": seed,
  }
  (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  return report


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Newman RT3 Studio</title>
<style>
  :root {
    --bg: #0e1014;
    --panel: #161a21;
    --panel-2: #1d222c;
    --border: #2a3140;
    --text: #e8ecf4;
    --muted: #93a0b5;
    --accent: #7aa8ff;
    --accent-2: #58d5b3;
    --warn: #f0b86c;
    --err: #f07b7b;
    --radius: 12px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }
  .wrap { max-width: 960px; margin: 0 auto; padding: 24px 20px 60px; }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }
  h1 { margin: 0; font-size: 20px; font-weight: 600; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 13px; margin-top: 2px; }
  .badge {
    font-size: 12px; padding: 5px 10px; border-radius: 999px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--accent-2);
    white-space: nowrap;
  }
  .tabs { display: flex; gap: 8px; margin-bottom: 18px; }
  .tab {
    background: var(--panel); border: 1px solid var(--border); color: var(--muted);
    padding: 9px 16px; border-radius: 9px; font-size: 14px; font-weight: 500; cursor: pointer;
  }
  .tab.active { background: var(--panel-2); color: var(--text); border-color: var(--accent); }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 18px; margin-bottom: 16px;
  }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 720px) { .grid, .grid-3 { grid-template-columns: 1fr; } }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; font-weight: 500; }
  select, input[type="text"], input[type="number"] {
    width: 100%; background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 11px; font-size: 14px;
  }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .range-row { display: flex; align-items: center; gap: 10px; }
  .range-val { min-width: 44px; text-align: right; font-variant-numeric: tabular-nums; font-size: 13px; }
  .drop {
    border: 1.5px dashed var(--border); border-radius: 10px; padding: 18px; text-align: center;
    background: #12151b; cursor: pointer; transition: border-color 0.15s;
  }
  .drop.drag { border-color: var(--accent); background: #161d29; }
  .drop-actions { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-top: 10px; }
  .btn {
    background: var(--accent); color: #0c1220; border: 0; border-radius: 9px;
    padding: 10px 18px; font-size: 14px; font-weight: 600; cursor: pointer;
  }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn-sec {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    padding: 7px 12px; border-radius: 8px; font-size: 13px; cursor: pointer; text-decoration: none;
    display: inline-block;
  }
  .btn-sec.active { border-color: var(--accent); color: var(--accent); }
  .note { font-size: 12px; color: var(--muted); margin-top: 5px; }
  .note.warn { color: var(--warn); }
  .note.err { color: var(--err); }
  .status { font-size: 13px; color: var(--muted); margin-left: 12px; }
  .actions-bar { display: flex; align-items: center; gap: 8px; margin-top: 16px; flex-wrap: wrap; }
  .player-box {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; margin-top: 10px;
  }
  .player-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; gap: 8px; }
  .player-title { font-size: 13px; font-weight: 600; }
  audio { width: 100%; height: 34px; }
  .stats { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 10px; font-size: 12px; color: var(--muted); }
  .stats b { color: var(--text); font-weight: 600; }
  .hidden { display: none; }
  .recent-item {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 8px 0; border-top: 1px solid var(--border); font-size: 13px;
  }
  .recent-item:first-child { border-top: 0; }
  .album-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin: 10px 0; }
  @media (max-width: 780px) { .album-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 520px) { .album-grid { grid-template-columns: 1fr; } }
  .album-card {
    background: #12151b; border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 10px; cursor: pointer; text-align: left; color: var(--text);
    display: flex; flex-direction: column; justify-content: space-between; gap: 6px;
    transition: border-color 0.15s, background 0.15s;
  }
  .album-card:hover { border-color: #3d4a63; }
  .album-card.active { border-color: var(--accent); background: #182131; }
  .album-title { font-size: 12.5px; font-weight: 600; line-height: 1.25; }
  .album-vibe { font-size: 11px; color: var(--muted); line-height: 1.25; }
  .album-foot { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .play-mini {
    background: var(--panel-2); border: 1px solid var(--border); color: var(--accent-2);
    border-radius: 6px; padding: 2px 7px; font-size: 11px; cursor: pointer;
  }
  .play-mini.playing { border-color: var(--accent-2); background: #162a26; }
  .style-upload-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Newman RT3 Studio</h1>
      <div class="subtitle">Local Thomas Newman LoRA player &amp; composer · Apple Silicon / MLX (no ScryaSynth, no PyTorch)</div>
    </div>
    <div id="env-badge" class="badge">Loading…</div>
  </header>

  <div class="tabs">
    <button class="tab active" data-tab="jam">Jam / Accompany</button>
    <button class="tab" data-tab="compose">Compose (“Harbor Glass”)</button>
  </div>

  <!-- TAB 1: JAM -->
  <section id="tab-jam">
    <div class="card">
      <label>Input Audio or MIDI (accompaniment guide — felt piano chords selected by default)</label>
      <div id="dropzone" class="drop">
        <div id="drop-label">Selected input: <b>Built-in Felt Piano &amp; Bass Chords (D minor @ 88 BPM)</b></div>
        <div class="drop-actions">
          <button type="button" class="btn-sec active" id="use-chords-btn">Built-in Felt Piano Chords (Default)</button>
          <button type="button" class="btn-sec" id="use-sample-btn">Sample Newman Piano</button>
          <button type="button" class="btn-sec" id="pick-file-btn">Choose Audio/.mid File</button>
          <button type="button" class="btn-sec" id="clear-input-btn">Standalone (No Input)</button>
        </div>
        <input type="file" id="file-input" accept="audio/*,.mid,.midi" class="hidden">
      </div>
      <div id="upload-status" class="note">Tip: A2A accompaniment sounds much smoother over felt piano chords or your own recording than in standalone mode.</div>
    </div>

    <div class="card">
      <label>1-Click Album Style Presets (click to select · click ▶ to audition 10s ref)</label>
      <div id="album-grid" class="album-grid"></div>
      <div style="display:flex; gap:6px; flex-wrap:wrap; margin-top:8px;">
        <button type="button" class="btn-sec style-chip" data-ref="strings">Solo: Strings ref</button>
        <button type="button" class="btn-sec style-chip" data-ref="piano">Solo: Piano ref</button>
        <button type="button" class="btn-sec style-chip" data-ref="wind">Solo: Wind ref</button>
        <button type="button" class="btn-sec style-chip active" data-ref="">Text Prompt</button>
        <button type="button" class="btn-sec" id="pick-style-btn">Upload Custom Style Ref…</button>
        <input type="file" id="style-file-input" accept="audio/*" class="hidden">
      </div>
      <div class="style-upload-row">
        <input type="text" id="jam-prompt" value="intimate Thomas Newman orchestral strings and felt piano" placeholder="Describe timbre or mood…" style="flex:1; min-width:220px;">
        <span id="style-status" class="note" style="margin-top:0;"></span>
      </div>
      <audio id="audition-player" class="hidden"></audio>
    </div>

    <div class="card">
      <div class="grid">
        <div>
          <label for="jam-model">Model</label>
          <select id="jam-model"></select>
        </div>
        <div>
          <label for="jam-strength">LoRA Strength</label>
          <div class="range-row">
            <input type="range" id="jam-strength" min="0" max="2" step="0.05" value="0.75">
            <span id="jam-strength-val" class="range-val">0.75</span>
          </div>
          <div id="jam-strength-note" class="note"></div>
        </div>
      </div>

      <div class="grid" style="margin-top:14px;">
        <div>
          <label for="jam-role">Role</label>
          <select id="jam-role">
            <option value="other">other (strings / piano / wind / perc)</option>
            <option value="bass">bass</option>
            <option value="drums">drums</option>
            <option value="bass+other">bass+other</option>
            <option value="drums+other">drums+other</option>
            <option value="bass+drums">bass+drums</option>
            <option value="bass+drums+other">bass+drums+other</option>
          </select>
        </div>
        <div>
          <label>Selected Style Target</label>
          <div id="selected-style-pill" class="note" style="margin-top:8px; color:var(--text);">Text prompt</div>
        </div>
      </div>

      <div class="grid-3" style="margin-top:14px;">
        <div>
          <label for="jam-seconds">Seconds</label>
          <input type="number" id="jam-seconds" min="2" max="32" step="1" value="8">
        </div>
        <div>
          <label for="jam-temp">Temperature</label>
          <input type="number" id="jam-temp" min="0.2" max="1.6" step="0.05" value="1.0">
        </div>
        <div>
          <label for="jam-seed">Seed</label>
          <input type="number" id="jam-seed" min="0" max="99999" step="1" value="0">
        </div>
      </div>

      <div class="actions-bar">
        <button id="jam-go" class="btn">Generate Accompaniment</button>
        <span id="jam-status" class="status"></span>
      </div>
      <div id="jam-error" class="note err"></div>
      <div id="jam-result" class="hidden"></div>
    </div>
  </section>

  <!-- TAB 2: COMPOSE -->
  <section id="tab-compose" class="hidden">
    <div class="card">
      <div class="note" style="margin-top:0; margin-bottom:12px;">
        Theory-locked D minor score (<b>Harbor Glass</b>): synthesizes felt piano + upright bass guide, then orchestrates Newman strings, pitched percussion, and optional chamber woodwind purely in MLX.
      </div>
      <div class="grid">
        <div>
          <label for="cmp-model">Model</label>
          <select id="cmp-model"></select>
        </div>
        <div>
          <label for="cmp-strength">LoRA Strength</label>
          <div class="range-row">
            <input type="range" id="cmp-strength" min="0" max="2" step="0.05" value="0.85">
            <span id="cmp-strength-val" class="range-val">0.85</span>
          </div>
          <div id="cmp-strength-note" class="note"></div>
        </div>
      </div>
      <div class="grid-3" style="margin-top:14px;">
        <div>
          <label for="cmp-bars">Bars (4/4)</label>
          <input type="number" id="cmp-bars" min="4" max="16" step="1" value="8">
        </div>
        <div>
          <label for="cmp-bpm">BPM</label>
          <input type="number" id="cmp-bpm" min="60" max="120" step="1" value="88">
        </div>
        <div>
          <label for="cmp-seed">Seed</label>
          <input type="number" id="cmp-seed" min="0" max="99999" step="1" value="101">
        </div>
      </div>
      <div style="margin-top:12px;" class="grid">
        <div>
          <label for="cmp-album">Album Style Preset (optional)</label>
          <select id="cmp-album">
            <option value="">Default (Good German solo strings)</option>
          </select>
        </div>
        <div style="display:flex; align-items:flex-end; padding-bottom:6px;">
          <label style="display:flex; align-items:center; gap:8px; color:var(--text); cursor:pointer; margin:0;">
            <input type="checkbox" id="cmp-wind">
            Include soft woodwind layer (optional, off by default)
          </label>
        </div>
      </div>
      <div class="actions-bar">
        <button id="cmp-go" class="btn">Compose Piece</button>
        <span id="cmp-status" class="status"></span>
      </div>
      <div id="cmp-error" class="note err"></div>
      <div id="cmp-result" class="hidden"></div>
    </div>
  </section>

  <div class="card">
    <label style="margin-bottom:8px;">Recent Renders</label>
    <div id="recent-list" class="note">None yet.</div>
  </div>
</div>

<script>
const state = {
  models: [],
  refs: [],
  albums: [],
  uploadId: null,
  inputRef: "felt_chords",
  styleMode: "prompt",
  styleRef: "",
  styleUploadId: null,
  playingBtn: null,
};

const $ = (id) => document.getElementById(id);

function syncStrengthUI(selectId, sliderId, noteId) {
  const name = $(selectId).value;
  const info = state.models.find(m => m.name === name);
  const slider = $(sliderId);
  const note = $(noteId);
  if (info && info.mode === "merged") {
    slider.disabled = true;
    note.textContent = `Merged model (baked strength ${info.merged_strength ?? "1.0"}); switch to live model for slider.`;
  } else if (info && info.mode === "base") {
    slider.disabled = true;
    note.textContent = "Base mrt3_base model (no LoRA).";
  } else {
    slider.disabled = false;
    note.textContent = "0.00 = stock mrt3_base · 0.75–1.00 = Thomas Newman · >1.0 = stronger";
  }
}

function renderRecent(items) {
  const el = $("recent-list");
  if (!items || !items.length) { el.textContent = "None yet."; return; }
  el.innerHTML = items.map(r => {
    const url = r.mix_url || r.stem_url;
    const label = r.kind === "compose"
      ? `Compose · ${r.bars} bars @ ${r.bpm} BPM · ${r.model}`
      : `Jam · ${r.model} (${r.strength}) · ${r.role} · ${r.duration_sec}s`;
    return `<div class="recent-item">
      <span>${label}</span>
      <span><a class="btn-sec" href="${url}" target="_blank">Open WAV</a></span>
    </div>`;
  }).join("");
}

function clearStyleActive() {
  document.querySelectorAll(".style-chip").forEach(b => b.classList.remove("active"));
  document.querySelectorAll(".album-card").forEach(c => c.classList.remove("active"));
}

function updateSelectedStyleUI(label) {
  $("selected-style-pill").textContent = label;
  $("jam-prompt").disabled = state.styleMode !== "prompt";
}

function stopAudition() {
  const ap = $("audition-player");
  ap.pause();
  ap.currentTime = 0;
  if (state.playingBtn) {
    state.playingBtn.textContent = "▶ 10s";
    state.playingBtn.classList.remove("playing");
    state.playingBtn = null;
  }
}

function renderAlbums(albums) {
  const grid = $("album-grid");
  const sel = $("cmp-album");
  if (!albums || !albums.length) {
    grid.innerHTML = `<div class="note">No album presets found under newman_refs/albums/.</div>`;
    return;
  }
  grid.innerHTML = albums.map(a => `
    <div class="album-card" data-slug="${a.slug}" role="button" tabindex="0">
      <div>
        <div class="album-title">${a.title}</div>
        <div class="album-vibe">${a.vibe}</div>
      </div>
      <div class="album-foot">
        <span class="note" style="margin:0;">${a.source_mode === "original" ? "pure score" : "no-vocal stems"}</span>
        <button type="button" class="play-mini" data-url="${a.preview_url}">▶ 10s</button>
      </div>
    </div>
  `).join("");
  sel.innerHTML = `<option value="">Default (Good German solo strings)</option>` +
    albums.map(a => `<option value="${a.slug}">${a.title}</option>`).join("");

  grid.querySelectorAll(".album-card").forEach(card => {
    card.addEventListener("click", (e) => {
      if (e.target.closest(".play-mini")) return;
      const slug = card.dataset.slug;
      const info = state.albums.find(x => x.slug === slug);
      clearStyleActive();
      card.classList.add("active");
      state.styleMode = "ref";
      state.styleRef = slug;
      state.styleUploadId = null;
      if (info && info.default_role) $("jam-role").value = info.default_role;
      $("style-status").textContent = "";
      updateSelectedStyleUI(`Album: ${info ? info.title : slug}`);
    });
  });

  grid.querySelectorAll(".play-mini").forEach(btn => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const ap = $("audition-player");
      if (state.playingBtn === btn) { stopAudition(); return; }
      stopAudition();
      ap.src = btn.dataset.url;
      ap.play().catch(() => {});
      btn.textContent = "■ Stop";
      btn.classList.add("playing");
      state.playingBtn = btn;
      ap.onended = () => stopAudition();
    });
  });
}

async function loadInfo() {
  const res = await fetch("/api/info");
  const data = await res.json();
  state.models = data.models || [];
  state.refs = data.refs || [];
  state.albums = data.albums || [];
  $("env-badge").textContent = `${data.device} · MLX ${data.mlx_version}`;

  for (const selId of ["jam-model", "cmp-model"]) {
    const sel = $(selId);
    sel.innerHTML = state.models.map(m => {
      const tag = m.name === "thomas_newman_4bit"
        ? "live · lower fidelity than merged"
        : (m.mode === "merged" ? "merged · best quality" : m.mode);
      return `<option value="${m.name}">${m.name} [${tag}]</option>`;
    }).join("");
  }
  const preferred = state.models.some(m => m.name === "thomas_newman_merged_4bit")
    ? "thomas_newman_merged_4bit"
    : (state.models.length ? state.models[0].name : "");
  if (preferred) {
    $("jam-model").value = preferred;
    $("cmp-model").value = preferred;
  }
  syncStrengthUI("jam-model", "jam-strength", "jam-strength-note");
  syncStrengthUI("cmp-model", "cmp-strength", "cmp-strength-note");

  // Disable ref chips not installed
  document.querySelectorAll(".style-chip").forEach(btn => {
    const ref = btn.dataset.ref;
    if (ref && !state.refs.includes(ref)) {
      btn.disabled = true;
      btn.title = `No ${ref} ref installed under newman_refs/`;
    }
  });
  if (!state.refs.includes("piano")) $("use-sample-btn").disabled = true;
  renderAlbums(state.albums);
  renderRecent(data.recent || []);
}

// Tabs
document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const t = btn.dataset.tab;
    $("tab-jam").classList.toggle("hidden", t !== "jam");
    $("tab-compose").classList.toggle("hidden", t !== "compose");
  });
});

$("jam-model").addEventListener("change", () => syncStrengthUI("jam-model", "jam-strength", "jam-strength-note"));
$("cmp-model").addEventListener("change", () => syncStrengthUI("cmp-model", "cmp-strength", "cmp-strength-note"));
$("jam-strength").addEventListener("input", (e) => $("jam-strength-val").textContent = Number(e.target.value).toFixed(2));
$("cmp-strength").addEventListener("input", (e) => $("cmp-strength-val").textContent = Number(e.target.value).toFixed(2));

document.querySelectorAll(".style-chip").forEach(btn => {
  btn.addEventListener("click", () => {
    clearStyleActive();
    btn.classList.add("active");
    const ref = btn.dataset.ref;
    state.styleUploadId = null;
    if (ref) {
      state.styleMode = "ref";
      state.styleRef = ref;
      updateSelectedStyleUI(`Solo ref: ${ref}`);
    } else {
      state.styleMode = "prompt";
      state.styleRef = "";
      updateSelectedStyleUI("Text prompt");
    }
    $("style-status").textContent = "";
  });
});

$("pick-style-btn").addEventListener("click", () => $("style-file-input").click());
$("style-file-input").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  $("style-status").textContent = `Uploading style ref ${f.name}…`;
  try {
    const res = await fetch(`/api/upload?filename=${encodeURIComponent(f.name)}`, {
      method: "POST",
      body: f,
      headers: {"Content-Type": "application/octet-stream"},
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Style upload failed");
    clearStyleActive();
    state.styleMode = "upload";
    state.styleRef = "";
    state.styleUploadId = data.upload_id;
    $("style-status").textContent = `Custom style: ${data.filename} (${data.duration_sec}s)`;
    updateSelectedStyleUI(`Custom ref: ${data.filename}`);
  } catch (err) {
    $("style-status").textContent = err.message;
  }
});

// Upload handling
async function uploadFile(file) {
  $("upload-status").textContent = `Uploading ${file.name}…`;
  const res = await fetch(`/api/upload?filename=${encodeURIComponent(file.name)}`, {
    method: "POST",
    body: file,
    headers: {"Content-Type": "application/octet-stream"},
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Upload failed");
  clearInputButtons();
  state.uploadId = data.upload_id;
  state.inputRef = null;
  $("drop-label").textContent = `Selected input: ${data.filename}`;
  $("upload-status").textContent = data.duration_sec
    ? `Ready (${data.duration_sec}s decoded).`
    : `Uploaded ${data.filename}.`;
}

const dropzone = $("dropzone");
["dragenter", "dragover"].forEach(ev => dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach(ev => dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", async (e) => {
  const f = e.dataTransfer.files[0];
  if (f) try { await uploadFile(f); } catch (err) { $("upload-status").textContent = err.message; }
});
$("pick-file-btn").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (f) try { await uploadFile(f); } catch (err) { $("upload-status").textContent = err.message; }
});
function clearInputButtons() {
  for (const id of ["use-chords-btn", "use-sample-btn", "clear-input-btn"]) {
    const el = $(id);
    if (el) el.classList.remove("active");
  }
}

$("use-chords-btn").addEventListener("click", () => {
  clearInputButtons();
  $("use-chords-btn").classList.add("active");
  state.uploadId = null;
  state.inputRef = "felt_chords";
  $("drop-label").innerHTML = "Selected input: <b>Built-in Felt Piano &amp; Bass Chords (D minor @ 88 BPM)</b>";
  $("upload-status").textContent = "Accompanying warm synthesized felt piano + bass chords.";
});
$("use-sample-btn").addEventListener("click", () => {
  clearInputButtons();
  $("use-sample-btn").classList.add("active");
  state.uploadId = null;
  state.inputRef = "piano";
  $("drop-label").textContent = "Selected input: Sample Newman Solo Piano (looped)";
  $("upload-status").textContent = "Using curated Newman piano reference as accompaniment guide.";
});
$("clear-input-btn").addEventListener("click", () => {
  clearInputButtons();
  $("clear-input-btn").classList.add("active");
  state.uploadId = null;
  state.inputRef = null;
  $("drop-label").textContent = "Standalone mode (no input audio)";
  $("upload-status").textContent = "Warning: A2A models can sound choppy without an input audio guide.";
});

function playerBlock(title, url, extra = "") {
  return `<div class="player-box">
    <div class="player-head">
      <span class="player-title">${title}</span>
      <span><a class="btn-sec" href="${url}" download>Download</a></span>
    </div>
    <audio controls preload="metadata" src="${url}"></audio>
    ${extra}
  </div>`;
}

// Generate
$("jam-go").addEventListener("click", async () => {
  $("jam-error").textContent = "";
  $("jam-go").disabled = true;
  $("jam-status").textContent = "Generating on GPU/Metal… (first load takes ~5–15s)";
  try {
    const body = {
      model: $("jam-model").value,
      strength: Number($("jam-strength").value),
      role: $("jam-role").value,
      style_mode: state.styleMode,
      style_ref: state.styleRef || null,
      style_upload_id: state.styleUploadId || null,
      prompt: $("jam-prompt").value,
      seconds: Number($("jam-seconds").value),
      temperature: Number($("jam-temp").value),
      seed: Number($("jam-seed").value),
      upload_id: state.uploadId,
      input_ref: state.inputRef,
    };
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    const r = await res.json();
    if (!res.ok) throw new Error(r.error || "Generation failed");
    const html = [
      r.mix_url ? playerBlock("Mix (Input + Newman Layer)", r.mix_url) : "",
      playerBlock("Isolated Generated Stem", r.stem_url),
      `<div class="stats">
        <span>Speed: <b>${r.ms_per_frame} ms/frame</b> (${r.rt_ratio}x vs 40 ms)</span>
        <span>Peak: <b>${r.peak}</b></span>
        <span>RMS: <b>${r.rms_db} dBFS</b></span>
        <span>Active: <b>${r.active_pct}%</b></span>
        <span>Strength: <b>${r.strength}</b></span>
      </div>`,
    ].join("");
    $("jam-result").innerHTML = html;
    $("jam-result").classList.remove("hidden");
    $("jam-status").textContent = `Done in ${r.elapsed_sec}s.`;
    loadInfo();
  } catch (err) {
    $("jam-error").textContent = err.message;
    $("jam-status").textContent = "";
  } finally {
    $("jam-go").disabled = false;
  }
});

// Compose
$("cmp-go").addEventListener("click", async () => {
  $("cmp-error").textContent = "";
  $("cmp-go").disabled = true;
  $("cmp-status").textContent = "Composing multi-stem piece… (can take 30–120s)";
  try {
    const body = {
      model: $("cmp-model").value,
      strength: Number($("cmp-strength").value),
      bars: Number($("cmp-bars").value),
      bpm: Number($("cmp-bpm").value),
      seed: Number($("cmp-seed").value),
      with_wind: $("cmp-wind").checked,
      album_style: $("cmp-album").value || null,
    };
    const res = await fetch("/api/compose", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    const r = await res.json();
    if (!res.ok) throw new Error(r.error || "Compose failed");
    const parts = [playerBlock("Master Mix", r.mix_url)];
    if (r.midi_url) {
      parts.push(`<div style="margin-top:8px;"><a class="btn-sec" href="${r.midi_url}" download>Download score.mid</a></div>`);
    }
    for (const s of r.stems) {
      parts.push(playerBlock(`${s.name} (peak ${s.peak}, rms ${s.rms_db} dBFS)`, s.url));
    }
    parts.push(`<div class="stats">
      <span>Duration: <b>${r.duration_sec}s</b></span>
      <span>Avg Speed: <b>${r.ms_per_frame} ms/frame</b> (${r.rt_ratio}x vs 40 ms)</span>
      <span>Mix Peak: <b>${r.mix_stats.peak}</b></span>
      <span>Mix RMS: <b>${r.mix_stats.rms_db} dBFS</b></span>
    </div>`);
    $("cmp-result").innerHTML = parts.join("");
    $("cmp-result").classList.remove("hidden");
    $("cmp-status").textContent = "Done.";
    loadInfo();
  } catch (err) {
    $("cmp-error").textContent = err.message;
    $("cmp-status").textContent = "";
  } finally {
    $("cmp-go").disabled = false;
  }
});

loadInfo().catch(err => { $("env-badge").textContent = "API Error"; console.error(err); });
</script>
</body>
</html>
"""


class NewmanHandler(BaseHTTPRequestHandler):
  def log_message(self, fmt: str, *args) -> None:
    print(f"[web_newman] {self.address_string()} - {fmt % args}", flush=True)

  def _send_json(self, code: int, obj: dict) -> None:
    body = json.dumps(obj).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(body)

  def _serve_file_range(self, path: Path) -> None:
    size = path.stat().st_size
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    range_hdr = self.headers.get("Range")
    if range_hdr and range_hdr.startswith("bytes="):
      spec = range_hdr[len("bytes="):].split(",", 1)[0].strip()
      m = re.match(r"^(\d*)-(\d*)$", spec)
      if m:
        s_str, e_str = m.groups()
        if s_str == "" and e_str == "":
          self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
          return
        start = int(s_str) if s_str else max(0, size - int(e_str))
        end = int(e_str) if (e_str and s_str) else size - 1
        end = min(end, size - 1)
        if start > end or start >= size:
          self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
          self.send_header("Content-Range", f"bytes */{size}")
          self.end_headers()
          return
        length = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with path.open("rb") as f:
          f.seek(start)
          rem = length
          while rem > 0:
            chunk = f.read(min(65536, rem))
            if not chunk:
              break
            self.wfile.write(chunk)
            rem -= len(chunk)
        return

    self.send_response(HTTPStatus.OK)
    self.send_header("Content-Type", ctype)
    self.send_header("Accept-Ranges", "bytes")
    self.send_header("Content-Length", str(size))
    self.end_headers()
    with path.open("rb") as f:
      while True:
        chunk = f.read(65536)
        if not chunk:
          break
        self.wfile.write(chunk)

  def do_GET(self) -> None:
    parsed = urllib.parse.urlparse(self.path)
    route = parsed.path

    if route in ("/", "/index.html"):
      body = INDEX_HTML.encode("utf-8")
      self.send_response(HTTPStatus.OK)
      self.send_header("Content-Type", "text/html; charset=utf-8")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
      return

    if route == "/api/info":
      def _info():
        import mlx.core as mx
        return {
            "device": str(mx.default_device()),
            "mlx_version": mx.__version__,
            "loaded_model": _CACHE["model_name"],
            "models": _discover_models(),
            "refs": _available_refs(),
            "albums": _available_albums(),
            "recent": _recent_renders(),
        }
      self._send_json(HTTPStatus.OK, _run_on_mlx_thread(_info))
      return

    if route.startswith("/refs/"):
      rel = urllib.parse.unquote(route[len("/refs/"):])
      root = _refs_root()
      target = (root / rel).resolve()
      if not target.is_relative_to(root) or not target.is_file():
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Ref not found"})
        return
      self._serve_file_range(target)
      return

    if route.startswith("/renders/"):
      rel = urllib.parse.unquote(route[len("/renders/"):])
      target = (RENDERS_DIR / rel).resolve()
      if not target.is_relative_to(RENDERS_DIR) or not target.is_file():
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
        return
      self._serve_file_range(target)
      return

    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

  def do_POST(self) -> None:
    parsed = urllib.parse.urlparse(self.path)
    route = parsed.path
    clen = int(self.headers.get("Content-Length") or "0")

    try:
      if route == "/api/upload":
        if clen <= 0 or clen > MAX_UPLOAD_BYTES:
          self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid upload size ({clen} bytes)"})
          return
        qs = urllib.parse.parse_qs(parsed.query)
        raw_name = (qs.get("filename") or ["upload.wav"])[0]
        safe_name = _safe_filename(raw_name)
        upload_id = f"{uuid.uuid4().hex[:8]}_{safe_name}"
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOADS_DIR / upload_id
        data = self.rfile.read(clen)
        dest.write_bytes(data)
        dur = None
        try:
          w = PN.load_audio_48k(dest)
          dur = round(len(w) / PN.SR, 2)
        except Exception as exc:
          dest.unlink(missing_ok=True)
          self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unsupported audio file: {exc}"})
          return
        self._send_json(HTTPStatus.OK, {"upload_id": upload_id, "filename": safe_name, "duration_sec": dur})
        return

      if route in ("/api/generate", "/api/compose"):
        raw = self.rfile.read(clen) if clen > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        fn = _run_generate if route == "/api/generate" else _run_compose
        result = _run_on_mlx_thread(fn, payload)
        self._send_json(HTTPStatus.OK, result)
        return

      self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})
    except Exception as exc:
      self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--host", default="127.0.0.1")
  p.add_argument("--port", type=int, default=7865)
  p.add_argument("--open", action="store_true", help="Open the browser automatically on startup")
  a = p.parse_args()

  RENDERS_DIR.mkdir(parents=True, exist_ok=True)
  url = f"http://{a.host}:{a.port}"
  srv = ThreadingHTTPServer((a.host, a.port), NewmanHandler)
  print(f"Newman RT3 Studio running at {url} (Ctrl+C to stop)", flush=True)
  if a.open:
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
  try:
    srv.serve_forever()
  except KeyboardInterrupt:
    print("\nShutting down.", flush=True)
  finally:
    srv.server_close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

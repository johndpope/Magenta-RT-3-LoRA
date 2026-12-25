#!/usr/bin/env python3
"""Build a resumable Thomas Newman SheetSage2 ABC corpus + harmony idiom profile (GPU 0 ComfyUI).

Also writes `ace_flash_lora_spec.json` documenting AceFlashLoRA compatibility for 5090 training.
Never touches GPU 1 (RTX 5090). Always calls POST /free on exit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import requests

SH_REPO = Path("/home/johndpope/Documents/GitHub/song-harness")
REMIXER_REPO = Path("/home/johndpope/Documents/GitHub/ComfyUI-ABC-Remixer")
sys.path.insert(0, str(SH_REPO))
sys.path.insert(0, str(REMIXER_REPO))

from core.parser import parse_abc  # noqa: E402
from song_harness.ace_lab import AceClient, sheetsage_abc_graph, ui_text  # noqa: E402

NEWMAN_ROOT = Path("/home/johndpope/Documents/GitHub/Newman")
OUT_ROOT = Path("/home/johndpope/Documents/Magenta/magenta-rt-v3/newman_abc_corpus")
COMFY_URL = "http://192.168.1.123:8188"
VAL_ALBUMS = {
    "Shawshank Redemption - Thomas Newman",
    "Road To Perdition - Thomas Newman",
}
SKIP_ALBUMS = {
    "Lost Boys Soundtrack - Thomas Newman",
    "Less Than Zero Original Score - Thomas Newman",
    "__pycache__",
}


def free_comfy_vram() -> None:
  try:
    r = requests.post(
        f"{COMFY_URL}/free",
        json={"unload_models": True, "free_memory": True},
        timeout=15,
    )
    print(f"ComfyUI /free -> HTTP {r.status_code}", flush=True)
  except Exception as exc:
    print(f"WARN: /free failed: {exc}", flush=True)


def vocals_rms_db(mp3_path: Path, start_s: float = 0.0, dur_s: float = 45.0) -> float:
  proc = subprocess.run(
      [
          "ffmpeg", "-v", "error", "-ss", f"{start_s:.2f}", "-t", f"{dur_s:.2f}",
          "-i", str(mp3_path), "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
      ],
      capture_output=True,
  )
  if proc.returncode != 0 or not proc.stdout:
    return -120.0
  arr = np.frombuffer(proc.stdout, dtype=np.float32)
  r = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
  return 20.0 * np.log10(max(r, 1e-6))


def probe_duration(mp3_path: Path) -> float:
  proc = subprocess.run(
      ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp3_path)],
      capture_output=True, text=True,
  )
  try:
    return float(proc.stdout.strip())
  except Exception:
    return 0.0


def extract_slice(mp3_path: Path, start_s: float, dur_s: float, out_wav: Path) -> None:
  subprocess.check_call([
      "ffmpeg", "-y", "-v", "error",
      "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
      "-i", str(mp3_path), "-ar", "48000", "-ac", "2", str(out_wav),
  ])


def slugify(text: str) -> str:
  return "".join(c if c.isalnum() else "_" for c in text).strip("_")[:80]


def discover_candidates(per_album: int, limit: int) -> list[dict]:
  # Prioritize iconic Newman albums first, then alphabetical
  priority = [
      "Shawshank Redemption - Thomas Newman",
      "Road To Perdition - Thomas Newman",
      "American Beauty OST",
      "Finding Nemo - Thomas Newman",
      "WALL-E - Thomas Newman",
      "Meet Joe Black - Thomas Newman (1998)",
      "Green Mile - Thomas Newman",
      "Little Children - Thomas Newman",
      "Lemony Snicket's A Series Of Unfortunate Events - Thomas Newman",
      "Scent of a Woman - Thomas Newman",
      "Thomas.Newman.-.The.Judge.OST.(2014)",
      "In The Bedroom - Thomas Newman",
  ]
  all_albums = sorted([d.name for d in NEWMAN_ROOT.iterdir() if d.is_dir() and d.name not in SKIP_ALBUMS])
  ordered = [a for a in priority if a in all_albums] + [a for a in all_albums if a not in priority]

  out = []
  for album in ordered:
    adir = NEWMAN_ROOT / album
    tracks = sorted([t for t in adir.iterdir() if t.is_dir() and (t / "original.mp3").is_file()])
    picked = 0
    for td in tracks:
      dur = probe_duration(td / "original.mp3")
      if dur < 50.0:
        continue
      start_s = min(max(10.0, dur * 0.25), max(0.0, dur - 46.0))
      voc_p = td / "vocals.mp3"
      vdb = vocals_rms_db(voc_p, start_s, 45.0) if voc_p.is_file() else -120.0
      if vdb > -38.0:
        continue
      out.append({
          "album": album,
          "track": td.name,
          "split": "val" if album in VAL_ALBUMS else "train",
          "mp3": str(td / "original.mp3"),
          "start_sec": round(start_s, 2),
          "dur_sec": 45.0,
          "vocals_db": round(vdb, 2),
      })
      picked += 1
      if per_album > 0 and picked >= per_album:
        break
      if limit > 0 and len(out) >= limit:
        return out
    if limit > 0 and len(out) >= limit:
      return out
  return out


def chord_label(c) -> str:
  names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
  return f"{names[c.root_pc % 12]}{c.quality}"


def build_harmony_profile(manifest_rows: list[dict]) -> dict:
  keys = Counter()
  modes = Counter()
  qualities = Counter()
  bigrams = Counter()
  bpms = []
  note_counts = []
  chord_counts = []
  for row in manifest_rows:
    abc_p = Path(row["abc_path"])
    if not abc_p.is_file():
      continue
    ast = parse_abc(abc_p.read_text(encoding="utf-8"))
    k = ast.initial_key.raw_str
    keys[k] += 1
    modes[ast.initial_key.mode] += 1
    bpms.append(round(float(ast.bpm), 1))
    note_counts.append(len(ast.vocal_notes) + len(ast.ins_notes))
    chord_counts.append(len(ast.chords))
    clabels = [chord_label(c) for c in ast.chords]
    for c in ast.chords:
      qualities[c.quality or "maj"] += 1
    for a, b in zip(clabels, clabels[1:]):
      if a != b:
        bigrams[f"{a} -> {b}"] += 1
  total_q = max(1, sum(qualities.values()))
  return {
      "tracks": len(manifest_rows),
      "train_tracks": sum(1 for r in manifest_rows if r.get("split") == "train"),
      "val_tracks": sum(1 for r in manifest_rows if r.get("split") == "val"),
      "bpm_stats": {
          "min": min(bpms) if bpms else 0.0,
          "median": round(float(np.median(bpms)), 1) if bpms else 0.0,
          "max": max(bpms) if bpms else 0.0,
      },
      "avg_notes_per_45s": round(float(np.mean(note_counts)), 1) if note_counts else 0.0,
      "avg_chords_per_45s": round(float(np.mean(chord_counts)), 1) if chord_counts else 0.0,
      "modes": dict(modes.most_common()),
      "top_keys": dict(keys.most_common(12)),
      "chord_quality_shares": {k: round(v / total_q, 4) for k, v in qualities.most_common(12)},
      "top_chord_transitions": [[k, v] for k, v in bigrams.most_common(15)],
      "val_albums": sorted(VAL_ALBUMS),
  }


def write_lora_spec(out_root: Path) -> None:
  ckpt = Path("/run/media/johndpope/2TB/ComfyUI/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors")
  loras_dir = Path("/run/media/johndpope/2TB/ComfyUI/models/loras/ace_music_flash")
  spec = {
      "target_node": "AceFlashLoRA",
      "adapter_dir": str(loras_dir),
      "adapter_dir_exists": loras_dir.is_dir(),
      "supported_linear_prefixes": ["diffusion_model.*", "lm.*"],
      "supported_tensor_naming": ["<prefix>.lora_A.weight / .lora_B.weight", "<prefix>.lora_down.weight / .lora_up.weight"],
      "chain_limit": 4,
      "separate_strength_controls": {"dit": "diffusion_model.* (default 1.0, -2..2)", "lm": "lm.* (default 1.0, -2..2)"},
      "installed_inference_checkpoint": {
          "path": str(ckpt),
          "exists": ckpt.is_file(),
          "size_gb": round(ckpt.stat().st_size / 1e9, 2) if ckpt.is_file() else 0.0,
          "dtype": "int8_convrot (inference-only quantized; keep BF16 base for LoRA training)",
      },
      "recommended_5090_training_plan": {
          "base_weights": "ACE-Music/ACE-Music-V1-Flash BF16 checkpoint (~10.5 GB VRAM weights, fits RTX 5090 32 GB)",
          "train_dataset": str(out_root / "manifest.jsonl"),
          "val_holdout_albums": sorted(VAL_ALBUMS),
          "conditioning_pair": "(SheetSage2 ABC score + caption='Thomas Newman orchestral film score...') -> 48 kHz stereo audio",
          "note": "Start training only when comfyui-5090.service is idle (30.5/32 GB currently in use).",
      },
  }
  (out_root / "ace_flash_lora_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--per-album", type=int, default=2, help="Max instrumental tracks per album (0 = all)")
  p.add_argument("--limit", type=int, default=24, help="Total tracks cap (0 = all)")
  p.add_argument("--out", type=Path, default=OUT_ROOT)
  p.add_argument("--free-after", action="store_true", help="Call POST /free on exit (off by default due to ComfyUI 0.48.1 unload race)")
  a = p.parse_args()

  scores_dir = a.out / "scores"
  scores_dir.mkdir(parents=True, exist_ok=True)
  manifest_path = a.out / "manifest.jsonl"

  done_keys = set()
  rows = []
  if manifest_path.is_file():
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
      if line.strip():
        r = json.loads(line)
        rows.append(r)
        done_keys.add(f"{r['album']}::{r['track']}")

  candidates = discover_candidates(a.per_album, a.limit)
  print(f"Discovered {len(candidates)} pure-score candidates ({len(done_keys)} already transcribed)", flush=True)
  client = AceClient(url=COMFY_URL)
  if not client.alive():
    raise RuntimeError(f"ComfyUI not reachable at {COMFY_URL}")

  try:
    with tempfile.TemporaryDirectory(prefix="newman_abc_") as td:
      tmp_wav = Path(td) / "slice.wav"
      for i, cand in enumerate(candidates, 1):
        key = f"{cand['album']}::{cand['track']}"
        if key in done_keys:
          continue
        extract_slice(Path(cand["mp3"]), cand["start_sec"], cand["dur_sec"], tmp_wav)
        up_name = client.upload(tmp_wav, name=f"newman_ss_{i}.wav")
        t0 = time.time()
        out = client.run(sheetsage_abc_graph(up_name, mode="full"), timeout=180.0)
        abc = ui_text(out.get("outputs", out), "4")
        ast = parse_abc(abc)
        n_notes = len(ast.vocal_notes) + len(ast.ins_notes)
        slug = f"{slugify(cand['album'])}__{slugify(cand['track'])}"
        abc_path = scores_dir / f"{slug}.abc"
        abc_path.write_text(abc, encoding="utf-8")
        row = {
            **cand,
            "slug": slug,
            "abc_path": str(abc_path),
            "key": ast.initial_key.raw_str,
            "mode": ast.initial_key.mode,
            "bpm": round(float(ast.bpm), 1),
            "measures": len(ast.measures),
            "chords": len(ast.chords),
            "notes": n_notes,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        rows.append(row)
        done_keys.add(key)
        with manifest_path.open("a", encoding="utf-8") as mf:
          mf.write(json.dumps(row) + "\n")
        print(
            f"[{i:2d}/{len(candidates)}] ({row['split']:5s}) {cand['album'][:28]:28s} | "
            f"{row['key']:4s} {row['bpm']:5.1f}bpm notes={n_notes:3d} chords={row['chords']:2d} ({row['elapsed_sec']:.1f}s)",
            flush=True,
        )
  finally:
    if a.free_after:
      free_comfy_vram()

  profile = build_harmony_profile(rows)
  (a.out / "newman_harmony_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
  write_lora_spec(a.out)
  print("\nHarmony profile:", json.dumps(profile, indent=2), flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

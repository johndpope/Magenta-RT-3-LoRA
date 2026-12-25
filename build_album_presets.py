#!/usr/bin/env python3
"""Extract 12 pure-score 10-second Thomas Newman album style presets from separated stems.

Outputs 48 kHz stereo 16-bit PCM WAVs (~1.9 MB each, ~23 MB total) + albums.json into:
  ~/Documents/Magenta/magenta-rt-v3/newman_refs/albums/
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

NEWMAN_ROOT = Path("/home/johndpope/Documents/GitHub/Newman")
OUT_DIR = Path("/home/johndpope/Documents/Magenta/magenta-rt-v3/newman_refs/albums")
PROBE_SR = 16_000
OUT_SR = 48_000
WIN_S = 10.0
HOP_S = 5.0
VOCAL_MAX_DB = -38.0
MAX_TRACKS_SCAN = 14

PRESETS = [
    dict(
        slug="american_beauty_perc",
        title="American Beauty (Marimba & Tabla)",
        vibe="Plucked marimba, tabla & kinetic percussion",
        album_folder="American Beauty OST",
        stems=["pitched_perc", "drums"],
        default_role="other",
    ),
    dict(
        slug="american_beauty_piano",
        title="American Beauty (Felt Piano & Strings)",
        vibe="Subtle intimate felt piano & warm sustained bed",
        album_folder="American Beauty OST",
        stems=["piano", "strings"],
        default_role="other",
    ),
    dict(
        slug="road_to_perdition",
        title="Road to Perdition (Strings & Piano)",
        vibe="Noir orchestral strings, elegiac piano",
        album_folder="Road To Perdition - Thomas Newman",
        stems=["strings", "piano"],
        default_role="other",
    ),
    dict(
        slug="shawshank",
        title="Shawshank Redemption (Warm Strings & Piano)",
        vibe="Hopeful pastoral strings & gentle piano",
        album_folder="Shawshank Redemption - Thomas Newman",
        stems=["strings", "piano"],
        default_role="other",
    ),
    dict(
        slug="finding_nemo",
        title="Finding Nemo (Shimmering Pads & Strings)",
        vibe="Oceanic shimmering keys, celesta & airy strings",
        album_folder="Finding Nemo - Thomas Newman",
        stems=["strings", "keys", "pitched_perc"],
        default_role="other",
    ),
    dict(
        slug="wall_e",
        title="WALL-E (Ambient Synth & Orchestra)",
        vibe="Spacious sci-fi ambient pads & delicate strings",
        album_folder="WALL-E - Thomas Newman",
        stems=["strings", "keys"],
        default_role="other",
    ),
    dict(
        slug="meet_joe_black",
        title="Meet Joe Black (Lush Romantic Strings)",
        vibe="Sweeping romantic legato string ensemble",
        album_folder="Meet Joe Black - Thomas Newman (1998)",
        stems=["strings"],
        default_role="other",
    ),
    dict(
        slug="green_mile",
        title="The Green Mile (Elegy Strings & Wind)",
        vibe="Solemn chamber strings & tender woodwinds",
        album_folder="Green Mile - Thomas Newman",
        stems=["strings", "wind"],
        default_role="other",
    ),
    dict(
        slug="lemony_snicket",
        title="Lemony Snicket (Quirky Chamber & Perc)",
        vibe="Playful gothic celesta, woodwinds & pizzicato",
        album_folder="Lemony Snicket's A Series Of Unfortunate Events - Thomas Newman",
        stems=["pitched_perc", "wind", "strings"],
        default_role="other",
    ),
    dict(
        slug="little_children",
        title="Little Children (Intimate Piano Ostinato)",
        vibe="Minimalist repetitive felt piano & hush strings",
        album_folder="Little Children - Thomas Newman",
        stems=["piano", "strings"],
        default_role="other",
    ),
    dict(
        slug="scent_of_a_woman",
        title="Scent of a Woman (Warm Strings & Guitar)",
        vibe="Warm acoustic guitar, strings & woodwind colors",
        album_folder="Scent of a Woman - Thomas Newman",
        stems=["strings", "ac_guitar", "wind"],
        default_role="other",
    ),
    dict(
        slug="the_judge",
        title="The Judge (Americana Piano & Strings)",
        vibe="Earthy felt piano, acoustic guitar & Americana strings",
        album_folder="Thomas.Newman.-.The.Judge.OST.(2014)",
        stems=["piano", "strings", "ac_guitar"],
        default_role="other",
    ),
]


def rms_db(x: np.ndarray) -> float:
  if x.size == 0:
    return -120.0
  r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
  return 20.0 * np.log10(max(r, 1e-6))


def decode_probe_mono(mp3_path: Path) -> np.ndarray:
  proc = subprocess.run(
      [
          "ffmpeg", "-v", "error", "-i", str(mp3_path),
          "-ac", "1", "-ar", str(PROBE_SR), "-f", "f32le", "pipe:1",
      ],
      capture_output=True,
  )
  if proc.returncode != 0 or not proc.stdout:
    return np.zeros(0, dtype=np.float32)
  return np.frombuffer(proc.stdout, dtype=np.float32)


def extract_stereo_48k(mp3_path: Path, start_s: float, dur_s: float = WIN_S) -> np.ndarray:
  proc = subprocess.run(
      [
          "ffmpeg", "-v", "error",
          "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
          "-i", str(mp3_path),
          "-ac", "2", "-ar", str(OUT_SR), "-f", "f32le", "pipe:1",
      ],
      capture_output=True,
  )
  if proc.returncode != 0 or not proc.stdout:
    return np.zeros((0, 2), dtype=np.float32)
  arr = np.frombuffer(proc.stdout, dtype=np.float32)
  n = len(arr) // 2
  return arr[: n * 2].reshape(n, 2).copy()


def normalize_clip(x: np.ndarray, target_rms_db: float = -16.0, max_peak: float = 0.90) -> tuple[np.ndarray, float, float]:
  x = x.astype(np.float32, copy=True)
  cur_rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
  tgt_rms = 10.0 ** (target_rms_db / 20.0)
  if cur_rms > 1e-6:
    x *= tgt_rms / cur_rms
  peak = float(np.max(np.abs(x))) if x.size else 0.0
  if peak > max_peak:
    x *= max_peak / peak
  fade = min(len(x) // 8, int(0.04 * OUT_SR))
  if fade > 1:
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    x[:fade] *= ramp
    x[-fade:] *= ramp[::-1]
  return x, round(rms_db(x), 2), round(float(np.max(np.abs(x))), 4)


def pick_best_window(spec: dict, used_tracks: set[str], vocal_max_db: float = VOCAL_MAX_DB) -> dict | None:
  album_dir = NEWMAN_ROOT / spec["album_folder"]
  if not album_dir.is_dir():
    print(f"MISSING album dir: {album_dir}", file=sys.stderr)
    return None

  track_dirs = sorted([d for d in album_dir.iterdir() if d.is_dir() and (d / "original.mp3").is_file()])
  # Avoid known pop/vocal openers if needed; scan up to MAX_TRACKS_SCAN tracks with required stems
  candidates = [d for d in track_dirs if (d / "vocals.mp3").is_file() and str(d) not in used_tracks]
  # Spread across album if > MAX_TRACKS_SCAN
  if len(candidates) > MAX_TRACKS_SCAN:
    idxs = np.linspace(0, len(candidates) - 1, MAX_TRACKS_SCAN, dtype=int)
    candidates = [candidates[i] for i in sorted(set(idxs.tolist()))]

  win_n = int(round(WIN_S * PROBE_SR))
  hop_n = int(round(HOP_S * PROBE_SR))
  best = None

  for td in candidates:
    stem_arrays = []
    present = []
    for sname in spec["stems"]:
      sp = td / f"{sname}.mp3"
      if sp.is_file():
        arr = decode_probe_mono(sp)
        if arr.size >= win_n:
          stem_arrays.append(arr)
          present.append(sname)
    if not stem_arrays:
      continue
    voc = decode_probe_mono(td / "vocals.mp3")
    min_len = min([voc.size] + [a.size for a in stem_arrays])
    if min_len < win_n:
      continue

    for s0 in range(0, min_len - win_n + 1, hop_n):
      vdb = rms_db(voc[s0 : s0 + win_n])
      if vdb > vocal_max_db:
        continue
      sdbs = [rms_db(a[s0 : s0 + win_n]) for a in stem_arrays]
      # Require every requested stem (at least the primary one) to carry real musical energy
      if sdbs[0] < -32.0:
        continue
      # Balanced score: favor strong target stems + low vocals + avoid overly quiet windows
      target_score = float(np.mean(sdbs)) + 0.5 * float(min(sdbs))
      # Slight bonus for clean silence in vocals
      clean_bonus = min(10.0, max(0.0, (-38.0 - vdb) * 0.25))
      score = target_score + clean_bonus
      if best is None or score > best["score"]:
        best = {
            "score": score,
            "track_dir": td,
            "track_name": td.name,
            "start_sec": round(s0 / PROBE_SR, 2),
            "vocals_db": round(vdb, 2),
            "stem_dbs": {n: round(d, 2) for n, d in zip(present, sdbs)},
        }

  return best


def main() -> int:
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  used_tracks_per_album: dict[str, set[str]] = {}
  catalog = []

  for spec in PRESETS:
    used = used_tracks_per_album.setdefault(spec["album_folder"], set())
    best = pick_best_window(spec, used)
    if best is None:
      # Fallback: relax vocal threshold to -30 dB and sum non-vocal stems if original had bleed
      print(f"WARN [{spec['slug']}]: no window < {VOCAL_MAX_DB} dB vocals; retrying relaxed scan", flush=True)
      best = pick_best_window(spec, used, vocal_max_db=-30.0)
    if best is None:
      print(f"SKIP [{spec['slug']}]: no suitable window found", flush=True)
      continue

    td: Path = best["track_dir"]
    used.add(str(td))
    start_s = float(best["start_sec"])

    # If vocals are genuinely clean (< -38 dB), take full original score blend; else sum clean stems.
    if best["vocals_db"] <= -38.0:
      raw = extract_stereo_48k(td / "original.mp3", start_s, WIN_S)
      source_mode = "original"
    else:
      raw = np.zeros((int(OUT_SR * WIN_S), 2), dtype=np.float32)
      for st_file in sorted(td.glob("*.mp3")):
        if st_file.stem in ("original", "vocals", "sfx"):
          continue
        part = extract_stereo_48k(st_file, start_s, WIN_S)
        n = min(len(raw), len(part))
        raw[:n] += part[:n]
      source_mode = "stems_no_vocals"

    if raw.shape[0] < int(OUT_SR * 8.0):
      print(f"SKIP [{spec['slug']}]: extracted audio too short ({raw.shape[0]})", flush=True)
      continue

    clip, out_rms, out_peak = normalize_clip(raw)
    out_path = OUT_DIR / f"{spec['slug']}.wav"
    sf.write(str(out_path), clip, OUT_SR, subtype="PCM_16")

    entry = {
        "slug": spec["slug"],
        "title": spec["title"],
        "vibe": spec["vibe"],
        "album_folder": spec["album_folder"],
        "track_name": best["track_name"],
        "start_sec": start_s,
        "file": out_path.name,
        "default_role": spec["default_role"],
        "source_mode": source_mode,
        "rms_db": out_rms,
        "peak": out_peak,
        "vocals_db": best["vocals_db"],
        "stem_dbs": best["stem_dbs"],
    }
    catalog.append(entry)
    print(
        f"OK [{spec['slug']:21s}] {best['track_name']} @ {start_s:5.1f}s | "
        f"rms={out_rms:6.2f} peak={out_peak:.3f} voc={best['vocals_db']:6.2f} ({source_mode})",
        flush=True,
    )

  (OUT_DIR / "albums.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
  print(f"\nWrote {len(catalog)}/12 album presets to {OUT_DIR}", flush=True)
  return 0 if len(catalog) >= 10 else 1


if __name__ == "__main__":
  raise SystemExit(main())

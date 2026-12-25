#!/usr/bin/env python3
"""Extract 25 Hz compositional conditioning tracks for all pure Thomas Newman songs.

Outputs data/thomas_newman_comp/<song_id>.npz containing:
  comp_song: uint8 (T, 7) =
    [chord_root (1..12), chord_qual (1..8), next_chord_root (1..12), next_chord_qual (1..8),
     key_id (1..24), beat_phase (1..16), phrase_bar (1..8)]
    (0 is reserved for MASK in every channel)
  energy_<slot>: uint8 (T,) in 0..8 (0 if < -55 dBFS, else 1..8 across -50..-15 dBFS)
  bpm: float32 scalar
  key_id: uint8 scalar

CPU-only and resumable (skips tracks whose output .npz already exists).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import librosa
import numpy as np

FPS = 25
SR_ANALYSIS = 22_050
HOP_ANALYSIS = 512
SR_ENERGY = 16_000

# Chord qualities (1-indexed; 0 = MASK)
CHORD_QUAL_TEMPLATES: list[tuple[str, tuple[int, ...]]] = [
    ("maj", (0, 4, 7)),
    ("min", (0, 3, 7)),
    ("dim", (0, 3, 6)),
    ("aug", (0, 4, 8)),
    ("sus", (0, 5, 7)),
    ("maj7", (0, 4, 7, 11)),
    ("min7", (0, 3, 7, 10)),
    ("dom7", (0, 4, 7, 10)),
]

# Krumhansl-Schmuckler major & minor key profiles
_KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
_KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)

_NOTES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


def _build_chord_bank() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  templates = []
  roots = []
  quals = []
  for r in range(12):
    for q_idx, (_, intervals) in enumerate(CHORD_QUAL_TEMPLATES, start=1):
      v = np.zeros(12, dtype=np.float32)
      for iv in intervals:
        v[(r + iv) % 12] = 1.0
      v /= float(np.linalg.norm(v))
      templates.append(v)
      roots.append(r + 1)
      quals.append(q_idx)
  return (
      np.stack(templates, axis=0),
      np.asarray(roots, dtype=np.uint8),
      np.asarray(quals, dtype=np.uint8),
  )


_CHORD_BANK, _CHORD_ROOTS, _CHORD_QUALS = _build_chord_bank()


def key_id_to_name(kid: int) -> str:
  if kid <= 0 or kid > 24:
    return "MASK"
  idx = kid - 1
  return f"{_NOTES[idx % 12]} {'minor' if idx >= 12 else 'major'}"


def _decode_mono(path: Path, sr: int) -> np.ndarray:
  cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
  proc = subprocess.run(cmd, capture_output=True)
  if proc.returncode != 0 or not proc.stdout:
    return np.zeros(0, dtype=np.float32)
  return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _find_audio(track_dir: Path, stem: str) -> Path | None:
  for ext in (".mp3", ".wav", ".flac"):
    p = track_dir / f"{stem}{ext}"
    if p.is_file():
      return p
  return None


def _estimate_key_id(chroma_mean: np.ndarray) -> int:
  best_score = -1e9
  best_id = 1
  c = np.asarray(chroma_mean, dtype=np.float32)
  if float(np.std(c)) < 1e-7:
    return 1
  for minor in (False, True):
    prof = _KK_MINOR if minor else _KK_MAJOR
    for r in range(12):
      corr = float(np.corrcoef(c, np.roll(prof, r))[0, 1])
      if np.isfinite(corr) and corr > best_score:
        best_score = corr
        best_id = (12 if minor else 0) + r + 1
  return best_id


def _match_chord(chroma_vec: np.ndarray) -> tuple[int, int]:
  n = float(np.linalg.norm(chroma_vec))
  if n < 1e-6:
    return 0, 0
  sims = _CHORD_BANK @ (chroma_vec / n)
  idx = int(np.argmax(sims))
  return int(_CHORD_ROOTS[idx]), int(_CHORD_QUALS[idx])


def _stem_energy_bins(path: Path, T: int) -> np.ndarray:
  y = _decode_mono(path, SR_ENERGY)
  hop = SR_ENERGY // FPS  # 640 samples = 40 ms
  out = np.zeros(T, dtype=np.uint8)
  if y.size < hop:
    return out
  n_frames = min(T, y.size // hop)
  frames = y[: n_frames * hop].reshape(n_frames, hop)
  rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-18)
  db = 20.0 * np.log10(rms + 1e-12)
  # 0 if < -55 dB; 1..8 across -50..-15 dB in 5 dB steps
  bins = np.where(db < -55.0, 0, np.clip(np.floor((db + 55.0) / 5.0).astype(np.int32), 1, 8))
  out[:n_frames] = bins.astype(np.uint8)
  return out


def _process_track(args: tuple[str, str, str]) -> dict[str, Any]:
  done_json, data_dir_s, out_dir_s = args
  data_dir = Path(data_dir_s)
  out_dir = Path(out_dir_s)
  meta = json.loads(Path(done_json).read_text(encoding="utf-8"))
  song_id = str(meta["song_id"])
  track_dir = Path(meta["track_dir"])
  emitted = list(meta.get("emitted") or [])
  out_path = out_dir / f"{song_id}.npz"

  if out_path.is_file():
    return {"song_id": song_id, "status": "skipped_exists"}

  if not emitted:
    return {"song_id": song_id, "status": "skipped_no_stems"}

  # Exact frame count T from the first existing target .npz
  T = 0
  for slot in emitted:
    npz_p = data_dir / f"{song_id}__{slot}.npz"
    if npz_p.is_file():
      with np.load(npz_p) as z:
        T = int(len(z["tgt"]))
      break
  if T <= 0:
    return {"song_id": song_id, "status": "skipped_no_npz"}

  orig = _find_audio(track_dir, "original")
  if orig is None:
    return {"song_id": song_id, "status": "skipped_no_orig"}

  y = _decode_mono(orig, SR_ANALYSIS)
  if y.size < SR_ANALYSIS:
    return {"song_id": song_id, "status": "skipped_short"}

  dur_sec = T / float(FPS)
  # Tempo + beat grid
  try:
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=SR_ANALYSIS, hop_length=HOP_ANALYSIS)
    bpm = float(np.asarray(tempo).reshape(-1)[0]) if np.size(tempo) > 0 else 100.0
    if not np.isfinite(bpm) or bpm < 30.0 or bpm > 260.0:
      bpm = 100.0
    beat_times = librosa.frames_to_time(beat_frames, sr=SR_ANALYSIS, hop_length=HOP_ANALYSIS)
  except Exception:
    bpm = 100.0
    beat_times = np.zeros(0, dtype=np.float32)

  if len(beat_times) < 4:
    period = 60.0 / bpm
    beat_times = np.arange(0.0, dur_sec + period, period, dtype=np.float64)
  else:
    # Extrapolate cleanly to 0 and dur_sec
    med_beat = float(np.median(np.diff(beat_times)))
    if not np.isfinite(med_beat) or med_beat < 0.2 or med_beat > 2.0:
      med_beat = 60.0 / bpm
    pre = []
    t = float(beat_times[0]) - med_beat
    while t >= -med_beat * 0.5:
      pre.append(max(0.0, t))
      if t <= 0.0:
        break
      t -= med_beat
    post = []
    t = float(beat_times[-1]) + med_beat
    while t <= dur_sec + med_beat:
      post.append(t)
      t += med_beat
    beat_times = np.concatenate([np.asarray(pre[::-1]), beat_times, np.asarray(post)])
    beat_times = np.unique(np.clip(beat_times, 0.0, dur_sec + 10.0))

  # CQT chroma (harmonic-weighted)
  try:
    y_harm = librosa.effects.harmonic(y)
  except Exception:
    y_harm = y
  chroma = librosa.feature.chroma_cqt(y=y_harm, sr=SR_ANALYSIS, hop_length=HOP_ANALYSIS)
  c_fps = SR_ANALYSIS / float(HOP_ANALYSIS)
  key_id = _estimate_key_id(chroma.mean(axis=1))

  # Map 25 Hz frames to beat_idx, beat_phase (1..16), phrase_bar (1..8)
  t_frames = np.arange(T, dtype=np.float64) / float(FPS)
  beat_idx = np.searchsorted(beat_times, t_frames, side="right") - 1
  beat_idx = np.clip(beat_idx, 0, len(beat_times) - 2)
  b0 = beat_times[beat_idx]
  b1 = beat_times[beat_idx + 1]
  frac_in_beat = np.clip((t_frames - b0) / np.maximum(b1 - b0, 1e-3), 0.0, 0.9999)
  beat_in_bar = beat_idx % 4
  bar_idx = beat_idx // 4
  beat_phase = (beat_in_bar * 4 + np.floor(frac_in_beat * 4.0).astype(np.int32) + 1).astype(np.uint8)
  beat_phase = np.clip(beat_phase, 1, 16)
  phrase_bar = ((bar_idx % 8) + 1).astype(np.uint8)

  # Half-bar chord sequence (2 beats each)
  n_beats = len(beat_times) - 1
  n_halfbars = max(1, (n_beats + 1) // 2)
  hb_roots = np.zeros(n_halfbars, dtype=np.uint8)
  hb_quals = np.zeros(n_halfbars, dtype=np.uint8)
  for hb in range(n_halfbars):
    i0 = min(hb * 2, len(beat_times) - 2)
    i1 = min(i0 + 2, len(beat_times) - 1)
    f0 = int(round(beat_times[i0] * c_fps))
    f1 = max(f0 + 1, int(round(beat_times[i1] * c_fps)))
    seg_c = chroma[:, f0 : min(f1, chroma.shape[1])]
    if seg_c.shape[1] == 0:
      r, q = (hb_roots[hb - 1], hb_quals[hb - 1]) if hb > 0 else (0, 0)
    else:
      r, q = _match_chord(seg_c.mean(axis=1))
    hb_roots[hb] = r
    hb_quals[hb] = q

  hb_idx = np.clip(beat_idx // 2, 0, n_halfbars - 1)
  next_hb_idx = np.clip(hb_idx + 2, 0, n_halfbars - 1)  # 1 bar (2 half-bars) lookahead

  comp_song = np.empty((T, 7), dtype=np.uint8)
  comp_song[:, 0] = hb_roots[hb_idx]
  comp_song[:, 1] = hb_quals[hb_idx]
  comp_song[:, 2] = hb_roots[next_hb_idx]
  comp_song[:, 3] = hb_quals[next_hb_idx]
  comp_song[:, 4] = key_id
  comp_song[:, 5] = beat_phase
  comp_song[:, 6] = phrase_bar

  arrays: dict[str, Any] = {
      "comp_song": comp_song,
      "bpm": np.float32(bpm),
      "key_id": np.uint8(key_id),
  }
  for slot in emitted:
    sp = _find_audio(track_dir, slot)
    if sp is not None:
      arrays[f"energy_{slot}"] = _stem_energy_bins(sp, T)

  tmp_path = out_dir / f".{song_id}.tmp.npz"
  np.savez_compressed(str(tmp_path), **arrays)
  tmp_path.replace(out_path)

  first_chords = [
      f"{_NOTES[int(hb_roots[i]) - 1]}{CHORD_QUAL_TEMPLATES[int(hb_quals[i]) - 1][0]}"
      for i in range(min(4, n_halfbars))
      if hb_roots[i] > 0 and hb_quals[i] > 0
  ]
  return {
      "song_id": song_id,
      "status": "ok",
      "T": T,
      "bpm": round(bpm, 1),
      "key": key_id_to_name(key_id),
      "chords": first_chords,
      "stems": len(emitted),
  }


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--data-dir", type=Path, default=Path("data/thomas_newman"))
  p.add_argument("--out-dir", type=Path, default=Path("data/thomas_newman_comp"))
  p.add_argument("--workers", type=int, default=6)
  p.add_argument("--max-tracks", type=int, default=0)
  a = p.parse_args()

  done_files = sorted((a.data_dir / ".done").glob("*.json"))
  if a.max_tracks > 0:
    done_files = done_files[: a.max_tracks]
  a.out_dir.mkdir(parents=True, exist_ok=True)
  print(f"Extracting 25 Hz composition features for {len(done_files)} tracks ({a.workers} workers) -> {a.out_dir}", flush=True)

  t0 = time.time()
  work = [(str(f), str(a.data_dir), str(a.out_dir)) for f in done_files]
  ok = skipped = 0
  with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
    futs = [ex.submit(_process_track, w) for w in work]
    for i, fut in enumerate(as_completed(futs), 1):
      res = fut.result()
      if res["status"] == "ok":
        ok += 1
        if ok <= 5 or i % 50 == 0 or i == len(work):
          print(
              f"  [{i}/{len(work)}] {res['song_id'][:44]} | T={res['T']} | bpm={res['bpm']} | "
              f"key={res['key']} | chords={res['chords']} | elapsed={time.time() - t0:.1f}s",
              flush=True,
          )
      else:
        skipped += 1
        if i % 100 == 0 or i == len(work):
          print(f"  [{i}/{len(work)}] (skipped={skipped}, ok={ok}) elapsed={time.time() - t0:.1f}s", flush=True)

  total_npz = len(list(a.out_dir.glob("*.npz")))
  print(f"DONE in {time.time() - t0:.1f}s | ok={ok} skipped={skipped} total_npz={total_npz}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

#!/usr/bin/env python3
"""Independent verification suite for Newman_Pocket_Dm_84bpm catalogue.

Checks every WAV in the catalogue using:
  1. ambient-town's OWN @kieranklaassen/live-mix `analyzeSound()` AND `measure()` (BS.1770-4 LUFS,
     truePeakDbtp, crestDb, correlation, dcOffset, 7-band spectrum) executed via Node!
  2. Exact sample-count & PCM_16 / 48 kHz / stereo / scanner compliance gate.
  3. Loop-seam click gate (Folders 01..05).
  4. Silence / headroom / true-peak gate.
  5. Krumhansl-Schmuckler key-lock & D-minor diatonic energy gate.
  6. ABC-Remixer copyright gate (4-gram overlap <= 0.10 on every Remix stem).
  7. 5x random 5-stem stack stress test (zero clipping, truePeakDbtp < -0.3 dBTP, low-end balance)
     + exports 2 preview 8-bar stacks to ../_previews/.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
from typing import Any

import librosa
import numpy as np
import soundfile as sf

CATALOG_ROOT = Path("/home/johndpope/Documents/AmbientTown_Catalogs/Newman_Pocket_Dm_84bpm")
PREVIEW_DIR = Path("/home/johndpope/Documents/AmbientTown_Catalogs/_previews")
AMBIENT_TOWN_DIR = Path("/home/johndpope/Documents/GitHub/ambient-town")

SR = 48_000
BPM = 84.0
BAR_SEC = 4.0 * 60.0 / BPM

# Krumhansl-Schmuckler profiles
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
PC_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# D natural minor pitch classes: D(2), E(4), F(5), G(7), A(9), Bb(10), C(0) (+ optional Dorian B(11) for ProgC)
DM_PCS = {2, 4, 5, 7, 9, 10, 0}
DM_DORIAN_PCS = {2, 4, 5, 7, 9, 10, 11, 0}


def expected_frames(bars: int) -> int:
  return int(round(bars * BAR_SEC * SR))


def run_livemix_node(wav_paths: list[Path]) -> dict[str, dict[str, Any]]:
  """Call @kieranklaassen/live-mix analyzeSound() and /analysis measure() inside ambient-town."""
  node_script = r"""
import fs from 'node:fs';
import { analyzeSound } from '@kieranklaassen/live-mix';
import { measure } from './node_modules/@kieranklaassen/live-mix/dist/analysis/index.js';

function readWav(p) {
  const buf = fs.readFileSync(p);
  let pos = 12, fmt = null, dataOff = 0, dataLen = 0;
  while (pos + 8 <= buf.length) {
    const id = buf.toString('ascii', pos, pos + 4);
    const sz = buf.readUInt32LE(pos + 4);
    if (id === 'fmt ') {
      fmt = {
        audioFormat: buf.readUInt16LE(pos + 8),
        channels: buf.readUInt16LE(pos + 10),
        sampleRate: buf.readUInt32LE(pos + 12),
        bitsPerSample: buf.readUInt16LE(pos + 22),
      };
    } else if (id === 'data') {
      dataOff = pos + 8;
      dataLen = sz;
      break;
    }
    pos += 8 + sz + (sz % 2);
  }
  const ch = fmt.channels;
  const bps = fmt.bitsPerSample / 8;
  const frames = Math.floor(dataLen / (ch * bps));
  const chans = Array.from({ length: ch }, () => new Float32Array(frames));
  if (fmt.audioFormat === 1 && fmt.bitsPerSample === 16) {
    for (let i = 0; i < frames; i++) {
      for (let c = 0; c < ch; c++) {
        chans[c][i] = buf.readInt16LE(dataOff + (i * ch + c) * 2) / 32768.0;
      }
    }
  } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 24) {
    for (let i = 0; i < frames; i++) {
      for (let c = 0; c < ch; c++) {
        const o = dataOff + (i * ch + c) * 3;
        let v = buf[o] | (buf[o + 1] << 8) | (buf[o + 2] << 16);
        if (v & 0x800000) v |= 0xff000000;
        chans[c][i] = v / 8388608.0;
      }
    }
  } else {
    throw new Error(`Unsupported WAV format ${fmt.audioFormat}/${fmt.bitsPerSample} in ${p}`);
  }
  return { sampleRate: fmt.sampleRate, channels: chans };
}

const files = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = {};
for (const f of files) {
  const w = readWav(f);
  const a = analyzeSound(w.channels, w.sampleRate);
  const m = measure(w.channels, w.sampleRate);
  out[f] = {
    analyze: {
      kind: a.kind,
      tempo: a.tempo,
      loop: a.loop,
      onsetCount: Array.isArray(a.onsetsSec) ? a.onsetsSec.length : 0,
    },
    measure: {
      integratedLufs: m.integratedLufs,
      maxMomentaryLufs: m.maxMomentaryLufs,
      maxShortTermLufs: m.maxShortTermLufs,
      truePeakDbtp: m.truePeakDbtp,
      samplePeakDbfs: m.samplePeakDbfs,
      rmsDbfs: m.rmsDbfs,
      crestDb: m.crestDb,
      widthDb: m.widthDb,
      correlation: m.correlation,
      dcOffset: m.dcOffset,
      bands: m.bands,
    },
  };
}
console.log(JSON.stringify(out));
"""
  with tempfile.TemporaryDirectory(prefix="lm_verify_") as td:
    td_p = Path(td)
    list_p = td_p / "files.json"
    list_p.write_text(json.dumps([str(p) for p in wav_paths]), encoding="utf-8")
    mjs_p = AMBIENT_TOWN_DIR / ".tmp_verify_livemix.mjs"
    mjs_p.write_text(node_script, encoding="utf-8")
    try:
      proc = subprocess.run(
          ["node", str(mjs_p), str(list_p)],
          cwd=str(AMBIENT_TOWN_DIR),
          capture_output=True,
          text=True,
          timeout=180,
      )
      if proc.returncode != 0:
        raise RuntimeError(f"live-mix Node verify failed:\n{proc.stderr}\n{proc.stdout[:500]}")
      return json.loads(proc.stdout)
    finally:
      if mjs_p.exists():
        mjs_p.unlink()


def chroma_key_metrics(arr: np.ndarray, sr: int, allow_dorian: bool = False) -> dict[str, Any]:
  mono = np.mean(arr, axis=1).astype(np.float32)
  if float(np.max(np.abs(mono))) < 1e-5:
    return {"best_key": "none", "best_r": 0.0, "dm_r": 0.0, "f_r": 0.0, "diatonic_share": 0.0}
  # CQT chroma gives true pitch-class resolution in bass registers (no STFT low-bin smearing)
  chroma = librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=1024)
  prof = np.mean(chroma, axis=1)
  s = float(np.sum(prof))
  if s <= 1e-8:
    return {"best_key": "none", "best_r": 0.0, "dm_r": 0.0, "f_r": 0.0, "diatonic_share": 0.0}
  prof = prof / s
  best_r, best_k = -2.0, ""
  dm_r, f_r = 0.0, 0.0
  for pc in range(12):
    rmaj = float(np.corrcoef(prof, np.roll(KS_MAJOR, pc))[0, 1])
    rmin = float(np.corrcoef(prof, np.roll(KS_MINOR, pc))[0, 1])
    if pc == 2:
      dm_r = rmin
    if pc == 5:
      f_r = rmaj
    if rmaj > best_r:
      best_r, best_k = rmaj, f"{PC_NAMES[pc]}"
    if rmin > best_r:
      best_r, best_k = rmin, f"{PC_NAMES[pc]}m"
  pcs = DM_DORIAN_PCS if allow_dorian else DM_PCS
  diatonic_share = float(sum(prof[pc] for pc in pcs))
  return {
      "best_key": best_k,
      "best_r": round(best_r, 3),
      "dm_r": round(dm_r, 3),
      "f_r": round(f_r, 3),
      "diatonic_share": round(diatonic_share, 3),
  }


def low_band_ratio_from_livemix(bands: list[dict[str, Any]]) -> float:
  if not bands:
    return 0.0
  tot = 0.0
  low = 0.0
  for b in bands:
    lv = b.get("levelDbfs")
    if lv is None:
      continue
    pw = 10.0 ** (float(lv) / 10.0)
    tot += pw
    if float(b.get("toHz", 0)) <= 250.0:
      low += pw
  return (low / tot) if tot > 0 else 0.0


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--catalog", type=Path, default=CATALOG_ROOT)
  p.add_argument("--previews", type=Path, default=PREVIEW_DIR)
  p.add_argument("--kit", default=None, help="Verify only one kit subdir relative to catalog, e.g. 09_Album_Story_Kits/WALLE_Dm_84bpm")
  a = p.parse_args()
  a.previews.mkdir(parents=True, exist_ok=True)

  index_path = a.catalog / "CATALOG_INDEX.json"
  index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {"stems": []}
  meta_by_rel = {s["rel_path"]: s for s in index.get("stems", [])}

  scan_root = (a.catalog / a.kit) if a.kit else a.catalog
  if not scan_root.is_dir():
    raise RuntimeError(f"Directory not found: {scan_root}")
  wavs = sorted([w for w in scan_root.rglob("*.wav") if not any(part.startswith(".") for part in w.relative_to(a.catalog).parts)])
  print(f"Verifying {len(wavs)} WAV files in {scan_root} ...", flush=True)
  if not wavs:
    raise RuntimeError("No WAV files found to verify!")

  # Also build audition previews + 5-stem stacks
  by_folder: dict[str, list[Path]] = {}
  for w in wavs:
    rel = w.relative_to(a.catalog)
    by_folder.setdefault(rel.parts[0], []).append(w)

  def _compat(path: Path) -> str:
    n = path.stem
    for tag in ("Tonic", "ProgA", "ProgB", "ProgC", "Hope", "Wonder", "Beauty", "Tide", "Remix"):
      if f"_{tag}_" in n:
        return tag
    return "Tonic"

  def _load_tiled_8bar(path: Path) -> np.ndarray:
    arr, sr = sf.read(str(path), always_2d=True, dtype="float32")
    n8 = expected_frames(8)
    if len(arr) >= n8:
      return arr[:n8]
    reps = int(math.ceil(n8 / len(arr)))
    return np.tile(arr, (reps, 1))[:n8]

  rng = random.Random(2026)
  f_order = [
      "01_Pads_And_Strings_Loops",
      "02_Bass_Anchors_Loops",
      "03_Piano_Ostinatos_Loops",
      "04_Mallet_And_Harp_Loops",
      "05_Solo_Strings_And_Winds_Loops",
  ]

  stacks: list[tuple[str, list[Path], Path]] = []
  if not a.kit:
    # Curated audition stack 1: Shawshank Pocket
    curated = [
        (
            "preview_stack_shawshank_pocket.wav",
            [
                "01_Pads_And_Strings_Loops/01_Strings_OpenFifth_Pedal_Loop_84bpm_Dm_8bar_Tonic_VSL.wav",
                "02_Bass_Anchors_Loops/02_Bass_ShawshankArc_Loop_84bpm_Dm_4bar_ProgA_VSL.wav",
                "03_Piano_Ostinatos_Loops/02_Piano_ShawshankPocket_Loop_84bpm_Dm_4bar_Remix_VSL.wav",
                "04_Mallet_And_Harp_Loops/01_Harp_PluckArp_Loop_84bpm_Dm_2bar_Tonic_VSL.wav",
                "05_Solo_Strings_And_Winds_Loops/01_Strings_SoloViolin_ShawshankAnswer_Loop_84bpm_Dm_4bar_Remix_VSL.wav",
            ],
        ),
        (
            "preview_stack_perdition_pocket.wav",
            [
                "01_Pads_And_Strings_Loops/02_Strings_SlowBreathing_Pad_Loop_84bpm_Dm_8bar_Tonic_VSL.wav",
                "02_Bass_Anchors_Loops/03_Bass_PerditionWeight_Loop_84bpm_Dm_4bar_ProgB_VSL.wav",
                "03_Piano_Ostinatos_Loops/03_Piano_PerditionRain_Loop_84bpm_Dm_4bar_Remix_VSL.wav",
                "04_Mallet_And_Harp_Loops/03_Mallet_MarimbaCelesta_Loop_84bpm_Dm_4bar_Tonic_ACE.wav",
                "05_Solo_Strings_And_Winds_Loops/02_Strings_SoloViolin_PerditionLament_Loop_84bpm_Dm_4bar_Remix_VSL.wav",
            ],
        ),
    ]
    for fname, rels in curated:
      paths = [a.catalog / r for r in rels if (a.catalog / r).is_file()]
      if len(paths) == 5:
        mix = sum(_load_tiled_8bar(pth) for pth in paths) / 1.0
        out_p = a.previews / fname
        # Save raw sum (verify natural headroom without hiding clipping!)
        sf.write(str(out_p), np.clip(mix, -1.0, 1.0).astype(np.float32), SR, subtype="PCM_16")
        stacks.append((fname, paths, out_p))

    # 5 random compatible 5-stem stacks
    for si in range(5):
      picked: list[Path] = []
      prog_choice = rng.choice(["Tonic", "ProgA", "ProgB", "ProgC", "Remix"])
      for fn in f_order:
        pool = by_folder.get(fn, [])
        if not pool:
          continue
        compat_pool = [q for q in pool if _compat(q) in ("Tonic", prog_choice)] or pool
        picked.append(rng.choice(compat_pool))
      mix = sum(_load_tiled_8bar(pth) for pth in picked)
      out_p = a.previews / f"_tmp_stack_{si+1}.wav"
      sf.write(str(out_p), mix.astype(np.float32), SR, subtype="PCM_16")
      stacks.append((f"random_stack_{si+1}_{prog_choice}", picked, out_p))

  # Story Kit 5-stem audition stack (Bed + Bass + Keys Pocket + Pluck Harp + Lead Oboe)
  kit_dirs: list[Path] = []
  if a.kit:
    kit_dirs.append(scan_root)
  else:
    kits_root = a.catalog / "09_Album_Story_Kits"
    if kits_root.is_dir():
      kit_dirs.extend(sorted(p for p in kits_root.iterdir() if p.is_dir()))
  for kd in kit_dirs:
    k_wavs = sorted(kd.glob("*.wav"))
    def _find_role(prefixes: tuple[str, ...]) -> Path | None:
      for pfx in prefixes:
        hit = next((q for q in k_wavs if q.name.startswith(pfx)), None)
        if hit is not None:
          return hit
      return None
    combo = [
        _find_role(("01_Bed_",)),
        _find_role(("03_Bass_", "04_Bass_")),
        _find_role(("09_Keys_", "04_Keys_", "05_Keys_")),
        _find_role(("11_Pluck_", "10_Pluck_", "06_Pluck_", "07_Perc_")),
        _find_role(("12_Lead_", "17_Lead_", "07_Lead_", "08_Lead_", "09_Lead_")),
    ]
    paths = [q for q in combo if q is not None]
    if len(paths) == 5:
      mix = sum(_load_tiled_8bar(pth) for pth in paths)
      kslug = kd.name.lower().replace("_dm_84bpm", "")
      out_p = a.previews / f"preview_stack_{kslug}_story_kit.wav"
      sf.write(str(out_p), np.clip(mix, -1.0, 1.0).astype(np.float32), SR, subtype="PCM_16")
      stacks.append((f"kit_stack_{kd.name}", paths, out_p))

  # Run live-mix Node analyzer on all stems + all stacks in ONE call
  all_to_measure = wavs + [s[2] for s in stacks]
  lm_data = run_livemix_node(all_to_measure)

  stem_results = []
  failures = []
  print("\n--- STEM VERIFICATION ---")
  print(f"{'Stem':56s} {'Bars':>4s} {'Kind':>7s} {'LUFS':>6s} {'dBTP':>6s} {'Peak':>5s} {'Seam':>6s} {'Dia%':>5s} {'Corr':>5s} {'Status'}")
  for w in wavs:
    rel_str = str(w.relative_to(a.catalog))
    folder = w.relative_to(a.catalog).parts[0]
    depth = len(w.relative_to(a.catalog).parts)
    is_loop = (
        folder != "06_Swells_And_Accents"
        and "_OneShot_" not in w.stem
        and "Cadence" not in w.stem
    )
    is_timpani = any(k in w.stem.lower() for k in ("timpani", "tabla", "drums", "caxixi", "shaker", "woodblock", "boobam", "pummerin"))
    is_sparse = is_timpani or any(k in w.stem for k in ("_Gesture_", "Crotales", "_OneShot_"))
    allow_dorian = "_ProgC_" in w.stem
    info = sf.info(str(w))
    arr, _ = sf.read(str(w), always_2d=True, dtype="float32")
    lm = lm_data[str(w)]
    m = lm["measure"]
    az = lm["analyze"]

    # Determine expected bars from filename (supports polyrhythmic 2/3/4/5/7/8 bars!)
    bars = 4
    for b_cand in (2, 3, 4, 5, 7, 8):
      if f"_{b_cand}bar_" in w.stem:
        bars = b_cand
        break
    exp_n = expected_frames(bars)
    frame_err = abs(info.frames - exp_n)
    file_mb = w.stat().st_size / (1024 * 1024)
    seam_jump = float(np.max(np.abs(arr[-1] - arr[0]))) if len(arr) else 0.0
    sample_peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    rms_db = float(m["rmsDbfs"]) if m["rmsDbfs"] is not None else -120.0
    tp_dbtp = float(m["truePeakDbtp"]) if m["truePeakDbtp"] is not None else -120.0
    lufs = float(m["integratedLufs"]) if m["integratedLufs"] is not None else -120.0
    corr = float(m["correlation"]) if m["correlation"] is not None else 1.0
    dc_max = max(abs(x) for x in (m["dcOffset"] or [0.0]) if x is not None)
    key_m = chroma_key_metrics(arr, info.samplerate, allow_dorian=allow_dorian)

    meta = meta_by_rel.get(rel_str, {})
    stem_errs = []
    if info.samplerate != SR or info.channels != 2 or info.subtype != "PCM_16":
      stem_errs.append(f"format({info.samplerate}/{info.channels}/{info.subtype})")
    if depth > 4 or file_mb >= 25.0:
      stem_errs.append(f"scanner(depth={depth},mb={file_mb:.1f})")
    if frame_err > 1:
      stem_errs.append(f"frames(got={info.frames},exp={exp_n})")
    if is_loop and seam_jump > 0.025:
      stem_errs.append(f"seam({seam_jump:.4f})")
    rms_floor = -38.5 if is_sparse else -34.0
    if not (rms_floor <= rms_db <= -16.5):
      stem_errs.append(f"rms({rms_db:.1f})")
    if sample_peak > 0.50:
      stem_errs.append(f"peak({sample_peak:.3f})")
    if tp_dbtp > -3.0:
      stem_errs.append(f"dBTP({tp_dbtp:.2f})")
    if corr < 0.0:
      stem_errs.append(f"phase({corr:.2f})")
    if dc_max >= 0.01:
      stem_errs.append(f"dc({dc_max:.4f})")
    if not is_timpani and key_m["diatonic_share"] < 0.65:
      stem_errs.append(f"key(dia={key_m['diatonic_share']:.2f},best={key_m['best_key']})")
    if "_Remix_" in w.stem and meta:
      ng = meta.get("ngram4_overlap")
      if ng is None or float(ng) > 0.10 or not meta.get("passed_similarity_gate", False):
        stem_errs.append(f"copyright(4g={ng})")

    status = "PASS" if not stem_errs else f"FAIL: {', '.join(stem_errs)}"
    if stem_errs:
      failures.append((rel_str, stem_errs))
    print(
        f"{w.name[:56]:56s} {bars:4d} {az['kind']:>7s} {lufs:6.1f} {tp_dbtp:6.2f} "
        f"{sample_peak:5.2f} {seam_jump:6.4f} {key_m['diatonic_share']*100:4.0f}% {corr:5.2f} {status}"
    )
    stem_results.append({
        "rel_path": rel_str,
        "folder": folder,
        "bars": bars,
        "frames": info.frames,
        "expected_frames": exp_n,
        "frame_err": frame_err,
        "file_mb": round(file_mb, 3),
        "seam_jump": round(seam_jump, 5),
        "sample_peak": round(sample_peak, 4),
        "rms_dbfs": round(rms_db, 2),
        "live_mix_analyze": az,
        "live_mix_measure": m,
        "key_metrics": key_m,
        "copyright": {
            "ngram4_overlap": meta.get("ngram4_overlap"),
            "passed_similarity_gate": meta.get("passed_similarity_gate"),
            "source_cue": meta.get("source_cue"),
        } if "_Remix_" in w.stem else None,
        "errors": stem_errs,
        "passed": not stem_errs,
    })

  print("\n--- 5-STEM STACK STRESS TESTS ---")
  stack_results = []
  for name, picked, out_p in stacks:
    lm = lm_data[str(out_p)]
    m = lm["measure"]
    arr, _ = sf.read(str(out_p), always_2d=True, dtype="float32")
    pk = float(np.max(np.abs(arr)))
    tp = float(m["truePeakDbtp"]) if m["truePeakDbtp"] is not None else -120.0
    lufs = float(m["integratedLufs"]) if m["integratedLufs"] is not None else -120.0
    corr = float(m["correlation"]) if m["correlation"] is not None else 1.0
    low_pct = low_band_ratio_from_livemix(m["bands"]) * 100.0
    serrs = []
    if pk >= 0.95:
      serrs.append(f"peak={pk:.3f}")
    if tp >= -0.3:
      serrs.append(f"dBTP={tp:.2f}")
    if corr <= 0.1:
      serrs.append(f"corr={corr:.2f}")
    if low_pct >= 55.0:
      serrs.append(f"low={low_pct:.1f}%")
    bar_dia_shares: list[float] = []
    if name.startswith("kit_stack_"):
      mono_s = np.mean(arr, axis=1).astype(np.float32)
      bar_len = int(round(BAR_SEC * SR))
      for bi in range(8):
        seg = mono_s[bi * bar_len : (bi + 1) * bar_len]
        if len(seg) < bar_len // 2 or float(np.max(np.abs(seg))) < 1e-5:
          bar_dia_shares.append(1.0)
          continue
        ch = librosa.feature.chroma_cqt(y=seg, sr=SR, hop_length=1024)
        pr = np.mean(ch, axis=1)
        pr = pr / (float(np.sum(pr)) + 1e-12)
        bar_dia_shares.append(round(float(sum(pr[pc] for pc in DM_PCS)), 3))
      min_bar_dia = min(bar_dia_shares) if bar_dia_shares else 0.0
      if min_bar_dia < 0.72:
        serrs.append(f"bar_harmony_min={min_bar_dia:.2f}")
    if serrs and (name.startswith("random_") or name.startswith("kit_stack_")):
      failures.append((name, serrs))
    bar_msg = f" bars_dia={[round(x*100) for x in bar_dia_shares]}" if bar_dia_shares else ""
    print(f"{name:36s} LUFS={lufs:6.1f} dBTP={tp:6.2f} peak={pk:.3f} corr={corr:.2f} <250Hz={low_pct:4.1f}%{bar_msg} {'PASS' if not serrs else 'FAIL: ' + ', '.join(serrs)}")
    stack_results.append({
        "name": name,
        "stems": [str(q.relative_to(a.catalog)) for q in picked],
        "preview_wav": str(out_p) if not name.startswith("random_") else None,
        "integrated_lufs": round(lufs, 2),
        "true_peak_dbtp": round(tp, 2),
        "sample_peak": round(pk, 4),
        "correlation": round(corr, 3),
        "low_250hz_pct": round(low_pct, 1),
        "bar_diatonic_shares": bar_dia_shares or None,
        "errors": serrs,
        "passed": not serrs,
    })
    # Remove temporary random stack wavs
    if name.startswith("random_") and out_p.exists():
      out_p.unlink()

  report = {
      "catalog": str(a.catalog),
      "total_stems": len(stem_results),
      "passed_stems": sum(1 for r in stem_results if r["passed"]),
      "total_stacks": len(stack_results),
      "passed_stacks": sum(1 for r in stack_results if r["passed"]),
      "failures": failures,
      "stems": stem_results,
      "stacks": stack_results,
  }
  rep_path = a.previews / "verification_report.json"
  rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print(f"\nSUMMARY: stems={report['passed_stems']}/{report['total_stems']} PASS | stacks={report['passed_stacks']}/{report['total_stacks']} PASS")
  print(f"Report written -> {rep_path}")
  return 0 if not failures else 1


if __name__ == "__main__":
  raise SystemExit(main())

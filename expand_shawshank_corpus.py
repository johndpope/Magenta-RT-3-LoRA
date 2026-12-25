#!/usr/bin/env python3
"""Transcribe ALL remaining Shawshank Redemption cues (tracks 01, 06, 11..21) via SheetSage2
on GPU 0 ComfyUI (:8188). Strictly NO POST /free call and NEVER touches GPU 1 (RTX 5090).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import build_newman_abc_corpus as C  # noqa: E402
from core.parser import parse_abc  # noqa: E402
from song_harness.ace_lab import AceClient, sheetsage_abc_graph, ui_text  # noqa: E402

SHAW_DIR = C.NEWMAN_ROOT / "Shawshank Redemption - Thomas Newman"
MANIFEST_PATH = C.OUT_ROOT / "manifest.jsonl"
SCORES_DIR = C.OUT_ROOT / "scores"


def main() -> int:
  SCORES_DIR.mkdir(parents=True, exist_ok=True)
  rows = [json.loads(ln) for ln in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
  done_keys = {f"{r['album']}::{r['track']}" for r in rows}

  client = AceClient(url=C.COMFY_URL)
  if not client.alive():
    raise RuntimeError(f"ComfyUI GPU 0 not reachable at {C.COMFY_URL}")

  tracks = sorted([t for t in SHAW_DIR.iterdir() if t.is_dir() and (t / "original.mp3").is_file()])
  print(f"Found {len(tracks)} Shawshank track folders on disk ({sum(1 for r in rows if 'shawshank' in r['album'].lower())} already in manifest)", flush=True)

  added = 0
  skipped = []
  with tempfile.TemporaryDirectory(prefix="shaw_ss_") as td:
    tmp_wav = Path(td) / "slice.wav"
    for td_dir in tracks:
      album = SHAW_DIR.name
      track = td_dir.name
      key = f"{album}::{track}"
      if key in done_keys:
        continue
      orig = td_dir / "original.mp3"
      dur = C.probe_duration(orig)
      if dur < 18.0:
        skipped.append((track, f"too short ({dur:.1f}s)"))
        continue
      slice_dur = min(45.0, max(16.0, dur - 2.0))
      start_s = max(0.0, (dur - slice_dur) * 0.5) if dur < 90.0 else min(max(12.0, dur * 0.25), dur - slice_dur - 1.0)
      voc_p = td_dir / "vocals.mp3"
      vdb = C.vocals_rms_db(voc_p, start_s, slice_dur) if voc_p.is_file() else -120.0
      if vdb > -26.0:
        skipped.append((track, f"vocals_db={vdb:.1f} dB"))
        continue

      C.extract_slice(orig, start_s, slice_dur, tmp_wav)
      up_name = client.upload(tmp_wav, name=f"shaw_ss_{track[:2]}.wav")
      t0 = time.time()
      out = client.run(sheetsage_abc_graph(up_name, mode="full"), timeout=180.0)
      abc = ui_text(out.get("outputs", out), "4")
      ast = parse_abc(abc)
      n_notes = len(ast.vocal_notes) + len(ast.ins_notes)
      slug = f"{C.slugify(album)}__{C.slugify(track)}"
      abc_path = SCORES_DIR / f"{slug}.abc"
      abc_path.write_text(abc, encoding="utf-8")
      row = {
          "album": album,
          "track": track,
          "split": "val",
          "mp3": str(orig),
          "start_sec": round(start_s, 2),
          "dur_sec": round(slice_dur, 2),
          "vocals_db": round(vdb, 2),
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
      added += 1
      with MANIFEST_PATH.open("a", encoding="utf-8") as mf:
        mf.write(json.dumps(row) + "\n")
      print(
          f"  [+] {track:32s} key={row['key']:4s} {row['bpm']:5.1f}bpm "
          f"notes={n_notes:3d} chords={row['chords']:2d} vdb={vdb:6.1f} ({row['elapsed_sec']:.1f}s)",
          flush=True,
      )

  print(f"\nDONE: added {added} new Shawshank cues (skipped {len(skipped)}):")
  for trk, reason in skipped:
    print(f"  [-] {trk}: {reason}")

  print("\n=== ALL SHAWSHANK CUES IN MANIFEST ===")
  shaw_rows = sorted([r for r in rows if "shawshank" in r["album"].lower()], key=lambda r: r["track"])
  for r in shaw_rows:
    abc_txt = Path(r["abc_path"]).read_text(encoding="utf-8")
    meter = next((ln[2:].strip() for ln in abc_txt.splitlines() if ln.startswith("M:")), "?")
    print(f"  {r['track']:32s} M:{meter:4s} key={r['key']:4s} {r['mode']:5s} bpm={r['bpm']:5.1f} notes={r['notes']:3d} chords={r['chords']:2d}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

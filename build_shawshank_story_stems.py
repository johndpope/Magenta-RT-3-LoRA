#!/usr/bin/env python3
"""Mint 6 missing *Shawshank Redemption* narrative stems into `07_Shawshank_Story_Stems/`
via VSL Special Edition on `m4.local` (ZERO brass/trumpet, ZERO GPU 1 use).

Adds:
  1. 01_Piano_BrooksBallad_Loop_84bpm_Dm_4bar_Remix_VSL.wav      (Steinway D, sparse open 10ths, remixed from 08 из Shawshank)
  2. 02_Strings_PizzHeartbeat_Loop_84bpm_Dm_2bar_Tonic_VSL.wav   (Cellos 8 pizzicato heartbeat)
  3. 03_Winds_SoloOboe_HopeTheme_Loop_84bpm_Dm_4bar_ProgA_VSL.wav (French Oboe I pastoral answer)
  4. 04_Strings_RooftopChorale_Loop_84bpm_Dm_8bar_Hope_VSL.wav   (Violins 14 moving Fmaj7->C/E->Dm7->Bbmaj7 chorale)
  5. 05_Strings_PacificHorizon_Loop_84bpm_Dm_8bar_Hope_VSL.wav   (Muted Violins 14 relative-major horizon glow)
  6. 06_Piano_StillWaterCadence_84bpm_Dm_4bar_Tonic_VSL.wav      (Steinway D true ending cadence fading to silence)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import build_ambient_town_catalog as B  # noqa: E402

CORPUS_MANIFEST = Path("/home/johndpope/Documents/Magenta/magenta-rt-v3/newman_abc_corpus/manifest.jsonl")
OUT_SUBDIR = "07_Shawshank_Story_Stems"

# Verified VSL patch URIs from m4.local
EXTRA_PATCHES = {
    "oboe_sus": "vol://at.co.vsl.sy.seI.ww:public/patches/12 Oboes/01 Oboe I (French)/04 OB1 sustain.vsynpatch",
    "violins14_sus": "vol://at.co.vsl.sy.seI.str:public/patches/03 Orchestral strings/01 Violins 14/04 VI-14 sustain.vsynpatch",
    "violins14_mute": "vol://at.co.vsl.sy.seI-PLUS.str:public/patches/03 Orchestral strings/01 Violins 14/52 VI-14 mute sustain.vsynpatch",
    "cello_pizz": "vol://at.co.vsl.sy.seI-PLUS.str:public/patches/03 Orchestral strings/03 Cellos 8/09 VC-8 pizz-snap.vsynpatch",
}
EXTRA_MIXER = {
    "oboe_sus": None,
    "violins14_sus": "02 Violin 1 Classic",
    "violins14_mute": "02 Violin 1 Classic",
    "cello_pizz": None,
}


def load_shawshank_08() -> dict:
  rows = [json.loads(l) for l in CORPUS_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
  hit = next((r for r in rows if "shawshank" in r["album"].lower() and "08 " in r["track"]), None)
  if not hit:
    hit = next(r for r in rows if "shawshank" in r["album"].lower())
  return hit


def build_brooks_ballad_events(ast_dm, bars: int = 4) -> list[dict]:
  """Ultra-sparse, fragile solo Steinway D ballad: wide open 10ths + <= 8 singing RH notes."""
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: (n.onset_tick, n.midi_pitch))

  # Choose the sparsest balanced 4-bar window (6..14 raw notes)
  best_sb, best_sc = 0, -1e9
  for sb in range(max(0, len(ast_dm.measures) - bars) + 1):
    b0, b1 = sb * 4.0, (sb + bars) * 4.0
    cnt = sum(1 for n in notes if b0 <= (n.onset_tick / ticks_per_beat) < b1)
    sc = -abs(cnt - 9.0) + (2.0 if cnt >= 5 else -10.0)
    if sc > best_sc:
      best_sc, best_sb = sc, sb
  t0_beats = best_sb * 4.0

  # Open 10th voicing beds: Dm(add9) | Bbmaj7 | C(add9) | Dm(add9)
  lh_bars = [
      (38, 45, 53),  # D2-A2-F3
      (34, 41, 50),  # Bb1-F2-D3
      (36, 43, 52),  # C2-G2-E3
      (38, 45, 52),  # D2-A2-E3
  ]
  events: list[dict] = []
  for bi, (r, f5, t10) in enumerate(lh_bars):
    events.append(B.ev_cc(bi * 4.0, 64, 0))
    events.append(B.ev_cc(bi * 4.0 + 0.05, 64, 114))
    events.extend(B.ev_note(bi * 4.0 + 0.00, 3.85, r, 48))
    events.extend(B.ev_note(bi * 4.0 + 0.28, 3.55, f5, 42))
    events.extend(B.ev_note(bi * 4.0 + 0.62, 3.20, t10, 40))

  kept = []
  last_on = -1.0
  for n in notes:
    nb = (n.onset_tick / ticks_per_beat) - t0_beats
    if nb < 0.4 or nb >= total_beats - 0.6:
      continue
    if nb - last_on < 1.25 or len(kept) >= 8:
      continue
    dur = max(1.6, min(total_beats - nb - 0.2, 3.2))
    p = int(n.midi_pitch)
    while p < 62:
      p += 12
    while p > 79:
      p -= 12
    p = B.snap_to_dm(p)
    kept.append((nb, dur, p))
    last_on = nb
  if len(kept) < 4:
    kept = [(1.0, 2.8, 69), (4.5, 3.0, 65), (9.0, 2.8, 64), (13.0, 2.6, 62)]
  for nb, dur, p in kept:
    events.extend(B.ev_note(nb, dur, p, 52))
  events.append(B.ev_cc(total_beats - 0.08, 64, 0))
  return B.sort_events(events)


def main() -> int:
  # Register extra VSL patches cleanly on module dicts
  B.VSL_PATCHES.update(EXTRA_PATCHES)
  B.VSL_MIXER.update(EXTRA_MIXER)

  cue08 = load_shawshank_08()
  print(f"Ballad remix seed: {cue08['album']} / {cue08['track']} ({cue08['key']}, {cue08['bpm']} BPM)", flush=True)
  ballad_ast, _, ballad_rep = B.make_remixed_dm_ast(cue08, seed=808, bars=4)
  print(f"  -> 4-gram overlap={ballad_rep.get('ngram4_overlap')}, gate={ballad_rep.get('passed_similarity_gate')}", flush=True)

  specs: list[dict] = []

  def add(name: str, patch: str, bars: int, events: list[dict], *, hpf: float | None, rms_db: float,
          is_loop: bool = True, compat: str = "Tonic", tag: str = "Purple", desc: str = "", remix_rep: dict | None = None):
    specs.append({
        "rel_path": f"{OUT_SUBDIR}/{name}",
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

  # 1. Brooks Ballad (Steinway D, sparse open 10ths, remixed from 08 из Shawshank)
  add(
      "01_Piano_BrooksBallad_Loop_84bpm_Dm_4bar_Remix_VSL.wav",
      "steinway", 4, build_brooks_ballad_events(ballad_ast, bars=4),
      hpf=35.0, rms_db=-18.5, compat="Remix", tag="Green",
      desc="VSL Steinway D fragile open-10th ballad remixed from 08 Shawshank (4-gram <= 0.10)",
      remix_rep=ballad_rep,
  )

  # 2. Orchestral Cellos Pizzicato Heartbeat (2 bars)
  ev = [B.ev_cc(0, 14, 96)]
  pizz_pat = [(0.0, 38, 56), (1.0, 45, 48), (2.0, 41, 52), (3.0, 45, 46),
              (4.0, 38, 54), (5.0, 45, 48), (6.0, 40, 50), (7.0, 45, 46)]
  for bt, p, v in pizz_pat:
    ev.extend(B.ev_note(bt, 0.45, p, v))
  add(
      "02_Strings_PizzHeartbeat_Loop_84bpm_Dm_2bar_Tonic_VSL.wav",
      "cello_pizz", 2, B.sort_events(ev),
      hpf=55.0, rms_db=-19.5, compat="Tonic", tag="Green",
      desc="VSL Cellos 8 delicate pizzicato heartbeat pulse in Dm",
  )

  # 3. Solo French Oboe I pastoral Hope motif (4 bars, fits ProgA & Fmaj7)
  ev = [B.ev_cc(0, 11, 92), B.ev_cc(0, 1, 60), B.ev_cc(0, 2, 56), B.ev_cc(0, 14, 108)]
  for i in range(16):
    ev.append(B.ev_cc(i, 11, int(76 + 30 * np.sin(np.pi * i / 16.0))))
  for bt, dur, p in [(0.5, 1.8, 69), (2.5, 1.2, 70), (4.0, 2.2, 69), (6.5, 1.3, 65),
                     (8.5, 2.0, 67), (10.7, 1.2, 69), (12.2, 1.6, 64), (14.0, 1.5, 62)]:
    ev.extend(B.ev_note(bt, dur, p, 62))
  add(
      "03_Winds_SoloOboe_HopeTheme_Loop_84bpm_Dm_4bar_ProgA_VSL.wav",
      "oboe_sus", 4, B.sort_events(ev),
      hpf=120.0, rms_db=-19.5, compat="ProgA", tag="Purple",
      desc="VSL French Oboe I warm pastoral hope theme over ProgA / Fmaj7",
  )

  # 4. Moving Orchestral String Chorale (8 bars: Fmaj7 | C/E | Dm7 | Bbmaj7 | Fmaj7 | C | Bbmaj7 | Dm(add9))
  ev = [B.ev_cc(0, 11, 78), B.ev_cc(0, 1, 56), B.ev_cc(0, 2, 52), B.ev_cc(0, 14, 112)]
  for i in range(32):
    arch = float(np.sin(np.pi * i / 31.0))
    ev.append(B.ev_cc(i, 11, int(68 + 44 * arch)))
    ev.append(B.ev_cc(i, 2, int(44 + 42 * arch)))
  chorale = [
      [53, 60, 64, 69],  # Fmaj7
      [52, 60, 67, 72],  # C/E
      [50, 60, 65, 69],  # Dm7
      [58, 62, 65, 69],  # Bbmaj7
      [53, 60, 69, 76],  # Fmaj7 (lift!)
      [55, 60, 64, 72],  # C
      [58, 62, 65, 74],  # Bbmaj7
      [50, 57, 64, 65],  # Dm(add9)
  ]
  for bi, notes_b in enumerate(chorale):
    for p in notes_b:
      ev.extend(B.ev_note(bi * 4.0, 3.92, p, 58))
  add(
      "04_Strings_RooftopChorale_Loop_84bpm_Dm_8bar_Hope_VSL.wav",
      "violins14_sus", 8, B.sort_events(ev),
      hpf=65.0, rms_db=-19.5, compat="ProgA", tag="Blue",
      desc="VSL Violins 14 moving relative-major Rooftop chorale (Fmaj7->C/E->Dm7->Bbmaj7)",
  )

  # 5. Relative-major Horizon Strings (8 bars, muted Violins 14: Fmaj7 / Cadd9 / Bbmaj7 / Fmaj7)
  ev = [B.ev_cc(0, 11, 74), B.ev_cc(0, 1, 50), B.ev_cc(0, 2, 46), B.ev_cc(0, 14, 116)]
  for i in range(32):
    sw = float(np.sin(np.pi * i / 31.0))
    ev.append(B.ev_cc(i, 11, int(64 + 28 * sw)))
  horizon = [
      [53, 60, 64, 69],  # Fmaj7 (2 bars)
      [55, 62, 64, 72],  # Cadd9 (2 bars)
      [58, 62, 65, 69],  # Bbmaj7 (2 bars)
      [53, 60, 64, 69],  # Fmaj7 (2 bars)
  ]
  for hi, notes_h in enumerate(horizon):
    for p in notes_h:
      ev.extend(B.ev_note(hi * 8.0, 7.90, p, 52))
  add(
      "05_Strings_PacificHorizon_Loop_84bpm_Dm_8bar_Hope_VSL.wav",
      "violins14_mute", 8, B.sort_events(ev),
      hpf=70.0, rms_db=-20.5, compat="Tonic", tag="Blue",
      desc="VSL Violins 14 muted Zihuatanejo horizon glow (Fmaj7->Cadd9->Bbmaj7->Fmaj7)",
  )

  # 6. True Final Ending Cadence (4 bars, single-pass, NO Loop token!)
  ev = [B.ev_cc(0.0, 64, 0), B.ev_cc(0.05, 64, 116)]
  # Bar 1: Bbmaj7
  for p, d, v in [(34, 3.85, 52), (41, 3.8, 44), (50, 3.7, 44), (69, 3.6, 48)]:
    ev.extend(B.ev_note(0.0 + (0.12 if p > 55 else 0.0), d, p, v))
  # Bar 2: C(add9)
  ev.extend([B.ev_cc(4.0, 64, 0), B.ev_cc(4.06, 64, 116)])
  for p, d, v in [(36, 3.85, 50), (43, 3.8, 42), (52, 3.7, 42), (67, 3.6, 46)]:
    ev.extend(B.ev_note(4.0 + (0.12 if p > 55 else 0.0), d, p, v))
  # Bar 3–4: Wide open Dm(add9) ringing gently to silence
  ev.extend([B.ev_cc(8.0, 64, 0), B.ev_cc(8.06, 64, 127)])
  for idx, (p, v) in enumerate([(38, 52), (45, 44), (50, 42), (64, 44), (65, 40), (69, 44)]):
    ev.extend(B.ev_note(8.0 + idx * 0.14, 7.2 - idx * 0.12, p, v))
  ev.append(B.ev_cc(15.6, 64, 0))
  add(
      "06_Piano_StillWaterCadence_84bpm_Dm_4bar_Tonic_VSL.wav",
      "steinway", 4, B.sort_events(ev),
      hpf=35.0, rms_db=-20.0, is_loop=False, compat="Tonic", tag="Yellow",
      desc="VSL Steinway D true ending cadence Bbmaj7->Cadd9->Dm(add9) fading to silence",
  )

  # Render via VSL batch on m4.local
  new_meta = B.render_vsl_batch(specs, B.CATALOG_ROOT)

  # Merge into CATALOG_INDEX.json + README.md + apply_mac_tags.sh
  idx_p = B.CATALOG_ROOT / "CATALOG_INDEX.json"
  idx = json.loads(idx_p.read_text(encoding="utf-8"))
  new_rels = {m["rel_path"] for m in new_meta}
  merged = [s for s in idx["stems"] if s["rel_path"] not in new_rels] + new_meta
  cues = {
      k: {"album": v["album"], "track": v["track"], "key": v.get("orig_key", "Dm"), "bpm": v.get("orig_bpm", B.BPM)}
      for k, v in idx.get("source_cues_remixed", {}).items()
  }
  cues["shawshank_ballad"] = {"album": cue08["album"], "track": cue08["track"], "key": cue08["key"], "bpm": cue08["bpm"]}
  B.write_docs(B.CATALOG_ROOT, merged, cues)
  print(f"\nDONE: added {len(new_meta)} story stems -> catalogue now has {len(merged)} stems!")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

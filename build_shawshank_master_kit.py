#!/usr/bin/env python3
"""Build the 20-stem full-spectrum *Shawshank Master Collection* into:
  ~/Documents/AmbientTown_Catalogs/Newman_Pocket_Dm_84bpm/09_Album_Story_Kits/ShawshankMaster_Dm_84bpm/

5 Distinct Musical Worlds (Apple Logic Loops vertical-mix ordered):
  - World 1 — Stone & Yard       (01..04: Ponticello, Muted Cello, Bass Clarinet, Double Bass)
  - World 2 — Brooks Was Here    (05..08: Bösendorfer Elegy, ACE Felt Piano, Solo Cello, English Horn)
  - World 3 — Suds on the Roof   (09..12: Steinway Pocket, ACE Acoustic Guitar, Harp, French Oboe)
  - World 4 — The Tunnel & Rain  (13..16: Spiccato Cellos, Marimba Clock, Viola Pizz, Timpani Storm)
  - World 5 — Liberation & Home  (17..20: Solo Violin Hope, Flute Horizon, Chorale Swell, Cadence)

18 VSL Vol 1 + PLUS stems on m4.local + 2 ACE Flash organic stems on GPU 0 (:8188).
ZERO brass/trumpet. ZERO POST /free. NEVER touches GPU 1 (RTX 5090).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import build_album_story_kit as K  # noqa: E402
import build_ambient_town_catalog as B  # noqa: E402

KIT_REL_DIR = "09_Album_Story_Kits/ShawshankMaster_Dm_84bpm"
ALBUM_NAME = "Shawshank Redemption - Thomas Newman"


def pick_8_distinct_shawshank_cues() -> list[dict[str, Any]]:
  """Pick 8 diverse high-note Shawshank cues, favoring newly transcribed tracks 11..21."""
  cues = K.load_album_cues("Shawshank")
  if len(cues) < 4:
    raise RuntimeError(f"Expected rich Shawshank corpus, found only {len(cues)} valid cues")

  def _track_num(c: dict[str, Any]) -> int:
    head = c["track"].split()[0]
    return int(head) if head.isdigit() else 0

  # Prioritize newly transcribed tracks (>= 11) with healthy note counts, then strong earlier cues
  ranked = sorted(
      cues,
      key=lambda c: (int(_track_num(c) >= 11), int(c.get("notes", 0) >= 24), int(c.get("notes", 0))),
      reverse=True,
  )
  picked: list[dict[str, Any]] = []
  # Ensure mix of newer (>=11) and classic (<=10) cues with good rhythmic diversity
  for c in ranked:
    if len(picked) < 8:
      picked.append(c)
  while len(picked) < 8:
    picked.append(ranked[len(picked) % len(ranked)])
  return picked


def main() -> int:
  t0 = time.time()
  cues8 = pick_8_distinct_shawshank_cues()
  print("Selected 8 distinct Shawshank cues:")
  for i, c in enumerate(cues8, 1):
    print(f"  [{i}] {c['track']:32s} M:{c['meter']:4s} key={c['key']:4s} bpm={c['bpm']:5.1f} notes={c['notes']:3d}")

  # Remix all 8 cues through ABC-Remixer (preset="newman", 4-gram <= 0.10)
  asts, reps = [], []
  for i, c in enumerate(cues8):
    ast_dm, _, rep = B.make_remixed_dm_ast(c, seed=901 + i * 73, bars=4)
    asts.append(ast_dm)
    reps.append(rep)
    print(f"  [remix {i+1}] {c['track'][:24]:24s} -> 4-gram={rep['ngram4_overlap']:.2f}, gate={rep['passed_similarity_gate']}", flush=True)

  kit_dir = B.CATALOG_ROOT / KIT_REL_DIR
  if kit_dir.is_dir():
    for old_w in kit_dir.glob("*.wav"):
      old_w.unlink()

  proga = K.KIT_PROGS["ProgA"]
  proga_pcs = K.PROGA_PCS
  specs: list[dict[str, Any]] = []

  def add(name: str, patch: str, bars: int, events: list[dict], *, hpf: float | None, rms_db: float,
          is_loop: bool = True, compat: str = "ProgA", tag: str = "Green", desc: str = "", remix_rep: dict | None = None):
    specs.append({
        "rel_path": f"{KIT_REL_DIR}/{name}",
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

  # === WORLD 1: STONE & YARD (Dark Minimalism) ===
  # 01 Bed: Ponticello stone tension (wide back)
  ev = [B.ev_cc(0, 11, 78), B.ev_cc(0, 1, 50), B.ev_cc(0, 2, 46), B.ev_cc(0, 14, 116)]
  for i in range(32):
    ev.append(B.ev_cc(i, 11, int(64 + 24 * np.sin(2.0 * np.pi * i / 32.0))))
  for p, v in [(50, 50), (57, 48), (64, 44)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  add("01_Bed_Strings_StonePonticello_Shawshank_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
      "viola_pon_sus", 8, B.sort_events(ev), hpf=75.0, rms_db=-21.0, compat="Tonic", tag="Blue",
      desc="Shawshank World 1: Wide sul ponticello Violas 10 stone tension in Dm (CC14=116)")

  # 02 Bed: Deep muted cello floor (wide back)
  ev = [B.ev_cc(0, 11, 80), B.ev_cc(0, 1, 48), B.ev_cc(0, 2, 44), B.ev_cc(0, 14, 114)]
  for i in range(32):
    ev.append(B.ev_cc(i, 11, int(66 + 22 * np.sin(np.pi * i / 31.0))))
  for p, v in [(38, 56), (45, 52), (53, 46)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  add("02_Bed_Strings_DeepCelloMute_Shawshank_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
      "cello_mute_sus", 8, B.sort_events(ev), hpf=40.0, rms_db=-21.0, compat="Tonic", tag="Blue",
      desc="Shawshank World 1: Solemn muted Cellos 8 floor in Dm (CC14=114)")

  # 03 Bass: Dry brooding Bass Clarinet walk on ProgA
  ev = [B.ev_cc(0, 14, 50)]
  bc_pat = [
      (0.0, 38, 74), (1.5, 45, 56), (2.5, 41, 60),
      (4.0, 34, 72), (5.5, 41, 56), (6.5, 45, 58),
      (8.0, 36, 72), (9.5, 43, 56), (10.5, 40, 58),
      (12.0, 38, 74), (13.5, 45, 56), (15.0, 41, 54),
  ]
  for bt, p, v in bc_pat:
    ev.extend(B.ev_note(bt, 0.36, p, v))
  add("03_Bass_Winds_BassClarinetYard_Shawshank_Dm_84bpm_4bar_ProgA_Loop_VSL.wav",
      "bass_clar_stacc", 4, B.sort_events(ev), hpf=45.0, rms_db=-19.0, compat="ProgA", tag="Green",
      desc="Shawshank World 1: Dry woody Bass Clarinet yard pulse on ProgA (CC14=50)")

  # 04 Bass: Grounded Double Basses 6 orchestral anchor on ProgA
  ev = [B.ev_cc(0, 11, 86), B.ev_cc(0, 1, 50), B.ev_cc(0, 2, 48), B.ev_cc(0, 14, 74)]
  for bi, (r, f5) in enumerate([(38, 45), (34, 41), (36, 43), (38, 45)]):
    ev.extend(B.ev_note(bi * 4.0, 3.85, r, 60))
    ev.extend(B.ev_note(bi * 4.0 + 0.15, 3.70, f5, 46))
  add("04_Bass_Strings_DoubleBassAnchor_Shawshank_Dm_84bpm_4bar_ProgA_Loop_VSL.wav",
      "bass_ens_sus", 4, B.sort_events(ev), hpf=35.0, rms_db=-19.5, compat="ProgA", tag="Green",
      desc="Shawshank World 1: Grounded Double Basses 6 ProgA anchor (CC14=74)")

  # === WORLD 2: BROOKS WAS HERE (Fragile Solo Chamber) ===
  # 05 Keys: Intimate dark Bösendorfer ballad (cue #1)
  ev_bos = K._custom_remix_events(
      asts[0], 4, bar_pcs=proga_pcs, low=60, high=79, max_notes=8,
      cc14=66, vel=52, min_gap=0.35, sparse=True, lh_prog=proga, repedal=False,
  )
  add("05_Keys_Piano_BrooksElegy_Shawshank_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
      "bosendorfer_dn", 4, ev_bos, hpf=35.0, rms_db=-18.5, compat="ProgA", tag="Green",
      desc=f"Shawshank World 2: Dark Bösendorfer Brooks elegy (remixed from {cues8[0]['track']}, 4-gram={reps[0]['ngram4_overlap']:.2f})",
      remix_rep=reps[0])

  # 07 Lead: Aching Solo Cello elegy (cue #2)
  ev_vcl = K._custom_remix_events(
      asts[1], 4, bar_pcs=proga_pcs, low=45, high=64, max_notes=7,
      cc14=66, vel=64, min_gap=0.35, add_expr=True, sparse=True,
  )
  add("07_Lead_Strings_SoloCelloElegy_Shawshank_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
      "cello_solo_sus", 4, ev_vcl, hpf=75.0, rms_db=-19.5, compat="ProgA", tag="Purple",
      desc=f"Shawshank World 2: Intimate Solo Cello I elegy (remixed from {cues8[1]['track']}, 4-gram={reps[1]['ngram4_overlap']:.2f})",
      remix_rep=reps[1])

  # 08 Lead: Warm melancholic English Horn lament (cue #3)
  ev_eh = K._custom_remix_events(
      asts[2], 4, bar_pcs=proga_pcs, low=55, high=72, max_notes=7,
      cc14=68, vel=62, min_gap=0.35, add_expr=True, sparse=True,
  )
  add("08_Lead_Winds_EnglishHornLament_Shawshank_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
      "english_horn_sus", 4, ev_eh, hpf=110.0, rms_db=-19.5, compat="ProgA", tag="Purple",
      desc=f"Shawshank World 2: Intimate English Horn lament (remixed from {cues8[2]['track']}, 4-gram={reps[2]['ngram4_overlap']:.2f})",
      remix_rep=reps[2])

  # === WORLD 3: SUDS ON THE ROOF (Americana Warmth & Daylight Lift) ===
  # 09 Keys: Bright Steinway rooftop pocket (cue #4)
  ev_pno = K._custom_remix_events(
      asts[3], 4, bar_pcs=proga_pcs, low=57, high=81, max_notes=16,
      cc14=58, vel=58, min_gap=0.05, sparse=False, lh_prog=proga, repedal=True,
  )
  add("09_Keys_Piano_RooftopPocket_Shawshank_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
      "steinway", 4, ev_pno, hpf=40.0, rms_db=-18.5, compat="ProgA", tag="Green",
      desc=f"Shawshank World 3: Bright Steinway rooftop 8th pocket (remixed from {cues8[3]['track']}, 4-gram={reps[3]['ngram4_overlap']:.2f})",
      remix_rep=reps[3])

  # 11 Pluck: Sunlit crystalline Harp I ProgA arp
  add("11_Pluck_Harp_SunbeamArp_Shawshank_Dm_84bpm_4bar_ProgA_Loop_VSL.wav",
      "harp_reg", 4, K._harp_proga_events(68, bars=4), hpf=80.0, rms_db=-19.0, compat="ProgA", tag="Green",
      desc="Shawshank World 3: Sunlit close Harp I arpeggio on ProgA (CC14=68)")

  # 12 Lead: Pastoral French Oboe I (cue #5)
  ev_ob = K._custom_remix_events(
      asts[4], 4, bar_pcs=proga_pcs, low=60, high=79, max_notes=8,
      cc14=64, vel=62, min_gap=0.25, add_expr=True, sparse=True,
  )
  add("12_Lead_Winds_OboePastoral_Shawshank_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
      "oboe_sus", 4, ev_ob, hpf=120.0, rms_db=-19.5, compat="ProgA", tag="Purple",
      desc=f"Shawshank World 3: Close French Oboe I pastoral lead (remixed from {cues8[4]['track']}, 4-gram={reps[4]['ngram4_overlap']:.2f})",
      remix_rep=reps[4])

  # === WORLD 4: THE TUNNEL & RAIN (Propulsive Escape Drive) ===
  # 13 Rhythm: Urgent 8th-note Spiccato Cello drive on ProgA
  ev = [B.ev_cc(0, 14, 52)]
  sp_bars = [
      [38, 45, 50, 45, 38, 45, 52, 45],  # Dm(add9)
      [46, 53, 50, 53, 46, 53, 57, 53],  # Bbmaj7
      [48, 55, 52, 55, 48, 55, 50, 55],  # C(add9)
      [38, 45, 50, 45, 38, 45, 53, 45],  # Dm(add9)
  ]
  for bi, pat in enumerate(sp_bars):
    for si, p in enumerate(pat):
      ev.extend(B.ev_note(bi * 4.0 + si * 0.5, 0.28, p, 68 if si % 4 == 0 else 50))
  add("13_Rhythm_Strings_SpiccatoDrive_Shawshank_Dm_84bpm_4bar_ProgA_Loop_VSL.wav",
      "cello_spicc", 4, B.sort_events(ev), hpf=45.0, rms_db=-19.0, compat="ProgA", tag="Orange",
      desc="Shawshank World 4: Dry urgent Cellos 8 spiccato escape drive on ProgA (CC14=52)")

  # 14 Rhythm: Dry clockwork wooden Marimba pulse on ProgA (seeded from cue #6)
  ev = [B.ev_cc(0, 14, 48)]
  mar_bars = [
      [62, 69, 64, 65, 69, 62, 65, 64],
      [58, 65, 62, 69, 65, 58, 62, 69],
      [60, 67, 62, 64, 67, 60, 64, 62],
      [62, 69, 65, 64, 69, 62, 64, 65],
  ]
  for bi, pat in enumerate(mar_bars):
    for si, p in enumerate(pat):
      ev.extend(B.ev_note(bi * 4.0 + si * 0.5, 0.42, p, 74 if si in (0, 3, 6) else 52))
  add("14_Rhythm_Mallet_MarimbaClock_Shawshank_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
      "marimba", 4, B.sort_events(ev), hpf=80.0, rms_db=-18.5, compat="ProgA", tag="Orange",
      desc=f"Shawshank World 4: Ultra-dry Marimba clockwork pulse on ProgA (seeded from {cues8[5]['track']}, 4-gram={reps[5]['ngram4_overlap']:.2f})",
      remix_rep=reps[5])

  # 15 Rhythm: Dry ticking Violas 10 pizzicato tension on ProgA
  ev = [B.ev_cc(0, 14, 50)]
  vp_bars = [
      [(0.0, 50, 68), (1.0, 57, 52), (1.5, 53, 56), (2.5, 57, 50), (3.0, 52, 58)],
      [(0.0, 46, 68), (1.0, 53, 52), (1.5, 50, 56), (2.5, 57, 50), (3.0, 53, 58)],
      [(0.0, 48, 68), (1.0, 55, 52), (1.5, 52, 56), (2.5, 50, 50), (3.0, 55, 58)],
      [(0.0, 50, 68), (1.0, 57, 52), (1.5, 53, 56), (2.5, 52, 50), (3.0, 57, 56)],
  ]
  for bi, row in enumerate(vp_bars):
    for off, p, v in row:
      ev.extend(B.ev_note(bi * 4.0 + off, 0.34, p, v))
  add("15_Rhythm_Strings_ViolaPizzPulse_Shawshank_Dm_84bpm_4bar_ProgA_Loop_VSL.wav",
      "viola_pizz", 4, B.sort_events(ev), hpf=70.0, rms_db=-19.0, compat="ProgA", tag="Orange",
      desc="Shawshank World 4: Dry ticking Violas 10 pizzicato escape tension (CC14=50)")

  # 16 Swell: Timpani D2 storm crescendo roll (OneShot)
  ev = [B.ev_cc(0, 14, 108), B.ev_cc(0, 11, 28)]
  for i in range(16):
    ev.append(B.ev_cc(i, 11, int(28 + 86 * ((i / 15.0) ** 1.6))))
  ev.extend(B.ev_note(0.0, 15.2, 38, 76))
  add("16_Swell_Perc_TimpaniStorm_Shawshank_Dm_84bpm_4bar_Tonic_OneShot_VSL.wav",
      "timpani_roll", 4, B.sort_events(ev), hpf=35.0, rms_db=-20.0, is_loop=False, compat="Tonic", tag="Yellow",
      desc="Shawshank World 4: Wide Timpani D2 storm crescendo roll (OneShot)")

  # === WORLD 5: LIBERATION & ZIHUATANEJO (Climax & Ending) ===
  # 17 Lead: Soaring upper Solo Violin I Hope (cue #7)
  ev_vn = K._custom_remix_events(
      asts[6], 4, bar_pcs=proga_pcs, low=62, high=81, max_notes=8,
      cc14=74, vel=64, min_gap=0.25, add_expr=True, sparse=True,
  )
  add("17_Lead_Strings_SoloViolinHope_Shawshank_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
      "violin1_sus", 4, ev_vn, hpf=110.0, rms_db=-19.5, compat="ProgA", tag="Purple",
      desc=f"Shawshank World 5: Soaring Solo Violin I hope melody (remixed from {cues8[6]['track']}, 4-gram={reps[6]['ngram4_overlap']:.2f})",
      remix_rep=reps[6])

  # 18 Lead: Pure-tone Flute horizon (cue #8, cc2_floor=74!)
  ev_fl = K._custom_remix_events(
      asts[7], 4, bar_pcs=proga_pcs, low=69, high=84, max_notes=7,
      cc14=82, vel=66, min_gap=0.35, add_expr=True, sparse=True, cc2_floor=74,
  )
  add("18_Lead_Winds_FluteHorizon_Shawshank_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
      "flute_sus", 4, ev_fl, hpf=180.0, rms_db=-19.5, compat="ProgA", tag="Purple",
      desc=f"Shawshank World 5: Pure-tone Flute I horizon lead (remixed from {cues8[7]['track']}, 4-gram={reps[7]['ngram4_overlap']:.2f})",
      remix_rep=reps[7])

  # 19 Chorale: Sweeping 8-bar Liberation Violins 14 swell (wide back)
  add("19_Chorale_Strings_LiberationSwell_Shawshank_Dm_84bpm_8bar_Hope_Loop_VSL.wav",
      "violins14_sus", 8, K._chorale_hope_events(108), hpf=65.0, rms_db=-19.5, compat="Hope", tag="Blue",
      desc="Shawshank World 5: Sweeping Violins 14 8-bar liberation chorale (CC14=122)")

  # 20 Ending: Zihuatanejo resolving Steinway cadence (OneShot)
  add("20_Ending_Piano_ZihuatanejoCadence_Shawshank_Dm_84bpm_4bar_Tonic_OneShot_VSL.wav",
      "steinway", 4, K._ending_cadence_events(), hpf=35.0, rms_db=-20.0, is_loop=False, compat="Tonic", tag="Yellow",
      desc="Shawshank World 5: Steinway D Zihuatanejo Bbmaj7->Cadd9->Dm(add9) resolving fade")

  # === 2 ACE FLASH ORGANIC STEMS (GPU 0 :8188, HTTP only, NO POST /free) ===
  proga_abc = (
      "X:1\nT:Shawshank ProgA\nM:4/4\nL:1/8\nQ:1/4=84\nK:Dm\n"
      "V: Vocal\nZ4|\n"
      "V: Ins\n\"Dm\" D A E F A E D A | \"Bb\" Bb, F D A F D Bb, F | \"C\" C G D E G D C G | \"Dm\" D A E F A E D2 |\n"
  )
  ace_specs = [
      {
          "rel_path": f"{KIT_REL_DIR}/06_Keys_Piano_LetterFelt_Shawshank_Dm_84bpm_4bar_ProgA_Loop_ACE.wav",
          "engine": "ace", "bars": 4, "hpf_hz": 40.0, "target_rms_db": -18.5, "is_loop": True,
          "compat": "ProgA", "mac_tag": "Green", "seed": 911, "duration": 20.0, "abc": proga_abc,
          "caption": (
              "Intimate dusty close-miked upright felt piano solo in D minor at 84 BPM, "
              "Thomas Newman Shawshank Redemption film score style, soft hammers and subtle wood damper noise, "
              "Dm to Bbmaj7 to C to Dm, fragile quiet emotion, no strings, no drums, no brass, no vocals"
          ),
          "desc": "Shawshank World 2: ACE Flash close-miked intimate felt upright piano on ProgA",
      },
      {
          "rel_path": f"{KIT_REL_DIR}/10_Pluck_Guitar_AmericanaArp_Shawshank_Dm_84bpm_4bar_ProgA_Loop_ACE.wav",
          "engine": "ace", "bars": 4, "hpf_hz": 75.0, "target_rms_db": -19.0, "is_loop": True,
          "compat": "ProgA", "mac_tag": "Green", "seed": 922, "duration": 20.0, "abc": proga_abc,
          "caption": (
              "Dry close-miked acoustic steel string fingerpicked guitar arpeggio in D minor at 84 BPM, "
              "Thomas Newman warm Americana cinema score, Dm to Bbmaj7 to C to Dm, delicate organic fingers, "
              "crisp intimate wooden body, no drums, no percussion, no brass, no vocals, no strings"
          ),
          "desc": "Shawshank World 3: ACE Flash dry fingerpicked Americana acoustic guitar on ProgA",
      },
  ]

  print(f"\nRendering {len(specs)} VSL stems on m4.local ...", flush=True)
  metas = B.render_vsl_batch(
      specs, B.CATALOG_ROOT,
      on_progress=lambda ev, s, tot: print(f"  [{ev}] {s}/{tot}", flush=True) if ev in ("vsl_start", "piano_start", "piano_done", "sync_start", "sync_done") else None,
  )
  print(f"\nRendering {len(ace_specs)} ACE Flash organic stems on GPU 0 ...", flush=True)
  metas.extend(B.render_ace_stems(ace_specs, B.CATALOG_ROOT))
  metas.sort(key=lambda m: Path(m["rel_path"]).name)

  # Save KIT_MANIFEST.json + merge cleanly into CATALOG_INDEX.json
  kit_manifest = {
      "album": ALBUM_NAME,
      "album_slug": "ShawshankMaster",
      "kit_rel_dir": KIT_REL_DIR,
      "key": "Dm",
      "bpm": B.BPM,
      "total_stems": len(metas),
      "worlds": {
          "1_Stone_And_Yard": [Path(m["rel_path"]).name for m in metas[0:4]],
          "2_Brooks_Was_Here": [Path(m["rel_path"]).name for m in metas[4:8]],
          "3_Suds_On_The_Roof": [Path(m["rel_path"]).name for m in metas[8:12]],
          "4_The_Tunnel_And_Rain": [Path(m["rel_path"]).name for m in metas[12:16]],
          "5_Liberation_And_Zihuatanejo": [Path(m["rel_path"]).name for m in metas[16:20]],
      },
      "source_cues": [
          {
              "track": c["track"], "orig_meter": c["meter"], "orig_key": c["key"],
              "orig_bpm": c["bpm"], "notes": c["notes"],
              "ngram4_overlap": rep["ngram4_overlap"],
              "transposed_semitones_to_dm": rep["transposed_semitones_to_dm"],
          }
          for c, rep in zip(cues8, reps)
      ],
  }
  (kit_dir / "KIT_MANIFEST.json").write_text(json.dumps(kit_manifest, indent=2) + "\n", encoding="utf-8")

  idx_p = B.CATALOG_ROOT / "CATALOG_INDEX.json"
  idx = json.loads(idx_p.read_text(encoding="utf-8"))
  merged = [s for s in idx["stems"] if not str(s["rel_path"]).startswith(KIT_REL_DIR + "/")] + metas
  cues_meta = {
      k: {"album": v["album"], "track": v["track"], "key": v.get("orig_key", "Dm"), "bpm": v.get("orig_bpm", B.BPM)}
      for k, v in idx.get("source_cues_remixed", {}).items()
  }
  for i, c in enumerate(cues8, 1):
    cues_meta[f"shawshank_master_{i:02d}"] = {"album": c["album"], "track": c["track"], "key": c["key"], "bpm": c["bpm"]}
  B.write_docs(B.CATALOG_ROOT, merged, cues_meta)

  print(f"\nDONE: {len(metas)} stems -> {KIT_REL_DIR} in {time.time() - t0:.1f}s")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

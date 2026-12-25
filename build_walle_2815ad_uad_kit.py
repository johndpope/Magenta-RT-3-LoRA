#!/usr/bin/env python3
"""Build the 14-stem "WALL-E Track 02 (2815 A.D.) — UAD Analog & Space Edition" pack into:
  ~/Documents/AmbientTown_Catalogs/Newman_Pocket_Dm_84bpm/11_WALLE_2815AD_UAD_Dm_84bpm/

Pipeline:
  1. Multi-section SheetSage2 transcription of WALL-E Track 02 on GPU 0 ComfyUI (:8188, NO POST /free)
     — cached in newman_abc_corpus/scores/walle_02_sections/ for fast re-runs.
  2. ABC-Remixer (4-gram <= 0.10), transposed to D minor @ 84 BPM, chord-locked to Wonder
     (Fmaj7 -> C(add9) -> Bbmaj7 -> Dm(add9)).
  3. 12 VSL Synchron / Steinway D stems rendered on m4.local + 2 native UADx PolyMAX vintage analog
     synth stems rendered via Pedalboard on m4.local.
  4. Real UAD / UADx hardware-modeled analog chains (Lexicon 224, Pure Plate, Verve Essentials,
     Teletronix LA-2A, UA 610-B, Showtime Amp) with 2-pass loop tail wrapping ([L : 2*L]).
  5. Linux mastering via B.master_stem() (48 kHz stereo PCM_16, exact integer-bar frames, 0.0000 seam).

ZERO brass/trumpet. NEVER touches GPU 1 (RTX 5090) or calls POST /free on ComfyUI GPU 0.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import soundfile as sf

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import build_album_story_kit as K  # noqa: E402
import build_ambient_town_catalog as B  # noqa: E402
import build_angles_and_gestures as AG  # noqa: E402
import build_newman_abc_corpus as C  # noqa: E402
from core.parser import parse_abc  # noqa: E402
from song_harness.ace_lab import AceClient, sheetsage_abc_graph, ui_text  # noqa: E402

PACK_REL_DIR = "11_WALLE_2815AD_UAD_Dm_84bpm"
TRACK_DIR = Path("/home/johndpope/Documents/GitHub/Newman/WALL-E - Thomas Newman/02 из Thomas.Newman.-.WALL-E.2008.EAC.Wavpack.Scans.FatC.zip")
FALLBACK_ABC = Path("/home/johndpope/Documents/Magenta/magenta-rt-v3/newman_abc_corpus/scores/WALL_E___Thomas_Newman__02_из_Thomas_Newman___WALL_E_2008_EAC_Wavpack_Scans_FatC_zip.abc")
SECTION_CACHE_DIR = Path("/home/johndpope/Documents/Magenta/magenta-rt-v3/newman_abc_corpus/scores/walle_02_sections")
MAC_PY = "/Users/johndpope/Documents/GitHub/one-take-harness/.venv/bin/python"

SECTIONS = [
    ("sec1_guitar", "ac_guitar.mp3", 0.0, 45.0),
    ("sec2_piano", "original.mp3", 35.0, 40.0),
    ("sec3_skyline", "original.mp3", 75.0, 45.0),
    ("sec4_cosmos", "original.mp3", 155.0, 45.0),
]

# Ensure extra Synchron patches from build_angles_and_gestures are registered
B.VSL_PATCHES.update(AG.NEW_VSL_PATCHES)
for _k in AG.NEW_VSL_PATCHES:
  B.VSL_MIXER.setdefault(_k, None)


def transcribe_sections() -> dict[str, dict[str, Any]]:
  """Transcribe 4 distinct sections of WALL-E Track 02 via SheetSage2 on GPU 0 (cached)."""
  SECTION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
  client = None
  out: dict[str, dict[str, Any]] = {}

  with tempfile.TemporaryDirectory(prefix="walle02_ss_") as td:
    tmp_wav = Path(td) / "slice.wav"
    for name, src_file, start_s, dur_s in SECTIONS:
      abc_p = SECTION_CACHE_DIR / f"{name}.abc"
      meta_p = SECTION_CACHE_DIR / f"{name}.json"
      if abc_p.is_file() and meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        out[name] = meta
        print(f"  [cache] {name:14s} key={meta['key']:4s} {meta['bpm']:5.1f}bpm notes={meta['notes']:3d} ({meta['source']})", flush=True)
        continue

      src_mp3 = TRACK_DIR / src_file
      if client is None:
        client = AceClient(url=C.COMFY_URL)
        if not client.alive():
          raise RuntimeError(f"ComfyUI GPU 0 not reachable at {C.COMFY_URL}")

      t0 = time.time()
      C.extract_slice(src_mp3, start_s, dur_s, tmp_wav)
      up_name = client.upload(tmp_wav, name=f"walle02_{name}.wav")
      res = client.run(sheetsage_abc_graph(up_name, mode="full"), timeout=180.0)
      abc = ui_text(res.get("outputs", res), "4")
      ast = parse_abc(abc)
      n_notes = len(ast.vocal_notes) + len(ast.ins_notes)
      elapsed = round(time.time() - t0, 2)

      used_fallback = False
      if n_notes < 8 and FALLBACK_ABC.is_file():
        abc = FALLBACK_ABC.read_text(encoding="utf-8")
        ast = parse_abc(abc)
        n_notes = len(ast.vocal_notes) + len(ast.ins_notes)
        used_fallback = True

      abc_p.write_text(abc, encoding="utf-8")
      meta = {
          "album": "WALL-E - Thomas Newman",
          "track": f"02_2815AD_{name}",
          "source": "fallback_corpus" if used_fallback else f"{src_file} [{start_s:.0f}s..{start_s + dur_s:.0f}s]",
          "abc_path": str(abc_p),
          "key": ast.initial_key.raw_str,
          "mode": ast.initial_key.mode,
          "bpm": round(float(ast.bpm), 1),
          "measures": len(ast.measures),
          "notes": n_notes,
          "elapsed_sec": elapsed,
      }
      meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
      out[name] = meta
      print(
          f"  [ss2]   {name:14s} key={meta['key']:4s} {meta['bpm']:5.1f}bpm "
          f"notes={n_notes:3d} src={meta['source']} ({elapsed:.1f}s)",
          flush=True,
      )
  return out


def _polymax_wonder_pad_midi() -> list[dict[str, Any]]:
  """8-bar warm sustained Wonder pad chords for UADx PolyMAX (two bars per chord)."""
  prog = K.KIT_PROGS["Wonder"]
  events: list[dict[str, Any]] = []
  bar_sec = 4.0 * 60.0 / 84.0  # 2.857142857s
  for hi, ch in enumerate(prog):
    t_on = hi * 2.0 * bar_sec
    t_off = (hi + 1) * 2.0 * bar_sec - 0.04
    for p in ch["voicing"]:
      events.append({"status": 0x90, "note": int(p), "vel": 70, "t": round(t_on, 5)})
      events.append({"status": 0x80, "note": int(p), "vel": 0, "t": round(t_off, 5)})
    # Soft warm root octave beneath
    lh_root = int(ch["lh"][0])
    events.append({"status": 0x90, "note": lh_root, "vel": 58, "t": round(t_on, 5)})
    events.append({"status": 0x80, "note": lh_root, "vel": 0, "t": round(t_off, 5)})
  events.sort(key=lambda e: (e["t"], e["status"]))
  return events


def _polymax_orbit_arp_midi() -> list[dict[str, Any]]:
  """4-bar retro 8th-note Wonder analog arpeggio for UADx PolyMAX."""
  bar_sec = 4.0 * 60.0 / 84.0
  eighth = bar_sec / 8.0
  bars_notes = [
      [65, 69, 72, 76, 72, 69, 65, 72],  # Fmaj7
      [60, 64, 67, 74, 67, 64, 60, 67],  # C(add9)
      [58, 62, 65, 69, 65, 62, 58, 69],  # Bbmaj7
      [62, 64, 65, 69, 65, 64, 62, 69],  # Dm(add9)
  ]
  events: list[dict[str, Any]] = []
  for bi, seq in enumerate(bars_notes):
    for si, p in enumerate(seq):
      t_on = bi * bar_sec + si * eighth
      t_off = t_on + eighth * 0.72
      vel = 78 if si % 4 == 0 else (62 if si % 2 == 0 else 50)
      events.append({"status": 0x90, "note": int(p), "vel": vel, "t": round(t_on, 5)})
      events.append({"status": 0x80, "note": int(p), "vel": 0, "t": round(t_off, 5)})
  events.sort(key=lambda e: (e["t"], e["status"]))
  return events


def build_specs(sec_meta: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
  """Build 12 VSL specs + 2 PolyMAX specs."""
  # Remix each of the 4 Track 02 sections with distinct seeds (all 4-gram <= 0.10)
  remixes: dict[str, tuple[Any, dict[str, Any]]] = {}
  seed_map = {"sec1_guitar": 2811, "sec2_piano": 2812, "sec3_skyline": 2813, "sec4_cosmos": 2814}
  for sname, seed in seed_map.items():
    ast_dm, _, rep = B.make_remixed_dm_ast(sec_meta[sname], seed=seed, bars=4)
    if float(rep.get("ngram4_overlap", 1.0)) > 0.10:
      ast_dm, _, rep = B.make_remixed_dm_ast(sec_meta[sname], seed=seed + 100, bars=4)
    remixes[sname] = (ast_dm, rep)
    print(
        f"  [remix] {sname:14s} -> 4-gram={rep['ngram4_overlap']:.3f} gate={rep['passed_similarity_gate']} "
        f"(src {sec_meta[sname]['key']} {sec_meta[sname]['bpm']}bpm)",
        flush=True,
    )

  wonder = K.KIT_PROGS["Wonder"]
  wonder_pcs = K.WONDER_PCS
  wonder_pcs_8 = wonder_pcs + wonder_pcs

  vsl_specs: list[dict[str, Any]] = []

  def add_vsl(name: str, patch: str, bars: int, events: list[dict], *, uad_chain: str,
              hpf: float | None, rms_db: float, is_loop: bool = True, compat: str = "Wonder",
              tag: str = "Blue", desc: str = "", remix_rep: dict | None = None):
    vsl_specs.append({
        "rel_path": f"{PACK_REL_DIR}/{name}",
        "engine": "vsl",
        "patch_key": patch,
        "uad_chain": uad_chain,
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

  # 01 Bed: Celestial Strings dust horizon (Dm tonic, wide Lexicon 224)
  ev = [B.ev_cc(0, 14, 96), B.ev_cc(0, 11, 80), B.ev_cc(0, 1, 44), B.ev_cc(0, 2, 46)]
  for i in range(32):
    sw = int(68 + 26 * np.sin(2.0 * np.pi * i / 32.0 - 0.3))
    ev.append(B.ev_cc(i, 11, sw))
  for p, v in [(50, 56), (57, 54), (62, 52), (65, 48), (69, 44)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  add_vsl("01_Bed_Strings_DustHorizon_2815AD_UAD_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
          "celestial_pad", 8, B.sort_events(ev), uad_chain="lexicon_space",
          hpf=95.0, rms_db=-20.5, compat="Tonic", tag="Blue",
          desc="2815AD 01: Celestial Strings Dm horizon pad -> UAD Lexicon 224 LgHall B")

  # 03 Bass: Contrabass earth anchor (Wonder roots, 610-B + LA-2A)
  ev = [B.ev_cc(0, 14, 56), B.ev_cc(0, 11, 88), B.ev_cc(0, 2, 72)]
  roots = [(0.0, 41, 70), (4.0, 36, 68), (8.0, 34, 68), (12.0, 38, 72)]
  for bt, p, v in roots:
    ev.extend(B.ev_note(bt, 3.82, p, v))
    ev.extend(B.ev_note(bt + 2.0, 1.80, p + 12, v - 14))
  add_vsl("03_Bass_Strings_ContrabassEarth_2815AD_UAD_Dm_84bpm_4bar_Wonder_Loop_VSL.wav",
          "bass_ens_sus", 4, B.sort_events(ev), uad_chain="ua610_la2a",
          hpf=35.0, rms_db=-19.8, compat="Wonder", tag="Red",
          desc="2815AD 03: Double Basses 6 Wonder anchor -> UADx 610-B Tube + LA-2A")

  # 04 Keys: Celesta Music Box (Track 02 sec4_cosmos remix -> Pure Plate)
  ev_cel = K._custom_remix_events(
      remixes["sec4_cosmos"][0], 4, bar_pcs=wonder_pcs, low=60, high=84, max_notes=14,
      cc14=66, vel=66, min_gap=0.05, sparse=False,
  )
  add_vsl("04_Keys_Mallet_CelestaMusicBox_2815AD_UAD_Dm_84bpm_4bar_Wonder_Remix_Loop_VSL.wav",
          "celesta_soft", 4, ev_cel, uad_chain="pure_plate",
          hpf=160.0, rms_db=-21.2, compat="Wonder", tag="Green",
          desc=f"2815AD 04: Celesta music box (sec4_cosmos remix, 4-gram={remixes['sec4_cosmos'][1]['ngram4_overlap']:.2f}) -> UADx Pure Plate",
          remix_rep=remixes["sec4_cosmos"][1])

  # 05 Keys: Soft Imperial 2815 Ballad (Track 02 sec2_piano remix -> Verve SWEETEN + Pure Plate)
  ev_pno = K._custom_remix_events(
      remixes["sec2_piano"][0], 4, bar_pcs=wonder_pcs, low=58, high=79, max_notes=12,
      cc14=74, vel=56, min_gap=0.22, sparse=True, lh_prog=wonder, repedal=True,
  )
  add_vsl("05_Keys_Piano_2815Ballad_2815AD_UAD_Dm_84bpm_4bar_Wonder_Remix_Loop_VSL.wav",
          "soft_imperial", 4, ev_pno, uad_chain="verve_plate",
          hpf=45.0, rms_db=-18.5, compat="Wonder", tag="Green",
          desc=f"2815AD 05: Soft Imperial ballad (sec2_piano remix, 4-gram={remixes['sec2_piano'][1]['ngram4_overlap']:.2f}) -> Verve SWEETEN + Pure Plate",
          remix_rep=remixes["sec2_piano"][1])

  # 06 Pluck: Harp Lonely Earth Arp (Track 02 sec1_guitar remix -> Verve VINTAGIZE + Showtime Amp vibrato)
  ev_hp = K._custom_remix_events(
      remixes["sec1_guitar"][0], 4, bar_pcs=wonder_pcs, low=53, high=77, max_notes=18,
      cc14=58, vel=64, min_gap=0.05, add_expr=False,
  )
  # Ensure rich harp arpeggio backbone locked to Wonder
  for bi, ch in enumerate(wonder):
    vs = ch["voicing"]
    for si, p in enumerate([vs[0], vs[1], vs[2], vs[3], vs[2], vs[1]]):
      bt = bi * 4.0 + si * 0.5
      if si in (0, 2, 4):
        ev_hp.extend(B.ev_note(bt, 1.35, p, 52 if si == 0 else 44))
  add_vsl("06_Pluck_Harp_LonelyEarthArp_2815AD_UAD_Dm_84bpm_4bar_Wonder_Remix_Loop_VSL.wav",
          "harp_reg", 4, B.sort_events(ev_hp), uad_chain="verve_showtime",
          hpf=110.0, rms_db=-20.5, compat="Wonder", tag="Green",
          desc=f"2815AD 06: Harp arp (sec1_guitar remix, 4-gram={remixes['sec1_guitar'][1]['ngram4_overlap']:.2f}) -> Verve VINTAGIZE + Showtime Amp",
          remix_rep=remixes["sec1_guitar"][1])

  # 07 Rhythm: Vibraphone Clockwork motor-on syncopated pulse (Verve WARM)
  ev = [B.ev_cc(0, 14, 60)]
  vib_bars = [
      [(0.0, 65, 62), (0.75, 69, 50), (1.5, 72, 58), (2.5, 64, 52), (3.0, 69, 56)],  # Fmaj7
      [(0.0, 60, 60), (0.75, 67, 50), (1.5, 74, 56), (2.5, 64, 52), (3.0, 67, 54)],  # Cadd9
      [(0.0, 58, 62), (0.75, 65, 50), (1.5, 69, 58), (2.5, 62, 52), (3.0, 65, 54)],  # Bbmaj7
      [(0.0, 62, 62), (0.75, 64, 50), (1.5, 69, 58), (2.5, 65, 52), (3.0, 64, 54)],  # Dm(add9)
  ]
  for bi, pat in enumerate(vib_bars):
    for bt, p, v in pat:
      ev.extend(B.ev_note(bi * 4.0 + bt, 1.15, p, v))
  add_vsl("07_Rhythm_Mallet_VibesClockwork_2815AD_UAD_Dm_84bpm_4bar_Wonder_Loop_VSL.wav",
          "vibe_on", 4, B.sort_events(ev), uad_chain="verve_warm",
          hpf=120.0, rms_db=-19.0, compat="Wonder", tag="Orange",
          desc="2815AD 07: Motor Vibraphone syncopated clockwork on Wonder -> UADx Verve WARM")

  # 08 Lead: French Oboe Skyline (Track 02 sec3_skyline remix -> 610-B + Pure Plate)
  ev_ob = K._custom_remix_events(
      remixes["sec3_skyline"][0], 4, bar_pcs=wonder_pcs, low=60, high=77, max_notes=9,
      cc14=64, vel=68, min_gap=0.35, add_expr=True, cc2_floor=56,
  )
  add_vsl("08_Lead_Winds_OboeSkyline_2815AD_UAD_Dm_84bpm_4bar_Wonder_Remix_Loop_VSL.wav",
          "oboe_sus", 4, ev_ob, uad_chain="ua610_plate",
          hpf=160.0, rms_db=-21.2, compat="Wonder", tag="Purple",
          desc=f"2815AD 08: French Oboe skyline (sec3_skyline remix, 4-gram={remixes['sec3_skyline'][1]['ngram4_overlap']:.2f}) -> UADx 610-B + Pure Plate",
          remix_rep=remixes["sec3_skyline"][1])

  # 09 Lead: Quirky Bass Clarinet Bot (Track 02 sec2_piano remix -> Verve THICKEN + LA-2A)
  ev_bcl = K._custom_remix_events(
      remixes["sec2_piano"][0], 4, bar_pcs=[ch["pcs"] for ch in wonder], low=48, high=65, max_notes=10,
      cc14=56, vel=76, min_gap=0.22, add_expr=False,
  )
  # Solid pitched chord-root anchors on beat 0 of each bar so pitched fundamental dominates key clicks
  for bi, r_midi in enumerate([53, 48, 46, 50]):
    ev_bcl.extend(B.ev_note(bi * 4.0, 0.85, r_midi, 76))
  add_vsl("09_Lead_Winds_BassClarinetBot_2815AD_UAD_Dm_84bpm_4bar_Wonder_Remix_Loop_VSL.wav",
          "bass_clar_stacc", 4, B.sort_events(ev_bcl), uad_chain="verve_la2a",
          hpf=70.0, rms_db=-18.8, compat="Wonder", tag="Purple",
          desc=f"2815AD 09: Bass Clarinet staccato bot hook (sec2_piano remix, 4-gram={remixes['sec2_piano'][1]['ngram4_overlap']:.2f}) -> Verve THICKEN + LA-2A",
          remix_rep=remixes["sec2_piano"][1])

  # 10 Lead: Violins 14 Stars (8-bar soaring Track 02 sec3 remix -> LA-2A + Lexicon 224)
  ev_vln = K._custom_remix_events(
      remixes["sec3_skyline"][0], 4, bar_pcs=wonder_pcs, low=67, high=84, max_notes=8,
      cc14=88, vel=64, min_gap=0.55, add_expr=True, cc2_floor=52,
  )
  # Expand to 8 bars with soaring Wonder relative-major octave lift on bars 5-8
  ev_vln8 = list(ev_vln)
  for bi in range(4):
    ch = wonder[bi]
    p_hi = int(ch["voicing"][-1])
    while p_hi < 72:
      p_hi += 12
    ev_vln8.extend(B.ev_note((4 + bi) * 4.0 + 0.0, 3.80, p_hi, 64))
    ev_vln8.extend(B.ev_note((4 + bi) * 4.0 + 2.0, 1.85, K.snap_to_pcs(p_hi - 3, ch["pcs"]), 58))
  for i in range(32):
    sw = float(np.sin(np.pi * i / 31.0))
    ev_vln8.append(B.ev_cc(i, 11, int(68 + 38 * sw)))
    ev_vln8.append(B.ev_cc(i, 2, int(48 + 42 * sw)))
  add_vsl("10_Lead_Strings_SoloViolinStars_2815AD_UAD_Dm_84bpm_8bar_Wonder_Remix_Loop_VSL.wav",
          "violins14_sus", 8, B.sort_events(ev_vln8), uad_chain="lexicon_la2a",
          hpf=190.0, rms_db=-19.0, compat="Wonder", tag="Purple",
          desc=f"2815AD 10: Violins 14 soaring stars (sec3_skyline remix, 4-gram={remixes['sec3_skyline'][1]['ngram4_overlap']:.2f}) -> LA-2A + Lexicon 224",
          remix_rep=remixes["sec3_skyline"][1])

  # 11 Poly 5-bar: Small Percussion Crotales Cosmos (Lexicon 224)
  ev = [B.ev_cc(0, 14, 80)]
  cr_pat = [
      (0.0, 74, 68), (2.5, 81, 60), (4.0, 77, 64), (6.0, 74, 58), (7.5, 76, 62),
      (9.0, 81, 64), (11.5, 77, 60), (13.0, 74, 66), (15.5, 81, 58), (17.5, 77, 62),
  ]
  for bt, p, v in cr_pat:
    ev.extend(B.ev_note(bt, 2.4, p, v))
  add_vsl("11_Poly_Bell_CrotalesCosmos_2815AD_UAD_Dm_84bpm_5bar_Tonic_Loop_VSL.wav",
          "small_crotales", 5, B.sort_events(ev), uad_chain="lexicon_space",
          hpf=420.0, rms_db=-20.0, compat="Tonic", tag="Yellow",
          desc="2815AD 11: 5-bar polyrhythmic Crotales cosmos pings -> UAD Lexicon 224 LgHall B")

  # 13 Bed: Space Organ Flutes breathing drone (Verve VINTAGIZE + Lexicon 224)
  ev = [B.ev_cc(0, 14, 102), B.ev_cc(0, 11, 78)]
  for i in range(32):
    ev.append(B.ev_cc(i, 11, int(68 + 26 * np.sin(2.0 * np.pi * i / 32.0))))
  for p, v in [(50, 62), (57, 56), (62, 54), (69, 48)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  add_vsl("13_Bed_Organ_SpaceFlutes_2815AD_UAD_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
          "space_organ", 8, B.sort_events(ev), uad_chain="verve_vintagize_lexicon",
          hpf=85.0, rms_db=-19.5, compat="Tonic", tag="Blue",
          desc="2815AD 13: Space Organ Flutes Dm open-fifth drone -> Verve VINTAGIZE + Lexicon 224")

  # 14 Ending: Steinway Sunset Dust one-shot cadence (Verve SWEETEN + Pure Plate)
  ev = [B.ev_cc(0, 64, 118)]
  cad = [
      (0.0, 5.2, [34, 46, 53, 58, 62, 65, 69], 72),   # Bbmaj7
      (4.0, 5.0, [36, 48, 55, 60, 62, 64, 67], 70),   # C(add9)
      (8.0, 7.6, [38, 45, 50, 57, 62, 64, 65], 68),   # Dm(add9) resolving home
  ]
  for bt, dur, notes_c, v in cad:
    if bt > 0:
      ev.append(B.ev_cc(bt - 0.08, 64, 0))
      ev.append(B.ev_cc(bt + 0.04, 64, 120))
    for i, p in enumerate(notes_c):
      ev.extend(B.ev_note(bt + i * 0.06, max(1.2, dur - i * 0.06), p, max(54, v - i * 2)))
  ev.append(B.ev_cc(15.85, 64, 0))
  add_vsl("14_Ending_Piano_SunsetDust_2815AD_UAD_Dm_84bpm_4bar_Tonic_OneShot_VSL.wav",
          "soft_imperial", 4, B.sort_events(ev), uad_chain="verve_plate_oneshot",
          hpf=35.0, rms_db=-19.0, is_loop=False, compat="Tonic", tag="Grey",
          desc="2815AD 14: Soft Imperial Bbmaj7 -> C(add9) -> Dm(add9) sunset cadence -> Verve + Pure Plate")

  # 2 Native UADx PolyMAX vintage analog synth stems
  polymax_specs = [
      {
          "rel_path": f"{PACK_REL_DIR}/02_Bed_Synth_PolyMAX_SolarDrift_2815AD_UAD_Dm_84bpm_8bar_Wonder_Loop_UADx.wav",
          "engine": "uadx_polymax",
          "patch_key": "polymax_pad",
          "uad_chain": "polymax_pad_lexicon",
          "bars": 8,
          "midi_events": _polymax_wonder_pad_midi(),
          "hpf_hz": 75.0,
          "target_rms_db": -19.5,
          "is_loop": True,
          "compat": "Wonder",
          "mac_tag": "Blue",
          "description": "2815AD 02: Native UADx PolyMAX warm Wonder analog pad -> Verve WARM + UAD Lexicon 224",
      },
      {
          "rel_path": f"{PACK_REL_DIR}/12_Pluck_Synth_PolyMAX_OrbitArp_2815AD_UAD_Dm_84bpm_4bar_Wonder_Loop_UADx.wav",
          "engine": "uadx_polymax",
          "patch_key": "polymax_arp",
          "uad_chain": "polymax_arp_plate",
          "bars": 4,
          "midi_events": _polymax_orbit_arp_midi(),
          "hpf_hz": 130.0,
          "target_rms_db": -19.2,
          "is_loop": True,
          "compat": "Wonder",
          "mac_tag": "Green",
          "description": "2815AD 12: Native UADx PolyMAX retro 8th-note Wonder analog arp -> UADx Pure Plate",
      },
  ]

  remix_summary = {k: {"source": sec_meta[k], "ngram4_overlap": v[1]["ngram4_overlap"], "gate": v[1]["passed_similarity_gate"]} for k, v in remixes.items()}
  return vsl_specs, polymax_specs, remix_summary


REMOTE_UAD_SCRIPT = r'''
import json, pathlib, sys
import numpy as np
import soundfile as sf
from scipy import signal
from pedalboard import load_plugin

SR = 48000
BAR_SEC = 4.0 * 60.0 / 84.0

req = json.loads(pathlib.Path("/tmp/walle2815_uad_req.json").read_text())

# Lazy plugin cache (one instance per plugin path, reset before each stem)
PLUGINS = {}
def get_pl(path):
    if path not in PLUGINS:
        PLUGINS[path] = load_plugin(path)
    return PLUGINS[path]

P_LEX = "/Library/Audio/Plug-Ins/VST3/Universal Audio/Reverb and Room/UAD Lexicon 224.vst3"
P_PLATE = "/Library/Audio/Plug-Ins/VST3/uaudio_pure_plate.vst3"
P_VERVE = "/Library/Audio/Plug-Ins/VST3/uaudio_verve_essentials.vst3"
P_LA2A = "/Library/Audio/Plug-Ins/VST3/uaudio_teletronix_la-2a_tc.vst3"
P_610 = "/Library/Audio/Plug-Ins/VST3/uaudio_610_b.vst3"
P_SHOW = "/Library/Audio/Plug-Ins/VST3/uaudio_showtime_amp.vst3"
P_POLY = "/Library/Audio/Plug-Ins/VST3/uaudio_polymax.vst3"

def to_stereo_48k(x, sr):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=0)
    elif x.shape[0] > x.shape[1]:
        x = x.T
    if x.shape[0] == 1:
        x = np.vstack([x, x])
    elif x.shape[0] > 2:
        x = x[:2]
    if sr != SR:
        g = np.gcd(sr, SR)
        x = signal.resample_poly(x, SR // g, sr // g, axis=1).astype(np.float32)
    return x

def lowpass_gentle(x, cutoff_hz):
    sos = signal.butter(2, cutoff_hz / (SR * 0.5), btype="low", output="sos")
    return signal.sosfiltfilt(sos, x, axis=1).astype(np.float32)

def run_chain(x, chain_name, is_loop, target_frames):
    # Trim/pad to exact target_frames first so loop wrap is sample-accurate
    if x.shape[1] >= target_frames:
        dry_base = x[:, :target_frames].copy()
    else:
        pad = np.zeros((2, target_frames - x.shape[1]), dtype=np.float32)
        dry_base = np.concatenate([x, pad], axis=1)

    if is_loop:
        work = np.concatenate([dry_base, dry_base], axis=1)
    else:
        work = np.concatenate([dry_base, np.zeros((2, int(SR * 1.5)), dtype=np.float32)], axis=1)

    def apply_verve(buf, machine, amount):
        pl = get_pl(P_VERVE)
        pl.reset()
        pl.power = True
        pl.master_bypass = False
        pl.machine = machine
        pl.param_1 = float(amount)
        return pl(buf, SR)

    def apply_la2a(buf, peak_reduct="25", gain="30"):
        pl = get_pl(P_LA2A)
        pl.reset()
        pl.power = True
        pl.master_bypass = False
        pl.comp_limit = "Comp"
        pl.peak_reduct = str(peak_reduct)
        pl.gain = str(gain)
        return pl(buf, SR)

    def apply_610(buf, lo_gain=0.0, hi_gain=1.5, level=6.0):
        pl = get_pl(P_610)
        pl.reset()
        pl.input_select = "Line"
        pl.lo_eq_freq = 100.0
        pl.lo_eq_gain = float(lo_gain)
        pl.hi_eq_freq = 10000.0
        pl.hi_eq_gain = float(hi_gain)
        pl.level = float(level)
        return pl(buf, SR)

    def apply_plate(buf, decay="2.4 s", mix=22.0, low_cut="90 Hz"):
        pl = get_pl(P_PLATE)
        pl.reset()
        pl.power = True
        pl.master_bypass = False
        pl.wet_solo = False
        pl.low_cut = low_cut
        pl.decay = decay
        pl.mix = float(mix)
        return pl(buf, SR)

    def apply_lexicon(buf, program="LgHall B", bass=" 3.0 s", mid=" 2.6 s", diffusion=36.0, dry_g=0.78, wet_g=0.30):
        pl = get_pl(P_LEX)
        pl.reset()
        pl.program = program
        pl.bass = bass
        pl.mid = mid
        pl.predelay = 24.0
        pl.diffusion = float(diffusion)
        wet = pl(buf, SR)
        return (dry_g * buf + wet_g * wet).astype(np.float32)

    def apply_showtime(buf, dry_g=0.68, amp_g=0.32):
        pl = get_pl(P_SHOW)
        pl.reset()
        pl.vibrato_enable = True
        pl.speed = 2.6
        pl.intensity = 3.8
        pl.cab_and_mic = "Ribbon 160"
        amp = pl(buf, SR)
        return (dry_g * buf + amp_g * amp).astype(np.float32)

    if chain_name == "lexicon_space":
        out = apply_lexicon(work, program="LgHall B", bass=" 3.0 s", mid=" 2.6 s", diffusion=36.0, dry_g=0.78, wet_g=0.30)
    elif chain_name == "lexicon_la2a":
        tmp = apply_la2a(work, "25", "30")
        out = apply_lexicon(tmp, program="SmHall A", bass=" 2.4 s", mid=" 2.0 s", diffusion=28.0, dry_g=0.80, wet_g=0.24)
    elif chain_name == "pure_plate":
        out = apply_plate(work, decay="2.8 s", mix=24.0, low_cut="90 Hz")
    elif chain_name == "verve_plate":
        tmp = apply_verve(work, "SWEETEN", 42.0)
        out = apply_plate(tmp, decay="2.4 s", mix=20.0, low_cut="90 Hz")
    elif chain_name == "verve_plate_oneshot":
        tmp = apply_verve(work, "SWEETEN", 20.0)
        out = apply_plate(tmp, decay="2.0 s", mix=15.0, low_cut="90 Hz")
    elif chain_name == "verve_warm":
        out = apply_verve(work, "WARM", 45.0)
    elif chain_name == "verve_la2a":
        tmp = apply_verve(work, "THICKEN", 38.0)
        out = apply_la2a(tmp, "24", "30")
    elif chain_name == "verve_showtime":
        tmp = apply_verve(work, "VINTAGIZE", 40.0)
        out = apply_showtime(tmp, dry_g=0.68, amp_g=0.32)
    elif chain_name == "ua610_la2a":
        tmp = apply_610(work, lo_gain=1.5, hi_gain=1.5, level=6.0)
        out = apply_la2a(tmp, "26", "30")
    elif chain_name == "ua610_plate":
        tmp = apply_610(work, lo_gain=0.0, hi_gain=1.5, level=6.0)
        out = apply_plate(tmp, decay="2.2 s", mix=18.0, low_cut="180 Hz")
    elif chain_name == "verve_vintagize_lexicon":
        tmp = apply_verve(work, "VINTAGIZE", 36.0)
        out = apply_lexicon(tmp, program="LgHall B", bass=" 3.0 s", mid=" 2.6 s", diffusion=36.0, dry_g=0.76, wet_g=0.28)
    elif chain_name == "polymax_pad_lexicon":
        tmp = lowpass_gentle(work, 4200.0)
        tmp = apply_verve(tmp, "WARM", 48.0)
        out = apply_lexicon(tmp, program="LgHall B", bass=" 3.0 s", mid=" 2.6 s", diffusion=40.0, dry_g=0.72, wet_g=0.34)
    elif chain_name == "polymax_arp_plate":
        tmp = lowpass_gentle(work, 5800.0)
        out = apply_plate(tmp, decay="2.6 s", mix=26.0, low_cut="180 Hz")
    else:
        out = work

    # Slice second pass for seamless wrapped loop tails!
    if is_loop:
        sliced = out[:, target_frames : 2 * target_frames]
    else:
        sliced = out[:, :target_frames]
    return np.clip(sliced, -0.99, 0.99).astype(np.float32)

# Render UADx PolyMAX MIDI items first
pm_results = {}
for pj in req.get("polymax_jobs", []):
    pm = get_pl(P_POLY)
    pm.reset()
    # Gentle warm retro cutoff tuning if parameter exists
    for cname in ("filter_cutoff", "cutoff", "vcf_cutoff", "lp_cutoff"):
        if cname in pm.parameters:
            try:
                pm.parameters[cname].raw_value = 0.42 if "pad" in pj["patch_key"] else 0.60
                print(f"POLY_PARAM {pj['id']} {cname} -> {getattr(pm, cname)}", flush=True)
            except Exception as e:
                print(f"POLY_PARAM_ERR {cname}: {e}", flush=True)
    # Render 2 full passes in MIDI so envelope & filter settle cleanly into pass 2!
    target_frames = int(round(pj["bars"] * BAR_SEC * SR))
    pass_sec = pj["bars"] * BAR_SEC
    msgs = []
    for rep in (0, 1):
        off = rep * pass_sec
        for e in pj["midi_events"]:
            msgs.append((bytes([e["status"], e["note"], e["vel"]]), e["t"] + off))
    raw_2x = pm(msgs, duration=pass_sec * 2.0 + 0.5, sample_rate=SR)
    raw_2x = to_stereo_48k(raw_2x, SR)
    pass2 = raw_2x[:, target_frames : 2 * target_frames]
    proc = run_chain(pass2, pj["uad_chain"], True, target_frames)
    sf.write(pj["out_wav"], proc.T, SR, subtype="FLOAT")
    rms = float(np.sqrt(np.mean(proc**2)))
    pm_results[pj["id"]] = {"rms": rms, "frames": int(proc.shape[1])}
    print(f"DONE_PM {pj['id']} {pj['uad_chain']} rms={rms:.4f} frames={proc.shape[1]}", flush=True)

vsl_results = {}
for vj in req.get("vsl_jobs", []):
    x, sr = sf.read(vj["in_wav"], always_2d=True, dtype="float32")
    x = to_stereo_48k(x.T, sr)
    target_frames = int(round(vj["bars"] * BAR_SEC * SR))
    proc = run_chain(x, vj["uad_chain"], bool(vj["is_loop"]), target_frames)
    sf.write(vj["out_wav"], proc.T, SR, subtype="FLOAT")
    rms = float(np.sqrt(np.mean(proc**2)))
    vsl_results[vj["id"]] = {"rms": rms, "frames": int(proc.shape[1])}
    print(f"DONE_VSL {vj['id']} {vj['uad_chain']} rms={rms:.4f} frames={proc.shape[1]}", flush=True)

print("UAD_JSON:" + json.dumps({"vsl": vsl_results, "polymax": pm_results}), flush=True)
'''


def render_and_process_all(
    vsl_specs: list[dict[str, Any]],
    polymax_specs: list[dict[str, Any]],
    out_root: Path,
    *,
    clean_dir: bool = True,
) -> list[dict[str, Any]]:
  """Render raw VSL on m4.local, process VSL + PolyMAX through UAD/UADx on m4.local, master on Linux."""
  pack_dir = out_root / PACK_REL_DIR
  pack_dir.mkdir(parents=True, exist_ok=True)
  if clean_dir:
    for old_w in pack_dir.glob("*.wav"):
      old_w.unlink()

  with tempfile.TemporaryDirectory(prefix="walle2815_uad_") as td:
    td_p = Path(td)
    # 1. Render raw VSL stems on m4.local using existing verified VSL batch runner
    payload_jobs = []
    for i, sp in enumerate(vsl_specs):
      dur = round(sp["bars"] * B.BAR_SEC + (3.2 if sp["is_loop"] else 1.2), 2)
      payload_jobs.append({
          "id": f"vsl_{i:02d}",
          "patch_key": sp["patch_key"],
          "patch_uri": None if sp["patch_key"] == "steinway" else B.VSL_PATCHES[sp["patch_key"]],
          "mixer_preset": None if sp["patch_key"] == "steinway" else B.VSL_MIXER.get(sp["patch_key"]),
          "midi_events": sp["events"],
          "duration_sec": dur,
          "wav_path": f"/tmp/w2815_raw_{i:02d}.wav",
      })
    req_p = td_p / "vsl_req.json"
    req_p.write_text(json.dumps({"sample_rate": B.RENDER_SR, "jobs": payload_jobs}), encoding="utf-8")
    subprocess.check_call(["scp", "-q", str(req_p), f"{B.MAC_HOST}:/tmp/at_vsl_req.json"])

    remote_vsl_py = r'''
import json, sys, pathlib
sys.path.insert(0, "/Users/johndpope/song-vst-bridge")
import synchron_bridge_mac as SB

req = json.loads(pathlib.Path("/tmp/at_vsl_req.json").read_text())
sr = int(req["sample_rate"])
sync_pl, st_json, summary = SB.extract_vsl_logicx_state()

sync_jobs, pno_jobs = [], []
for j in req["jobs"]:
    if j["patch_key"] == "steinway":
        pno_jobs.append({
            "id": j["id"], "midi_events": j["midi_events"],
            "duration_sec": j["duration_sec"], "wav_path": j["wav_path"], "load_wait_sec": 3.2,
        })
    else:
        title = j["patch_uri"].split("/")[-1].replace(".vsynpatch", "")
        state = SB._make_single_patch_state(st_json, j["patch_uri"], title, range_from=21, range_to=108)
        if j["mixer_preset"]:
            try:
                SB._apply_mixer_preset(state, j["mixer_preset"])
            except Exception:
                pass
        pl_b64 = SB.build_modified_plist(sync_pl, state, strip_data=True)
        sync_jobs.append({
            "id": j["id"], "plist_b64": pl_b64, "midi_events": j["midi_events"],
            "duration_sec": j["duration_sec"], "wav_path": j["wav_path"], "load_wait_sec": 1.4,
        })

out = {"sync": {"results": []}, "piano": {"results": []}}
if pno_jobs:
    out["piano"] = SB._call_render_bin({
        "action": "render_batch", "component_path": SB.PIANOS_COMPONENT_PATH,
        "sample_rate": sr, "load_wait_sec": 3.2, "jobs": pno_jobs,
    }, timeout=600.0)
    silent = [pj for pj, r in zip(pno_jobs, out["piano"].get("results", [])) if float(r.get("rms", 0.0)) < 1e-5]
    if silent:
        for pj in silent:
            pj["load_wait_sec"] = 5.0
        retry = SB._call_render_bin({
            "action": "render_batch", "component_path": SB.PIANOS_COMPONENT_PATH,
            "sample_rate": sr, "load_wait_sec": 5.0, "jobs": silent,
        }, timeout=600.0)
        by_id = {r["id"]: r for r in out["piano"].get("results", [])}
        for r in retry.get("results", []):
            by_id[r["id"]] = r
        out["piano"]["results"] = list(by_id.values())
if sync_jobs:
    out["sync"] = SB._call_render_bin({"action": "render_batch", "sample_rate": sr, "jobs": sync_jobs}, timeout=600.0)
print("JSON_RESULT:" + json.dumps(out), flush=True)
'''
    print(f"Rendering {len(vsl_specs)} raw VSL stems on {B.MAC_HOST} ...", flush=True)
    t0 = time.time()
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", B.MAC_HOST, f"~/song-vst-bridge/.venv/bin/python - <<'EOF'\n{remote_vsl_py}\nEOF"],
        capture_output=True, text=True, timeout=720,
    )
    if proc.returncode != 0:
      raise RuntimeError(f"m4.local VSL batch render failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    res_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("JSON_RESULT:")][-1]
    res = json.loads(res_line[len("JSON_RESULT:"):])
    rms_by_id = {}
    for bkt in ("sync", "piano"):
      for r in res.get(bkt, {}).get("results", []):
        rms_by_id[r.get("id")] = float(r.get("rms", 0.0))
    for i, sp in enumerate(vsl_specs):
      r = rms_by_id.get(f"vsl_{i:02d}", 0.0)
      if r < 1e-5:
        raise RuntimeError(f"Raw VSL stem {sp['rel_path']} ({sp['patch_key']}) rendered silent (rms={r})")
    print(f"Raw VSL batch complete in {time.time() - t0:.1f}s ({len(vsl_specs)} stems OK)", flush=True)

    # 2. Run remote UAD/UADx processing + PolyMAX rendering via Pedalboard
    uad_req = {
        "vsl_jobs": [
            {
                "id": f"vsl_{i:02d}",
                "in_wav": f"/tmp/w2815_raw_{i:02d}.wav",
                "out_wav": f"/tmp/w2815_uad_vsl_{i:02d}.wav",
                "bars": sp["bars"],
                "is_loop": sp["is_loop"],
                "uad_chain": sp["uad_chain"],
            }
            for i, sp in enumerate(vsl_specs)
        ],
        "polymax_jobs": [
            {
                "id": f"pm_{i:02d}",
                "patch_key": sp["patch_key"],
                "midi_events": sp["midi_events"],
                "out_wav": f"/tmp/w2815_uad_pm_{i:02d}.wav",
                "bars": sp["bars"],
                "uad_chain": sp["uad_chain"],
            }
            for i, sp in enumerate(polymax_specs)
        ],
    }
    uad_req_p = td_p / "uad_req.json"
    uad_req_p.write_text(json.dumps(uad_req), encoding="utf-8")
    uad_py_p = td_p / "uad_process_walle2815.py"
    uad_py_p.write_text(REMOTE_UAD_SCRIPT, encoding="utf-8")
    subprocess.check_call(["scp", "-q", str(uad_req_p), f"{B.MAC_HOST}:/tmp/walle2815_uad_req.json"])
    subprocess.check_call(["scp", "-q", str(uad_py_p), f"{B.MAC_HOST}:/tmp/uad_process_walle2815.py"])

    print(f"Processing {len(vsl_specs)} VSL + {len(polymax_specs)} PolyMAX stems through UAD/UADx on {B.MAC_HOST} ...", flush=True)
    t1 = time.time()
    p2 = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", B.MAC_HOST, f"{MAC_PY} /tmp/uad_process_walle2815.py"],
        capture_output=True, text=True, timeout=600,
    )
    for ln in p2.stdout.splitlines():
      if ln.startswith(("DONE_", "POLY_PARAM", "UAD_JSON:")):
        print("  " + ln[:140], flush=True)
    if p2.returncode != 0:
      raise RuntimeError(f"m4.local UAD processing failed:\n{p2.stdout[-1500:]}\n{p2.stderr[-1500:]}")
    print(f"UAD/UADx processing complete in {time.time() - t1:.1f}s", flush=True)

    # 3. Pull all 14 UAD-processed WAVs back to Linux and master via B.master_stem()
    all_jobs: list[tuple[dict[str, Any], str]] = []
    for i, sp in enumerate(vsl_specs):
      all_jobs.append((sp, f"/tmp/w2815_uad_vsl_{i:02d}.wav"))
    for i, sp in enumerate(polymax_specs):
      all_jobs.append((sp, f"/tmp/w2815_uad_pm_{i:02d}.wav"))
    all_jobs.sort(key=lambda pair: pair[0]["rel_path"])

    meta_out: list[dict[str, Any]] = []
    for idx, (sp, remote_wav) in enumerate(all_jobs):
      local_raw = td_p / f"stem_{idx:02d}.wav"
      subprocess.check_call(["scp", "-q", f"{B.MAC_HOST}:{remote_wav}", str(local_raw)])
      arr, sr = sf.read(str(local_raw), always_2d=True, dtype="float32")
      arr48 = B.resample_48k(arr, sr)
      n_frames = B.expected_frames(sp["bars"])
      processed = B.master_stem(
          arr48,
          n_frames,
          hpf_hz=sp["hpf_hz"],
          target_rms_db=sp["target_rms_db"] - 5.5,
          is_loop=sp["is_loop"],
          max_peak=0.33,
          crossfade_sec=0.06,
      )
      dst = out_root / sp["rel_path"]
      sf.write(str(dst), processed, B.SR, subtype="PCM_16")
      pk = float(np.max(np.abs(processed)))
      rms_db = 20.0 * np.log10(max(float(np.sqrt(np.mean(processed * processed))), 1e-8))
      print(
          f"  [MASTER] {Path(sp['rel_path']).name:74s} {len(processed):7d}f peak={pk:.3f} rms={rms_db:5.1f} dBFS [{sp['uad_chain']}]",
          flush=True,
      )
      rec = {
          "rel_path": sp["rel_path"],
          "engine": sp["engine"],
          "patch": sp["patch_key"],
          "uad_chain": sp["uad_chain"],
          "bars": sp["bars"],
          "frames": len(processed),
          "bpm": B.BPM,
          "key": "Dm",
          "compat": sp["compat"],
          "is_loop": sp["is_loop"],
          "rms_dbfs": round(rms_db, 2),
          "peak": round(pk, 4),
          "description": sp["description"],
      }
      if sp.get("remix_report"):
        rep = sp["remix_report"]
        rec["ngram4_overlap"] = round(float(rep.get("ngram4_overlap", 0.0)), 4)
        rec["passed_similarity_gate"] = bool(rep.get("passed_similarity_gate", False))
      meta_out.append(rec)
    return meta_out


def main() -> int:
  import argparse
  ap = argparse.ArgumentParser()
  ap.add_argument("--only-ending", action="store_true", help="Re-render only stem 14 ending cadence and update manifest.")
  args = ap.parse_args()

  t0 = time.time()
  print("=== Stage 1: Multi-Section SheetSage2 Transcription (WALL-E Track 02) ===", flush=True)
  sec_meta = transcribe_sections()

  print("\n=== Stage 2: ABC-Remixer + Wonder Chord Locking ===", flush=True)
  vsl_specs, polymax_specs, remix_summary = build_specs(sec_meta)

  m_path = B.CATALOG_ROOT / PACK_REL_DIR / "KIT_MANIFEST.json"
  if args.only_ending:
    end_specs = [sp for sp in vsl_specs if "14_Ending_" in sp["rel_path"]]
    print(f"\n=== Stage 3 (--only-ending): Render & UAD/UADx Chain ({len(end_specs)} stem) ===", flush=True)
    new_meta = render_and_process_all(end_specs, [], B.CATALOG_ROOT, clean_dir=False)
    manifest = json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {"stems": []}
    by_rel = {s["rel_path"]: s for s in manifest.get("stems", [])}
    for s in new_meta:
      by_rel[s["rel_path"]] = s
    manifest["stems"] = [by_rel[k] for k in sorted(by_rel)]
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDONE (--only-ending) in {time.time() - t0:.1f}s -> updated {m_path}", flush=True)
    return 0

  print(f"\n=== Stage 3: Render & UAD/UADx Analog Chain ({len(vsl_specs)} VSL + {len(polymax_specs)} PolyMAX) ===", flush=True)
  meta = render_and_process_all(vsl_specs, polymax_specs, B.CATALOG_ROOT)

  manifest = {
      "album": "WALL-E - Thomas Newman",
      "track": "02 из Thomas.Newman.-.WALL-E.2008.EAC.Wavpack.Scans.FatC.zip (2815 A.D.)",
      "kit_rel_dir": PACK_REL_DIR,
      "key": "Dm",
      "bpm": 84.0,
      "harmony": "Wonder: Fmaj7 -> C(add9) -> Bbmaj7 -> Dm(add9)",
      "sections": remix_summary,
      "stems": meta,
  }
  m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
  print(f"\nDONE in {time.time() - t0:.1f}s -> {len(meta)} stems + {m_path}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

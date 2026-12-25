#!/usr/bin/env python3
"""Build the 18-stem "Angles, Gestures & New Vienna Libraries" pack into:
  ~/Documents/AmbientTown_Catalogs/Newman_Pocket_Dm_84bpm/10_Angles_And_Gestures_Dm_84bpm/

Taps 12+ newly installed Vienna Synchron libraries on m4.local (all verified ok=True @ MIDI 62):
  - Soft Imperial, Celestial Strings, Angelic Choir, Fujara Flute, Harp Glissandos (D minor),
    Violin Runs (minor), Small Percussion (Caxixi, Woodblocks, Crotales), Space Organ,
    Pummerin + Pummerin reverse.
ZERO brass/trumpet (Big Bang Orchestra excluded). NEVER touches GPU 1 or calls POST /free.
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

PACK_REL_DIR = "10_Angles_And_Gestures_Dm_84bpm"

NEW_VSL_PATCHES = {
    "soft_imperial": "vol://at.co.vsl.sy.ilokteaser.softimp:public/patches/03 Soft Imperial/Soft Imperial.vsynpatch",
    "celestial_pad": "vol://at.co.vsl.sy.ilokteaser.celstr:public/patches/04 Celestial Strings/Celestial Strings Pad.vsynpatch",
    "angelic_choir": "vol://at.co.vsl.sy.angelicchoir:public/patches/08 Angelic Choir/11 Sopran-16 sus AA.vsynpatch",
    "fujara_vib": "vol://at.co.vsl.sy.ilokteaser.fujara:public/patches/02 Fujara Flute/02 Fujara Long Vibrato.vsynpatch",
    "fujara_cres": "vol://at.co.vsl.sy.ilokteaser.fujara:public/patches/02 Fujara Flute/04 Fujara cres short.vsynpatch",
    "harp_gliss_dm": "vol://at.co.vsl.sy.ilokteaser.harpgliss:public/patches/06 Harp Glissandos/02 Minor/03 HA_gliss_D-mi.vsynpatch",
    "violin_runs_min": "vol://at.co.vsl.sy.ilokteaser.viruns:public/patches/05 Violin Runs/01 Violins Octave Runs/26 Violins runs minor.vsynpatch",
    "small_boobams": "vol://at.co.vsl.sy.smallperc:public/patches/07 Small Percussion/01 Boobams.vsynpatch",
    "small_woodblocks": "vol://at.co.vsl.sy.smallperc:public/patches/07 Small Percussion/03 Woodblocks.vsynpatch",
    "small_caxixi": "vol://at.co.vsl.sy.smallperc:public/patches/07 Small Percussion/06 Caxixi.vsynpatch",
    "small_shaker": "vol://at.co.vsl.sy.smallperc:public/patches/07 Small Percussion/07 Shaker.vsynpatch",
    "small_crotales": "vol://at.co.vsl.sy.smallperc:public/patches/07 Small Percussion/11 Crotales.vsynpatch",
    "space_organ": "vol://at.co.vsl.sy.spaceorgan:public/patches/10 Space Organ/11 Organ Flutes manual.vsynpatch",
    "pummerin": "vol://at.co.vsl.sy.pummerin:public/patches/09 Jingle bells & Pummerin/02 Pummerin.vsynpatch",
    "pummerin_rev": "vol://at.co.vsl.sy.pummerin:public/patches/09 Jingle bells & Pummerin/03 Pummerin reverse.vsynpatch",
}

B.VSL_PATCHES.update(NEW_VSL_PATCHES)
for _k in NEW_VSL_PATCHES:
  B.VSL_MIXER[_k] = None


def _pick_shawshank_17() -> dict[str, Any]:
  cues = K.load_album_cues("Shawshank")
  return (
      next((c for c in cues if "17 " in c["track"]), None)
      or next((c for c in cues if "08 " in c["track"]), None)
      or cues[0]
  )


def _hairpin_swell_events(prog: list[dict[str, Any]], bars: int = 4, cc14: int = 104) -> list[dict]:
  """Dramatic pp -> mf -> pp CC2/CC11 arch with delayed CC1 vibrato bloom."""
  ev = [B.ev_cc(0, 14, cc14), B.ev_cc(0, 11, 56), B.ev_cc(0, 2, 34), B.ev_cc(0, 1, 22)]
  total_b = bars * 4.0
  default_voicings = [
      [50, 57, 64, 65],  # Dm(add9)
      [58, 62, 65, 69],  # Bbmaj7
      [55, 60, 62, 64],  # C(add9)
      [50, 57, 64, 65],  # Dm(add9)
  ]
  for i in range(int(total_b * 2)):
    bt = i * 0.5
    u = bt / max(1.0, total_b - 0.5)
    arch = float(np.sin(np.pi * u)) ** 1.35
    vib = float(max(0.0, (u - 0.25) / 0.75)) ** 1.1  # delayed vibrato bloom!
    ev.append(B.ev_cc(bt, 11, int(52 + 64 * arch)))
    ev.append(B.ev_cc(bt, 2, int(30 + 68 * arch)))
    ev.append(B.ev_cc(bt, 1, int(20 + 78 * vib * arch)))
  for bi in range(bars):
    ch = prog[bi % len(prog)]
    vs = ch.get("voicing") or default_voicings[bi % len(default_voicings)]
    for p in vs:
      ev.extend(B.ev_note(bi * 4.0, 3.92, p, 64))
  return B.sort_events(ev)


def main() -> int:
  t0 = time.time()
  cue = _pick_shawshank_17()
  print(f"Camera Angle source cue: {cue['album']} / {cue['track']} ({cue['key']}, {cue['bpm']} BPM)", flush=True)
  ast_dm, _, rep = B.make_remixed_dm_ast(cue, seed=1717, bars=4)
  print(f"  -> 4-gram overlap={rep['ngram4_overlap']:.2f}, gate={rep['passed_similarity_gate']}", flush=True)

  pack_dir = B.CATALOG_ROOT / PACK_REL_DIR
  if pack_dir.is_dir():
    for old_w in pack_dir.glob("*.wav"):
      old_w.unlink()

  proga = K.KIT_PROGS["ProgA"]
  proga_pcs = K.PROGA_PCS
  specs: list[dict[str, Any]] = []

  def add(name: str, patch: str, bars: int, events: list[dict], *, hpf: float | None, rms_db: float,
          is_loop: bool = True, compat: str = "Tonic", tag: str = "Purple", desc: str = "", remix_rep: dict | None = None):
    specs.append({
        "rel_path": f"{PACK_REL_DIR}/{name}",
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

  # === A. POLYRHYTHMIC / ASYMMETRIC LOOPS (3, 5, 7 bars!) ===
  # 01 Poly 3-bar: Soft Imperial rubato Dm(add9) ripples
  ev = [B.ev_cc(0, 14, 56)]
  rub = [0.00, 0.03, 0.05, 0.02, 0.04, 0.06, 0.01, 0.04]
  rip_bars = [
      [50, 57, 62, 64, 65, 64, 62, 57],
      [50, 57, 65, 69, 64, 62, 57, 64],
      [50, 55, 62, 64, 67, 64, 62, 57],
  ]
  for bi, pat in enumerate(rip_bars):
    ev.append(B.ev_cc(bi * 4.0, 64, 0))
    ev.append(B.ev_cc(bi * 4.0 + 0.05, 64, 114))
    ev.extend(B.ev_note(bi * 4.0, 3.85, 38, 48))
    for si, p in enumerate(pat):
      bt = bi * 4.0 + si * 0.5 + rub[si]
      if bt < 11.82:
        ev.extend(B.ev_note(bt, 1.15, p, 52 if si % 4 == 0 else 40))
  ev.append(B.ev_cc(11.92, 64, 0))
  add("01_Poly_Keys_SoftImperial_RubatoRipples_Dm_84bpm_3bar_Tonic_Loop_VSL.wav",
      "soft_imperial", 3, B.sort_events(ev), hpf=35.0, rms_db=-19.0, compat="Tonic", tag="Green",
      desc="3-bar polyrhythmic Soft Imperial rubato Dm(add9) ripples (CC14=56)")

  # 02 Poly 5-bar: Fujara Flute haunting overtone breaths (~60% air)
  ev = [B.ev_cc(0, 14, 92), B.ev_cc(0, 11, 74), B.ev_cc(0, 2, 54)]
  for i in range(20):
    ev.append(B.ev_cc(i, 11, int(62 + 38 * max(0.0, np.sin(np.pi * (i % 10) / 9.0)))))
  for bt, dur, p, v in [(0.5, 3.6, 62, 64), (7.0, 2.8, 69, 58), (12.5, 3.2, 65, 60), (17.2, 2.1, 62, 54)]:
    ev.extend(B.ev_note(bt, dur, p, v))
  add("02_Poly_Winds_Fujara_OvertoneBreath_Dm_84bpm_5bar_Tonic_Loop_VSL.wav",
      "fujara_vib", 5, B.sort_events(ev), hpf=90.0, rms_db=-19.5, compat="Tonic", tag="Purple",
      desc="5-bar polyrhythmic Fujara wooden overtone flute breaths (CC14=92)")

  # 03 Poly 3-bar: Small Percussion Caxixi dry shaker pulse (MIDI 62 verified!)
  ev = [B.ev_cc(0, 14, 56)]
  for bi in range(3):
    for si in range(12):
      bt = bi * 4.0 + si * (4.0 / 12.0)
      v = 80 if si in (0, 3, 6, 9) else 52
      ev.extend(B.ev_note(bt, 0.25, 62, v))
  add("03_Poly_Perc_SmallPerc_CaxixiPulse_Dm_84bpm_3bar_Tonic_Loop_VSL.wav",
      "small_caxixi", 3, B.sort_events(ev), hpf=280.0, rms_db=-20.0, compat="Tonic", tag="Orange",
      desc="3-bar dry organic Caxixi shaker groove (Small Percussion, CC14=56)")

  # 04 Poly 5-bar: Small Percussion Woodblock clockwork (MIDI 62 prominent!)
  ev = [B.ev_cc(0, 14, 62)]
  wb_pat = [
      (0.0, 62, 78), (1.0, 62, 54), (1.5, 62, 62), (2.5, 62, 68), (3.5, 62, 52),
      (4.0, 62, 76), (5.0, 62, 56), (6.0, 62, 62), (6.5, 62, 70), (7.5, 62, 52),
      (8.0, 62, 78), (9.5, 62, 60), (10.5, 62, 68), (11.0, 62, 52),
      (12.0, 62, 74), (13.0, 62, 54), (13.5, 62, 64), (14.5, 62, 58), (15.5, 62, 52),
      (16.0, 62, 78), (17.5, 62, 62), (18.5, 62, 66), (19.5, 62, 52),
  ]
  for bt, p, v in wb_pat:
    ev.extend(B.ev_note(bt, 0.25, p, v))
  add("04_Poly_Perc_SmallPerc_WoodblockPocket_Dm_84bpm_5bar_Tonic_Loop_VSL.wav",
      "small_woodblocks", 5, B.sort_events(ev), hpf=240.0, rms_db=-19.5, compat="Tonic", tag="Orange",
      desc="5-bar dry wooden clockwork Woodblock groove (Small Percussion, CC14=62)")

  # 05 Poly 7-bar: Small Percussion Crotales starlight chimes (healthy decay + RMS!)
  ev = [B.ev_cc(0, 14, 78)]
  cr_notes = [
      (0.0, 3.8, 62, 72), (3.0, 3.5, 69, 64),
      (6.5, 3.8, 65, 68), (10.0, 3.5, 62, 66),
      (14.0, 3.8, 69, 70), (18.0, 3.6, 65, 64),
      (21.5, 3.5, 62, 68), (24.5, 3.0, 69, 60),
  ]
  for bt, d, p, v in cr_notes:
    ev.extend(B.ev_note(bt, d, p, v))
  add("05_Poly_Bell_Crotales_Starlight_Dm_84bpm_7bar_Tonic_Loop_VSL.wav",
      "small_crotales", 7, B.sort_events(ev), hpf=400.0, rms_db=-20.5, compat="Tonic", tag="Yellow",
      desc="7-bar crystalline bronze Crotales starlight chimes in Dm (Small Percussion)")

  # === B. 4 CAMERA ANGLES OF ONE SHAWSHANK CUE (Track 17 native 4/4 Dm) ===
  # 06 Angle 1: Close Whisper (Soft Imperial)
  ev_a1 = K._custom_remix_events(
      ast_dm, 4, bar_pcs=proga_pcs, low=57, high=79, max_notes=10,
      cc14=48, vel=48, min_gap=0.30, sparse=True, lh_prog=proga, repedal=True,
  )
  add("06_Angle1_Whisper_SoftImperial_Intimate_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
      "soft_imperial", 4, ev_a1, hpf=35.0, rms_db=-18.5, compat="ProgA", tag="Green",
      desc=f"Camera Angle 1 (Whisper): dry close Soft Imperial ballad (Shawshank 17, 4-gram={rep['ngram4_overlap']:.2f})",
      remix_rep=rep)

  # 07 Angle 2: Hairpin Swell + Delayed Vibrato (Violins 14)
  add("07_Angle2_Swell_Strings_HairpinVibrato_Dm_84bpm_4bar_ProgA_Loop_VSL.wav",
      "violins14_sus", 4, _hairpin_swell_events(proga, bars=4, cc14=104),
      hpf=70.0, rms_db=-19.5, compat="ProgA", tag="Blue",
      desc="Camera Angle 2 (Swell): dramatic pp->mf->pp CC2/CC11 arch + delayed CC1 vibrato bloom on ProgA")

  # 08 Angle 3: Short Rhythmic Spiccato Bounce (Cellos 8)
  ev = [B.ev_cc(0, 14, 48)]
  sp_bars = [
      [38, 45, 50, 45, 38, 45, 52, 45],
      [46, 53, 50, 53, 46, 53, 57, 53],
      [48, 55, 52, 55, 48, 55, 50, 55],
      [38, 45, 50, 45, 38, 45, 53, 45],
  ]
  for bi, pat in enumerate(sp_bars):
    for si, p in enumerate(pat):
      ev.extend(B.ev_note(bi * 4.0 + si * 0.5, 0.25, p, 72 if si % 4 == 0 else 50))
  add("08_Angle3_Short_Strings_SpiccatoBounce_Dm_84bpm_4bar_ProgA_Loop_VSL.wav",
      "cello_spicc", 4, B.sort_events(ev), hpf=45.0, rms_db=-19.0, compat="ProgA", tag="Orange",
      desc="Camera Angle 3 (Short): ultra-dry Cellos 8 spiccato bounce on ProgA (CC14=48)")

  # 09 Angle 4: Distant Ghost Halo (Celestial Strings Pad)
  ev = [B.ev_cc(0, 14, 124), B.ev_cc(0, 11, 76), B.ev_cc(0, 2, 46)]
  for i in range(32):
    ev.append(B.ev_cc(i, 11, int(62 + 28 * np.sin(np.pi * i / 31.0))))
  for p, v in [(50, 52), (57, 50), (64, 46), (65, 46)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  add("09_Angle4_Ghost_CelestialStrings_Halo_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
      "celestial_pad", 8, B.sort_events(ev), hpf=70.0, rms_db=-20.5, compat="Tonic", tag="Blue",
      desc="Camera Angle 4 (Ghost): wide ethereal Celestial Strings halo in Dm (CC14=124)")

  # === C. ETHEREAL CHOIR & SPACE ORGAN ===
  # 10 Halo: Angelic Choir 16 Sopranos AA on Hope
  hope_voicings = [
      [65, 69, 72],  # Fmaj
      [64, 67, 72],  # C/E
      [62, 65, 69],  # Dm
      [62, 65, 70],  # Bb
  ]
  ev = [B.ev_cc(0, 14, 122), B.ev_cc(0, 11, 66), B.ev_cc(0, 2, 44)]
  for i in range(32):
    ev.append(B.ev_cc(i, 11, int(58 + 38 * np.sin(np.pi * i / 31.0))))
  for hi, vs in enumerate(hope_voicings):
    for p in vs:
      ev.extend(B.ev_note(hi * 8.0, 7.90, p, 52))
  add("10_Halo_Choir_AngelicSoprano_Dm_84bpm_8bar_Hope_Loop_VSL.wav",
      "angelic_choir", 8, B.sort_events(ev), hpf=180.0, rms_db=-20.5, compat="Hope", tag="Blue",
      desc="Wide pp wordless Angelic Choir (16 Sopranos AA) Hope swell (CC14=122)")

  # 11 Drone: Space Organ Flutes manual Dm(add9)
  ev = [B.ev_cc(0, 14, 116), B.ev_cc(0, 11, 74)]
  for i in range(32):
    ev.append(B.ev_cc(i, 11, int(62 + 24 * np.sin(2.0 * np.pi * i / 32.0))))
  for p, v in [(50, 56), (57, 52), (62, 48), (64, 46)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  add("11_Drone_Organ_SpaceFlutes_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
      "space_organ", 8, B.sort_events(ev), hpf=50.0, rms_db=-20.5, compat="Tonic", tag="Blue",
      desc="Warm breathing Space Organ Flutes Dm(add9) drone (CC14=116)")

  # === D. SPARSE CHANCE MICRO-GESTURES ===
  # 12 Gesture: Fujara crescendo call + breathing air
  ev = [B.ev_cc(0, 14, 96), B.ev_cc(0, 11, 96)]
  ev.extend(B.ev_note(0.5, 4.8, 62, 82))
  ev.extend(B.ev_note(6.0, 3.8, 69, 74))
  ev.extend(B.ev_note(10.8, 3.2, 62, 68))
  add("12_Gesture_Winds_FujaraCrescendo_Dm_84bpm_4bar_Tonic_Loop_VSL.wav",
      "fujara_cres", 4, B.sort_events(ev), hpf=90.0, rms_db=-20.0, compat="Tonic", tag="Purple",
      desc="Sparse chance gesture: Fujara crescendo call + resting silence")

  # 13 Gesture: Pure-tone Flute harmonic 3-note call + silence
  ev = [B.ev_cc(0, 14, 88), B.ev_cc(0, 11, 84), B.ev_cc(0, 2, 76), B.ev_cc(0, 1, 56)]
  ev.extend(B.ev_note(1.0, 2.2, 74, 64))
  ev.extend(B.ev_note(3.5, 1.8, 76, 58))
  ev.extend(B.ev_note(6.0, 3.2, 81, 62))
  add("13_Gesture_Winds_FluteHarmonicAir_Dm_84bpm_4bar_Tonic_Loop_VSL.wav",
      "flute_sus", 4, B.sort_events(ev), hpf=200.0, rms_db=-20.0, compat="Tonic", tag="Purple",
      desc="Sparse chance gesture: pure-tone Flute 3-note call + 2 bars air")

  # 14 Gesture: Solo Cello fp -> swell -> sigh
  ev = [B.ev_cc(0, 14, 82), B.ev_cc(0, 11, 96), B.ev_cc(0, 2, 80), B.ev_cc(0, 1, 36)]
  for bt, cc11, cc2, cc1 in [(0.5, 96, 82, 30), (1.0, 48, 38, 26), (3.5, 108, 90, 74), (6.5, 42, 34, 48), (11.0, 78, 66, 62), (14.5, 24, 24, 30)]:
    ev.extend([B.ev_cc(bt, 11, cc11), B.ev_cc(bt, 2, cc2), B.ev_cc(bt, 1, cc1)])
  ev.extend(B.ev_note(0.5, 5.8, 57, 74))
  ev.extend(B.ev_note(7.0, 3.5, 53, 62))
  ev.extend(B.ev_note(11.0, 4.0, 50, 58))
  add("14_Gesture_Strings_CelloFpSigh_Dm_84bpm_4bar_Tonic_Loop_VSL.wav",
      "cello_solo_sus", 4, B.sort_events(ev), hpf=70.0, rms_db=-20.0, compat="Tonic", tag="Purple",
      desc="Sparse chance gesture: Solo Cello fp->swell->sigh A3->F3->D3")

  # === E. REAL SAMPLED TRANSITIONS & CATHEDRAL BELLS (OneShot) ===
  # 15 Accent: Real Harp D-minor Glissando
  ev = [B.ev_cc(0, 14, 86)]
  ev.extend(B.ev_note(0.0, 4.8, 62, 86))
  add("15_Accent_Harp_GlissDMinor_Dm_84bpm_2bar_Tonic_OneShot_VSL.wav",
      "harp_gliss_dm", 2, B.sort_events(ev), hpf=80.0, rms_db=-20.0, is_loop=False, compat="Tonic", tag="Yellow",
      desc="Real sampled Vienna D-minor Harp Glissando transition (OneShot)")

  # 16 Accent: Real Minor Violin Run
  ev = [B.ev_cc(0, 14, 88)]
  ev.extend(B.ev_note(0.0, 4.6, 62, 84))
  add("16_Accent_Strings_ViolinRunMinor_Dm_84bpm_2bar_Tonic_OneShot_VSL.wav",
      "violin_runs_min", 2, B.sort_events(ev), hpf=120.0, rms_db=-19.5, is_loop=False, compat="Tonic", tag="Yellow",
      desc="Real sampled Vienna minor Violins 14 octave run transition (OneShot)")

  # 17 Accent: Pummerin Reverse Cathedral Bell Swell
  ev = [B.ev_cc(0, 14, 96)]
  ev.extend(B.ev_note(0.0, 10.5, 62, 82))
  add("17_Accent_Bell_PummerinReverseSwell_Dm_84bpm_4bar_Tonic_OneShot_VSL.wav",
      "pummerin_rev", 4, B.sort_events(ev), hpf=40.0, rms_db=-20.5, is_loop=False, compat="Tonic", tag="Yellow",
      desc="Real Vienna Pummerin reverse cathedral bell pre-swell (OneShot)")

  # 18 Accent: Pummerin Cathedral Bell Toll
  ev = [B.ev_cc(0, 14, 102)]
  ev.extend(B.ev_note(0.0, 10.5, 62, 82))
  add("18_Accent_Bell_PummerinToll_Dm_84bpm_4bar_Tonic_OneShot_VSL.wav",
      "pummerin", 4, B.sort_events(ev), hpf=40.0, rms_db=-20.0, is_loop=False, compat="Tonic", tag="Yellow",
      desc="Real Vienna Pummerin distant cathedral bell toll (OneShot)")

  print(f"\nRendering {len(specs)} Angles & Gestures VSL stems on m4.local ...", flush=True)
  metas = B.render_vsl_batch(
      specs, B.CATALOG_ROOT,
      on_progress=lambda ev, s, tot: print(f"  [{ev}] {s}/{tot}", flush=True) if ev in ("vsl_start", "piano_start", "piano_done", "sync_start", "sync_done") else None,
  )
  metas.sort(key=lambda m: Path(m["rel_path"]).name)

  pack_manifest = {
      "name": "Angles, Gestures & New Vienna Libraries",
      "pack_rel_dir": PACK_REL_DIR,
      "key": "Dm",
      "bpm": B.BPM,
      "total_stems": len(metas),
      "groups": {
          "polyrhythmic_3_5_7": [Path(m["rel_path"]).name for m in metas[0:5]],
          "four_camera_angles": [Path(m["rel_path"]).name for m in metas[5:9]],
          "choir_and_organ": [Path(m["rel_path"]).name for m in metas[9:11]],
          "chance_micro_gestures": [Path(m["rel_path"]).name for m in metas[11:14]],
          "sampled_transitions_and_bells": [Path(m["rel_path"]).name for m in metas[14:18]],
      },
      "stems": [Path(m["rel_path"]).name for m in metas],
  }
  (pack_dir / "PACK_MANIFEST.json").write_text(json.dumps(pack_manifest, indent=2) + "\n", encoding="utf-8")

  idx_p = B.CATALOG_ROOT / "CATALOG_INDEX.json"
  idx = json.loads(idx_p.read_text(encoding="utf-8"))
  merged = [s for s in idx["stems"] if not str(s["rel_path"]).startswith(PACK_REL_DIR + "/")] + metas
  cues_meta = {
      k: {"album": v["album"], "track": v["track"], "key": v.get("orig_key", "Dm"), "bpm": v.get("orig_bpm", B.BPM)}
      for k, v in idx.get("source_cues_remixed", {}).items()
  }
  cues_meta["angles_shawshank_17"] = {"album": cue["album"], "track": cue["track"], "key": cue["key"], "bpm": cue["bpm"]}
  B.write_docs(B.CATALOG_ROOT, merged, cues_meta)
  print(f"\nDONE: {len(metas)} stems -> {PACK_REL_DIR} in {time.time() - t0:.1f}s")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

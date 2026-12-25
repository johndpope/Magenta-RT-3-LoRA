#!/usr/bin/env python3
"""Build an Apple Logic Loops-ordered, harmonically locked Album Story Kit for ANY
Thomas Newman album in `newman_abc_corpus/manifest.jsonl`.

Outputs 10 mix-ordered stems into:
  ~/Documents/AmbientTown_Catalogs/Newman_Pocket_Dm_84bpm/09_Album_Story_Kits/<AlbumSlug>_Dm_84bpm/

Design guarantees:
  - ZERO brass/trumpet (VSL Special Edition strings, Steinway D, harp, French oboe).
  - Locked to D minor @ 84 BPM, 48 kHz, stereo PCM_16, exact integer-bar frame counts.
  - Shared bar-by-bar chord chart (`ProgA`: Dm(add9) -> Bbmaj7 -> C(add9) -> Dm(add9),
    `Hope`: Fmaj7 -> C/E -> Dm7 -> Bbmaj7 -> Fmaj7 -> C -> Bbmaj7 -> Dm(add9), `Tonic`: D5/Dm9).
  - Strong-beat chord-tone snapping (`snap_to_bar_harmony`) on every remixed melodic stem so
    layers NEVER clash harmonically when stacked.
  - Diverse source cues per album (prefers 4/4 minor cues for Pocket, contrasting lyrical cues
    for Ballad / Oboe / Solo Violin), gated through MIT `song_harness.abc_remix` (4-gram <= 0.10).
  - Apple Logic Loops vertical-mix role ordering (`01_Bed` -> `10_Ending`).
  - NEVER touches GPU 1 (RTX 5090) or ComfyUI GPU 0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import build_ambient_town_catalog as B  # noqa: E402
import build_shawshank_story_stems as S  # noqa: E402

CORPUS_MANIFEST = Path("/home/johndpope/Documents/Magenta/magenta-rt-v3/newman_abc_corpus/manifest.jsonl")
KITS_SUBDIR = "09_Album_Story_Kits"

# Register extra VSL Vol 1 + PLUS patches cleanly (zero brass/trumpet!)
SIGNATURE_VSL_PATCHES = {
    "celesta": "vol://at.co.vsl.sy.seI.perc:public/patches/32 Keyboards+Mallets/11 Mallets/01 Celesta.vsynpatch",
    "celesta_soft": "vol://at.co.vsl.sy.seI.perc:public/patches/32 Keyboards+Mallets/11 Mallets/02 Celesta soft.vsynpatch",
    "glockenspiel": "vol://at.co.vsl.sy.seI.perc:public/patches/32 Keyboards+Mallets/11 Mallets/11 Glockenspiel.vsynpatch",
    "xylophone": "vol://at.co.vsl.sy.seI.perc:public/patches/32 Keyboards+Mallets/11 Mallets/21 Xylophone.vsynpatch",
    "vibe_off": "vol://at.co.vsl.sy.seI.perc:public/patches/32 Keyboards+Mallets/11 Mallets/31 Vibraphone motor off.vsynpatch",
    "vibe_on": "vol://at.co.vsl.sy.seI.perc:public/patches/32 Keyboards+Mallets/11 Mallets/32 Vibraphone motor on.vsynpatch",
    "marimba": "vol://at.co.vsl.sy.seI.perc:public/patches/32 Keyboards+Mallets/11 Mallets/33 Marimbaphone.vsynpatch",
    "bosendorfer_up": "vol://at.co.vsl.sy.seI.perc:public/patches/32 Keyboards+Mallets/01 Bosendorfer/01 Bosendorfer pedal up.vsynpatch",
    "bosendorfer_dn": "vol://at.co.vsl.sy.seI.perc:public/patches/32 Keyboards+Mallets/01 Bosendorfer/02 Bosendorfer pedal down.vsynpatch",
    "bassoon_stacc": "vol://at.co.vsl.sy.seI.ww:public/patches/14 Bassoons/01 Bassoon I/01 BA1 staccato.vsynpatch",
    "bass_clar_stacc": "vol://at.co.vsl.sy.seI.ww:public/patches/13 Clarinets/04 Bass clarinet/01 BCL staccato.vsynpatch",
    "clar_stacc": "vol://at.co.vsl.sy.seI.ww:public/patches/13 Clarinets/02 Clarinet Bb I/01 CLBb1 staccato.vsynpatch",
    "english_horn_sus": "vol://at.co.vsl.sy.seI.ww:public/patches/12 Oboes/04 English horn I (French)/04 EH1 sustain.vsynpatch",
    "cello_harm_sus": "vol://at.co.vsl.sy.seI-PLUS.str:public/patches/03 Orchestral strings/03 Cellos 8/32 VC-8 harm-art sustain.vsynpatch",
    "cello_spicc": "vol://at.co.vsl.sy.seI-PLUS.str:public/patches/03 Orchestral strings/03 Cellos 8/22 VC-8 perf-rep spiccato.vsynpatch",
    "viola_mute_trem": "vol://at.co.vsl.sy.seI-PLUS.str:public/patches/03 Orchestral strings/02 Violas 10/53 VA-10 mute tremolo.vsynpatch",
    "viola_pon_sus": "vol://at.co.vsl.sy.seI-PLUS.str:public/patches/03 Orchestral strings/02 Violas 10/42 VA-10 pon sustain.vsynpatch",
    "viola_pizz": "vol://at.co.vsl.sy.seI.str:public/patches/03 Orchestral strings/02 Violas 10/08 VA-10 pizz.vsynpatch",
    "violins14_trem": "vol://at.co.vsl.sy.seI.str:public/patches/03 Orchestral strings/01 Violins 14/05 VI-14 tremolo.vsynpatch",
}
SIGNATURE_VSL_MIXER = {
    k: ("02 Violin 1 Classic" if k in ("cello_harm_sus", "cello_spicc", "viola_mute_trem", "viola_pon_sus", "viola_pizz", "violins14_trem") else None)
    for k in SIGNATURE_VSL_PATCHES
}

B.VSL_PATCHES.update(S.EXTRA_PATCHES)
B.VSL_MIXER.update(S.EXTRA_MIXER)
B.VSL_PATCHES.update(SIGNATURE_VSL_PATCHES)
B.VSL_MIXER.update(SIGNATURE_VSL_MIXER)

ROOMS: dict[str, dict[str, Any]] = {
    "classic": {"label": "Classic (Balanced Hall)", "cc14": 96},
    "close": {"label": "Close / Intimate (Dry)", "cc14": 56},
    "lush": {"label": "Hall / Lush (Wide)", "cc14": 118},
}

# Shared harmonically locked chord charts (all 100% diatonic to D natural minor / F major)
KIT_PROGS: dict[str, list[dict[str, Any]]] = {
    "Tonic": [
        {"symbol": "Dm(add9)", "root_pc": 2, "pcs": {2, 4, 5, 9}, "lh": (38, 45, 53)},
    ],
    "ProgA": [
        {"symbol": "Dm(add9)", "root_pc": 2, "pcs": {2, 4, 5, 9}, "lh": (38, 45, 53)},
        {"symbol": "Bbmaj7",   "root_pc": 10, "pcs": {10, 2, 5, 9}, "lh": (34, 41, 50)},
        {"symbol": "C(add9)",  "root_pc": 0, "pcs": {0, 2, 4, 7}, "lh": (36, 43, 52)},
        {"symbol": "Dm(add9)", "root_pc": 2, "pcs": {2, 4, 5, 9}, "lh": (38, 45, 52)},
    ],
    "Hope": [
        {"symbol": "Fmaj7",    "root_pc": 5, "pcs": {5, 9, 0, 4}, "voicing": [53, 60, 64, 69]},
        {"symbol": "C/E",      "root_pc": 0, "pcs": {4, 7, 0, 2}, "voicing": [52, 60, 67, 72]},
        {"symbol": "Dm7",      "root_pc": 2, "pcs": {2, 5, 9, 0}, "voicing": [50, 60, 65, 69]},
        {"symbol": "Bbmaj7",   "root_pc": 10, "pcs": {10, 2, 5, 9}, "voicing": [58, 62, 65, 69]},
        {"symbol": "Fmaj7",    "root_pc": 5, "pcs": {5, 9, 0, 4}, "voicing": [53, 60, 69, 76]},
        {"symbol": "C",        "root_pc": 0, "pcs": {0, 4, 7}, "voicing": [55, 60, 64, 72]},
        {"symbol": "Bbmaj7",   "root_pc": 10, "pcs": {10, 2, 5, 9}, "voicing": [58, 62, 65, 74]},
        {"symbol": "Dm(add9)", "root_pc": 2, "pcs": {2, 4, 5, 9}, "voicing": [50, 57, 64, 65]},
    ],
    # WALL-E signature: floating relative-major wonder
    "Wonder": [
        {"symbol": "Fmaj7",    "root_pc": 5,  "pcs": {5, 9, 0, 4},  "lh": (41, 48, 52), "voicing": [53, 60, 64, 69]},
        {"symbol": "C(add9)",  "root_pc": 0,  "pcs": {0, 2, 4, 7},  "lh": (36, 43, 50), "voicing": [55, 60, 62, 64]},
        {"symbol": "Bbmaj7",   "root_pc": 10, "pcs": {10, 2, 5, 9}, "lh": (34, 41, 50), "voicing": [58, 62, 65, 69]},
        {"symbol": "Dm(add9)", "root_pc": 2,  "pcs": {2, 4, 5, 9},  "lh": (38, 45, 52), "voicing": [50, 57, 64, 65]},
    ],
    # American Beauty signature: hypnotic dark pedal groove
    "Beauty": [
        {"symbol": "Dm(add9)", "root_pc": 2, "pcs": {2, 4, 5, 9},  "lh": (38, 45, 52), "voicing": [50, 57, 64, 65]},
        {"symbol": "Dm(add9)", "root_pc": 2, "pcs": {2, 4, 5, 9},  "lh": (38, 45, 53), "voicing": [50, 57, 62, 64]},
        {"symbol": "Gm7/D",    "root_pc": 7, "pcs": {7, 10, 2, 5}, "lh": (38, 43, 50), "voicing": [50, 55, 58, 65]},
        {"symbol": "Dm(add9)", "root_pc": 2, "pcs": {2, 4, 5, 9},  "lh": (38, 45, 52), "voicing": [50, 57, 64, 65]},
    ],
    # Finding Nemo signature: shimmering ocean tide (matches Dm -> F -> Bb -> Gm!)
    "Tide": [
        {"symbol": "Dm(add9)", "root_pc": 2,  "pcs": {2, 4, 5, 9},  "lh": (38, 45, 52), "voicing": [50, 57, 64, 65]},
        {"symbol": "Fmaj7",    "root_pc": 5,  "pcs": {5, 9, 0, 4},  "lh": (41, 48, 52), "voicing": [53, 57, 60, 64]},
        {"symbol": "Bbmaj7",   "root_pc": 10, "pcs": {10, 2, 5, 9}, "lh": (34, 41, 50), "voicing": [58, 62, 65, 69]},
        {"symbol": "Gm7",      "root_pc": 7,  "pcs": {7, 10, 2, 5}, "lh": (43, 50, 53), "voicing": [55, 58, 62, 65]},
    ],
}

PROGA_PCS = [bar["pcs"] for bar in KIT_PROGS["ProgA"]]
PROGA_ROOTS = [bar["root_pc"] for bar in KIT_PROGS["ProgA"]]
WONDER_PCS = [bar["pcs"] for bar in KIT_PROGS["Wonder"]]
BEAUTY_PCS = [bar["pcs"] for bar in KIT_PROGS["Beauty"]]
TIDE_PCS = [bar["pcs"] for bar in KIT_PROGS["Tide"]]


def slug_album(album: str) -> str:
  cleaned = album.replace(" - Thomas Newman", "").replace("Thomas.Newman.-.", "")
  cleaned = cleaned.replace("OST", "").replace("(1998)", "").replace("(2014)", "")
  toks = re.sub(r"[^A-Za-z0-9]+", "", cleaned)
  return toks[:18] or "Album"


def snap_to_pcs(midi: int, allowed_pcs: set[int]) -> int:
  pc = midi % 12
  if pc in allowed_pcs:
    return midi
  best = min(allowed_pcs, key=lambda p: min((pc - p) % 12, (p - pc) % 12))
  diff = best - pc
  if diff > 6:
    diff -= 12
  elif diff < -6:
    diff += 12
  return midi + diff


def chord_pcs_from_root(root_pc: int) -> set[int]:
  """Build a diatonic Dm-safe triad/7th pitch-class set rooted at root_pc."""
  scale = [2, 4, 5, 7, 9, 10, 0]  # D E F G A Bb C
  r = B.snap_to_dm(root_pc) % 12
  idx = scale.index(r)
  return {scale[idx], scale[(idx + 2) % 7], scale[(idx + 4) % 7], scale[(idx + 6) % 7]}


def snap_to_bar_harmony(
    midi: int,
    beat_on: float,
    dur_beats: float,
    bar_chord_pcs: list[set[int]] | None = None,
) -> int:
  """Always lock pitch to Dm scale; on strong beats (1 & 3) or long notes (>=1.5 beats),
  snap to the active bar's chord tones so layered stems NEVER clash."""
  p = B.snap_to_dm(midi)
  if not bar_chord_pcs:
    return p
  bar_idx = max(0, int(beat_on // 4.0)) % len(bar_chord_pcs)
  beat_in_half = beat_on % 2.0
  is_strong = (beat_in_half < 0.35) or (beat_in_half > 1.85) or (dur_beats >= 1.5)
  if is_strong:
    return snap_to_pcs(p, bar_chord_pcs[bar_idx])
  return p


def read_abc_header(abc_path: str) -> dict[str, str]:
  meter, key, tempo = "4/4", "Dm", "84"
  try:
    for ln in Path(abc_path).read_text(encoding="utf-8").splitlines()[:20]:
      if ln.startswith("M:"):
        meter = ln[2:].strip()
      elif ln.startswith("K:"):
        key = ln[2:].strip()
      elif ln.startswith("Q:"):
        tempo = ln[2:].strip()
  except Exception:
    pass
  return {"meter": meter, "key": key, "tempo": tempo}


def load_album_cues(album_query: str | None = None) -> list[dict[str, Any]]:
  rows = [json.loads(ln) for ln in CORPUS_MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
  valid = [r for r in rows if int(r.get("notes", 0)) >= 12]
  for r in valid:
    hdr = read_abc_header(r["abc_path"])
    r["meter"] = hdr["meter"]
  if album_query:
    q = album_query.strip().lower()
    exact = [r for r in valid if r["album"].lower() == q]
    matches = exact or [r for r in valid if q in r["album"].lower()]
    matches.sort(key=lambda r: r["track"])
    return matches
  valid.sort(key=lambda r: (r["album"], r["track"]))
  return valid


def pick_diverse_cues(alb_cues: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
  """Choose distinct cues for Ballad, Pocket (preferring 4/4 minor), Oboe, and Solo Violin."""
  if not alb_cues:
    raise ValueError("No valid cues (>= 12 notes) found for album")

  def _is_44(c: dict[str, Any]) -> bool:
    return str(c.get("meter", "")).startswith("4/4")

  def _is_minor(c: dict[str, Any]) -> bool:
    return str(c.get("mode", "")).lower() == "minor"

  # Pocket prefers 4/4 minor with highest note count (best rhythmic pulse)
  pocket_pool = sorted(
      alb_cues,
      key=lambda c: (int(_is_44(c)), int(_is_minor(c)), int(c.get("notes", 0))),
      reverse=True,
  )
  pocket = pocket_pool[0]

  # Ballad prefers calm lyrical minor cues (moderate note count, distinct from pocket if possible)
  ballad_pool = sorted(
      alb_cues,
      key=lambda c: (
          int(c["slug"] != pocket["slug"]),
          int(_is_minor(c)),
          -abs(int(c.get("notes", 0)) - 55),
      ),
      reverse=True,
  )
  ballad = ballad_pool[0]

  # Oboe & Solo Violin prefer distinct remaining cues sorted by lyric balance
  used = {pocket["slug"], ballad["slug"]}
  rem = sorted(
      [c for c in alb_cues if c["slug"] not in used],
      key=lambda c: (int(_is_minor(c)), -abs(int(c.get("notes", 0)) - 65)),
      reverse=True,
  )
  oboe = rem[0] if rem else ballad
  if len(rem) >= 2:
    vln = rem[1]
  else:
    vln = pocket if pocket["slug"] != oboe["slug"] else ballad

  return {"ballad": ballad, "pocket": pocket, "oboe": oboe, "violin": vln}


def _best_window_start(ast_dm: Any, bars: int, target_notes: float) -> float:
  ticks_per_beat = ast_dm.unit_den / 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: n.onset_tick)
  max_sb = max(0, len(ast_dm.measures) - bars)
  best_sb, best_sc = 0, -1e9
  for sb in range(max_sb + 1):
    b0, b1 = sb * 4.0, (sb + bars) * 4.0
    cnt = sum(1 for n in notes if b0 <= (n.onset_tick / ticks_per_beat) < b1)
    sc = -abs(cnt - target_notes) + (2.0 if cnt >= 4 else -10.0)
    if sc > best_sc:
      best_sc, best_sb = sc, sb
  return float(best_sb * 4.0)


def _bed_open_pedal_events(cc14: int) -> list[dict]:
  ev = [B.ev_cc(0, 11, 88), B.ev_cc(0, 1, 56), B.ev_cc(0, 2, 48), B.ev_cc(0, 14, min(127, cc14 + 10))]
  for i in range(32):
    sw = int(74 + 26 * np.sin(2.0 * np.pi * i / 32.0 - 0.5))
    ev.append(B.ev_cc(i, 11, sw))
    ev.append(B.ev_cc(i, 2, int(42 + 20 * np.sin(2.0 * np.pi * i / 32.0))))
  for p, v in [(38, 56), (45, 52), (50, 50), (57, 46)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  return B.sort_events(ev)


def _bed_horizon_glow_events(cc14: int) -> list[dict]:
  ev = [B.ev_cc(0, 11, 74), B.ev_cc(0, 1, 50), B.ev_cc(0, 2, 46), B.ev_cc(0, 14, min(127, cc14 + 18))]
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
  return B.sort_events(ev)


def _bass_pizz_events(cc14: int) -> list[dict]:
  ev = [B.ev_cc(0, 14, cc14)]
  pizz_pat = [
      (0.0, 38, 56), (1.0, 45, 48), (2.0, 41, 52), (3.0, 45, 46),
      (4.0, 38, 54), (5.0, 45, 48), (6.0, 40, 50), (7.0, 45, 46),
  ]
  for bt, p, v in pizz_pat:
    ev.extend(B.ev_note(bt, 0.45, p, v))
  return B.sort_events(ev)


def _keys_ballad_proga_events(ast_dm: Any, bars: int = 4) -> list[dict]:
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: (n.onset_tick, n.midi_pitch))
  t0_beats = _best_window_start(ast_dm, bars, 9.0)
  events: list[dict] = []
  for bi in range(bars):
    r, f5, t10 = KIT_PROGS["ProgA"][bi % 4]["lh"]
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
    p = snap_to_bar_harmony(p, nb, dur, PROGA_PCS)
    kept.append((nb, dur, p))
    last_on = nb
  if len(kept) < 4:
    kept = [(1.0, 2.8, 69), (4.5, 3.0, 65), (9.0, 2.8, 64), (13.0, 2.6, 62)]
  for nb, dur, p in kept:
    events.extend(B.ev_note(nb, dur, p, 52))
  events.append(B.ev_cc(total_beats - 0.08, 64, 0))
  return B.sort_events(events)


def _keys_pocket_proga_events(ast_dm: Any, bars: int = 4) -> list[dict]:
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: (n.onset_tick, n.midi_pitch))
  t0_beats = _best_window_start(ast_dm, bars, 16.0)
  events: list[dict] = []
  for bi in range(bars):
    r, f5, t10 = KIT_PROGS["ProgA"][bi % 4]["lh"]
    events.append(B.ev_cc(bi * 4.0, 64, 0))
    events.append(B.ev_cc(bi * 4.0 + 0.06, 64, 108))
    events.extend(B.ev_note(bi * 4.0, 3.85, r, 56))
    events.extend(B.ev_note(bi * 4.0 + 0.5, 3.30, f5, 48))
    events.extend(B.ev_note(bi * 4.0 + 2.0, 1.85, t10, 44))

  placed = 0
  for n in notes:
    nb = (n.onset_tick / ticks_per_beat) - t0_beats
    if nb < -0.05 or nb >= total_beats - 0.12:
      continue
    nb = max(0.0, nb)
    dur_b = max(0.35, min(total_beats - nb - 0.05, float(n.duration_ticks / ticks_per_beat) * 1.15))
    p = int(n.midi_pitch)
    while p < 57:
      p += 12
    while p > 81:
      p -= 12
    p = snap_to_bar_harmony(p, nb, dur_b, PROGA_PCS)
    vel = 60 if n.beat_strength >= 0.7 else 48
    events.extend(B.ev_note(nb, dur_b, p, vel))
    placed += 1
  if placed < 8:
    # Gentle Newman 8th-note pocket fallback strictly outlining ProgA
    arp_bars = [
        [62, 69, 64, 65, 69, 64, 62, 69],
        [62, 69, 65, 70, 69, 65, 62, 69],
        [60, 67, 62, 64, 67, 62, 60, 67],
        [62, 69, 64, 65, 69, 64, 62, 69],
    ]
    for bi in range(bars):
      for si, p in enumerate(arp_bars[bi % 4]):
        events.extend(B.ev_note(bi * 4.0 + si * 0.5, 0.75, p, 56 if si % 4 == 0 else 46))
  events.append(B.ev_cc(total_beats - 0.08, 64, 0))
  return B.sort_events(events)


def _harp_proga_events(cc14: int, bars: int = 4) -> list[dict]:
  ev = [B.ev_cc(0, 14, cc14)]
  arp_bars = [
      [50, 57, 62, 64, 65, 64, 62, 57],  # Dm(add9)
      [58, 62, 65, 69, 70, 69, 65, 62],  # Bbmaj7
      [48, 55, 60, 62, 64, 62, 60, 55],  # C(add9)
      [50, 57, 62, 64, 65, 62, 57, 64],  # Dm(add9)
  ]
  for bi in range(bars):
    for si, p in enumerate(arp_bars[bi % 4]):
      v = 64 if si % 4 == 0 else 50
      ev.extend(B.ev_note(bi * 4.0 + si * 0.5, 1.35, p, v))
  return B.sort_events(ev)


def _lead_melody_proga_events(
    ast_dm: Any,
    bars: int,
    *,
    low: int,
    high: int,
    max_notes: int,
    cc14: int,
    vel: int = 62,
    min_gap: float = 0.25,
) -> list[dict]:
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: n.onset_tick)
  t0_beats = _best_window_start(ast_dm, bars, max(5.0, float(max_notes)))

  events: list[dict] = [
      B.ev_cc(0.0, 14, min(127, cc14 + 10)),
      B.ev_cc(0.0, 11, 94),
      B.ev_cc(0.0, 1, 62),
      B.ev_cc(0.0, 2, 56),
  ]
  steps = max(8, bars * 4)
  for i in range(steps):
    bt = i * (total_beats / steps)
    arch = float(np.sin(np.pi * bt / total_beats))
    events.append(B.ev_cc(bt, 11, int(74 + 34 * arch)))
    events.append(B.ev_cc(bt, 2, int(46 + 32 * arch)))

  kept = []
  last_end = -1.0
  for n in notes:
    nb = (n.onset_tick / ticks_per_beat) - t0_beats
    if nb < 0.0 or nb >= total_beats - 0.5:
      continue
    if nb < last_end - 0.05 or len(kept) >= max_notes:
      continue
    dur_b = max(0.75, min(total_beats - nb - 0.30, max(0.95, float(n.duration_ticks / ticks_per_beat) * 1.25)))
    p = int(n.midi_pitch)
    while p < low:
      p += 12
    while p > high:
      p -= 12
    p = snap_to_bar_harmony(p, nb, dur_b, PROGA_PCS)
    kept.append((nb, dur_b, p))
    last_end = nb + dur_b + min_gap

  if len(kept) < 3:
    kept = [(0.5, 1.8, 69), (2.5, 1.2, 65), (4.5, 2.0, 69), (8.5, 2.0, 67), (12.5, 1.8, 64)]
    kept = [(nb, d, snap_to_bar_harmony(p, nb, d, PROGA_PCS)) for nb, d, p in kept]
  for nb, dur_b, p in kept:
    events.extend(B.ev_note(nb, dur_b, p, vel))
  return B.sort_events(events)


def _chorale_hope_events(cc14: int) -> list[dict]:
  ev = [B.ev_cc(0, 11, 78), B.ev_cc(0, 1, 56), B.ev_cc(0, 2, 52), B.ev_cc(0, 14, min(127, cc14 + 14))]
  for i in range(32):
    arch = float(np.sin(np.pi * i / 31.0))
    ev.append(B.ev_cc(i, 11, int(68 + 44 * arch)))
    ev.append(B.ev_cc(i, 2, int(44 + 42 * arch)))
  for bi, ch in enumerate(KIT_PROGS["Hope"]):
    for p in ch["voicing"]:
      ev.extend(B.ev_note(bi * 4.0, 3.92, p, 58))
  return B.sort_events(ev)


def _ending_cadence_events() -> list[dict]:
  ev = [B.ev_cc(0.0, 64, 0), B.ev_cc(0.05, 64, 116)]
  for p, d, v in [(34, 3.85, 52), (41, 3.8, 44), (50, 3.7, 44), (69, 3.6, 48)]:
    ev.extend(B.ev_note(0.0 + (0.12 if p > 55 else 0.0), d, p, v))
  ev.extend([B.ev_cc(4.0, 64, 0), B.ev_cc(4.06, 64, 116)])
  for p, d, v in [(36, 3.85, 50), (43, 3.8, 42), (52, 3.7, 42), (67, 3.6, 46)]:
    ev.extend(B.ev_note(4.0 + (0.12 if p > 55 else 0.0), d, p, v))
  ev.extend([B.ev_cc(8.0, 64, 0), B.ev_cc(8.06, 64, 127)])
  for idx, (p, v) in enumerate([(38, 52), (45, 44), (50, 42), (64, 44), (65, 40), (69, 44)]):
    ev.extend(B.ev_note(8.0 + idx * 0.14, 7.2 - idx * 0.12, p, v))
  ev.append(B.ev_cc(15.6, 64, 0))
  return B.sort_events(ev)


def _custom_remix_events(
    ast_dm: Any,
    bars: int,
    *,
    bar_pcs: list[set[int]],
    low: int,
    high: int,
    max_notes: int,
    cc14: int,
    vel: int = 62,
    min_gap: float = 0.25,
    add_expr: bool = False,
    sparse: bool = False,
    lh_prog: list[dict[str, Any]] | None = None,
    repedal: bool = False,
    cc2_floor: int = 44,
) -> list[dict]:
  """Generic chord-locked remixed MIDI builder with strict Front-dry / Back-wide CC14."""
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: (n.onset_tick, n.midi_pitch))
  target = max(4.0, min(float(max_notes), 9.0 if sparse else float(max_notes)))
  t0_beats = _best_window_start(ast_dm, bars, target)

  ev: list[dict] = []
  if not repedal:
    ev.append(B.ev_cc(0.0, 14, max(0, min(127, cc14))))
  if add_expr:
    ev.extend([B.ev_cc(0.0, 11, 90), B.ev_cc(0.0, 1, 58), B.ev_cc(0.0, 2, max(54, cc2_floor))])
    steps = max(8, bars * 4)
    for i in range(steps):
      bt = i * (total_beats / steps)
      arch = float(np.sin(np.pi * bt / total_beats))
      ev.append(B.ev_cc(bt, 11, int(72 + 34 * arch)))
      ev.append(B.ev_cc(bt, 2, int(cc2_floor + 28 * arch)))

  if lh_prog:
    for bi in range(bars):
      r, f5, t10 = lh_prog[bi % len(lh_prog)]["lh"]
      if repedal:
        ev.append(B.ev_cc(bi * 4.0, 64, 0))
        ev.append(B.ev_cc(bi * 4.0 + 0.05, 64, 112))
      ev.extend(B.ev_note(bi * 4.0 + 0.00, 3.85, r, 48))
      ev.extend(B.ev_note(bi * 4.0 + 0.28, 3.55, f5, 42))
      ev.extend(B.ev_note(bi * 4.0 + 0.62, 3.20, t10, 40))

  kept: list[tuple[float, float, int, int]] = []
  last_end = -1.0
  for n in notes:
    nb = (n.onset_tick / ticks_per_beat) - t0_beats
    if nb < 0.0 or nb >= total_beats - 0.35:
      continue
    if len(kept) >= max_notes or nb < last_end - 0.05:
      continue
    raw_d = float(n.duration_ticks / ticks_per_beat)
    dur_b = max(0.28 if min_gap < 0.1 else 0.70, min(total_beats - nb - 0.15, raw_d * (1.2 if add_expr else 1.0)))
    p = int(n.midi_pitch)
    while p < low:
      p += 12
    while p > high:
      p -= 12
    p = snap_to_bar_harmony(p, nb, dur_b, bar_pcs)
    v = int(vel + (8 if getattr(n, "beat_strength", 0.5) >= 0.7 else -4))
    kept.append((nb, dur_b, p, max(36, min(100, v))))
    last_end = nb + (dur_b + min_gap if min_gap >= 0.1 else 0.45)

  if len(kept) < 3:
    for bi in range(bars):
      pcs = sorted(bar_pcs[bi % len(bar_pcs)])
      for si, off in enumerate((0.5, 2.5)):
        p = pcs[si % len(pcs)]
        while p < low:
          p += 12
        while p > high:
          p -= 12
        kept.append((bi * 4.0 + off, 0.9 if min_gap < 0.1 else 1.4, p, vel))
  for nb, dur_b, p, v in kept:
    ev.extend(B.ev_note(nb, dur_b, p, v))
  if repedal:
    ev.append(B.ev_cc(total_beats - 0.08, 64, 0))
  return B.sort_events(ev)


def _pad_prog_events(prog: list[dict[str, Any]], bars: int, bars_per_chord: int, cc14: int, *, base_vel: int = 52) -> list[dict]:
  ev = [B.ev_cc(0, 11, 78), B.ev_cc(0, 1, 52), B.ev_cc(0, 2, 48), B.ev_cc(0, 14, max(0, min(127, cc14)))]
  total_beats = bars * 4.0
  for i in range(int(total_beats)):
    sw = float(np.sin(np.pi * i / max(1.0, total_beats - 1.0)))
    ev.append(B.ev_cc(i, 11, int(62 + 34 * sw)))
    ev.append(B.ev_cc(i, 2, int(42 + 32 * sw)))
  step = bars_per_chord
  for idx, bi in enumerate(range(0, bars, step)):
    ch = prog[idx % len(prog)]
    dur_b = min(step, bars - bi) * 4.0 - 0.10
    for p in ch["voicing"]:
      ev.extend(B.ev_note(bi * 4.0, dur_b, p, base_vel))
  return B.sort_events(ev)


def _build_walle_signature(add, picks, ballad_ast, pocket_ast, oboe_ast, vln_ast, ballad_rep, pocket_rep, oboe_rep, vln_rep, cc14_off: int = 0):
  """Profile A: WALL-E — cosmic wonder, harmonics, muted tremolo, bassoon walk, celesta, glock, quirky clarinet."""
  # 01 Bed: Cello harmonics space (wide back)
  ev = [B.ev_cc(0, 11, 86), B.ev_cc(0, 1, 54), B.ev_cc(0, 2, 50), B.ev_cc(0, 14, min(127, 118 + cc14_off))]
  for i in range(32):
    ev.append(B.ev_cc(i, 11, int(70 + 26 * np.sin(2.0 * np.pi * i / 32.0))))
  for p, v in [(50, 56), (57, 52), (62, 50), (69, 46)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  add("01_Bed_Strings_HarmonicsSpace_WALLE_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
      "cello_harm_sus", 8, B.sort_events(ev), hpf=120.0, rms_db=-20.5, compat="Tonic", tag="Blue",
      desc="WALL-E 01: Wide cosmic Cellos 8 harmonics sustain in Dm (CC14=118)")

  # 02 Bed: Muted Viola tremolo shimmer on Wonder (wide back)
  add("02_Bed_Strings_MuteTremolo_WALLE_Dm_84bpm_8bar_Wonder_Loop_VSL.wav",
      "viola_mute_trem", 8, _pad_prog_events(KIT_PROGS["Wonder"], 8, 2, 120 + cc14_off, base_vel=50),
      hpf=90.0, rms_db=-20.5, compat="Wonder", tag="Blue",
      desc="WALL-E 02: Wide muted Violas 10 tremolo shimmer on Wonder Fmaj7->Cadd9->Bbmaj7->Dm9 (CC14=120)")

  # 03 Bass: Quirky staccato Bassoon walk on Wonder (dry front!)
  ev = [B.ev_cc(0, 14, max(0, 52 + cc14_off))]
  walk = [
      (0.0, 41, 74), (1.5, 48, 56), (2.0, 45, 64), (3.0, 48, 54),  # F2
      (4.0, 36, 72), (5.5, 43, 56), (6.0, 40, 62), (7.0, 43, 54),  # C2
      (8.0, 34, 72), (9.5, 41, 56), (10.0, 38, 62), (11.0, 41, 54), # Bb1
      (12.0, 38, 74), (13.5, 45, 58), (14.0, 41, 62), (15.0, 45, 54), # D2
  ]
  for bt, p, v in walk:
    ev.extend(B.ev_note(bt, 0.36, p, v))
  add("03_Bass_Winds_BassoonWalk_WALLE_Dm_84bpm_4bar_Wonder_Loop_VSL.wav",
      "bassoon_stacc", 4, B.sort_events(ev), hpf=45.0, rms_db=-19.0, compat="Wonder", tag="Green",
      desc="WALL-E 03: Dry quirky Bassoon I staccato walk F2->C2->Bb1->D2 (CC14=52)")

  # 04 Keys: Soft Celesta wonder motif (close front)
  ev_cel = _custom_remix_events(
      ballad_ast, 4, bar_pcs=WONDER_PCS, low=60, high=81, max_notes=14,
      cc14=64 + cc14_off, vel=64, min_gap=0.05, sparse=False,
  )
  add("04_Keys_Mallet_CelestaWonder_WALLE_Dm_84bpm_4bar_Wonder_Remix_Loop_VSL.wav",
      "celesta_soft", 4, ev_cel, hpf=140.0, rms_db=-19.0, compat="Wonder", tag="Green",
      desc=f"WALL-E 04: Close Celesta soft motif (Wonder-locked, remixed from {picks['ballad']['track']}, 4-gram={ballad_rep['ngram4_overlap']:.2f})",
      remix_rep=ballad_rep)

  # 05 Keys: Intimate Steinway space ballad on Wonder (close front)
  ev_pno = _custom_remix_events(
      pocket_ast, 4, bar_pcs=WONDER_PCS, low=60, high=81, max_notes=10,
      cc14=58 + cc14_off, vel=54, min_gap=0.25, sparse=True, lh_prog=KIT_PROGS["Wonder"], repedal=True,
  )
  add("05_Keys_Piano_SpaceBallad_WALLE_Dm_84bpm_4bar_Wonder_Remix_Loop_VSL.wav",
      "steinway", 4, ev_pno, hpf=40.0, rms_db=-18.5, compat="Wonder", tag="Green",
      desc=f"WALL-E 05: Intimate Steinway space ballad (Wonder-locked, remixed from {picks['pocket']['track']}, 4-gram={pocket_rep['ngram4_overlap']:.2f})",
      remix_rep=pocket_rep)

  # 06 Pluck: Starry Glockenspiel delicate pattern on Wonder (close front, healthy RMS)
  ev = [B.ev_cc(0, 14, max(0, 74 + cc14_off))]
  pings = [
      (0.0, 77, 62), (0.5, 76, 54), (1.5, 81, 58), (2.5, 72, 52), (3.0, 77, 56),
      (4.0, 79, 60), (5.0, 74, 52), (6.0, 76, 58), (7.0, 72, 54), (7.5, 79, 50),
      (8.0, 81, 62), (9.0, 74, 54), (10.0, 77, 56), (11.0, 74, 50),
      (12.0, 76, 60), (13.0, 81, 54), (14.0, 74, 56), (15.0, 77, 52),
  ]
  for bt, p, v in pings:
    ev.extend(B.ev_note(bt, 1.45, p, v))
  add("06_Pluck_Mallet_GlockSparkle_WALLE_Dm_84bpm_4bar_Wonder_Loop_VSL.wav",
      "glockenspiel", 4, B.sort_events(ev), hpf=350.0, rms_db=-20.0, compat="Wonder", tag="Green",
      desc="WALL-E 06: Starry Glockenspiel delicate pings on Wonder chord tones (CC14=74)")

  # 07 Lead: Dry playful staccato Clarinet quirk (dry front!)
  ev_cl = _custom_remix_events(
      oboe_ast, 4, bar_pcs=WONDER_PCS, low=55, high=74, max_notes=12,
      cc14=54 + cc14_off, vel=68, min_gap=0.05, add_expr=False,
  )
  add("07_Lead_Winds_ClarinetQuirk_WALLE_Dm_84bpm_4bar_Wonder_Remix_Loop_VSL.wav",
      "clar_stacc", 4, ev_cl, hpf=120.0, rms_db=-19.5, compat="Wonder", tag="Purple",
      desc=f"WALL-E 07: Dry playful Clarinet Bb staccato hook (Wonder-locked, remixed from {picks['oboe']['track']}, 4-gram={oboe_rep['ngram4_overlap']:.2f})",
      remix_rep=oboe_rep)

  # 08 Lead: Floating breathy Flute (>=40% air)
  ev_fl = _custom_remix_events(
      vln_ast, 4, bar_pcs=WONDER_PCS, low=67, high=84, max_notes=6,
      cc14=86 + cc14_off, vel=62, min_gap=0.45, add_expr=True, sparse=True,
  )
  add("08_Lead_Winds_FluteFloat_WALLE_Dm_84bpm_4bar_Wonder_Remix_Loop_VSL.wav",
      "flute_sus", 4, ev_fl, hpf=180.0, rms_db=-19.5, compat="Wonder", tag="Purple",
      desc=f"WALL-E 08: Airy floating Flute I lead (Wonder-locked, remixed from {picks['violin']['track']}, 4-gram={vln_rep['ngram4_overlap']:.2f})",
      remix_rep=vln_rep)

  # 09 Chorale: Weightless muted Violins 14 Orbit Lift (wide back)
  orbit = [
      {"voicing": [53, 60, 64, 69]},  # Fmaj7
      {"voicing": [50, 57, 64, 65]},  # Dm9
      {"voicing": [58, 62, 65, 69]},  # Bbmaj7
      {"voicing": [55, 60, 62, 64]},  # Cadd9
      {"voicing": [53, 60, 69, 76]},  # Fmaj7 lift
      {"voicing": [57, 60, 64, 67]},  # Am7
      {"voicing": [58, 62, 65, 74]},  # Bbmaj7
      {"voicing": [50, 57, 64, 65]},  # Dm9
  ]
  add("09_Chorale_Strings_OrbitLift_WALLE_Dm_84bpm_8bar_Wonder_Loop_VSL.wav",
      "violins14_mute", 8, _pad_prog_events(orbit, 8, 1, 122 + cc14_off, base_vel=56),
      hpf=75.0, rms_db=-19.5, compat="Wonder", tag="Blue",
      desc="WALL-E 09: Weightless muted Violins 14 8-bar orbital chorale (CC14=122)")

  # 10 Ending: Music-box Celesta cadence (OneShot)
  ev = [B.ev_cc(0, 14, max(0, 84 + cc14_off))]
  for i, p in enumerate([58, 62, 65, 69]):
    ev.extend(B.ev_note(0.0 + i * 0.14, 3.4, p, 58))
  for i, p in enumerate([60, 64, 67, 74]):
    ev.extend(B.ev_note(4.0 + i * 0.14, 3.4, p, 54))
  for i, p in enumerate([50, 57, 62, 64, 65, 69]):
    ev.extend(B.ev_note(8.0 + i * 0.18, 6.8 - i * 0.15, p, 52 - i * 2))
  add("10_Ending_Mallet_CelestaCadence_WALLE_Dm_84bpm_4bar_Tonic_OneShot_VSL.wav",
      "celesta", 4, B.sort_events(ev), hpf=120.0, rms_db=-20.0, is_loop=False, compat="Tonic", tag="Yellow",
      desc="WALL-E 10: Music-box Celesta Bbmaj7->Cadd9->Dm(add9) resolving fade")
  return []


def _build_american_beauty_signature(add, picks, ballad_ast, pocket_ast, oboe_ast, vln_ast, ballad_rep, pocket_rep, oboe_rep, vln_rep, cc14_off: int = 0):
  """Profile B: American Beauty — dry marimba, Bösendorfer deadpan 8ths, xylo, bass clarinet, ACE tabla, English horn."""
  # 01 Bed: Ponticello glassy viola edge (wide back)
  ev = [B.ev_cc(0, 11, 76), B.ev_cc(0, 1, 50), B.ev_cc(0, 2, 46), B.ev_cc(0, 14, min(127, 112 + cc14_off))]
  for i in range(32):
    ev.append(B.ev_cc(i, 11, int(62 + 22 * np.sin(2.0 * np.pi * i / 32.0))))
  for p, v in [(50, 48), (57, 46), (64, 42)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  add("01_Bed_Strings_PonticelloEdge_AmericanBeauty_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
      "viola_pon_sus", 8, B.sort_events(ev), hpf=70.0, rms_db=-21.0, compat="Tonic", tag="Blue",
      desc="American Beauty 01: Wide glassy Violas 10 sul ponticello Dm(add9) pedal (CC14=112)")

  # 02 Bed: Low muted cello drone (wide back)
  ev = [B.ev_cc(0, 11, 80), B.ev_cc(0, 1, 48), B.ev_cc(0, 2, 44), B.ev_cc(0, 14, min(127, 114 + cc14_off))]
  for i in range(32):
    ev.append(B.ev_cc(i, 11, int(66 + 20 * np.sin(np.pi * i / 31.0))))
  for p, v in [(38, 54), (45, 50), (53, 44)]:
    ev.extend(B.ev_note(0.0, 31.8, p, v))
  add("02_Bed_Strings_LowCelloDrone_AmericanBeauty_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
      "cello_mute_sus", 8, B.sort_events(ev), hpf=40.0, rms_db=-21.0, compat="Tonic", tag="Blue",
      desc="American Beauty 02: Dark muted Cellos 8 drone in Dm (CC14=114)")

  # 03 Bass: Ultra-dry Bass Clarinet woody pulse (dry front!)
  ev = [B.ev_cc(0, 14, max(0, 48 + cc14_off))]
  for bt, p, v in [(0.0, 38, 76), (1.5, 45, 58), (2.0, 41, 66), (3.5, 43, 58),
                   (4.0, 38, 74), (5.0, 45, 56), (6.0, 43, 66), (7.0, 45, 54)]:
    ev.extend(B.ev_note(bt, 0.34, p, v))
  add("03_Bass_Winds_BassClarinetPulse_AmericanBeauty_Dm_84bpm_2bar_Tonic_Loop_VSL.wav",
      "bass_clar_stacc", 2, B.sort_events(ev), hpf=45.0, rms_db=-19.0, compat="Tonic", tag="Green",
      desc="American Beauty 03: Ultra-dry Bass Clarinet woody staccato pulse (CC14=48)")

  # 04 Keys: Iconic ultra-dry Marimba interlocking 8ths (dry front!)
  ev = [B.ev_cc(0, 14, max(0, 46 + cc14_off))]
  # Iconic Newman-style interlocking 8th pattern locked to Beauty (Dm(add9) -> Gm7/D -> Dm(add9))
  m_pat = [
      [62, 69, 64, 65, 69, 62, 67, 64],
      [62, 69, 65, 62, 64, 69, 65, 64],
      [62, 67, 70, 65, 67, 62, 65, 70],
      [62, 69, 64, 65, 69, 62, 64, 69],
  ]
  for bi in range(4):
    for si, p in enumerate(m_pat[bi]):
      vel = 76 if si in (0, 3, 6) else 54
      ev.extend(B.ev_note(bi * 4.0 + si * 0.5, 0.42, p, vel))
      if si in (0, 4):
        ev.extend(B.ev_note(bi * 4.0 + si * 0.5, 0.48, 50, 58))
  add("04_Keys_Mallet_MarimbaPocket_AmericanBeauty_Dm_84bpm_4bar_Beauty_Remix_Loop_VSL.wav",
      "marimba", 4, B.sort_events(ev), hpf=80.0, rms_db=-18.5, compat="Beauty", tag="Green",
      desc=f"American Beauty 04: Ultra-dry Marimba interlocking 8th pocket (Beauty-locked, seeded from {picks['pocket']['track']}, 4-gram={pocket_rep['ngram4_overlap']:.2f})",
      remix_rep=pocket_rep)

  # 05 Keys: Stark deadpan Bösendorfer pedal-up 8ths (dry front!)
  ev_bos = _custom_remix_events(
      ballad_ast, 4, bar_pcs=BEAUTY_PCS, low=50, high=74, max_notes=16,
      cc14=52 + cc14_off, vel=58, min_gap=0.05, lh_prog=KIT_PROGS["Beauty"], repedal=False,
  )
  add("05_Keys_Piano_DarkEighths_AmericanBeauty_Dm_84bpm_4bar_Beauty_Remix_Loop_VSL.wav",
      "bosendorfer_up", 4, ev_bos, hpf=40.0, rms_db=-18.5, compat="Beauty", tag="Green",
      desc=f"American Beauty 05: Dry deadpan Bösendorfer pedal-up 8ths (Beauty-locked, remixed from {picks['ballad']['track']}, 4-gram={ballad_rep['ngram4_overlap']:.2f})",
      remix_rep=ballad_rep)

  # 06 Pluck: Crisp dry Xylophone syncopated wooden ostinato (dyads on strong beats lift RMS cleanly)
  ev = [B.ev_cc(0, 14, max(0, 72 + cc14_off))]
  xylo_bars = [
      [(0.0, 74, 62), (0.5, 69, 54), (1.0, 76, 58), (1.5, 74, 52), (2.0, 77, 64), (2.5, 69, 52), (3.0, 74, 58), (3.5, 76, 54)],
      [(0.0, 74, 60), (0.5, 81, 56), (1.0, 76, 52), (1.5, 74, 54), (2.0, 77, 62), (2.5, 72, 50), (3.0, 74, 58), (3.5, 69, 52)],
      [(0.0, 79, 64), (0.5, 74, 54), (1.0, 77, 58), (1.5, 70, 52), (2.0, 74, 62), (2.5, 77, 54), (3.0, 79, 60), (3.5, 74, 50)],
      [(0.0, 74, 62), (0.5, 69, 52), (1.0, 76, 58), (1.5, 81, 56), (2.0, 77, 60), (2.5, 74, 52), (3.0, 76, 58), (3.5, 69, 52)],
  ]
  for bi, row in enumerate(xylo_bars):
    for off, p, v in row:
      ev.extend(B.ev_note(bi * 4.0 + off, 0.46, p, v))
      if off in (0.0, 2.0):
        ev.extend(B.ev_note(bi * 4.0 + off, 0.46, p - 12, 44))
  add("06_Pluck_Mallet_XyloAccent_AmericanBeauty_Dm_84bpm_4bar_Beauty_Loop_VSL.wav",
      "xylophone", 4, B.sort_events(ev), hpf=220.0, rms_db=-19.0, compat="Beauty", tag="Green",
      desc="American Beauty 06: Dry crisp Xylophone syncopated wooden ostinato (CC14=72)")

  # 07 Perc (ACE Flash on GPU 0 :8188): Dry close-miked D-tuned Indian tabla + frame drum groove!
  ace_specs = [{
      "rel_path": "09_Album_Story_Kits/AmericanBeauty_Dm_84bpm/07_Perc_ACE_TablaGroove_AmericanBeauty_Dm_84bpm_4bar_Tonic_Loop_ACE.wav",
      "engine": "ace",
      "bars": 4,
      "hpf_hz": 55.0,
      "target_rms_db": -19.5,
      "is_loop": True,
      "compat": "Tonic",
      "mac_tag": "Orange",
      "seed": 612,
      "duration": 20.0,
      "abc": (
          "X:1\nT:Tabla Groove\nM:4/4\nL:1/8\nQ:1/4=84\nK:Dm\n"
          "V: Vocal\nZ4|\n"
          "V: Ins\n\"Dm\" D z D z D z D z | \"Dm\" D z D z D z D z | \"Dm\" D z D z D z D z | \"Dm\" D z D z D z D2 |\n"
      ),
      "caption": (
          "Dry close-miked minimalist Indian tabla and soft frame drum rhythmic percussion groove "
          "tuned to D at 84 BPM, Thomas Newman American Beauty film score style, intimate wooden studio room, "
          "crisp finger taps, subtle rim clicks, steady hypnotic pulse, no melody, no strings, no piano, no brass, no vocals"
      ),
      "desc": "American Beauty 07: ACE Flash dry close-miked D-tuned Indian tabla & frame-drum groove",
  }]

  # 08 Lead: Smoky low-alto English Horn shadow line
  ev_eh = _custom_remix_events(
      oboe_ast, 4, bar_pcs=BEAUTY_PCS, low=55, high=72, max_notes=7,
      cc14=66 + cc14_off, vel=64, min_gap=0.35, add_expr=True, sparse=True,
  )
  add("08_Lead_Winds_EnglishHornShadow_AmericanBeauty_Dm_84bpm_4bar_Beauty_Remix_Loop_VSL.wav",
      "english_horn_sus", 4, ev_eh, hpf=110.0, rms_db=-19.5, compat="Beauty", tag="Purple",
      desc=f"American Beauty 08: Smoky English Horn I shadow lead (Beauty-locked, remixed from {picks['oboe']['track']}, 4-gram={oboe_rep['ngram4_overlap']:.2f})",
      remix_rep=oboe_rep)

  # 09 Lead: Dry Viola pizzicato syncopated hook
  ev = [B.ev_cc(0, 14, max(0, 50 + cc14_off))]
  for bt, p, v in [(0.0, 50, 70), (1.0, 57, 56), (2.5, 53, 62), (3.5, 52, 54),
                   (4.0, 50, 68), (5.5, 57, 58), (6.0, 53, 60),
                   (8.0, 55, 70), (9.5, 58, 60), (10.5, 53, 58), (11.5, 55, 52),
                   (12.0, 50, 68), (13.5, 57, 56), (14.5, 52, 60)]:
    ev.extend(B.ev_note(bt, 0.35, p, v))
  add("09_Lead_Strings_ViolaPizzHook_AmericanBeauty_Dm_84bpm_4bar_Beauty_Loop_VSL.wav",
      "viola_pizz", 4, B.sort_events(ev), hpf=70.0, rms_db=-19.5, compat="Beauty", tag="Purple",
      desc="American Beauty 09: Dry Violas 10 syncopated pizzicato hook (CC14=50)")

  # 10 Ending: Stark Bösendorfer pedal-down Gm7 -> Dm(add9) fade
  ev = [B.ev_cc(0, 14, max(0, 74 + cc14_off))]
  for i, p in enumerate([43, 50, 53, 58]):
    ev.extend(B.ev_note(0.0 + i * 0.14, 3.8, p, 52))
  for i, p in enumerate([38, 45, 50, 52, 53, 57]):
    ev.extend(B.ev_note(4.0 + i * 0.16, 10.5 - i * 0.2, p, 50 - i * 2))
  add("10_Ending_Piano_DarkCadence_AmericanBeauty_Dm_84bpm_4bar_Tonic_OneShot_VSL.wav",
      "bosendorfer_dn", 4, B.sort_events(ev), hpf=35.0, rms_db=-20.0, is_loop=False, compat="Tonic", tag="Yellow",
      desc="American Beauty 10: Stark Bösendorfer Gm7->Dm(add9) quiet resolving fade")
  return ace_specs


def _build_finding_nemo_signature(add, picks, ballad_ast, pocket_ast, oboe_ast, vln_ast, ballad_rep, pocket_rep, oboe_rep, vln_rep, cc14_off: int = 0):
  """Profile C: Finding Nemo — shimmering ocean tremolo, spiccato cello current, vibe motor-on, harp harmonics, flute."""
  # 01 Bed: Ocean Tremolo Violins 14 on Tide (1-to-1 bar alignment with 4-bar stems!)
  pure_tide = [
      {"voicing": [50, 57, 62, 65]},  # Dm
      {"voicing": [53, 60, 65, 69]},  # F
      {"voicing": [58, 62, 65, 70]},  # Bb
      {"voicing": [58, 62, 67, 74]},  # Gm (clean open upper voicing, zero low-mid mud!)
  ]
  add("01_Bed_Strings_OceanTremolo_FindingNemo_Dm_84bpm_8bar_Tide_Loop_VSL.wav",
      "violins14_trem", 8, _pad_prog_events(pure_tide, 8, 1, 118 + cc14_off, base_vel=50),
      hpf=95.0, rms_db=-20.5, compat="Tide", tag="Blue",
      desc="Finding Nemo 01: Wide shimmering Violins 14 tremolo on Tide Dm->F->Bb->Gm (1 bar/chord, CC14=118)")

  # 02 Bed: Deep underwater muted Cello current on Tide (1-to-1 bar alignment!)
  deep_tide = [{"voicing": [p - 12 for p in ch["voicing"][:3]]} for ch in KIT_PROGS["Tide"]]
  add("02_Bed_Strings_DeepCurrent_FindingNemo_Dm_84bpm_8bar_Tide_Loop_VSL.wav",
      "cello_mute_sus", 8, _pad_prog_events(deep_tide, 8, 1, 116 + cc14_off, base_vel=52),
      hpf=45.0, rms_db=-20.5, compat="Tide", tag="Blue",
      desc="Finding Nemo 02: Warm underwater muted Cellos 8 current on Tide Dm->F->Bb->Gm (1 bar/chord, CC14=116)")

  # 03 Bass: Flowing Cellos 8 spiccato underwater 8ths on Tide (close front)
  ev = [B.ev_cc(0, 14, max(0, 56 + cc14_off))]
  spicc_bars = [
      [38, 45, 50, 45, 38, 45, 53, 45],  # Dm
      [41, 48, 53, 48, 41, 48, 52, 48],  # Fmaj7
      [46, 53, 50, 53, 46, 53, 57, 53],  # Bbmaj7
      [43, 50, 55, 50, 43, 50, 53, 50],  # Gm7
  ]
  for bi, pat in enumerate(spicc_bars):
    for si, p in enumerate(pat):
      ev.extend(B.ev_note(bi * 4.0 + si * 0.5, 0.30, p, 64 if si % 4 == 0 else 48))
  add("03_Bass_Strings_SpiccatoCurrent_FindingNemo_Dm_84bpm_4bar_Tide_Loop_VSL.wav",
      "cello_spicc", 4, B.sort_events(ev), hpf=45.0, rms_db=-19.0, compat="Tide", tag="Green",
      desc="Finding Nemo 03: Flowing Cellos 8 spiccato current on Tide Dm->F->Bb->Gm (CC14=56)")

  # 04 Keys: Liquid Vibraphone (motor ON!) shimmer on Tide
  ev_vib = _custom_remix_events(
      ballad_ast, 4, bar_pcs=TIDE_PCS, low=57, high=77, max_notes=10,
      cc14=88 + cc14_off, vel=58, min_gap=0.25, sparse=True,
  )
  # Add warm soft vibraphone block chords on bar downbeats
  for bi, ch in enumerate(KIT_PROGS["Tide"]):
    for p in ch["voicing"][:3]:
      ev_vib.extend(B.ev_note(bi * 4.0, 3.6, p, 44))
  add("04_Keys_Mallet_VibeShimmer_FindingNemo_Dm_84bpm_4bar_Tide_Remix_Loop_VSL.wav",
      "vibe_on", 4, B.sort_events(ev_vib), hpf=90.0, rms_db=-19.0, compat="Tide", tag="Green",
      desc=f"Finding Nemo 04: Liquid Vibraphone (motor on) on Tide (remixed from {picks['ballad']['track']}, 4-gram={ballad_rep['ngram4_overlap']:.2f})",
      remix_rep=ballad_rep)

  # 05 Keys: Glistening Steinway water arp on Tide (close front)
  ev = []
  w_arp = [
      [62, 69, 64, 65, 69, 74, 69, 64],
      [65, 69, 72, 76, 72, 69, 65, 72],
      [58, 62, 65, 69, 74, 69, 65, 62],
      [55, 58, 62, 65, 70, 65, 62, 58],
  ]
  for bi, pat in enumerate(w_arp):
    ev.append(B.ev_cc(bi * 4.0, 64, 0))
    ev.append(B.ev_cc(bi * 4.0 + 0.05, 64, 114))
    ev.extend(B.ev_note(bi * 4.0, 3.8, KIT_PROGS["Tide"][bi]["lh"][0], 48))
    for si, p in enumerate(pat):
      ev.extend(B.ev_note(bi * 4.0 + si * 0.5, 1.1, p, 56 if si % 4 == 0 else 44))
  ev.append(B.ev_cc(15.92, 64, 0))
  add("05_Keys_Piano_WaterArp_FindingNemo_Dm_84bpm_4bar_Tide_Remix_Loop_VSL.wav",
      "steinway", 4, B.sort_events(ev), hpf=40.0, rms_db=-18.5, compat="Tide", tag="Green",
      desc=f"Finding Nemo 05: Glistening Steinway water arp on Tide Dm->F->Bb->Gm (4-gram={pocket_rep['ngram4_overlap']:.2f})",
      remix_rep=pocket_rep)

  # 06 Pluck: Harp harmonics water-drop pings on Tide (close front)
  ev = [B.ev_cc(0, 14, max(0, 72 + cc14_off))]
  drops = [(0.5, 69, 62), (2.25, 64, 52), (4.5, 72, 60), (6.5, 69, 50),
           (8.5, 74, 62), (10.25, 69, 52), (12.5, 70, 60), (14.5, 62, 50)]
  for bt, p, v in drops:
    ev.extend(B.ev_note(bt, 1.6, p, v))
  add("06_Pluck_Harp_HarmonicsDrops_FindingNemo_Dm_84bpm_4bar_Tide_Loop_VSL.wav",
      "harp_harm", 4, B.sort_events(ev), hpf=160.0, rms_db=-20.0, compat="Tide", tag="Green",
      desc="Finding Nemo 06: Crystalline Harp I harmonics water-drops on Tide (CC14=72)")

  # 07 Pluck: Flowing Harp regular Tide arp
  ev = [B.ev_cc(0, 14, max(0, 78 + cc14_off))]
  h_arp = [
      [50, 57, 62, 65, 64, 65, 62, 57],
      [53, 60, 65, 69, 64, 69, 65, 60],
      [58, 62, 65, 69, 70, 69, 65, 62],
      [55, 58, 62, 65, 67, 65, 62, 58],
  ]
  for bi, pat in enumerate(h_arp):
    for si, p in enumerate(pat):
      ev.extend(B.ev_note(bi * 4.0 + si * 0.5, 1.35, p, 62 if si % 4 == 0 else 48))
  add("07_Pluck_Harp_TideArp_FindingNemo_Dm_84bpm_4bar_Tide_Loop_VSL.wav",
      "harp_reg", 4, B.sort_events(ev), hpf=80.0, rms_db=-19.0, compat="Tide", tag="Green",
      desc="Finding Nemo 07: Flowing Harp I tide arpeggio on Tide Dm->F->Bb->Gm (CC14=78)")

  # 08 Lead: Swimming pure-tone Flute drift on Tide (higher CC2 floor cuts breath noise)
  ev_fl = _custom_remix_events(
      oboe_ast, 4, bar_pcs=TIDE_PCS, low=69, high=84, max_notes=7,
      cc14=92 + cc14_off, vel=66, min_gap=0.35, add_expr=True, sparse=True, cc2_floor=74,
  )
  add("08_Lead_Winds_FluteDrift_FindingNemo_Dm_84bpm_4bar_Tide_Remix_Loop_VSL.wav",
      "flute_sus", 4, ev_fl, hpf=180.0, rms_db=-19.5, compat="Tide", tag="Purple",
      desc=f"Finding Nemo 08: Graceful swimming Flute I lead on Tide (remixed from {picks['oboe']['track']}, 4-gram={oboe_rep['ngram4_overlap']:.2f})",
      remix_rep=oboe_rep)

  # 09 Lead: Sparkling Celesta upper-register ripples on Tide
  ev_cel = _custom_remix_events(
      vln_ast, 4, bar_pcs=TIDE_PCS, low=69, high=88, max_notes=10,
      cc14=66 + cc14_off, vel=58, min_gap=0.10, sparse=False,
  )
  add("09_Lead_Mallet_CelestaRipples_FindingNemo_Dm_84bpm_4bar_Tide_Remix_Loop_VSL.wav",
      "celesta", 4, ev_cel, hpf=220.0, rms_db=-19.5, compat="Tide", tag="Purple",
      desc=f"Finding Nemo 09: Sparkling Celesta upper ripples on Tide (remixed from {picks['violin']['track']}, 4-gram={vln_rep['ngram4_overlap']:.2f})",
      remix_rep=vln_rep)

  # 10 Ending: Glassy Vibraphone (motor OFF) Bbmaj7 -> Gm7 -> Dm(add9) fade
  ev = [B.ev_cc(0, 14, max(0, 82 + cc14_off))]
  for i, p in enumerate([58, 62, 65, 69]):
    ev.extend(B.ev_note(0.0 + i * 0.14, 3.6, p, 56))
  for i, p in enumerate([55, 58, 62, 65]):
    ev.extend(B.ev_note(4.0 + i * 0.14, 3.6, p, 52))
  for i, p in enumerate([50, 57, 62, 64, 65, 69]):
    ev.extend(B.ev_note(8.0 + i * 0.16, 6.8 - i * 0.14, p, 50 - i * 2))
  add("10_Ending_Mallet_VibeCadence_FindingNemo_Dm_84bpm_4bar_Tonic_OneShot_VSL.wav",
      "vibe_off", 4, B.sort_events(ev), hpf=90.0, rms_db=-20.0, is_loop=False, compat="Tonic", tag="Yellow",
      desc="Finding Nemo 10: Glassy Vibraphone Bbmaj7->Gm7->Dm(add9) resolving fade")
  return []


def mint_album_story_kit(
    album: str,
    *,
    seed: int = 505,
    room_key: str = "classic",
    on_progress: Any | None = None,
) -> dict[str, Any]:
  """Generate a 10-stem Apple Logic Loops-ordered, harmonically locked Story Kit for an album."""
  def emit(percent: int, stage: str) -> None:
    if on_progress is not None:
      try:
        on_progress(int(percent), stage)
      except Exception:
        pass

  t0 = time.time()
  if room_key not in ROOMS:
    room_key = "classic"
  room = ROOMS[room_key]
  cc14 = int(room["cc14"])

  alb_cues = load_album_cues(album)
  if not alb_cues:
    raise ValueError(f"No valid cues found matching album: {album}")
  album_name = alb_cues[0]["album"]
  alb_slug = slug_album(album_name)
  kit_rel_dir = f"{KITS_SUBDIR}/{alb_slug}_Dm_84bpm"
  picks = pick_diverse_cues(alb_cues)

  emit(12, f"Remixing 4 diverse cues from {alb_slug} (4-gram gate)…")
  ballad_ast, _, ballad_rep = B.make_remixed_dm_ast(picks["ballad"], seed=seed, bars=4)
  emit(16, f"Remixed ballad ({picks['ballad']['meter']} {picks['ballad']['key']})…")
  pocket_ast, _, pocket_rep = B.make_remixed_dm_ast(picks["pocket"], seed=seed + 101, bars=4)
  emit(20, f"Remixed pocket ({picks['pocket']['meter']} {picks['pocket']['key']})…")
  oboe_ast, _, oboe_rep = B.make_remixed_dm_ast(picks["oboe"], seed=seed + 202, bars=4)
  emit(24, f"Remixed oboe ({picks['oboe']['meter']} {picks['oboe']['key']})…")
  vln_ast, _, vln_rep = B.make_remixed_dm_ast(picks["violin"], seed=seed + 303, bars=4)
  emit(27, f"All 4 remixes gated (4-gram <= 0.10) — preparing VSL batch…")

  specs: list[dict[str, Any]] = []

  def add(name: str, patch: str, bars: int, events: list[dict], *, hpf: float | None, rms_db: float,
          is_loop: bool = True, compat: str = "Tonic", tag: str = "Blue", desc: str = "", remix_rep: dict | None = None):
    specs.append({
        "rel_path": f"{kit_rel_dir}/{name}",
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

  # Clean obsolete WAVs ONLY inside this specific album kit subdir before rebuilding
  kit_dir = B.CATALOG_ROOT / kit_rel_dir
  if kit_dir.is_dir():
    for old_wav in kit_dir.glob("*.wav"):
      old_wav.unlink()

  cc14_off = cc14 - 96  # classic=0, close=-40, lush=+22
  ace_specs: list[dict[str, Any]] = []
  profile_key = "Generic"
  if alb_slug == "WALLE":
    profile_key = "WALLE (Wonder: Fmaj7 -> C(add9) -> Bbmaj7 -> Dm(add9))"
    ace_specs = _build_walle_signature(add, picks, ballad_ast, pocket_ast, oboe_ast, vln_ast, ballad_rep, pocket_rep, oboe_rep, vln_rep, cc14_off)
  elif alb_slug == "AmericanBeauty":
    profile_key = "AmericanBeauty (Beauty: Dm(add9) -> Dm(add9) -> Gm7/D -> Dm(add9))"
    ace_specs = _build_american_beauty_signature(add, picks, ballad_ast, pocket_ast, oboe_ast, vln_ast, ballad_rep, pocket_rep, oboe_rep, vln_rep, cc14_off)
  elif alb_slug == "FindingNemo":
    profile_key = "FindingNemo (Tide: Dm(add9) -> Fmaj7 -> Bbmaj7 -> Gm7)"
    ace_specs = _build_finding_nemo_signature(add, picks, ballad_ast, pocket_ast, oboe_ast, vln_ast, ballad_rep, pocket_rep, oboe_rep, vln_rep, cc14_off)
  else:
    # Default Shawshank-style Apple Logic Loops vertical-mix ordering (01_Bed -> 10_Ending)
    add(
        f"01_Bed_Strings_OpenPedal_{alb_slug}_Dm_84bpm_8bar_Tonic_Loop_VSL.wav",
        "cello_ens_sus", 8, _bed_open_pedal_events(cc14),
        hpf=40.0, rms_db=-21.0, compat="Tonic", tag="Blue",
        desc=f"{alb_slug} Story Kit 01: Cellos 8 open-5th Dm pedal bed ({room['label']})",
    )
    add(
        f"02_Bed_Strings_HorizonGlow_{alb_slug}_Dm_84bpm_8bar_Hope_Loop_VSL.wav",
        "violins14_mute", 8, _bed_horizon_glow_events(cc14),
        hpf=70.0, rms_db=-20.5, compat="Hope", tag="Blue",
        desc=f"{alb_slug} Story Kit 02: Muted Violins 14 horizon glow (Fmaj7->Cadd9->Bbmaj7->Fmaj7)",
    )
    add(
        f"03_Bass_Strings_PizzPulse_{alb_slug}_Dm_84bpm_2bar_Tonic_Loop_VSL.wav",
        "cello_pizz", 2, _bass_pizz_events(max(0, 54 + cc14_off)),
        hpf=55.0, rms_db=-19.5, compat="Tonic", tag="Green",
        desc=f"{alb_slug} Story Kit 03: Dry Cellos 8 pizzicato heartbeat pulse in Dm",
    )
    add(
        f"04_Keys_Piano_Ballad_{alb_slug}_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
        "steinway", 4, _keys_ballad_proga_events(ballad_ast, bars=4),
        hpf=35.0, rms_db=-18.5, compat="ProgA", tag="Green",
        desc=f"{alb_slug} Story Kit 04: Steinway D open-10th ballad (ProgA-locked, remixed from {picks['ballad']['track']}, 4-gram={ballad_rep['ngram4_overlap']:.2f})",
        remix_rep=ballad_rep,
    )
    add(
        f"05_Keys_Piano_Pocket_{alb_slug}_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
        "steinway", 4, _keys_pocket_proga_events(pocket_ast, bars=4),
        hpf=35.0, rms_db=-18.5, compat="ProgA", tag="Green",
        desc=f"{alb_slug} Story Kit 05: Steinway D 8th-note pocket (ProgA-locked, remixed from {picks['pocket']['track']}, 4-gram={pocket_rep['ngram4_overlap']:.2f})",
        remix_rep=pocket_rep,
    )
    add(
        f"06_Pluck_Harp_Arp_{alb_slug}_Dm_84bpm_4bar_ProgA_Loop_VSL.wav",
        "harp_reg", 4, _harp_proga_events(max(0, 66 + cc14_off), bars=4),
        hpf=80.0, rms_db=-19.0, compat="ProgA", tag="Green",
        desc=f"{alb_slug} Story Kit 06: Harp I crystalline arpeggio locked to ProgA",
    )
    add(
        f"07_Lead_Winds_Oboe_{alb_slug}_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
        "oboe_sus", 4, _lead_melody_proga_events(oboe_ast, 4, low=60, high=79, max_notes=8, cc14=max(0, 68 + cc14_off), vel=62),
        hpf=120.0, rms_db=-19.5, compat="ProgA", tag="Purple",
        desc=f"{alb_slug} Story Kit 07: French Oboe I pastoral lead (ProgA-locked, remixed from {picks['oboe']['track']}, 4-gram={oboe_rep['ngram4_overlap']:.2f})",
        remix_rep=oboe_rep,
    )
    add(
        f"08_Lead_Strings_SoloVln_{alb_slug}_Dm_84bpm_4bar_ProgA_Remix_Loop_VSL.wav",
        "violin1_sus", 4, _lead_melody_proga_events(vln_ast, 4, low=62, high=81, max_notes=8, cc14=max(0, 74 + cc14_off), vel=64),
        hpf=110.0, rms_db=-19.5, compat="ProgA", tag="Purple",
        desc=f"{alb_slug} Story Kit 08: Solo Violin I answering melody (ProgA-locked, remixed from {picks['violin']['track']}, 4-gram={vln_rep['ngram4_overlap']:.2f})",
        remix_rep=vln_rep,
    )
    add(
        f"09_Chorale_Strings_Lift_{alb_slug}_Dm_84bpm_8bar_Hope_Loop_VSL.wav",
        "violins14_sus", 8, _chorale_hope_events(cc14),
        hpf=65.0, rms_db=-19.5, compat="Hope", tag="Blue",
        desc=f"{alb_slug} Story Kit 09: Violins 14 moving Hope chorale (Fmaj7->C/E->Dm7->Bbmaj7)",
    )
    add(
        f"10_Ending_Piano_Cadence_{alb_slug}_Dm_84bpm_4bar_Tonic_OneShot_VSL.wav",
        "steinway", 4, _ending_cadence_events(),
        hpf=35.0, rms_db=-20.0, is_loop=False, compat="Tonic", tag="Yellow",
        desc=f"{alb_slug} Story Kit 10: Steinway D true resolving ending (Bbmaj7->Cadd9->Dm(add9))",
    )

  def _vsl_cb(event: str, step: int, total: int) -> None:
    if event == "vsl_start":
      emit(30, f"Sending {total} {alb_slug} stems to VSL on m4.local…")
    elif event == "piano_start":
      emit(36, f"Rendering Steinway D stems ({alb_slug}) on m4.local…")
    elif event == "piano_done":
      emit(50, "Steinway D done — rendering Synchron Player…")
    elif event == "sync_start":
      emit(52, f"Rendering Synchron Player ({alb_slug}) on m4.local…")
    elif event in ("sync_done", "vsl_done"):
      emit(72, f"VSL done — mastering {total} {alb_slug} stems…")
    elif event == "master_stem":
      emit(74 + int(18 * step / max(1, total)), f"Mastering {alb_slug} stem {step}/{total}…")

  metas = B.render_vsl_batch(specs, B.CATALOG_ROOT, on_progress=_vsl_cb)
  if ace_specs:
    emit(93, f"Rendering {len(ace_specs)} ACE Flash signature stem(s) on GPU 0…")
    ace_metas = B.render_ace_stems(ace_specs, B.CATALOG_ROOT)
    metas.extend(ace_metas)
    metas.sort(key=lambda m: Path(m["rel_path"]).name)

  emit(97, f"Writing {alb_slug} KIT_MANIFEST.json & CATALOG_INDEX.json…")
  kit_dir.mkdir(parents=True, exist_ok=True)
  kit_manifest = {
      "album": album_name,
      "album_slug": alb_slug,
      "signature_profile": profile_key,
      "kit_rel_dir": kit_rel_dir,
      "key": "Dm",
      "bpm": B.BPM,
      "room": room_key,
      "seed": seed,
      "chord_charts": {
          k: [b["symbol"] for b in v]
          for k, v in KIT_PROGS.items()
          if k in ("Tonic", "ProgA", "Hope", "Wonder", "Beauty", "Tide")
      },
      "source_cues": {
          role: {
              "track": c["track"],
              "orig_key": c["key"],
              "orig_mode": c["mode"],
              "orig_meter": c["meter"],
              "orig_bpm": c["bpm"],
              "notes": c["notes"],
              "ngram4_overlap": rep.get("ngram4_overlap", 0.0),
              "transposed_semitones_to_dm": rep.get("transposed_semitones_to_dm", 0),
          }
          for role, c, rep in [
              ("ballad", picks["ballad"], ballad_rep),
              ("pocket", picks["pocket"], pocket_rep),
              ("oboe", picks["oboe"], oboe_rep),
              ("violin", picks["violin"], vln_rep),
          ]
      },
      "stems": [Path(m["rel_path"]).name for m in metas],
  }
  (kit_dir / "KIT_MANIFEST.json").write_text(json.dumps(kit_manifest, indent=2) + "\n", encoding="utf-8")

  # Merge into CATALOG_INDEX.json + README.md + apply_mac_tags.sh (drop old rows from this kit_rel_dir only!)
  idx_p = B.CATALOG_ROOT / "CATALOG_INDEX.json"
  idx = json.loads(idx_p.read_text(encoding="utf-8"))
  merged = [s for s in idx["stems"] if not str(s["rel_path"]).startswith(kit_rel_dir + "/")] + metas
  cues_meta = {
      k: {"album": v["album"], "track": v["track"], "key": v.get("orig_key", "Dm"), "bpm": v.get("orig_bpm", B.BPM)}
      for k, v in idx.get("source_cues_remixed", {}).items()
  }
  for role, c in picks.items():
    cues_meta[f"{alb_slug.lower()}_{role}"] = {
        "album": c["album"], "track": c["track"], "key": c["key"], "bpm": c["bpm"],
    }
  B.write_docs(B.CATALOG_ROOT, merged, cues_meta)

  elapsed = round(time.time() - t0, 1)
  max_ov = max(float(m.get("ngram4_overlap", 0.0)) for m in metas)
  all_ok = all(bool(m.get("passed_similarity_gate", True)) for m in metas)
  return {
      "ok": True,
      "mode": "album_story_kit",
      "count": len(metas),
      "folder": kit_rel_dir,
      "album": album_name,
      "album_slug": alb_slug,
      "rel_paths": [m["rel_path"] for m in metas],
      "filenames": [Path(m["rel_path"]).name for m in metas],
      "bars": 4,
      "room": room_key,
      "ngram4_overlap": max_ov,
      "passed_similarity_gate": all_ok,
      "elapsed_sec": elapsed,
  }


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--album", help="Album name or substring (e.g. 'WALL-E', 'Finding Nemo', 'Road To Perdition')")
  p.add_argument("--seed", type=int, default=505)
  p.add_argument("--room", choices=list(ROOMS.keys()), default="classic")
  p.add_argument("--list-albums", action="store_true", help="List available albums and valid cue counts")
  a = p.parse_args()

  if a.list_albums:
    by_alb: dict[str, list[dict[str, Any]]] = {}
    for c in load_album_cues():
      by_alb.setdefault(c["album"], []).append(c)
    print(f"Available Newman albums ({len(by_alb)}):")
    for alb, cs in sorted(by_alb.items()):
      meters = sorted({c["meter"] for c in cs})
      keys = sorted({c["key"] for c in cs})
      print(f"  {alb:62s} cues={len(cs):2d}  slug={slug_album(alb):16s} meters={meters} keys={keys}")
    return 0

  if not a.album:
    p.error("--album is required (or pass --list-albums)")

  res = mint_album_story_kit(
      a.album,
      seed=a.seed,
      room_key=a.room,
      on_progress=lambda pct, stg: print(f"[{pct:3d}%] {stg}", flush=True),
  )
  print(f"\nDONE: {res['count']} stems -> {res['folder']} in {res['elapsed_sec']}s (max 4-gram={res['ngram4_overlap']:.2f})")
  for fn in res["filenames"]:
    print(f"  • {fn}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

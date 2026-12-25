#!/usr/bin/env python3
"""Local HTTP service for Ambient Town's "Mint stem" button.

Runs strictly on CPU (`ABC-Remixer`, preset="newman", 4-gram <= 0.10) + VSL Special Edition
on `m4.local` (ZERO brass/trumpet, ZERO GPU 1 use). Listens on http://127.0.0.1:47448.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import uuid

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import build_album_story_kit as K  # noqa: E402
import build_ambient_town_catalog as B  # noqa: E402
import build_shawshank_story_stems as S  # noqa: E402

CORPUS_MANIFEST = Path("/home/johndpope/Documents/Magenta/magenta-rt-v3/newman_abc_corpus/manifest.jsonl")
MINT_SUBDIR = "08_Minted_Stems"

# Register extra VSL patches cleanly
B.VSL_PATCHES.update(S.EXTRA_PATCHES)
B.VSL_MIXER.update(S.EXTRA_MIXER)

# Register extra new Vienna Synchron teaser patches for Camera Angles mode
B.VSL_PATCHES.update({
    "soft_imperial": "vol://at.co.vsl.sy.ilokteaser.softimp:public/patches/03 Soft Imperial/Soft Imperial.vsynpatch",
    "celestial_pad": "vol://at.co.vsl.sy.ilokteaser.celstr:public/patches/04 Celestial Strings/Celestial Strings Pad.vsynpatch",
    "angelic_choir": "vol://at.co.vsl.sy.angelicchoir:public/patches/08 Angelic Choir/11 Sopran-16 sus AA.vsynpatch",
    "fujara_vib": "vol://at.co.vsl.sy.ilokteaser.fujara:public/patches/02 Fujara Flute/02 Fujara Long Vibrato.vsynpatch",
})
for _pk in ("soft_imperial", "celestial_pad", "angelic_choir", "fujara_vib"):
  B.VSL_MIXER[_pk] = None

RENDER_LOCK = threading.Lock()
JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}
INDEX_LOCK = threading.Lock()
_INDEX_CACHE: dict[str, Any] = {"index": None, "mtime": 0.0}

SONG_HARNESS_ROOT = "/home/johndpope/Documents/GitHub/song-harness"
SECTION_ROLES_ORDER = ["Bed", "Bass", "Keys", "Pluck", "Lead", "Air"]
ALBUM_HINTS = [
    ("walle", "WALL-E"),
    ("2815", "WALL-E"),
    ("nemo", "Finding Nemo"),
    ("findingnemo", "Finding Nemo"),
    ("americanbeauty", "American Beauty"),
    ("plasticbag", "American Beauty"),
    ("roadtoperdition", "Road To Perdition"),
    ("perdition", "Road To Perdition"),
    ("greenmile", "Green Mile"),
    ("shawshank", "Shawshank"),
    ("joeblack", "Meet Joe Black"),
    ("lemony", "Lemony Snicket"),
    ("judge", "The Judge"),
]


def _ensure_song_harness() -> None:
  if SONG_HARNESS_ROOT not in sys.path:
    sys.path.insert(0, SONG_HARNESS_ROOT)


def _get_catalog_index(refresh: bool = False) -> dict[str, Any]:
  _ensure_song_harness()
  from song_harness import stem_recommender as SR  # noqa: E402

  cache_file = B.CATALOG_ROOT / SR.DEFAULT_CACHE_NAME
  cur_mtime = cache_file.stat().st_mtime if cache_file.is_file() else 0.0
  with INDEX_LOCK:
    if (
        not refresh
        and _INDEX_CACHE["index"] is not None
        and _INDEX_CACHE["mtime"] == cur_mtime
        and cur_mtime > 0.0
    ):
      return _INDEX_CACHE["index"]
  idx = SR.build_catalog_index(B.CATALOG_ROOT)
  new_mtime = cache_file.stat().st_mtime if cache_file.is_file() else 0.0
  with INDEX_LOCK:
    _INDEX_CACHE["index"] = idx
    _INDEX_CACHE["mtime"] = new_mtime
  return idx


def _resolve_section_stems(
    stems_payload: list[Any], idx: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[float], list[str]]:
  by_rel: dict[str, dict[str, Any]] = {}
  by_base: dict[str, dict[str, Any]] = {}
  for it in idx.get("stems", []):
    rel = str(it.get("rel_path", ""))
    by_rel[rel] = it
    by_base[Path(rel).name] = it

  resolved: list[dict[str, Any]] = []
  gains_db: list[float] = []
  unresolved: list[str] = []
  seen_abs: set[str] = set()
  for row in stems_payload:
    if isinstance(row, str):
      rel_in, g_db = row.strip(), 0.0
    elif isinstance(row, dict):
      rel_in = str(row.get("rel_path") or row.get("name") or "").strip()
      try:
        g_db = float(row.get("gain_db", 0.0) or 0.0)
      except Exception:
        g_db = 0.0
    else:
      continue
    if not rel_in:
      continue
    hit = by_rel.get(rel_in) or by_base.get(Path(rel_in).name)
    if hit is None:
      unresolved.append(rel_in)
      continue
    ap = str(hit.get("abs_path", ""))
    if ap in seen_abs:
      continue
    seen_abs.add(ap)
    resolved.append(hit)
    gains_db.append(g_db)
  return resolved, gains_db, unresolved


def _infer_compat(resolved: list[dict[str, Any]], requested: str = "auto") -> str:
  req = str(requested or "auto").strip()
  if req in ("Tonic", "Wonder", "ProgA"):
    return req
  compats = [str(it.get("compat", "")) for it in resolved]
  if "Wonder" in compats:
    return "Wonder"
  if "ProgA" in compats:
    return "ProgA"
  return "Tonic"


def _infer_album_hint(rel_paths: list[str]) -> str | None:
  blob = re.sub(r"[^a-z0-9]+", "", " ".join(rel_paths).lower())
  for needle, alb in ALBUM_HINTS:
    if needle in blob:
      return alb
  return None


def _wav_rms(path: Path) -> float:
  try:
    import soundfile as sf  # noqa: E402

    arr, _ = sf.read(str(path), dtype="float32", always_2d=True)
    if arr.size == 0:
      return 0.0
    return float(np.sqrt(np.mean(arr * arr)))
  except Exception:
    return 0.0


def _pick_variation_instrument(resolved: list[dict[str, Any]], requested: str = "") -> str:
  req = requested.strip()
  if req in INSTRUMENTS:
    return req
  role_to_inst = {
      "Lead": "solo_flute",
      "Keys": "steinway_ballad",
      "Pluck": "harp_arp",
      "Bed": "violins14_chorale",
      "Bass": "cello_pizz",
      "Air": "solo_flute",
  }
  if req in role_to_inst:
    return role_to_inst[req]
  present_roles = {str(it.get("role", "")) for it in resolved}
  for role, inst_key in [
      ("Lead", "solo_flute"),
      ("Pluck", "harp_arp"),
      ("Keys", "steinway_ballad"),
      ("Bed", "violins14_chorale"),
      ("Bass", "cello_pizz"),
  ]:
    if role not in present_roles:
      return inst_key
  return "solo_oboe"


def _set_job(job_id: str, **fields: Any) -> None:
  with JOBS_LOCK:
    job = JOBS.get(job_id)
    if job is not None:
      job.update(fields)


def _create_job() -> dict[str, Any]:
  job_id = uuid.uuid4().hex[:10]
  job = {
      "job_id": job_id,
      "state": "queued",
      "stage": "Queued…",
      "percent": 2,
      "started_at": time.time(),
      "elapsed_sec": 0.0,
      "result": None,
      "error": None,
  }
  with JOBS_LOCK:
    JOBS[job_id] = job
    if len(JOBS) > 50:
      oldest = sorted(JOBS.values(), key=lambda j: j["started_at"])[: len(JOBS) - 50]
      for old in oldest:
        JOBS.pop(old["job_id"], None)
  return job

PRIORITY_ALBUMS = [
    "Shawshank Redemption - Thomas Newman",
    "Road To Perdition - Thomas Newman",
    "American Beauty OST",
    "Green Mile - Thomas Newman",
    "Finding Nemo - Thomas Newman",
    "WALL-E - Thomas Newman",
    "Little Children - Thomas Newman",
    "Meet Joe Black - Thomas Newman (1998)",
    "Lemony Snicket's A Series Of Unfortunate Events - Thomas Newman",
    "Thomas.Newman.-.The.Judge.OST.(2014)",
]

INSTRUMENTS: dict[str, dict[str, Any]] = {
    "violins14_chorale": {"label": "Violins 14 — Moving Chorale", "role": "Bed", "family": "Strings", "short": "Chorale", "patch": "violins14_sus", "hpf": 65.0, "rms": -19.5, "tag": "Blue"},
    "cello_pizz": {"label": "Cellos 8 — Pizzicato Pulse", "role": "Bass", "family": "Strings", "short": "Pizz", "patch": "cello_pizz", "hpf": 55.0, "rms": -19.5, "tag": "Green"},
    "steinway_ballad": {"label": "Steinway D — Fragile Ballad", "role": "Keys", "family": "Piano", "short": "Ballad", "patch": "steinway", "hpf": 35.0, "rms": -18.5, "tag": "Green"},
    "steinway_pocket": {"label": "Steinway D — 8th-Note Pocket", "role": "Keys", "family": "Piano", "short": "Pocket", "patch": "steinway", "hpf": 35.0, "rms": -18.5, "tag": "Green"},
    "harp_arp": {"label": "Harp I — Plucked Arp", "role": "Pluck", "family": "Harp", "short": "HarpArp", "patch": "harp_reg", "hpf": 80.0, "rms": -19.0, "tag": "Green"},
    "solo_oboe": {"label": "French Oboe I — Pastoral", "role": "Lead", "family": "Winds", "short": "Oboe", "patch": "oboe_sus", "hpf": 120.0, "rms": -19.5, "tag": "Purple"},
    "solo_flute": {"label": "Flute I — Breathy", "role": "Lead", "family": "Winds", "short": "Flute", "patch": "flute_sus", "hpf": 160.0, "rms": -20.0, "tag": "Purple"},
    "solo_clarinet": {"label": "Clarinet Bb I — Chalumeau", "role": "Lead", "family": "Winds", "short": "Clarinet", "patch": "clarinet_sus", "hpf": 100.0, "rms": -20.0, "tag": "Purple"},
    "solo_violin": {"label": "Solo Violin I — Answer", "role": "Lead", "family": "Strings", "short": "SoloVln", "patch": "violin1_sus", "hpf": 110.0, "rms": -19.5, "tag": "Purple"},
    "solo_cello": {"label": "Solo Cello I — Lyric", "role": "Lead", "family": "Strings", "short": "SoloVcl", "patch": "cello_solo_sus", "hpf": 80.0, "rms": -19.5, "tag": "Purple"},
}

ROOMS: dict[str, dict[str, Any]] = {
    "classic": {"label": "Classic (Balanced Hall)", "cc14": 96},
    "close": {"label": "Close / Intimate (Dry)", "cc14": 56},
    "lush": {"label": "Hall / Lush (Wide)", "cc14": 118},
}


def load_cues() -> list[dict[str, Any]]:
  rows = [json.loads(ln) for ln in CORPUS_MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
  valid = [r for r in rows if int(r.get("notes", 0)) >= 12]

  def _sort_key(r: dict[str, Any]) -> tuple[int, str, str]:
    alb = r["album"]
    rank = PRIORITY_ALBUMS.index(alb) if alb in PRIORITY_ALBUMS else 99
    return (rank, alb, r["track"])

  valid.sort(key=_sort_key)
  return valid


def _slug_short(text: str) -> str:
  cleaned = re.sub(r"[^A-Za-z0-9]+", "", text)
  return cleaned[:16] or "Cue"


def _next_index(mint_dir: Path) -> int:
  if not mint_dir.is_dir():
    return 1
  nums = []
  for p in mint_dir.iterdir():
    m = re.match(r"^(\d+)_", p.name)
    if m and (p.is_dir() or p.suffix.lower() == ".wav"):
      nums.append(int(m.group(1)))
  return (max(nums) + 1) if nums else 1


def _ranked_bar_window(ast_dm: Any, bars: int, target_notes: float, window_rank: int = 0) -> float:
  """Return start beat of the window_rank-th best balanced bar window inside ast_dm."""
  ticks_per_beat = ast_dm.unit_den / 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: n.onset_tick)
  max_sb = max(0, len(ast_dm.measures) - bars)
  if max_sb == 0:
    return 0.0
  ranked = []
  for sb in range(max_sb + 1):
    b0, b1 = sb * 4.0, (sb + bars) * 4.0
    cnt = sum(1 for n in notes if b0 <= (n.onset_tick / ticks_per_beat) < b1)
    sc = -abs(cnt - target_notes) + (2.0 if cnt >= 3 else -10.0)
    ranked.append((sc, sb))
  ranked.sort(key=lambda x: (-x[0], x[1]))
  # Prefer well-spaced distinct start bars when fanning out takes
  picked: list[int] = []
  for _, sb in ranked:
    if all(abs(sb - p) >= max(2, bars // 2) for p in picked):
      picked.append(sb)
  if len(picked) < max_sb + 1:
    for _, sb in ranked:
      if sb not in picked:
        picked.append(sb)
  return float(picked[window_rank % len(picked)] * 4.0)


def _extract_shared_roots(ast_dm: Any, t0_beats: float, bars: int) -> list[int]:
  ticks_per_beat = ast_dm.unit_den / 4.0
  chords = sorted(list(ast_dm.chords), key=lambda c: c.tick)
  roots: list[int] = []
  for bi in range(bars):
    cands = [c for c in chords if (c.tick / ticks_per_beat) <= t0_beats + bi * 4.0 + 0.5]
    root_pc = cands[-1].root_pc if cands else 2
    roots.append(B.snap_to_dm(root_pc) % 12)
  return roots


def _melody_events(ast_dm: Any, bars: int, *, low: int, high: int, max_notes: int, cc14: int,
                   add_expr: bool = True, min_gap: float = 0.25, vel: int = 62, window_rank: int = 0,
                   fixed_t0_beats: float | None = None, bar_chord_pcs: list[set[int]] | None = None) -> list[dict]:
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: n.onset_tick)
  target = max(4.0, min(float(max_notes), bars * 2.0))
  t0_beats = fixed_t0_beats if fixed_t0_beats is not None else _ranked_bar_window(ast_dm, bars, target, window_rank=window_rank)

  events: list[dict] = [B.ev_cc(0.0, 14, cc14)]
  if add_expr:
    steps = max(8, bars * 4)
    used_learned = False
    try:
      _ensure_song_harness()
      from song_harness import expression_model as EM  # noqa: E402

      if EM.load_expression_model() is not None:
        cc_evs = EM.predict_vsl_expression_cc(total_beats, family="winds" if high >= 68 else "strings", bpm=float(B.BPM), steps=steps)
        for ev in cc_evs:
          events.append(B.ev_cc(float(ev["beat"]), int(ev["cc"]), int(ev["value"])))
        used_learned = True
    except Exception:
      pass
    if not used_learned:
      events.extend([B.ev_cc(0.0, 11, 96), B.ev_cc(0.0, 1, 64), B.ev_cc(0.0, 2, 58)])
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
    dur_b = max(0.7, min(total_beats - nb - 0.25, max(0.9, float(n.duration_ticks / ticks_per_beat) * 1.25)))
    p = int(n.midi_pitch)
    while p < low:
      p += 12
    while p > high:
      p -= 12
    p = K.snap_to_bar_harmony(p, nb, dur_b, bar_chord_pcs)
    kept.append((nb, dur_b, p))
    last_end = nb + dur_b + min_gap

  if not kept:
    kept = [(0.5, min(2.4, total_beats - 1.0), K.snap_to_bar_harmony((low + high) // 2, 0.5, 2.0, bar_chord_pcs))]
  for nb, dur_b, p in kept:
    events.extend(B.ev_note(nb, dur_b, p, vel))
  return B.sort_events(events)


def _piano_ballad_events(ast_dm: Any, bars: int, window_rank: int = 0,
                         fixed_t0_beats: float | None = None, shared_roots: list[int] | None = None,
                         bar_chord_pcs: list[set[int]] | None = None) -> list[dict]:
  if window_rank == 0 and fixed_t0_beats is None and shared_roots is None:
    return S.build_brooks_ballad_events(ast_dm, bars=bars)
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: (n.onset_tick, n.midi_pitch))
  t0_beats = fixed_t0_beats if fixed_t0_beats is not None else _ranked_bar_window(ast_dm, bars, 9.0, window_rank=window_rank)
  lh_bars = [(38, 45, 53), (34, 41, 50), (36, 43, 52), (38, 45, 52)]
  events: list[dict] = []
  for bi in range(bars):
    if shared_roots is not None:
      rpc = shared_roots[bi % len(shared_roots)]
      r = B.snap_to_dm(36 + rpc)
      if r > 43:
        r -= 12
      f5 = B.snap_to_dm(r + 7)
      t10 = B.snap_to_dm(r + 15)
    else:
      r, f5, t10 = lh_bars[(bi + window_rank) % len(lh_bars)]
    events.append(B.ev_cc(bi * 4.0, 64, 0))
    events.append(B.ev_cc(bi * 4.0 + 0.05, 64, 114))
    events.extend(B.ev_note(bi * 4.0, 3.85, r, 48))
    events.extend(B.ev_note(bi * 4.0 + 0.28, 3.55, f5, 42))
    events.extend(B.ev_note(bi * 4.0 + 0.62, 3.20, t10, 40))
  kept, last_on = [], -1.0
  for n in notes:
    nb = (n.onset_tick / ticks_per_beat) - t0_beats
    if nb < 0.4 or nb >= total_beats - 0.6 or nb - last_on < 1.25 or len(kept) >= max(6, bars * 2):
      continue
    dur = max(1.6, min(total_beats - nb - 0.2, 3.2))
    p = int(n.midi_pitch)
    while p < 62:
      p += 12
    while p > 79:
      p -= 12
    kept.append((nb, dur, K.snap_to_bar_harmony(p, nb, dur, bar_chord_pcs)))
    last_on = nb
  if len(kept) < 3:
    kept = [(1.0, 2.8, K.snap_to_bar_harmony(69, 1.0, 2.8, bar_chord_pcs)),
            (4.5, 3.0, K.snap_to_bar_harmony(65, 4.5, 3.0, bar_chord_pcs)),
            (9.0, 2.8, K.snap_to_bar_harmony(64, 9.0, 2.8, bar_chord_pcs))]
  for nb, dur, p in kept:
    events.extend(B.ev_note(nb, dur, p, 52))
  events.append(B.ev_cc(total_beats - 0.08, 64, 0))
  return B.sort_events(events)


def _piano_pocket_events(ast_dm: Any, bars: int, window_rank: int = 0,
                         fixed_t0_beats: float | None = None, shared_roots: list[int] | None = None,
                         bar_chord_pcs: list[set[int]] | None = None) -> list[dict]:
  if window_rank == 0 and fixed_t0_beats is None and shared_roots is None:
    return B.ast_to_piano_events(ast_dm, bars=bars)
  ticks_per_beat = ast_dm.unit_den / 4.0
  total_beats = bars * 4.0
  notes = sorted(list(ast_dm.ins_notes) + list(ast_dm.vocal_notes), key=lambda n: (n.onset_tick, n.midi_pitch))
  chords = sorted(list(ast_dm.chords), key=lambda c: c.tick)
  t0_beats = fixed_t0_beats if fixed_t0_beats is not None else _ranked_bar_window(ast_dm, bars, 16.0, window_rank=window_rank)
  events: list[dict] = []
  for bar_i in range(bars):
    events.append(B.ev_cc(bar_i * 4.0, 64, 0))
    events.append(B.ev_cc(bar_i * 4.0 + 0.06, 64, 108))
    if shared_roots is not None:
      root_pc = shared_roots[bar_i % len(shared_roots)]
    else:
      c_cands = [c for c in chords if (c.tick / ticks_per_beat) <= t0_beats + bar_i * 4.0 + 0.5]
      root_pc = c_cands[-1].root_pc if c_cands else 2
    lh_root = B.snap_to_dm(36 + root_pc - (12 if 36 + root_pc > 43 else 0))
    events.extend(B.ev_note(bar_i * 4.0, 3.85, lh_root, 58))
    events.extend(B.ev_note(bar_i * 4.0 + 0.5, 3.30, B.snap_to_dm(lh_root + 7), 50))
    events.extend(B.ev_note(bar_i * 4.0 + 2.0, 1.85, B.snap_to_dm(lh_root + 12), 46))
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
    p = K.snap_to_bar_harmony(p, nb, dur_b, bar_chord_pcs)
    events.extend(B.ev_note(nb, dur_b, p, 60 if n.beat_strength >= 0.7 else 48))
  events.append(B.ev_cc(total_beats - 0.08, 64, 0))
  return B.sort_events(events)


def _chorale_events(ast_dm: Any, bars: int, cc14: int, window_rank: int = 0,
                    fixed_t0_beats: float | None = None, shared_roots: list[int] | None = None) -> list[dict]:
  ticks_per_beat = ast_dm.unit_den / 4.0
  chords = sorted(list(ast_dm.chords), key=lambda c: c.tick)
  t0_beats = fixed_t0_beats if fixed_t0_beats is not None else _ranked_bar_window(ast_dm, bars, 10.0, window_rank=window_rank)
  events: list[dict] = [B.ev_cc(0.0, 14, cc14), B.ev_cc(0.0, 11, 78), B.ev_cc(0.0, 1, 56), B.ev_cc(0.0, 2, 50)]
  for i in range(bars * 4):
    arch = float(np.sin(np.pi * i / max(1, bars * 4 - 1)))
    events.append(B.ev_cc(i, 11, int(68 + 42 * arch)))
    events.append(B.ev_cc(i, 2, int(44 + 38 * arch)))
  for bi in range(bars):
    if shared_roots is not None:
      root_pc = shared_roots[bi % len(shared_roots)]
    else:
      c_cands = [c for c in chords if (c.tick / ticks_per_beat) <= t0_beats + bi * 4.0 + 0.5]
      root_pc = c_cands[-1].root_pc if c_cands else 2
    bass = B.snap_to_dm(48 + root_pc)
    if bass > 57:
      bass -= 12
    voicing = [bass, B.snap_to_dm(bass + 7), B.snap_to_dm(bass + 12), B.snap_to_dm(bass + 15)]
    for p in voicing:
      events.extend(B.ev_note(bi * 4.0, 3.90, p, 56))
  return B.sort_events(events)


def _harp_events(ast_dm: Any, bars: int, cc14: int, window_rank: int = 0,
                 fixed_t0_beats: float | None = None, shared_roots: list[int] | None = None) -> list[dict]:
  ticks_per_beat = ast_dm.unit_den / 4.0
  chords = sorted(list(ast_dm.chords), key=lambda c: c.tick)
  t0_beats = fixed_t0_beats if fixed_t0_beats is not None else _ranked_bar_window(ast_dm, bars, 10.0, window_rank=window_rank)
  events: list[dict] = [B.ev_cc(0.0, 14, cc14)]
  for bi in range(bars):
    if shared_roots is not None:
      root_pc = shared_roots[bi % len(shared_roots)]
    else:
      c_cands = [c for c in chords if (c.tick / ticks_per_beat) <= t0_beats + bi * 4.0 + 0.5]
      root_pc = c_cands[-1].root_pc if c_cands else 2
    r = B.snap_to_dm(55 + root_pc)
    while r > 67:
      r -= 12
    pat = [r, B.snap_to_dm(r + 7), B.snap_to_dm(r + 12), B.snap_to_dm(r + 14),
           B.snap_to_dm(r + 15), B.snap_to_dm(r + 12), B.snap_to_dm(r + 7), B.snap_to_dm(r + 14)]
    for si, p in enumerate(pat):
      v = 66 if si % 4 == 0 else 52
      events.extend(B.ev_note(bi * 4.0 + si * 0.5, 1.35, p, v))
  return B.sort_events(events)


def _pizz_events(ast_dm: Any, bars: int, cc14: int, window_rank: int = 0,
                 fixed_t0_beats: float | None = None, shared_roots: list[int] | None = None) -> list[dict]:
  ticks_per_beat = ast_dm.unit_den / 4.0
  chords = sorted(list(ast_dm.chords), key=lambda c: c.tick)
  t0_beats = fixed_t0_beats if fixed_t0_beats is not None else _ranked_bar_window(ast_dm, bars, 10.0, window_rank=window_rank)
  events: list[dict] = [B.ev_cc(0.0, 14, cc14)]
  for bi in range(bars):
    if shared_roots is not None:
      root_pc = shared_roots[bi % len(shared_roots)]
    else:
      c_cands = [c for c in chords if (c.tick / ticks_per_beat) <= t0_beats + bi * 4.0 + 0.5]
      root_pc = c_cands[-1].root_pc if c_cands else 2
    r = B.snap_to_dm(36 + root_pc)
    if r > 45:
      r -= 12
    for step, p, v in [(0.0, r, 56), (1.0, B.snap_to_dm(r + 7), 48), (2.0, B.snap_to_dm(r + 3), 52), (3.0, B.snap_to_dm(r + 7), 46)]:
      events.extend(B.ev_note(bi * 4.0 + step, 0.45, p, v))
  return B.sort_events(events)


def build_events(inst_key: str, ast_dm: Any, bars: int, cc14: int, window_rank: int = 0,
                 fixed_t0_beats: float | None = None, shared_roots: list[int] | None = None,
                 bar_chord_pcs: list[set[int]] | None = None) -> list[dict]:
  if inst_key == "steinway_ballad":
    return _piano_ballad_events(ast_dm, bars, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, shared_roots=shared_roots, bar_chord_pcs=bar_chord_pcs)
  if inst_key == "steinway_pocket":
    return _piano_pocket_events(ast_dm, bars, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, shared_roots=shared_roots, bar_chord_pcs=bar_chord_pcs)
  if inst_key == "solo_violin":
    return _melody_events(ast_dm, bars, low=62, high=81, max_notes=max(5, bars * 2), cc14=cc14, vel=64, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, bar_chord_pcs=bar_chord_pcs)
  if inst_key == "solo_cello":
    return _melody_events(ast_dm, bars, low=45, high=64, max_notes=max(4, int(bars * 1.6)), cc14=cc14, vel=64, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, bar_chord_pcs=bar_chord_pcs)
  if inst_key == "solo_oboe":
    return _melody_events(ast_dm, bars, low=60, high=79, max_notes=max(5, bars * 2), cc14=cc14, vel=62, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, bar_chord_pcs=bar_chord_pcs)
  if inst_key == "solo_flute":
    return _melody_events(ast_dm, bars, low=69, high=86, max_notes=max(4, int(bars * 1.5)), cc14=cc14, vel=60, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, bar_chord_pcs=bar_chord_pcs)
  if inst_key == "solo_clarinet":
    return _melody_events(ast_dm, bars, low=50, high=69, max_notes=max(4, int(bars * 1.5)), cc14=cc14, vel=60, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, bar_chord_pcs=bar_chord_pcs)
  if inst_key == "harp_arp":
    return _harp_events(ast_dm, bars, cc14, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, shared_roots=shared_roots)
  if inst_key == "violins14_chorale":
    return _chorale_events(ast_dm, bars, cc14, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, shared_roots=shared_roots)
  if inst_key == "cello_pizz":
    return _pizz_events(ast_dm, bars, cc14, window_rank=window_rank, fixed_t0_beats=fixed_t0_beats, shared_roots=shared_roots)
  raise ValueError(f"Unknown instrument: {inst_key}")


def mint_stems(payload: dict[str, Any], progress_cb: Any | None = None) -> dict[str, Any]:
  def emit(percent: int, stage: str) -> None:
    if progress_cb is not None:
      try:
        progress_cb(int(percent), stage)
      except Exception:
        pass

  emit(5, "Validating cue & parameters…")
  t0 = time.time()
  cues = load_cues()
  cue_slug = str(payload.get("cue_slug") or "")
  cue = next((c for c in cues if c["slug"] == cue_slug), None)
  if not cue:
    raise ValueError(f"Cue not found: {cue_slug}")
  raw_inst = str(payload.get("instrument") or "solo_oboe")
  mode = str(payload.get("mode") or ("all_instruments" if (raw_inst == "all" or payload.get("fanout") is True) else "single"))
  if mode not in ("single", "track_takes", "album_inst", "all_instruments", "album_story_kit", "camera_angles"):
    raise ValueError(f"Unknown mode: {mode}")
  if mode not in ("all_instruments", "album_story_kit", "camera_angles"):
    if raw_inst == "all":
      raw_inst = "solo_oboe"
    if raw_inst not in INSTRUMENTS:
      raise ValueError(f"Unknown instrument: {raw_inst}")
  room_key = str(payload.get("room") or "classic")
  if room_key not in ROOMS:
    room_key = "classic"
  bars = int(payload.get("bars") or 4)
  if bars not in (2, 4, 8):
    bars = 4
  seed = int(payload.get("seed") or 101)
  takes = max(2, min(8, int(payload.get("takes") or 4)))

  room = ROOMS[room_key]
  alb_short = _slug_short(cue["album"].replace(" - Thomas Newman", "").replace("Thomas.Newman.-.", ""))

  if RENDER_LOCK.locked():
    emit(8, "Waiting for active VSL render…")

  with RENDER_LOCK:
    if mode == "album_story_kit":
      return K.mint_album_story_kit(cue["album"], seed=seed, room_key=room_key, on_progress=progress_cb)

    mint_dir = B.CATALOG_ROOT / MINT_SUBDIR
    nn = _next_index(mint_dir)
    specs: list[dict[str, Any]] = []

    if mode == "single":
      emit(14, "Remixing with ABC-Remixer (4-gram gate)…")
      inst = INSTRUMENTS[raw_inst]
      ast_dm, _, rep = B.make_remixed_dm_ast(cue, seed=seed, bars=bars)
      kit_rel_dir = MINT_SUBDIR
      fname = f"{nn:02d}_{inst['role']}_{inst['family']}_{alb_short}_{inst['short']}_s{seed}_Dm_84bpm_{bars}bar_Remix_Loop_VSL.wav"
      specs.append({
          "rel_path": f"{kit_rel_dir}/{fname}",
          "engine": "vsl", "patch_key": inst["patch"], "bars": bars,
          "events": build_events(raw_inst, ast_dm, bars, int(room["cc14"]), window_rank=0),
          "hpf_hz": inst["hpf"], "target_rms_db": inst["rms"], "is_loop": True,
          "compat": "Remix", "mac_tag": inst["tag"],
          "description": f"Minted {inst['label']} ({room['label']}) from {cue['album']} / {cue['track']} (seed {seed}, 4-gram={rep.get('ngram4_overlap', 0.0):.2f})",
          "remix_report": rep,
      })
    elif mode == "camera_angles":
      emit(14, "Remixing cue for 4 Camera Angles (Whisper / Swell / Short / Ghost)…")
      ast_dm, _, rep = B.make_remixed_dm_ast(cue, seed=seed, bars=bars)
      shared_t0 = _ranked_bar_window(ast_dm, bars, 10.0, window_rank=0)
      shared_roots = _extract_shared_roots(ast_dm, shared_t0, bars)
      shared_pcs = [K.chord_pcs_from_root(r) for r in shared_roots]
      kit_rel_dir = f"{MINT_SUBDIR}/{nn:02d}_{alb_short}_4Angles_s{seed}_{bars}bar"
      # Angle 1: Close Whisper (Soft Imperial)
      specs.append({
          "rel_path": f"{kit_rel_dir}/01_Angle1_Whisper_SoftImperial_Dm_84bpm_{bars}bar_Remix_Loop_VSL.wav",
          "engine": "vsl", "patch_key": "soft_imperial", "bars": bars,
          "events": K._custom_remix_events(ast_dm, bars, bar_pcs=shared_pcs, low=57, high=79, max_notes=10, cc14=48, vel=48, min_gap=0.30, sparse=True, lh_prog=K.KIT_PROGS["ProgA"], repedal=True),
          "hpf_hz": 35.0, "target_rms_db": -18.5, "is_loop": True, "compat": "Remix", "mac_tag": "Green",
          "description": f"Angle 1 (Whisper): dry close Soft Imperial from {cue['track']} (seed {seed}, 4-gram={rep.get('ngram4_overlap', 0.0):.2f})",
          "remix_report": rep,
      })
      # Angle 2: Hairpin Swell (Violins 14)
      ev_sw = [B.ev_cc(0, 14, 104), B.ev_cc(0, 11, 56), B.ev_cc(0, 2, 34), B.ev_cc(0, 1, 22)]
      tot_b = bars * 4.0
      for i in range(int(tot_b * 2)):
        u = (i * 0.5) / max(1.0, tot_b - 0.5)
        arch = float(np.sin(np.pi * u)) ** 1.35
        ev_sw.extend([B.ev_cc(i * 0.5, 11, int(52 + 64 * arch)), B.ev_cc(i * 0.5, 2, int(30 + 68 * arch)), B.ev_cc(i * 0.5, 1, int(20 + 76 * u * arch))])
      for bi in range(bars):
        broot = B.snap_to_dm(48 + shared_roots[bi % len(shared_roots)])
        for p in (broot, B.snap_to_dm(broot + 7), B.snap_to_dm(broot + 12), B.snap_to_dm(broot + 15)):
          ev_sw.extend(B.ev_note(bi * 4.0, 3.92, p, 64))
      specs.append({
          "rel_path": f"{kit_rel_dir}/02_Angle2_Swell_Violins_Dm_84bpm_{bars}bar_Remix_Loop_VSL.wav",
          "engine": "vsl", "patch_key": "violins14_sus", "bars": bars,
          "events": B.sort_events(ev_sw),
          "hpf_hz": 70.0, "target_rms_db": -19.5, "is_loop": True, "compat": "Remix", "mac_tag": "Blue",
          "description": f"Angle 2 (Swell): hairpin pp->mf->pp + delayed vibrato Violins 14 from {cue['track']} (seed {seed})",
          "remix_report": rep,
      })
      # Angle 3: Short Rhythmic Spiccato (Cellos 8)
      ev_sp = [B.ev_cc(0, 14, 48)]
      for bi in range(bars):
        r = B.snap_to_dm(36 + shared_roots[bi % len(shared_roots)])
        if r > 45:
          r -= 12
        for si, off in enumerate((0, 7, 12, 7, 0, 7, 14, 7)):
          ev_sp.extend(B.ev_note(bi * 4.0 + si * 0.5, 0.25, B.snap_to_dm(r + off), 72 if si % 4 == 0 else 50))
      specs.append({
          "rel_path": f"{kit_rel_dir}/03_Angle3_Short_CelloSpicc_Dm_84bpm_{bars}bar_Remix_Loop_VSL.wav",
          "engine": "vsl", "patch_key": "cello_spicc", "bars": bars,
          "events": B.sort_events(ev_sp),
          "hpf_hz": 45.0, "target_rms_db": -19.0, "is_loop": True, "compat": "Remix", "mac_tag": "Orange",
          "description": f"Angle 3 (Short): dry rhythmic spiccato Cellos 8 from {cue['track']} (seed {seed})",
          "remix_report": rep,
      })
      # Angle 4: Distant Ghost Halo (Celestial Strings)
      ev_gh = [B.ev_cc(0, 14, 124), B.ev_cc(0, 11, 74), B.ev_cc(0, 2, 44)]
      for p, v in [(50, 52), (57, 50), (64, 46), (65, 46)]:
        ev_gh.extend(B.ev_note(0.0, tot_b - 0.15, p, v))
      specs.append({
          "rel_path": f"{kit_rel_dir}/04_Angle4_Ghost_CelestialStrings_Dm_84bpm_{bars}bar_Remix_Loop_VSL.wav",
          "engine": "vsl", "patch_key": "celestial_pad", "bars": bars,
          "events": B.sort_events(ev_gh),
          "hpf_hz": 70.0, "target_rms_db": -20.5, "is_loop": True, "compat": "Remix", "mac_tag": "Blue",
          "description": f"Angle 4 (Ghost): wide Celestial Strings halo from {cue['track']} (seed {seed})",
          "remix_report": rep,
      })
    elif mode == "all_instruments":
      emit(14, "Remixing cue for harmonically locked 10-instrument kit…")
      ast_dm, _, rep = B.make_remixed_dm_ast(cue, seed=seed, bars=bars)
      shared_t0 = _ranked_bar_window(ast_dm, bars, 10.0, window_rank=0)
      shared_roots = _extract_shared_roots(ast_dm, shared_t0, bars)
      shared_pcs = [K.chord_pcs_from_root(r) for r in shared_roots]
      kit_rel_dir = f"{MINT_SUBDIR}/{nn:02d}_{alb_short}_s{seed}_{bars}bar"
      for idx_i, inst_key in enumerate(INSTRUMENTS.keys(), 1):
        inst = INSTRUMENTS[inst_key]
        fname = f"{idx_i:02d}_{inst['role']}_{inst['family']}_{inst['short']}_Dm_84bpm_{bars}bar_Remix_Loop_VSL.wav"
        specs.append({
            "rel_path": f"{kit_rel_dir}/{fname}",
            "engine": "vsl", "patch_key": inst["patch"], "bars": bars,
            "events": build_events(
                inst_key, ast_dm, bars, int(room["cc14"]), window_rank=0,
                fixed_t0_beats=shared_t0, shared_roots=shared_roots, bar_chord_pcs=shared_pcs,
            ),
            "hpf_hz": inst["hpf"], "target_rms_db": inst["rms"], "is_loop": True,
            "compat": "Remix", "mac_tag": inst["tag"],
            "description": f"Minted {inst['label']} ({room['label']}, shared-window locked) from {cue['album']} / {cue['track']} (seed {seed}, 4-gram={rep.get('ngram4_overlap', 0.0):.2f})",
            "remix_report": rep,
        })
    elif mode == "track_takes":
      inst = INSTRUMENTS[raw_inst]
      kit_rel_dir = f"{MINT_SUBDIR}/{nn:02d}_{alb_short}_{inst['short']}_{takes}xTakes_s{seed}_{bars}bar"
      for k in range(takes):
        emit(10 + int(16 * (k + 1) / takes), f"Remixing take {k + 1}/{takes} (4-gram gate)…")
        seed_k = seed + k * 101
        ast_dm, _, rep = B.make_remixed_dm_ast(cue, seed=seed_k, bars=bars)
        fname = f"{k+1:02d}_{inst['family']}_{inst['short']}_Take{k+1}_s{seed_k}_Loop_84bpm_Dm_{bars}bar_Remix_VSL.wav"
        specs.append({
            "rel_path": f"{kit_rel_dir}/{fname}",
            "engine": "vsl", "patch_key": inst["patch"], "bars": bars,
            "events": build_events(raw_inst, ast_dm, bars, int(room["cc14"]), window_rank=k),
            "hpf_hz": inst["hpf"], "target_rms_db": inst["rms"], "is_loop": True,
            "compat": "Remix", "mac_tag": inst["tag"],
            "description": f"Take {k+1}/{takes} {inst['label']} ({room['label']}) from {cue['album']} / {cue['track']} (seed {seed_k}, 4-gram={rep.get('ngram4_overlap', 0.0):.2f})",
            "remix_report": rep,
        })
    else:  # album_inst
      inst = INSTRUMENTS[raw_inst]
      alb_cues = [c for c in cues if c["album"] == cue["album"]][:8]
      kit_rel_dir = f"{MINT_SUBDIR}/{nn:02d}_{alb_short}_{inst['short']}_Album_{bars}bar"
      for k, c_row in enumerate(alb_cues):
        emit(10 + int(16 * (k + 1) / max(1, len(alb_cues))), f"Remixing album cue {k + 1}/{len(alb_cues)}…")
        seed_k = seed + k * 37
        ast_dm, _, rep = B.make_remixed_dm_ast(c_row, seed=seed_k, bars=bars)
        trk_short = _slug_short(c_row["track"])
        fname = f"{k+1:02d}_{inst['family']}_{trk_short}_{inst['short']}_Loop_84bpm_Dm_{bars}bar_Remix_VSL.wav"
        specs.append({
            "rel_path": f"{kit_rel_dir}/{fname}",
            "engine": "vsl", "patch_key": inst["patch"], "bars": bars,
            "events": build_events(raw_inst, ast_dm, bars, int(room["cc14"]), window_rank=0),
            "hpf_hz": inst["hpf"], "target_rms_db": inst["rms"], "is_loop": True,
            "compat": "Remix", "mac_tag": inst["tag"],
            "description": f"Album fan-out {inst['label']} ({room['label']}) from {c_row['album']} / {c_row['track']} (seed {seed_k}, 4-gram={rep.get('ngram4_overlap', 0.0):.2f})",
            "remix_report": rep,
        })

    def vsl_progress(event: str, step: int, total: int) -> None:
      s = "s" if total != 1 else ""
      if event == "vsl_start":
        emit(30, f"Sending {total} stem{s} to VSL on m4.local…")
      elif event == "piano_start":
        emit(36, "Rendering Steinway D on m4.local…")
      elif event == "piano_done":
        emit(50, "Steinway D ready — rendering Synchron Player…")
      elif event == "sync_start":
        emit(52, f"Rendering Synchron Player ({total} stem{s}) on m4.local…")
      elif event in ("sync_done", "vsl_done"):
        emit(72, f"VSL done — mastering {total} stem{s}…")
      elif event == "master_stem":
        emit(74 + int(21 * step / max(1, total)), f"Mastering stem {step}/{total} (loop seam & headroom)…")

    metas = B.render_vsl_batch(specs, B.CATALOG_ROOT, on_progress=vsl_progress)

    emit(97, "Updating CATALOG_INDEX.json…")
    idx_p = B.CATALOG_ROOT / "CATALOG_INDEX.json"
    idx = json.loads(idx_p.read_text(encoding="utf-8"))
    new_rels = {m["rel_path"] for m in metas}
    merged = [s for s in idx["stems"] if s["rel_path"] not in new_rels] + metas
    cues_meta = {
        k: {"album": v["album"], "track": v["track"], "key": v.get("orig_key", "Dm"), "bpm": v.get("orig_bpm", B.BPM)}
        for k, v in idx.get("source_cues_remixed", {}).items()
    }
    B.write_docs(B.CATALOG_ROOT, merged, cues_meta)

  elapsed = round(time.time() - t0, 1)
  max_ov = max(float(m.get("ngram4_overlap", 0.0)) for m in metas)
  all_ok = all(bool(m.get("passed_similarity_gate", True)) for m in metas)
  if len(metas) > 1:
    return {
        "ok": True, "mode": mode, "count": len(metas), "folder": kit_rel_dir,
        "rel_paths": [m["rel_path"] for m in metas],
        "filenames": [Path(m["rel_path"]).name for m in metas],
        "bars": bars, "room": room_key,
        "ngram4_overlap": max_ov, "passed_similarity_gate": all_ok,
        "elapsed_sec": elapsed,
    }
  meta = metas[0]
  return {
      "ok": True, "mode": mode, "count": 1,
      "rel_path": meta["rel_path"], "filename": Path(meta["rel_path"]).name,
      "bars": bars, "room": room_key,
      "ngram4_overlap": max_ov, "passed_similarity_gate": all_ok,
      "rms_dbfs": meta.get("rms_dbfs"), "peak": meta.get("peak"),
      "elapsed_sec": elapsed,
  }


class MintHandler(BaseHTTPRequestHandler):
  def _cors(self) -> None:
    self.send_header("Access-Control-Allow-Origin", "*")
    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    self.send_header("Access-Control-Allow-Headers", "Content-Type")

  def _json(self, code: int, obj: dict[str, Any]) -> None:
    body = json.dumps(obj).encode("utf-8")
    self.send_response(code)
    self._cors()
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def log_message(self, fmt: str, *args: Any) -> None:
    print(f"[mint] {fmt % args}", flush=True)

  def do_OPTIONS(self) -> None:
    self.send_response(204)
    self._cors()
    self.end_headers()

  def do_GET(self) -> None:
    parsed = urlparse(self.path)
    if parsed.path == "/api/health":
      self._json(200, {"ok": True, "port": self.server.server_port, "catalog": str(B.CATALOG_ROOT)})
      return
    if parsed.path == "/api/tracks":
      newman_root = Path("/home/johndpope/Documents/GitHub/Newman")
      tracks = []
      albums_seen = []
      if newman_root.is_dir():
        for alb in sorted(newman_root.iterdir()):
          if not alb.is_dir():
            continue
          alb_has = False
          for td in sorted(alb.iterdir()):
            if td.is_dir() and ((td / "original.mp3").is_file() or (td / "original.wav").is_file()):
              tracks.append({"album": alb.name, "track": td.name, "path": str(td)})
              alb_has = True
          if alb_has:
            albums_seen.append(alb.name)
      self._json(200, {"ok": True, "albums": albums_seen, "count": len(tracks), "tracks": tracks})
      return
    if parsed.path == "/api/section/feedback/stats":
      try:
        _ensure_song_harness()
        from song_harness import masked_stem_ranker as MSR  # noqa: E402
        from song_harness import taste_feedback as TF  # noqa: E402
        self._json(200, {
            "ok": True,
            "stats": TF.get_taste_stats(),
            "ranker": MSR.get_model_summary(),
        })
      except Exception as exc:
        self._json(500, {"ok": False, "error": str(exc)})
      return
    if parsed.path == "/api/mint/status":
      job_id = (parse_qs(parsed.query).get("job_id") or [""])[0]
      with JOBS_LOCK:
        job = dict(JOBS[job_id]) if job_id in JOBS else None
      if job is None:
        self._json(404, {"ok": False, "error": "Job not found"})
        return
      elapsed = (
          round(time.time() - job["started_at"], 1)
          if job["state"] in ("queued", "running")
          else job["elapsed_sec"]
      )
      self._json(200, {
          "ok": True,
          "job_id": job["job_id"],
          "state": job["state"],
          "stage": job["stage"],
          "percent": job["percent"],
          "elapsed_sec": elapsed,
          "result": job["result"],
          "error": job["error"],
      })
      return
    if parsed.path == "/api/options":
      cues = load_cues()
      albums = list(dict.fromkeys(c["album"] for c in cues))
      self._json(200, {
          "bpm": B.BPM,
          "key": "Dm",
          "bars_options": [2, 4, 8],
          "albums": albums,
          "cues": [
              {k: c[k] for k in ("slug", "album", "track", "key", "bpm", "notes", "chords")}
              for c in cues
          ],
          "modes": [
              {"id": "camera_angles", "label": "Fan-out: 4 Camera Angles (Whisper / Swell / Short / Ghost)"},
              {"id": "album_story_kit", "label": "Fan-out: Album Story Kit (10 Logic-ordered stems)"},
              {"id": "all_instruments", "label": "Fan-out: All 10 instruments (shared window)"},
              {"id": "single", "label": "Single stem"},
              {"id": "track_takes", "label": "Fan-out: 4× takes (this track)"},
              {"id": "album_inst", "label": "Fan-out: Whole album (this inst)"},
          ],
          "instruments": [
              {"id": k, "label": v["label"], "family": v["family"]}
              for k, v in INSTRUMENTS.items()
          ],
          "rooms": [
              {"id": k, "label": v["label"]}
              for k, v in ROOMS.items()
          ],
      })
      return
    self._json(404, {"ok": False, "error": "Not found"})

  def do_POST(self) -> None:
    parsed = urlparse(self.path)
    if parsed.path == "/api/mint/start":
      try:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        job = _create_job()
        job_id = job["job_id"]
        started_at = job["started_at"]

        def _run_job() -> None:
          try:
            _set_job(job_id, state="running", percent=4, stage="Starting…")
            res = mint_stems(
                payload,
                progress_cb=lambda p, s: _set_job(job_id, state="running", percent=p, stage=s),
            )
            _set_job(
                job_id,
                state="done",
                percent=100,
                stage="Complete",
                elapsed_sec=round(time.time() - started_at, 1),
                result=res,
            )
          except Exception as exc:
            print(f"[mint] ERROR ({job_id}): {exc}", flush=True)
            _set_job(
                job_id,
                state="error",
                stage="Failed",
                elapsed_sec=round(time.time() - started_at, 1),
                error=str(exc),
            )

        threading.Thread(target=_run_job, daemon=True).start()
        self._json(200, {"ok": True, "job_id": job_id})
      except Exception as exc:
        print(f"[mint] ERROR: {exc}", flush=True)
        self._json(500, {"ok": False, "error": str(exc)})
      return

    if parsed.path == "/api/auto-arrange/start":
      try:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        track_dir = Path(str(payload.get("track_dir", "")).strip())
        if not track_dir.is_dir():
          self._json(400, {"ok": False, "error": f"track_dir not found: {track_dir}"})
          return
        compat = str(payload.get("compat", "auto"))
        bars = int(payload.get("bars", 96))
        exclude_album = str(payload.get("exclude_album", "")).strip()
        mint_missing = bool(payload.get("mint_missing", False))

        job = _create_job()
        job_id = job["job_id"]
        started_at = job["started_at"]

        def _run_aa() -> None:
          try:
            _set_job(job_id, state="running", percent=4, stage="Starting auto-arrange…")
            sh_root = "/home/johndpope/Documents/GitHub/song-harness"
            if sh_root not in sys.path:
              sys.path.insert(0, sh_root)
            from song_harness import ambient_auto_arrange as AA  # noqa: E402
            from song_harness import stem_recommender as SR  # noqa: E402

            idx = SR.build_catalog_index(B.CATALOG_ROOT)
            plan = AA.auto_arrange_track(
                track_dir, idx, bars=bars, compat=compat,
                exclude_album=exclude_album, mint_missing=mint_missing,
                progress_cb=lambda p, s: _set_job(job_id, state="running", percent=p, stage=s),
            )
            out_dir = B.CATALOG_ROOT / "_sessions" / "auto_arrangements"
            out_dir.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{plan['album_name']}__{plan['track_name']}")[:64]
            plan_path = out_dir / f"{slug}_{plan['compat']}_{plan['bars']}bars.json"
            plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
            res = {
                "ok": True,
                "plan_path": str(plan_path),
                "summary": {
                    "title": plan["title"],
                    "compat": plan["compat"],
                    "detected_key": plan["progression_evidence"]["detected_key"],
                    "method": plan["progression_evidence"]["method"],
                    "bars": plan["bars"],
                    "strokes": len(plan["strokes"]),
                    "strips": len(plan["mixer"]),
                    "instrument": plan["session"]["instrument"],
                    "all_acts_pass": plan["verification"]["all_acts_pass"],
                    "register_ok": plan["verification"]["register_ok"],
                    "lufs_arc_ok": plan["verification"]["lufs_arc_ok"],
                    "drop_contrast_db": plan["verification"]["drop_contrast_db"],
                    "minted_count": len((plan.get("minted_thematic") or {}).get("stems", {})),
                    "mint_gaps": len(plan["mint_gaps"]),
                },
                "plan": plan,
            }
            _set_job(job_id, state="done", percent=100, stage="Complete",
                     elapsed_sec=round(time.time() - started_at, 1), result=res)
          except Exception as exc:
            print(f"[auto-arrange] ERROR ({job_id}): {exc}", flush=True)
            _set_job(job_id, state="error", stage="Failed",
                     elapsed_sec=round(time.time() - started_at, 1), error=str(exc))

        threading.Thread(target=_run_aa, daemon=True).start()
        self._json(200, {"ok": True, "job_id": job_id})
      except Exception as exc:
        print(f"[auto-arrange] ERROR: {exc}", flush=True)
        self._json(500, {"ok": False, "error": str(exc)})
      return

    if parsed.path == "/api/auto-arrange":
      try:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        track_dir = Path(str(payload.get("track_dir", "")).strip())
        if not track_dir.is_dir():
          self._json(400, {"ok": False, "error": f"track_dir not found: {track_dir}"})
          return
        compat = str(payload.get("compat", "auto"))
        bars = int(payload.get("bars", 96))
        exclude_album = str(payload.get("exclude_album", "")).strip()

        sh_root = "/home/johndpope/Documents/GitHub/song-harness"
        if sh_root not in sys.path:
          sys.path.insert(0, sh_root)
        from song_harness import ambient_auto_arrange as AA  # noqa: E402
        from song_harness import stem_recommender as SR  # noqa: E402

        idx = SR.build_catalog_index(B.CATALOG_ROOT)
        plan = AA.auto_arrange_track(track_dir, idx, bars=bars, compat=compat, exclude_album=exclude_album)
        out_dir = B.CATALOG_ROOT / "_sessions" / "auto_arrangements"
        out_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{plan['album_name']}__{plan['track_name']}")[:64]
        plan_path = out_dir / f"{slug}_{plan['compat']}_{plan['bars']}bars.json"
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        self._json(200, {
            "ok": True,
            "plan_path": str(plan_path),
            "summary": {
                "title": plan["title"],
                "compat": plan["compat"],
                "bars": plan["bars"],
                "strokes": len(plan["strokes"]),
                "strips": len(plan["mixer"]),
                "instrument": plan["session"]["instrument"],
                "all_acts_pass": plan["verification"]["all_acts_pass"],
                "mint_gaps": len(plan["mint_gaps"]),
            },
            "plan": plan,
        })
      except Exception as exc:
        print(f"[auto-arrange] ERROR: {exc}", flush=True)
        self._json(500, {"ok": False, "error": str(exc)})
      return

    if parsed.path == "/api/section/audit":
      try:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        stems_in = payload.get("stems") or []
        _ensure_song_harness()
        from song_harness import stem_recommender as SR  # noqa: E402

        idx = _get_catalog_index()
        resolved, gains_db, unresolved = _resolve_section_stems(stems_in, idx)
        if not resolved:
          self._json(200, {
              "ok": True,
              "resolved_count": 0,
              "unresolved": unresolved,
              "passes_gates": False,
              "min_bar_dia": 0.0,
              "mean_bar_dia": 0.0,
              "bars_dia": [],
              "low250_share": 0.0,
              "peak": 0.0,
              "corr": 1.0,
              "register_collisions": [],
              "roles_present": [],
              "missing_roles": list(SECTION_ROLES_ORDER),
              "advice": ["No catalog WAV stems matched this section yet — add a stem or mint one."],
          })
          return

        abs_paths = [it["abs_path"] for it in resolved]
        ev = SR.evaluate_stack(abs_paths, gains_db=gains_db)

        collisions: list[dict[str, Any]] = []
        melodic = [it for it in resolved if str(it.get("role", "")) in ("Lead", "Keys", "Pluck")]
        for i in range(len(melodic)):
          fi = float(melodic[i].get("features", {}).get("median_f0_hz") or melodic[i].get("features", {}).get("centroid_hz") or 0.0)
          if fi <= 30.0:
            continue
          for j in range(i + 1, len(melodic)):
            fj = float(melodic[j].get("features", {}).get("median_f0_hz") or melodic[j].get("features", {}).get("centroid_hz") or 0.0)
            if fj <= 30.0:
              continue
            st = abs(12.0 * math.log2(fi / fj))
            if st <= 2.5:
              collisions.append({
                  "a": Path(str(melodic[i]["rel_path"])).name,
                  "b": Path(str(melodic[j]["rel_path"])).name,
                  "semitones": round(st, 2),
              })

        roles_present = sorted({str(it.get("role", "")) for it in resolved if it.get("role")})
        missing_roles = [r for r in SECTION_ROLES_ORDER if r not in roles_present]
        advice: list[str] = []
        if ev["min_bar_dia"] < 0.72:
          advice.append(f"Harmony dip: min bar diatonic is {ev['min_bar_dia']*100:.0f}% (<72%).")
        if ev["low250_share"] > 0.45:
          advice.append(f"Trim bass/bed (-2 dB): <250Hz energy is {ev['low250_share']*100:.0f}% (>45%).")
        if ev["corr"] < 0.10:
          advice.append(f"Stereo phase risk: corr is {ev['corr']:.2f} (<0.10) — narrow wide layers.")
        if ev["peak"] > 0.95:
          advice.append(f"Headroom tight: peak is {ev['peak']:.2f} (>0.95) — pull levels down.")
        for col in collisions[:3]:
          advice.append(f"Register clash between {col['a']} and {col['b']} ({col['semitones']:.1f} st).")
        if not advice:
          advice.append("All 4 gates PASS — clean headroom, harmony & register separation.")

        self._json(200, {
            "ok": True,
            "resolved_count": len(resolved),
            "unresolved": unresolved,
            "passes_gates": bool(ev["passes_gates"]),
            "min_bar_dia": float(ev["min_bar_dia"]),
            "mean_bar_dia": float(ev["mean_bar_dia"]),
            "bars_dia": list(ev["bars_dia"]),
            "low250_share": float(ev["low250_share"]),
            "peak": float(ev["peak"]),
            "corr": float(ev["corr"]),
            "register_collisions": collisions,
            "roles_present": roles_present,
            "missing_roles": missing_roles,
            "advice": advice,
        })
      except Exception as exc:
        print(f"[section/audit] ERROR: {exc}", flush=True)
        self._json(500, {"ok": False, "error": str(exc)})
      return

    if parsed.path == "/api/section/recommend-next":
      try:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        stems_in = payload.get("stems") or []
        req_compat = str(payload.get("compat", "auto"))
        top_k = max(1, min(6, int(payload.get("top_k", 4) or 4)))
        allow_same_role = bool(payload.get("allow_same_role", False))
        arc_pos = max(0.0, min(1.0, float(payload.get("arc_pos", 0.5) if payload.get("arc_pos") is not None else 0.5)))

        _ensure_song_harness()
        from song_harness import stem_recommender as SR  # noqa: E402

        idx = _get_catalog_index()
        resolved, _, _ = _resolve_section_stems(stems_in, idx)
        compat = _infer_compat(resolved, req_compat)
        abs_paths = [it["abs_path"] for it in resolved]
        res = SR.recommend_next(
            abs_paths,
            idx,
            compat=compat,
            top_k=top_k,
            allow_same_role=allow_same_role,
            arc_pos=arc_pos,
        )
        recs = []
        for r in res.get("recommendations", [])[:top_k]:
          recs.append({
              "rel_path": r["rel_path"],
              "role": r["role"],
              "compat": r["compat"],
              "bars": r["bars"],
              "score": r["score"],
              "parts": r.get("parts", {}),
              "why": r["why"],
              "stack_eval": r["stack_eval"],
          })
        rejected_sample = []
        for rj in res.get("rejected_sample", [])[:4]:
          rejected_sample.append({
              "rel_path": rj["rel_path"],
              "role": rj["role"],
              "score": rj["score"],
              "rejected_reasons": rj.get("rejected_reasons", []),
              "parts": rj.get("parts", {}),
          })
        self._json(200, {
            "ok": True,
            "compat": compat,
            "arc_pos": res.get("arc_pos", arc_pos),
            "current_count": len(abs_paths),
            "recommendations": recs,
            "rejected_count": int(res.get("rejected_count", 0)),
            "rejected_sample": rejected_sample,
            "model_meta": res.get("model_meta", {}),
        })
      except Exception as exc:
        print(f"[section/recommend-next] ERROR: {exc}", flush=True)
        self._json(500, {"ok": False, "error": str(exc)})
      return

    if parsed.path == "/api/section/feedback":
      try:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        stems_in = payload.get("stems") or []
        sec_paths = [str(s.get("rel_path", "")) if isinstance(s, dict) else str(s) for s in stems_in]
        cand_rel = str(payload.get("candidate_rel_path", "")).strip()
        if not cand_rel:
          self._json(400, {"ok": False, "error": "candidate_rel_path required"})
          return
        label = 1 if int(payload.get("label", 1)) >= 0 else -1
        source = str(payload.get("source", "thumbs_up" if label > 0 else "thumbs_down"))
        arc_pos = max(0.0, min(1.0, float(payload.get("arc_pos", 0.5) if payload.get("arc_pos") is not None else 0.5)))
        marker_name = str(payload.get("marker_name", ""))
        compat = str(payload.get("compat", "auto"))

        _ensure_song_harness()
        from song_harness import taste_feedback as TF  # noqa: E402
        stats = TF.record_feedback(
            sec_paths,
            cand_rel,
            label,
            source=source,
            arc_pos=arc_pos,
            marker_name=marker_name,
            compat=compat,
            catalog_index=_get_catalog_index(),
        )
        self._json(200, {"ok": True, "stats": stats})
      except Exception as exc:
        print(f"[section/feedback] ERROR: {exc}", flush=True)
        self._json(500, {"ok": False, "error": str(exc)})
      return

    if parsed.path == "/api/section/feedback/reset":
      try:
        _ensure_song_harness()
        from song_harness import taste_feedback as TF  # noqa: E402
        TF.reset_taste()
        self._json(200, {"ok": True, "stats": TF.get_taste_stats()})
      except Exception as exc:
        self._json(500, {"ok": False, "error": str(exc)})
      return

    if parsed.path == "/api/section/mint-variation/start":
      try:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        stems_in = payload.get("stems") or []
        req_role = str(payload.get("role") or "").strip()
        bars = int(payload.get("bars") or 4)
        bars = 8 if bars >= 8 else 4
        seed = int(payload.get("seed") or (int(time.time()) % 9000 + 100))
        marker_name = str(payload.get("marker_name") or "Section").strip()

        job = _create_job()
        job_id = job["job_id"]
        started_at = job["started_at"]

        def _run_var() -> None:
          try:
            _set_job(job_id, state="running", percent=6, stage="Analyzing section context…")
            idx = _get_catalog_index()
            resolved, _, _ = _resolve_section_stems(stems_in, idx)
            rel_paths = [str(it.get("rel_path", "")) for it in resolved]
            album_hint = _infer_album_hint(rel_paths)
            cues = load_cues()
            if not cues:
              raise RuntimeError("No ABC corpus cues found.")
            matched = [c for c in cues if album_hint and album_hint.lower() in c["album"].lower()]
            cue = matched[seed % len(matched)] if matched else cues[seed % len(cues)]
            inst_key = _pick_variation_instrument(resolved, req_role)
            inst_meta = INSTRUMENTS[inst_key]
            compat = _infer_compat(resolved, "auto")
            _set_job(
                job_id,
                state="running",
                percent=14,
                stage=f"Minting {inst_meta['short']} variation from {cue['track'][:24]}…",
            )

            def _prog(pct: int, stg: str) -> None:
              _set_job(job_id, state="running", percent=max(15, min(92, int(pct))), stage=stg)

            mint_res = None
            try:
              mint_res = mint_stems(
                  {
                      "cue_slug": cue["slug"],
                      "instrument": inst_key,
                      "room": "classic",
                      "bars": bars,
                      "seed": seed,
                      "mode": "single",
                  },
                  progress_cb=_prog,
              )
              out_wav = B.CATALOG_ROOT / str(mint_res["rel_path"])
              if not out_wav.is_file() or _wav_rms(out_wav) < 1e-5:
                raise RuntimeError("Primary VSL patch rendered near-silent (iLok USB unplugged?)")
            except Exception as primary_err:
              # Automatic non-iLok teaser fallback (zero brass)
              fb_patch_map = {
                  "Lead": "fujara_vib",
                  "Air": "fujara_vib",
                  "Keys": "soft_imperial",
                  "Pluck": "soft_imperial",
                  "Bed": "celestial_pad",
                  "Bass": "soft_imperial",
              }
              fb_patch = fb_patch_map.get(inst_meta["role"], "fujara_vib")
              _set_job(
                  job_id,
                  state="running",
                  percent=40,
                  stage=f"Switching to non-iLok {fb_patch} fallback…",
              )
              ast_dm, _, rep = B.make_remixed_dm_ast(cue, seed=seed, bars=bars)
              ev = build_events(inst_key, ast_dm, bars, int(ROOMS["classic"]["cc14"]), window_rank=0)
              with RENDER_LOCK:
                mint_dir = B.CATALOG_ROOT / MINT_SUBDIR
                nn = _next_index(mint_dir)
                sec_slug = _slug_short(marker_name)
                fname = f"{nn:02d}_{inst_meta['role']}_{inst_meta['family']}_{sec_slug}_{fb_patch}_Dm_84bpm_{bars}bar_{compat}_Remix_Loop_VSL.wav"
                rel_p = f"{MINT_SUBDIR}/{fname}"
                spec = {
                    "rel_path": rel_p,
                    "engine": "vsl",
                    "patch_key": fb_patch,
                    "bars": bars,
                    "events": ev,
                    "hpf_hz": inst_meta["hpf"],
                    "target_rms_db": inst_meta["rms"],
                    "is_loop": True,
                    "compat": compat,
                    "mac_tag": inst_meta["tag"],
                    "description": f"Section variation ({marker_name}, fallback {fb_patch}) from {cue['album']} / {cue['track']} (seed {seed}; primary skipped: {primary_err})",
                    "remix_report": rep,
                }
                metas = B.render_vsl_batch([spec], B.CATALOG_ROOT)
              meta = metas[0]
              mint_res = {
                  "ok": True,
                  "rel_path": meta["rel_path"],
                  "filename": Path(meta["rel_path"]).name,
                  "bars": bars,
                  "ngram4_overlap": float(meta.get("ngram4_overlap", 0.0)),
                  "fallback_patch": fb_patch,
                  "elapsed_sec": round(time.time() - started_at, 1),
              }

            _set_job(job_id, state="running", percent=95, stage="Re-indexing catalog…")
            _get_catalog_index(refresh=True)
            res = {
                "ok": True,
                "rel_path": mint_res["rel_path"],
                "filename": mint_res["filename"],
                "role": inst_meta["role"],
                "bars": bars,
                "ngram4_overlap": float(mint_res.get("ngram4_overlap", 0.0)),
                "elapsed_sec": round(time.time() - started_at, 1),
                **({"fallback_patch": mint_res["fallback_patch"]} if "fallback_patch" in mint_res else {}),
            }
            _set_job(job_id, state="done", percent=100, stage="Complete",
                     elapsed_sec=res["elapsed_sec"], result=res)
          except Exception as exc:
            print(f"[section/mint-variation] ERROR ({job_id}): {exc}", flush=True)
            _set_job(job_id, state="error", stage="Failed",
                     elapsed_sec=round(time.time() - started_at, 1), error=str(exc))

        threading.Thread(target=_run_var, daemon=True).start()
        self._json(200, {"ok": True, "job_id": job_id})
      except Exception as exc:
        print(f"[section/mint-variation] ERROR: {exc}", flush=True)
        self._json(500, {"ok": False, "error": str(exc)})
      return

    if parsed.path == "/api/section/context":
      try:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        out_dir = B.CATALOG_ROOT / "_sessions"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "active_section_context.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._json(200, {"ok": True, "path": str(out_path)})
      except Exception as exc:
        print(f"[section/context] ERROR: {exc}", flush=True)
        self._json(500, {"ok": False, "error": str(exc)})
      return

    if parsed.path != "/api/mint":
      self._json(404, {"ok": False, "error": "Not found"})
      return
    try:
      n = int(self.headers.get("Content-Length", "0"))
      raw = self.rfile.read(n) if n > 0 else b"{}"
      payload = json.loads(raw.decode("utf-8"))
      result = mint_stems(payload)
      self._json(200, result)
    except Exception as exc:
      print(f"[mint] ERROR: {exc}", flush=True)
      self._json(500, {"ok": False, "error": str(exc)})


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--host", default="127.0.0.1")
  p.add_argument("--port", type=int, default=47448)
  a = p.parse_args()
  srv = ThreadingHTTPServer((a.host, a.port), MintHandler)
  print(f"Newman Mint server listening on http://{a.host}:{a.port}", flush=True)
  srv.serve_forever()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

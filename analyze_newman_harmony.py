#!/usr/bin/env python3
"""Deep Roman-numeral harmonic transition, modal-mixture, voicing & pocket analysis
of the Thomas Newman SheetSage2 ABC corpus.

Writes:
  1. /home/johndpope/Documents/Magenta/magenta-rt-v3/newman_abc_corpus/newman_harmonic_grammar.json
  2. /home/johndpope/Documents/AmbientTown_Catalogs/Newman_Pocket_Dm_84bpm/NEWMAN_HARMONY_STUDY.md
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REMIXER_REPO = Path("/home/johndpope/Documents/GitHub/ComfyUI-ABC-Remixer")
sys.path.insert(0, str(REMIXER_REPO))

from core.parser import parse_abc  # noqa: E402

CORPUS_ROOT = Path("/home/johndpope/Documents/Magenta/magenta-rt-v3/newman_abc_corpus")
CATALOG_ROOT = Path("/home/johndpope/Documents/AmbientTown_Catalogs/Newman_Pocket_Dm_84bpm")

PC_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Scale degree labels indexed by (chord_root_pc - key_tonic_pc) % 12
DEGREE_MINOR = {
    0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV",
    6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII",
}
DEGREE_MAJOR = {
    0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV",
    6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII",
}

FOCUS_ALBUMS = [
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


def _is_minor_quality(q: str) -> bool:
  ql = (q or "").lower()
  return ql.startswith("m") and not ql.startswith("maj")


def _is_dim_quality(q: str) -> bool:
  ql = (q or "").lower()
  return "dim" in ql or "m7b5" in ql or "hdim" in ql


def _quality_bucket(q: str) -> str:
  ql = (q or "").lower()
  if not ql:
    return "maj"
  if ql == "m":
    return "m"
  if "maj7" in ql or "maj9" in ql:
    return "maj7"
  if "m7b5" in ql or "dim" in ql:
    return "dim"
  if "m7" in ql or "m9" in ql or "m6" in ql:
    return "m7"
  if "sus" in ql:
    return "sus"
  if "add9" in ql or ql == "9":
    return "add9/9"
  if "7" in ql:
    return "7"
  if "aug" in ql:
    return "aug"
  if "m" in ql:
    return "m_other"
  return "other"


def to_roman(root_pc: int, quality: str, key_pc: int, mode: str) -> tuple[str, str]:
  """Return (triad_roman, color_roman) relative to key tonic."""
  st = (root_pc - key_pc) % 12
  base = (DEGREE_MINOR if mode == "minor" else DEGREE_MAJOR)[st]
  if _is_dim_quality(quality):
    tri = base.lower() + "°"
  elif _is_minor_quality(quality):
    tri = base.lower()
  else:
    tri = base
  q = quality or ""
  if _is_dim_quality(q):
    col = base.lower() + q
  elif _is_minor_quality(q):
    col = base.lower() + q[1:]  # strip leading 'm' since case encodes minor
  else:
    col = base + q
  return tri, col


def _markov_dict(transitions: dict[str, Counter], top_k: int = 4) -> dict[str, Any]:
  out: dict[str, Any] = {}
  for src, ctr in sorted(transitions.items(), key=lambda kv: -sum(kv[1].values())):
    total = sum(ctr.values())
    if total < 2:
      continue
    out[src] = {
        "total": total,
        "next": [
            {"to": dst, "count": cnt, "prob": round(cnt / total, 4)}
            for dst, cnt in ctr.most_common(top_k)
        ],
    }
  return out


def _interval_bucket(abs_diff: int) -> str:
  if abs_diff == 0:
    return "unison"
  if abs_diff <= 2:
    return "step_1_2"
  if abs_diff <= 4:
    return "third_3_4"
  if abs_diff <= 7:
    return "fourth_fifth_5_7"
  return "leap_8plus"


def _root_motion_bucket(st_diff: int) -> str:
  d = min(st_diff % 12, (12 - st_diff) % 12)
  if d == 0:
    return "pedal_0"
  if d in (5, 7):
    return "fourth_fifth_5_7"
  if d in (3, 4):
    return "mediant_3_4"
  if d in (1, 2):
    return "step_1_2"
  return "tritone_6"


def _rest_ratio_16ths(notes: list[Any], total_ticks: int, unit_den: int) -> float:
  if total_ticks <= 0:
    return 1.0
  # Convert total ticks into 16th-note grid cells
  ticks_per_16th = max(1, unit_den // 16)
  n_cells = max(1, (total_ticks + ticks_per_16th - 1) // ticks_per_16th)
  occ = np.zeros(n_cells, dtype=bool)
  for n in notes:
    a = max(0, min(n_cells - 1, int(n.onset_tick // ticks_per_16th)))
    b = max(a + 1, min(n_cells, int((n.end_tick + ticks_per_16th - 1) // ticks_per_16th)))
    occ[a:b] = True
  return float(1.0 - np.mean(occ))


def analyze_corpus(manifest_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
  rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

  trans_all: dict[str, Counter] = defaultdict(Counter)
  trans_minor: dict[str, Counter] = defaultdict(Counter)
  trans_major: dict[str, Counter] = defaultdict(Counter)
  trans_minor_color: dict[str, Counter] = defaultdict(Counter)

  cells_3_minor = Counter()
  cells_4_minor = Counter()
  cells_3_major = Counter()
  cells_4_major = Counter()
  cells_4_minor_color = Counter()

  quality_counts = Counter()
  root_motion_counts = Counter()
  root_motion_minor = Counter()
  interval_counts = Counter()
  all_pitches: list[int] = []
  mode_counts = Counter()
  key_counts = Counter()

  # Modal-mixture stats (per-chord counts + per-track presence)
  minor_tracks = 0
  major_tracks = 0
  minor_chords_total = 0
  major_chords_total = 0
  minor_borrow_chords = Counter()
  minor_borrow_tracks = Counter()
  major_borrow_chords = Counter()
  major_borrow_tracks = Counter()

  album_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {
      "tracks": 0, "minor": 0, "major": 0, "bpms": [], "notes_per_bar": [],
      "rest_ratios": [], "chord_tone_rates": [], "pitches": [],
      "qualities": Counter(), "cells_4": Counter(), "borrowed": Counter(),
      "intervals": Counter(), "keys": Counter(),
  })

  cue_candidates: list[dict[str, Any]] = []
  all_bpms: list[float] = []
  all_npb: list[float] = []
  all_rest: list[float] = []
  all_ctr: list[float] = []

  for r in rows:
    abc_p = Path(r["abc_path"])
    if not abc_p.is_file():
      continue
    ast = parse_abc(abc_p.read_text(encoding="utf-8"))
    k_pc = ast.initial_key.tonic_pc
    mode = ast.initial_key.mode
    mode_counts[mode] += 1
    key_counts[ast.initial_key.raw_str] += 1
    bpm = float(ast.bpm)
    all_bpms.append(bpm)

    notes = sorted(list(ast.vocal_notes) + list(ast.ins_notes), key=lambda n: (n.onset_tick, n.midi_pitch))
    n_bars = max(1, len(ast.measures))
    npb = len(notes) / n_bars
    rest_r = _rest_ratio_16ths(notes, ast.total_ticks, ast.unit_den)
    all_npb.append(npb)
    all_rest.append(rest_r)

    # Strong-beat chord tone rate
    strong_tot = 0
    strong_hit = 0
    chords = sorted(ast.chords, key=lambda c: c.tick)
    def _chord_at(t: int):
      cur = chords[0] if chords else None
      for c in chords:
        if c.tick <= t:
          cur = c
        else:
          break
      return cur

    for n in notes:
      all_pitches.append(int(n.midi_pitch))
      if n.beat_strength >= 0.5 and chords:
        ch = _chord_at(n.onset_tick)
        if ch is not None:
          strong_tot += 1
          if (n.midi_pitch % 12) in ch.chord_pcs:
            strong_hit += 1
    ctr_rate = (strong_hit / strong_tot) if strong_tot > 0 else 0.0
    if strong_tot > 0:
      all_ctr.append(ctr_rate)

    # Melodic intervals
    trk_intervals = Counter()
    for a, b in zip(notes, notes[1:]):
      if b.onset_tick - a.end_tick <= ast.unit_den:  # within ~1 whole note gap
        bk = _interval_bucket(abs(b.midi_pitch - a.midi_pitch))
        interval_counts[bk] += 1
        trk_intervals[bk] += 1

    # Chords & Roman numerals (dedup consecutive identical triad labels)
    tri_seq: list[str] = []
    col_seq: list[str] = []
    raw_tris: list[str] = []
    seen_borrow = set()
    alb = album_stats[r["album"]]
    alb["tracks"] += 1
    alb[mode] += 1
    alb["bpms"].append(bpm)
    alb["notes_per_bar"].append(npb)
    alb["rest_ratios"].append(rest_r)
    if strong_tot > 0:
      alb["chord_tone_rates"].append(ctr_rate)
    alb["pitches"].extend([int(n.midi_pitch) for n in notes])
    alb["keys"][ast.initial_key.raw_str] += 1
    alb["intervals"].update(trk_intervals)

    if mode == "minor":
      minor_tracks += 1
    else:
      major_tracks += 1

    for idx, c in enumerate(chords):
      qb = _quality_bucket(c.quality)
      quality_counts[qb] += 1
      alb["qualities"][qb] += 1
      tri, col = to_roman(c.root_pc, c.quality, k_pc, mode)
      raw_tris.append(tri)
      if mode == "minor":
        minor_chords_total += 1
        if tri in ("IV", "I", "bII", "V", "v", "vi", "III"):
          minor_borrow_chords[tri] += 1
          seen_borrow.add(tri)
      else:
        major_chords_total += 1
        if tri in ("bVII", "iv", "bVI", "bIII", "v", "II", "III"):
          major_borrow_chords[tri] += 1
          seen_borrow.add(tri)

      if not tri_seq or tri != tri_seq[-1]:
        tri_seq.append(tri)
        col_seq.append(col)
      if idx > 0:
        rm = _root_motion_bucket(c.root_pc - chords[idx - 1].root_pc)
        if chords[idx - 1].root_pc != c.root_pc:
          root_motion_counts[rm] += 1
          if mode == "minor":
            root_motion_minor[rm] += 1

    for b in seen_borrow:
      alb["borrowed"][b] += 1
      if mode == "minor":
        minor_borrow_tracks[b] += 1
      else:
        major_borrow_tracks[b] += 1

    # Transitions & n-grams
    for a, b in zip(tri_seq, tri_seq[1:]):
      trans_all[a][b] += 1
      if mode == "minor":
        trans_minor[a][b] += 1
      else:
        trans_major[a][b] += 1
    for a, b in zip(col_seq, col_seq[1:]):
      if mode == "minor":
        trans_minor_color[a][b] += 1

    for i in range(len(tri_seq) - 2):
      g3 = " -> ".join(tri_seq[i : i + 3])
      (cells_3_minor if mode == "minor" else cells_3_major)[g3] += 1
    for i in range(len(tri_seq) - 3):
      g4 = " -> ".join(tri_seq[i : i + 4])
      if mode == "minor":
        cells_4_minor[g4] += 1
      else:
        cells_4_major[g4] += 1
      alb["cells_4"][g4] += 1
    for i in range(len(col_seq) - 3):
      if mode == "minor":
        cells_4_minor_color[" -> ".join(col_seq[i : i + 4])] += 1

    # Candidate score for ABC-Remixer seeding (favor rich Shawshank / R2P / AB cues with clear harmony)
    is_priority = any(k in r["album"].lower() for k in ("shawshank", "perdition", "american beauty"))
    if is_priority and len(notes) >= 35 and len(chords) >= 12:
      score = (
          len(notes) * 0.45
          + len(chords) * 1.2
          + ctr_rate * 25.0
          + (12.0 if mode == "minor" else 0.0)
          + (10.0 if 68.0 <= bpm <= 108.0 else 0.0)
      )
      cue_candidates.append({
          "album": r["album"],
          "track": r["track"],
          "slug": r["slug"],
          "abc_path": r["abc_path"],
          "key": ast.initial_key.raw_str,
          "mode": mode,
          "bpm": round(bpm, 1),
          "notes": len(notes),
          "chords": len(chords),
          "notes_per_bar": round(npb, 2),
          "rest_ratio": round(rest_r, 3),
          "chord_tone_rate": round(ctr_rate, 3),
          "roman_preview": " | ".join(tri_seq[:8]),
          "rank_score": round(score, 2),
      })

  cue_candidates.sort(key=lambda x: -x["rank_score"])

  # Summarize ratios
  tot_q = max(1, sum(quality_counts.values()))
  tot_rm = max(1, sum(root_motion_counts.values()))
  tot_rm_min = max(1, sum(root_motion_minor.values()))
  tot_int = max(1, sum(interval_counts.values()))

  per_album_summary: dict[str, Any] = {}
  for alb_name in FOCUS_ALBUMS + sorted(k for k in album_stats if k not in FOCUS_ALBUMS):
    if alb_name not in album_stats:
      continue
    s = album_stats[alb_name]
    aq_tot = max(1, sum(s["qualities"].values()))
    ai_tot = max(1, sum(s["intervals"].values()))
    per_album_summary[alb_name] = {
        "tracks": s["tracks"],
        "minor_tracks": s["minor"],
        "major_tracks": s["major"],
        "minor_share": round(s["minor"] / max(1, s["tracks"]), 3),
        "median_bpm": round(float(np.median(s["bpms"])), 1) if s["bpms"] else 0.0,
        "avg_notes_per_bar": round(float(np.mean(s["notes_per_bar"])), 2) if s["notes_per_bar"] else 0.0,
        "avg_rest_ratio_16th": round(float(np.mean(s["rest_ratios"])), 3) if s["rest_ratios"] else 0.0,
        "avg_chord_tone_rate": round(float(np.mean(s["chord_tone_rates"])), 3) if s["chord_tone_rates"] else 0.0,
        "pitch_p10_p50_p90": [round(float(np.percentile(s["pitches"], p)), 1) for p in (10, 50, 90)] if s["pitches"] else [],
        "leap_share_8plus": round(s["intervals"]["leap_8plus"] / ai_tot, 3),
        "step_share_1_2": round(s["intervals"]["step_1_2"] / ai_tot, 3),
        "top_keys": dict(s["keys"].most_common(5)),
        "top_qualities": {k: round(v / aq_tot, 3) for k, v in s["qualities"].most_common(6)},
        "borrowed_track_counts": dict(s["borrowed"].most_common(6)),
        "top_4chord_cells": [[k, v] for k, v in s["cells_4"].most_common(6)],
    }

  grammar = {
      "corpus_tracks": len(rows),
      "modes": dict(mode_counts),
      "top_keys": dict(key_counts.most_common(12)),
      "bpm_percentiles": {p: round(float(np.percentile(all_bpms, p)), 1) for p in (10, 25, 50, 75, 90)} if all_bpms else {},
      "avg_notes_per_bar": round(float(np.mean(all_npb)), 2) if all_npb else 0.0,
      "avg_rest_ratio_16th": round(float(np.mean(all_rest)), 3) if all_rest else 0.0,
      "avg_strong_beat_chord_tone_rate": round(float(np.mean(all_ctr)), 3) if all_ctr else 0.0,
      "pitch_percentiles_midi": {p: round(float(np.percentile(all_pitches, p)), 1) for p in (10, 25, 50, 75, 90)} if all_pitches else {},
      "chord_quality_shares": {k: round(v / tot_q, 4) for k, v in quality_counts.most_common()},
      "root_motion_shares_all": {k: round(v / tot_rm, 4) for k, v in root_motion_counts.most_common()},
      "root_motion_shares_minor": {k: round(v / tot_rm_min, 4) for k, v in root_motion_minor.most_common()},
      "melodic_interval_shares": {k: round(v / tot_int, 4) for k, v in interval_counts.most_common()},
      "modal_mixture": {
          "minor_tracks": minor_tracks,
          "minor_chords_total": minor_chords_total,
          "minor_borrowed": {
              k: {
                  "chord_count": v,
                  "chord_share": round(v / max(1, minor_chords_total), 4),
                  "track_share": round(minor_borrow_tracks[k] / max(1, minor_tracks), 3),
              }
              for k, v in minor_borrow_chords.most_common()
          },
          "major_tracks": major_tracks,
          "major_chords_total": major_chords_total,
          "major_borrowed": {
              k: {
                  "chord_count": v,
                  "chord_share": round(v / max(1, major_chords_total), 4),
                  "track_share": round(major_borrow_tracks[k] / max(1, major_tracks), 3),
              }
              for k, v in major_borrow_chords.most_common()
          },
      },
      "markov_minor_triad": _markov_dict(trans_minor),
      "markov_major_triad": _markov_dict(trans_major),
      "markov_minor_color": _markov_dict(trans_minor_color),
      "top_3chord_minor": [[k, v] for k, v in cells_3_minor.most_common(15)],
      "top_4chord_minor": [[k, v] for k, v in cells_4_minor.most_common(15)],
      "top_4chord_minor_color": [[k, v] for k, v in cells_4_minor_color.most_common(12)],
      "top_3chord_major": [[k, v] for k, v in cells_3_major.most_common(12)],
      "top_4chord_major": [[k, v] for k, v in cells_4_major.most_common(12)],
      "per_album": per_album_summary,
      "remix_candidates": cue_candidates[:24],
  }
  return grammar, cue_candidates


def write_markdown_study(grammar: dict[str, Any], out_path: Path) -> None:
  out_path.parent.mkdir(parents=True, exist_ok=True)
  lines: list[str] = []
  lines.append("# Thomas Newman Harmonic & Pocket Study")
  lines.append("")
  lines.append(f"Extracted directly from **{grammar['corpus_tracks']} pure-score `.abc` transcriptions** (SheetSage2 on GPU 0 ComfyUI; DeFormer-verified vocal-free excerpts).")
  lines.append("")
  bp = grammar["bpm_percentiles"]
  lines.append("## 1. Corpus Fingerprint")
  lines.append(f"- **Modes:** `{grammar['modes']}`")
  lines.append(f"- **BPM percentiles:** p10=`{bp.get(10)}` · p25=`{bp.get(25)}` · **median=`{bp.get(50)}`** · p75=`{bp.get(75)}` · p90=`{bp.get(90)}` (catalogue locked to **84 BPM**)")
  lines.append(f"- **Avg density:** `{grammar['avg_notes_per_bar']}` notes/bar · **16th-tick rest/space ratio:** `{grammar['avg_rest_ratio_16th']*100:.1f}%` air")
  lines.append(f"- **Strong-beat chord-tone rate:** `{grammar['avg_strong_beat_chord_tone_rate']*100:.1f}%`")
  lines.append(f"- **MIDI pitch register (p10 / p50 / p90):** `{grammar['pitch_percentiles_midi'].get(10)}` / `{grammar['pitch_percentiles_midi'].get(50)}` / `{grammar['pitch_percentiles_midi'].get(90)}`")
  lines.append("")

  lines.append("## 2. Minor-Key Roman-Numeral Markov Transitions (Self-Loops Removed)")
  lines.append("| From | Next (prob, count) | 2nd | 3rd | 4th |")
  lines.append("| :--- | :--- | :--- | :--- | :--- |")
  for src, data in list(grammar["markov_minor_triad"].items())[:12]:
    nxt = [f"`{x['to']}` ({x['prob']*100:.0f}%, n={x['count']})" for x in data["next"]]
    nxt += ["—"] * (4 - len(nxt))
    lines.append(f"| **{src}** (n={data['total']}) | {nxt[0]} | {nxt[1]} | {nxt[2]} | {nxt[3]} |")
  lines.append("")

  lines.append("## 3. Top 4-Chord Harmonic Cells")
  lines.append("### Minor Mode")
  lines.append("| Progression | Count |")
  lines.append("| :--- | ---: |")
  for prog, cnt in grammar["top_4chord_minor"][:12]:
    lines.append(f"| `{prog}` | {cnt} |")
  lines.append("")
  lines.append("### Minor Mode (with Chord Color / Extensions)")
  lines.append("| Progression | Count |")
  lines.append("| :--- | ---: |")
  for prog, cnt in grammar["top_4chord_minor_color"][:8]:
    lines.append(f"| `{prog}` | {cnt} |")
  lines.append("")
  lines.append("### Major Mode")
  lines.append("| Progression | Count |")
  lines.append("| :--- | ---: |")
  for prog, cnt in grammar["top_4chord_major"][:8]:
    lines.append(f"| `{prog}` | {cnt} |")
  lines.append("")

  lines.append("## 4. Modal Mixture, Root Motion & Chord Extensions")
  mm = grammar["modal_mixture"]
  lines.append(f"### Borrowed Chords in Minor Cues (`n={mm['minor_tracks']}` tracks, `{mm['minor_chords_total']}` chords)")
  lines.append("| Roman | Count | Chord Share | % of Minor Tracks |")
  lines.append("| :--- | ---: | ---: | ---: |")
  for k, v in mm["minor_borrowed"].items():
    lines.append(f"| **{k}** | {v['chord_count']} | {v['chord_share']*100:.1f}% | {v['track_share']*100:.0f}% |")
  lines.append("")
  lines.append(f"### Borrowed Chords in Major Cues (`n={mm['major_tracks']}` tracks, `{mm['major_chords_total']}` chords)")
  lines.append("| Roman | Count | Chord Share | % of Major Tracks |")
  lines.append("| :--- | ---: | ---: | ---: |")
  for k, v in mm["major_borrowed"].items():
    lines.append(f"| **{k}** | {v['chord_count']} | {v['chord_share']*100:.1f}% | {v['track_share']*100:.0f}% |")
  lines.append("")
  lines.append("### Root-Motion Shares (All / Minor)")
  rm_all = grammar["root_motion_shares_all"]
  rm_min = grammar["root_motion_shares_minor"]
  lines.append("| Interval Class | All | Minor |")
  lines.append("| :--- | ---: | ---: |")
  for k in ("fourth_fifth_5_7", "step_1_2", "mediant_3_4", "tritone_6"):
    lines.append(f"| `{k}` | {rm_all.get(k,0)*100:.1f}% | {rm_min.get(k,0)*100:.1f}% |")
  lines.append("")
  lines.append("### Chord Quality Distribution")
  lines.append(", ".join(f"`{k}`: **{v*100:.1f}%**" for k, v in list(grammar["chord_quality_shares"].items())[:8]))
  lines.append("")
  lines.append("### Melodic Interval Distribution")
  lines.append(", ".join(f"`{k}`: **{v*100:.1f}%**" for k, v in grammar["melodic_interval_shares"].items()))
  lines.append("")

  lines.append("## 5. Album-by-Album Comparison (Shawshank vs. Road to Perdition vs. Rest)")
  lines.append("| Album | Cues | % Minor | Med BPM | Notes/Bar | % Air (Rest) | Chord-Tone | p10/p50/p90 | Top Cell |")
  lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
  for alb_name in FOCUS_ALBUMS:
    a = grammar["per_album"].get(alb_name)
    if not a:
      continue
    short = alb_name.replace(" - Thomas Newman", "").replace("Thomas.Newman.-.", "").replace(" (1998)", "").replace(".(2014)", "")
    top_c = a["top_4chord_cells"][0][0] if a["top_4chord_cells"] else "—"
    pp = "/".join(str(int(round(x))) for x in a["pitch_p10_p50_p90"]) if a["pitch_p10_p50_p90"] else "—"
    lines.append(
        f"| **{short[:30]}** | {a['tracks']} | {a['minor_share']*100:.0f}% | {a['median_bpm']:.0f} | "
        f"{a['avg_notes_per_bar']:.1f} | {a['avg_rest_ratio_16th']*100:.0f}% | {a['avg_chord_tone_rate']*100:.0f}% | {pp} | `{top_c}` |"
    )
  lines.append("")

  lines.append("## 6. D-Minor Newman Voicing Cheat Sheet (Used in `Newman_Pocket_Dm_84bpm`)")
  lines.append("| Function | Chord | Piano LH | Piano RH | String Divisi / Pedal | Compatibility Tag |")
  lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
  lines.append("| **Open Tonic** | `Dm(add9)` | `D2 – A2` | `E4 – F4 – A4` | Cello `D2`, Viola `A3`, Vln `E4` | `Tonic` (fits over everything) |")
  lines.append("| **Minor Lift** | `Bbmaj7(#11)` / `Bbmaj7` | `Bb1 – F2` | `D4 – A4 – C5` | Cello `Bb1`, Viola `F3`, Vln `D4–A4` | `ProgA` / `ProgB` |")
  lines.append("| **Aeolian Release** | `C(add9)` | `C2 – G2` | `D4 – E4 – G4` | Cello `C2`, Viola `G3`, Vln `D4` | `ProgA` / `ProgC` |")
  lines.append("| **Subdominant Weight** | `Gm9` | `G1 – D2` | `F4 – A4 – Bb4` | Cello `G2`, Viola `D3–F3` | `ProgB` |")
  lines.append("| **Suspended Tension** | `A7sus4` | `A1 – E2` | `D4 – G4 – A4` | Cello `A1`, Viola `E3`, Vln `D4` | `ProgB` |")
  lines.append("| **Dorian Glow** | `G(add9)` | `G1 – D2` | `A3 – B3 – D4` | Avoid `Bb` clash! Pair only with `ProgC` | `ProgC` |")
  lines.append("")
  lines.append("## 7. Top Priority Cues Selected for `ABC-Remixer` (`4-gram <= 0.10`)")
  lines.append("| Album | Track | Orig Key | BPM | Notes | Chords | Rest % | Roman Preview |")
  lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
  for c in grammar["remix_candidates"][:10]:
    lines.append(
        f"| {c['album'].replace(' - Thomas Newman','')[:22]} | `{c['track'][:32]}` | `{c['key']}` | "
        f"{c['bpm']:.0f} | {c['notes']} | {c['chords']} | {c['rest_ratio']*100:.0f}% | `{c['roman_preview']}` |"
    )
  lines.append("")
  out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--manifest", type=Path, default=CORPUS_ROOT / "manifest.jsonl")
  p.add_argument("--json-out", type=Path, default=CORPUS_ROOT / "newman_harmonic_grammar.json")
  p.add_argument("--md-out", type=Path, default=CATALOG_ROOT / "NEWMAN_HARMONY_STUDY.md")
  a = p.parse_args()

  grammar, _ = analyze_corpus(a.manifest)
  a.json_out.parent.mkdir(parents=True, exist_ok=True)
  a.json_out.write_text(json.dumps(grammar, indent=2) + "\n", encoding="utf-8")
  write_markdown_study(grammar, a.md_out)
  print(f"Analyzed {grammar['corpus_tracks']} cues -> {a.json_out}")
  print(f"Wrote study -> {a.md_out}")
  print(f"Modes: {grammar['modes']} | Median BPM: {grammar['bpm_percentiles'].get(50)} | Avg rest: {grammar['avg_rest_ratio_16th']*100:.1f}%")
  print("Top 5 minor 4-chord cells:", grammar["top_4chord_minor"][:5])
  print("Top 5 remix candidates:")
  for c in grammar["remix_candidates"][:5]:
    print(f"  [{c['rank_score']:5.1f}] {c['album'][:25]:25s} | {c['track'][:34]:34s} | {c['key']:4s} {c['bpm']:5.1f}bpm n={c['notes']:3d} c={c['chords']:2d}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

#!/usr/bin/env python3
"""Controlled end-to-end Shawshank Redemption remix experiment:
  SheetSage2AudioToABC (GPU 0 ComfyUI)
    -> ComfyUI-ABC-Remixer (MIT pure Python, incl. instrumental-voice promotion)
    -> AceFlashGenerateSong (GPU 0 ComfyUI, int8_convrot)
    -> Independent song-harness evaluation (song_map, audio stats, chroma sim).

Never touches GPU 1 (RTX 5090). Always frees GPU 0 VRAM via POST /free on exit.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import librosa
import numpy as np
import requests
import soundfile as sf

SH_REPO = Path("/home/johndpope/Documents/GitHub/song-harness")
REMIXER_REPO = Path("/home/johndpope/Documents/GitHub/ComfyUI-ABC-Remixer")
sys.path.insert(0, str(SH_REPO))
sys.path.insert(0, str(REMIXER_REPO))

from core import remix_abc_score  # noqa: E402
from core.parser import parse_abc  # noqa: E402
from core.serializer import serialize_abc, validate_abc_dialect  # noqa: E402
from core.midi_export import score_to_midi_bytes  # noqa: E402
from song_harness.ace_lab import AceClient, ui_files, ui_text  # noqa: E402
from song_harness import song_map  # noqa: E402

COMFY_URL = "http://192.168.1.123:8188"
OUT_DIR = Path("/home/johndpope/Documents/GitHub/Magenta-RT-3-LoRA/runs/shawshank_abc_remix")
SHAWSHANK_DIR = Path("/home/johndpope/Documents/GitHub/Newman/Shawshank Redemption - Thomas Newman")
CANDIDATES = [
    ("08 из Shawshank Redemption", 55.0, 45.0),
    ("18 из Shawshank Redemption", 0.0, 45.0),
]
CAPTION = (
    "Warm intimate orchestral film score, felt piano, lush legato strings, warm cello, "
    "subtle acoustic harp, nostalgic, bittersweet, purely instrumental, no vocals, no brass"
)
LYRICS = "[Instrumental]"


def free_comfy_vram() -> None:
  try:
    r = requests.post(
        f"{COMFY_URL}/free",
        json={"unload_models": True, "free_memory": True},
        timeout=15,
    )
    print(f"ComfyUI /free -> HTTP {r.status_code}", flush=True)
  except Exception as exc:
    print(f"WARN: /free failed: {exc}", flush=True)


def extract_slice(mp3_path: Path, start_s: float, dur_s: float, out_wav: Path) -> None:
  subprocess.check_call([
      "ffmpeg", "-y", "-v", "error",
      "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
      "-i", str(mp3_path), "-ar", "48000", "-ac", "2", str(out_wav),
  ])


def run_comfy(client: AceClient, graph: dict, label: str, timeout: float = 300.0) -> dict:
  pid = client.queue(graph)
  print(f"  [{label}] queued prompt_id={pid}", flush=True)
  t0 = time.time()
  while time.time() - t0 < timeout:
    hist = client.history(pid)
    if hist is not None:
      status = hist.get("status") or {}
      if status.get("status_str") == "error":
        raise RuntimeError(f"[{label}] ComfyUI error: {json.dumps(status)[:1500]}")
      outputs = hist.get("outputs") or {}
      if outputs:
        print(f"  [{label}] done in {time.time() - t0:.1f}s", flush=True)
        return outputs
    time.sleep(1.0)
  raise TimeoutError(f"[{label}] timed out after {timeout}s")


def download_audio_output(item: dict, dest_wav: Path) -> Path:
  params = {
      "filename": item["filename"],
      "subfolder": item.get("subfolder", ""),
      "type": item.get("type", "output"),
  }
  r = requests.get(f"{COMFY_URL}/view", params=params, timeout=120)
  r.raise_for_status()
  raw_ext = Path(item["filename"]).suffix or ".flac"
  tmp_path = dest_wav.with_suffix(raw_ext)
  tmp_path.write_bytes(r.content)
  if tmp_path != dest_wav:
    w, sr = sf.read(str(tmp_path), always_2d=True, dtype="float32")
    sf.write(str(dest_wav), w, sr)
    tmp_path.unlink(missing_ok=True)
  return dest_wav


def transcribe_via_sheetsage(client: AceClient, wav_path: Path) -> str:
  uploaded = client.upload(wav_path, name=f"shawshank_src_{wav_path.stat().st_size}.wav")
  graph = {
      "1": {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": "sheetsage2_bf16.safetensors"}},
      "2": {"class_type": "LoadAudio", "inputs": {"audio": uploaded}},
      "3": {"class_type": "SheetSage2AudioToABC", "inputs": {"audio_encoder": ["1", 0], "audio": ["2", 0], "mode": "full"}},
      "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}},
  }
  outputs = run_comfy(client, graph, "SheetSage2", timeout=180.0)
  abc = ui_text(outputs, "4")
  return abc


def promote_ins_to_vocal(abc: str) -> tuple[str, bool]:
  """If V: Vocal is empty/sparse (<10 notes) while V: Ins holds the melody, promote V: Ins -> V: Vocal."""
  ast = parse_abc(abc)
  if len(ast.vocal_notes) >= 10 or len(ast.ins_notes) < 10:
    return abc, False
  promoted = ast.clone()
  promoted.vocal_notes = list(ast.ins_notes)
  promoted.ins_notes = []
  return serialize_abc(promoted), True


def restore_vocal_to_ins(abc: str) -> str:
  """Move remixed melody back to V: Ins so ACE Flash treats it as a pure instrumental score."""
  ast = parse_abc(abc)
  restored = ast.clone()
  restored.ins_notes = list(ast.vocal_notes)
  restored.vocal_notes = []
  return serialize_abc(restored)


def render_ace_flash(client: AceClient, abc: str, duration: float, seed: int, prefix: str, out_wav: Path) -> dict:
  graph = {
      "1": {
          "class_type": "AceFlashOptions",
          "inputs": {
              "checkpoint": "ace_music_v1_flash_int8_convrot.safetensors",
              "backend": "auto",
              "score_mode": "provided",
              "steps": 25,
              "cfg": 1.0,
              "sampler_seed": -1,
              "download": "off",
              "loop_depth": 2,
              "max_abc_tokens": 8192,
              "sampler": "ab3",
              "scheduler": "simple",
              "plan_temperature": 1.0,
              "plan_top_k": 30,
              "plan_top_p": 0.9,
              "plan_repetition_penalty": 1.0,
              "plan_penalty_window": 0,
              "abc_temperature": 0.7,
              "abc_top_k": 30,
              "abc_top_p": 0.9,
              "abc_repetition_penalty": 1.005,
              "abc_penalty_window": 100,
              "music_temperature": 1.0,
              "music_top_k": 100,
              "music_top_p": 0.95,
              "music_repetition_penalty": 1.2,
              "music_penalty_window": 50,
          },
      },
      "2": {
          "class_type": "AceFlashGenerateSong",
          "inputs": {
              "caption": CAPTION,
              "lyrics": LYRICS,
              "duration": float(min(48.0, max(12.0, duration))),
              "seed": int(seed),
              "score_abc": abc,
              "options": ["1", 0],
          },
      },
      "3": {"class_type": "SaveAudio", "inputs": {"audio": ["2", 0], "filename_prefix": f"shawshank_abc/{prefix}"}},
      "4": {"class_type": "PreviewAny", "inputs": {"source": ["2", 2]}},
  }
  outputs = run_comfy(client, graph, f"AceFlash:{prefix}", timeout=300.0)
  files = ui_files(outputs, "3", kind="audio")
  if not files:
    raise RuntimeError(f"AceFlash:{prefix} returned no audio files: {outputs}")
  download_audio_output(files[0], out_wav)
  info_txt = ui_text(outputs, "4")
  try:
    info = json.loads(info_txt)
  except Exception:
    info = {"raw": info_txt[:1000]}
  return info


def audio_metrics(wav_path: Path, ref_chroma: np.ndarray | None = None) -> dict:
  w, sr = sf.read(str(wav_path), always_2d=True, dtype="float32")
  mono = w.mean(axis=1)
  peak = float(np.max(np.abs(w))) if w.size else 0.0
  rms = float(np.sqrt(np.mean(w * w))) if w.size else 0.0
  rms_db = 20.0 * np.log10(max(rms, 1e-8))
  spec = np.abs(np.fft.rfft(mono)) + 1e-12
  freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
  hf_ratio = float(np.sum(spec[freqs > 6000] ** 2) / np.sum(spec ** 2))
  flat = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
  diffs = np.abs(np.diff(w[:, 0]))
  b_idx = np.arange(1919, len(diffs), 1920)
  bnd_ratio = float(np.median(diffs[b_idx]) / (np.median(diffs) + 1e-8)) if len(b_idx) else 0.0

  # song_harness.song_map key / BPM / diatonic_share
  sm_key, sm_bpm, sm_diatonic = None, None, None
  try:
    sm = song_map.build_song_map(str(wav_path))
    sm_key = sm.get("key") or (sm.get("harmony", {}) or {}).get("key")
    sm_bpm = sm.get("bpm") or (sm.get("tempo", {}) or {}).get("bpm")
    sm_diatonic = sm.get("diatonic_share") or (sm.get("harmony", {}) or {}).get("diatonic_share")
  except Exception as exc:
    print(f"  WARN song_map({wav_path.name}): {exc}", flush=True)

  # Fallback librosa key/tempo if song_map API uses different fields
  y22 = librosa.resample(mono, orig_sr=sr, target_sr=22050)
  chroma = librosa.feature.chroma_cqt(y=y22, sr=22050, hop_length=512)
  chroma_norm = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8)
  if sm_bpm is None:
    tempo, _ = librosa.beat.beat_track(y=y22, sr=22050)
    sm_bpm = round(float(np.atleast_1d(tempo)[0]), 2)

  chroma_sim = None
  if ref_chroma is not None:
    T = min(ref_chroma.shape[1], chroma_norm.shape[1])
    if T > 0:
      chroma_sim = round(float(np.mean(np.sum(ref_chroma[:, :T] * chroma_norm[:, :T], axis=0))), 4)

  return {
      "file": wav_path.name,
      "duration_sec": round(len(w) / sr, 2),
      "peak": round(peak, 4),
      "rms_db": round(rms_db, 2),
      "hf_ratio": round(hf_ratio, 4),
      "spectral_flatness": round(flat, 4),
      "bnd_ratio": round(bnd_ratio, 3),
      "song_map_key": sm_key,
      "bpm": sm_bpm,
      "diatonic_share": round(float(sm_diatonic), 4) if sm_diatonic is not None else None,
      "chroma_sim_vs_orig": chroma_sim,
  }, chroma_norm


def main() -> int:
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  client = AceClient(url=COMFY_URL)
  if not client.alive():
    raise RuntimeError(f"ComfyUI not reachable at {COMFY_URL}")

  try:
    print("=== Stage 1: Extract Shawshank slice & transcribe via SheetSage2 ===", flush=True)
    raw_abc = ""
    chosen = None
    orig_wav = OUT_DIR / "00_original_slice.wav"
    for track_name, start_s, dur_s in CANDIDATES:
      mp3 = SHAWSHANK_DIR / track_name / "original.mp3"
      if not mp3.is_file():
        continue
      extract_slice(mp3, start_s, dur_s, orig_wav)
      abc = transcribe_via_sheetsage(client, orig_wav)
      ast = parse_abc(abc)
      n_total = len(ast.vocal_notes) + len(ast.ins_notes)
      print(
          f"  Candidate '{track_name}' @{start_s}s: vocal={len(ast.vocal_notes)} "
          f"ins={len(ast.ins_notes)} chords={len(ast.chords)} measures={len(ast.measures)} "
          f"key={ast.initial_key.raw_str} bpm={ast.bpm:.1f}",
          flush=True,
      )
      if n_total >= 20:
        raw_abc = abc
        chosen = {"track": track_name, "start_sec": start_s, "dur_sec": dur_s}
        break
    if not raw_abc:
      raise RuntimeError("SheetSage2 transcribed <20 notes on both Shawshank candidates")
    (OUT_DIR / "01_transcribed_raw.abc").write_text(raw_abc, encoding="utf-8")

    # Promote V: Ins -> V: Vocal if this instrumental score landed in V: Ins
    work_abc, promoted = promote_ins_to_vocal(raw_abc)
    orig_ast = parse_abc(raw_abc)
    print(f"  Chosen: {chosen} | promoted_ins_to_vocal={promoted}", flush=True)

    print("=== Stage 2: Remix ABC (Variant A core_preserving + Variant B auto_contrast) ===", flush=True)
    # Also verify the live ComfyUI ABCMelodyRemixer node on Variant A
    node_out = run_comfy(
        client,
        {
            "1": {
                "class_type": "ABCMelodyRemixer",
                "inputs": {
                    "abc": work_abc,
                    "seed": 42,
                    "variation_strength": 0.75,
                    "pentatonic_bias": 0.35,
                    "reharmonize_mode": "color_substitute",
                    "contour_strategy": "core_preserving",
                    "rhythm_jitter": 0.0,
                    "ins_track_mode": "clear_to_rests",
                    "transpose_semitones": 0,
                    "bpm_scale": 1.0,
                    "vocal_range_preset": "auto_preserve",
                    "max_4gram_overlap": 0.10,
                    "core_similarity": 0.30,
                },
            },
            "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 2]}},
        },
        "ABCMelodyRemixer:node_check",
        timeout=30.0,
    )
    (OUT_DIR / "02_node_check.json").write_text(ui_text(node_out, "2"), encoding="utf-8")

    remixes = {}
    configs = [
        (
            "02_remix_core_preserving",
            dict(
                contour_strategy="core_preserving",
                core_similarity=0.30,
                reharmonize_mode="color_substitute",
                ins_track_mode="clear_to_rests",
                pentatonic_bias=0.35,
                seed=42,
            ),
        ),
        (
            "03_remix_auto_contrast",
            dict(
                contour_strategy="auto_contrast",
                variation_strength=0.80,
                reharmonize_mode="functional_reharm",
                ins_track_mode="clear_to_rests",
                max_4gram_overlap=0.10,
                pentatonic_bias=0.35,
                seed=42,
            ),
        ),
    ]
    for tag, kw in configs:
      rem_abc, rec_dur, rep = remix_abc_score(work_abc, **kw)
      final_abc = restore_vocal_to_ins(rem_abc) if promoted else rem_abc
      val = validate_abc_dialect(final_abc)
      rep["final_dialect_valid"] = bool(val["valid"])
      rep["final_dialect_errors"] = list(val["errors"])
      rep["promoted_ins_to_vocal"] = promoted
      (OUT_DIR / f"{tag}.abc").write_text(final_abc, encoding="utf-8")
      (OUT_DIR / f"{tag}_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
      ast_out = parse_abc(final_abc)
      (OUT_DIR / f"{tag}.mid").write_bytes(score_to_midi_bytes(ast_out))
      remixes[tag] = (final_abc, rec_dur, rep)
      print(
          f"  [{tag}] valid={val['valid']} rec_dur={rec_dur:.1f}s "
          f"4gram={rep.get('interval_4gram_overlap')} chord_tone={rep.get('strong_beat_chord_tone_ratio')} "
          f"r={rep.get('contour_pearson_r')} gate={rep.get('passed_similarity_gate')}",
          flush=True,
      )

    print("=== Stage 3: Render 3 tracks via AceFlashGenerateSong (GPU 0) ===", flush=True)
    ace_infos = {}
    ace_renders = [
        ("01_ace_from_orig_abc", raw_abc, 45.0, 101),
        ("02_remix_core_preserving", remixes["02_remix_core_preserving"][0], remixes["02_remix_core_preserving"][1], 101),
        ("03_remix_auto_contrast", remixes["03_remix_auto_contrast"][0], remixes["03_remix_auto_contrast"][1], 101),
    ]
    for tag, abc_txt, dur, seed in ace_renders:
      out_wav = OUT_DIR / f"{tag}.wav"
      ace_infos[tag] = render_ace_flash(client, abc_txt, dur, seed, tag, out_wav)
      print(f"  Rendered {out_wav.name} | info={str(ace_infos[tag])[:180]}", flush=True)

  finally:
    free_comfy_vram()

  print("=== Stage 4: Objective Evaluation (song_map + audio + chroma) ===", flush=True)
  orig_metrics, orig_chroma = audio_metrics(OUT_DIR / "00_original_slice.wav", None)
  eval_out = {
      "source": chosen,
      "promoted_ins_to_vocal": promoted,
      "transcribed": {
          "vocal_notes": len(orig_ast.vocal_notes),
          "ins_notes": len(orig_ast.ins_notes),
          "chords": len(orig_ast.chords),
          "measures": len(orig_ast.measures),
          "key": orig_ast.initial_key.raw_str,
          "bpm": round(orig_ast.bpm, 2),
      },
      "audio": {
          "00_original_slice": orig_metrics,
      },
      "remix_reports": {k: v[2] for k, v in remixes.items()},
      "ace_info": ace_infos,
  }
  for tag in ("01_ace_from_orig_abc", "02_remix_core_preserving", "03_remix_auto_contrast"):
    m, _ = audio_metrics(OUT_DIR / f"{tag}.wav", orig_chroma)
    eval_out["audio"][tag] = m
    print(f"  EVAL {tag}: {m}", flush=True)

  (OUT_DIR / "evaluation.json").write_text(json.dumps(eval_out, indent=2) + "\n", encoding="utf-8")
  print(f"\nDONE: saved evaluation to {OUT_DIR / 'evaluation.json'}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

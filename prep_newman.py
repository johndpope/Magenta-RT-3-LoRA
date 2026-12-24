#!/usr/bin/env python3
"""Filter pure Thomas Newman DeFormer stems and prep 8-instrument Magenta RT 3 LoRA tokens.

Two-stage pipeline:
  - CPU worker pool (spawn): MP3 decode, 48 kHz resampling, active-window checks,
    and active-clip-only MusicCoCa TFLite embeddings.
  - Main process (RTX 5090 GPU exclusively): batched SpectroStream encoding via
    spectrostream_encoder.mlxfn (28 s chunks with 1 s left-context overlap).

Emits 8 individual target streams using stock Magenta RT 3 role IDs:
  drums -> drums
  bass  -> bass
  strings, piano, wind, pitched_perc, keys, ac_guitar -> other
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

SR = 48_000
FRAME = 1920           # 25 Hz frames (40 ms)
CLIP = 250             # MusicCoCa clip: 10 s = 250 frames
CROP_T = 400           # training crop: 16 s = 400 frames
MAX_OFFSET = 16
EDGE = 2
MIN_ACTIVE = 0.75
MIN_DUR_SEC = 20.0

CHUNK_FRAMES = 700     # 1,344,000 samples = 28 s (spectrostream_encoder.mlxfn fixed input)
OVERLAP_FRAMES = 25    # 1 s left context between chunks
STRIDE_FRAMES = CHUNK_FRAMES - OVERLAP_FRAMES  # 675

ALL_SLOTS = (
    "drums",
    "bass",
    "vocals",
    "piano",
    "ac_guitar",
    "e_guitar",
    "wind",
    "pitched_perc",
    "keys",
    "sitar",
    "sfx",
    "strings",
)
TARGET_SLOTS = (
    "drums",
    "bass",
    "strings",
    "piano",
    "wind",
    "pitched_perc",
    "keys",
    "ac_guitar",
)
SLOT_TO_ROLE = {
    "drums": "drums",
    "bass": "bass",
    "strings": "other",
    "piano": "other",
    "wind": "other",
    "pitched_perc": "other",
    "keys": "other",
    "ac_guitar": "other",
}

EXCLUDED_ALBUMS = {
    "Thomas.Newman.-.The.Salton.Sea.-.OST": "duplicate of Salton Sea - Thomas Newman",
    "Up, Close & Personal - Thomas Newman": "duplicate of Up Close & Personal - Thomas Newman",
    "Finding Nemo - Thomas Newman": "duplicate of Finding Nemo (Promo Complete Score) - Thomas Newman",
    "Phenomenon - Thomas Newman": "10/11 pop tracks (keeping Phenomenon (Promo))",
}


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def make_song_id(album: str, track: str, used: set[str]) -> str:
    a = slug(album)[:36].replace("__", "_").strip("_")
    t = slug(track)[:24].replace("__", "_").strip("_")
    base = f"{a}_{t}" if t else a
    cand = base
    n = 2
    while cand in used:
        cand = f"{base}_{n}"
        n += 1
    used.add(cand)
    return cand


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Filter & prep 8-instrument Thomas Newman stems for Magenta RT 3 LoRA.")
    p.add_argument("--root", type=Path, default=Path("/home/johndpope/Documents/GitHub/Newman"))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("/home/johndpope/Documents/GitHub/Magenta-RT-3-LoRA/data/thomas_newman"),
    )
    p.add_argument("--workers", type=int, default=10, help="CPU worker processes for decode/resample/MusicCoCa.")
    p.add_argument("--limit", type=int, default=None, help="Process at most N pending tracks (for pilot testing).")
    p.add_argument("--dry-run", action="store_true", help="Only run the filter and write filter_manifest.json.")
    return p.parse_args(argv)


def _probe_track(done_path: Path) -> dict:
    track_dir = done_path.parent
    album = track_dir.parent.name
    track = track_dir.name
    meta = json.loads(done_path.read_text(encoding="utf-8"))
    dur = float(meta.get("duration_sec", 0.0))
    orig = track_dir / (meta.get("original_file") or "original.mp3")
    artist = ""
    album_artist = ""
    title = ""
    if orig.exists():
        try:
            out = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format_tags=artist,album_artist,title",
                    "-of",
                    "json",
                    str(orig),
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            tags = {k.lower(): str(v) for k, v in json.loads(out).get("format", {}).get("tags", {}).items()}
            artist = tags.get("artist", "").strip()
            album_artist = tags.get("album_artist", "").strip()
            title = tags.get("title", "").strip()
        except Exception:
            pass
    return {
        "track_dir": str(track_dir),
        "album": album,
        "track": track,
        "artist": artist,
        "album_artist": album_artist,
        "title": title,
        "duration_sec": dur,
        "written_stems": list(meta.get("written_stems", [])),
    }


def filter_reason(rec: dict) -> str | None:
    album = rec["album"]
    artist = rec["artist"]
    aartist = rec["album_artist"]
    title = rec["title"]
    dur = rec["duration_sec"]
    artist_l = artist.lower()
    aartist_l = aartist.lower()
    title_l = title.lower()

    if album in EXCLUDED_ALBUMS:
        return EXCLUDED_ALBUMS[album]
    if dur < MIN_DUR_SEC:
        return f"too short ({dur:.1f}s < {MIN_DUR_SEC:.0f}s)"

    effective_artist_l = artist_l if artist_l else aartist_l
    allowed_artist = (
        ("newman" in effective_artist_l)
        or (album == "Erin Brockovich - Thomas Newman" and artist == "Ensemble")
        or (album == "Thomas Newman - The Film Music of Thomas Newman (SILCD1262)")
    )
    if not allowed_artist:
        return f"non-Newman artist ({artist or aartist or 'EMPTY'})"

    if "va" in artist_l:
        if album == "Corrina, Corrina - Thomas Newman":
            if "original score" not in title_l:
                return f"Corrina VA non-score track ({title})"
        elif album == "Jumpin' Jack Flash - Thomas Newman":
            if not title_l.startswith("thomas newman"):
                return f"Jumpin' Jack Flash VA non-score track ({title})"

    for bad in ("performed by", "feat.", "featuring"):
        if bad in title_l:
            return f"licensed/featured title ({title})"

    if album == "Cinderella Man - Thomas Newman" and " - " in title:
        return f"Cinderella Man vintage song ({title})"
    if album == "Meet Joe Black - Thomas Newman (1998)" and "somewhere over the rainbow" in title_l:
        return f"licensed cover ({title})"

    return None


def _read_mp3_stereo_f32(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.concatenate([data, data], axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def _resample_48k_frames(audio_f32: np.ndarray, orig_sr: int) -> np.ndarray:
    import librosa
    import scipy.fft

    if orig_sr != SR:
        n = audio_f32.shape[0]
        new_n = scipy.fft.next_fast_len(n, real=True)
        padded = np.pad(audio_f32, pad_width=[(0, new_n - n), (0, 0)])
        ys = librosa.resample(padded.T, orig_sr=orig_sr, target_sr=SR, res_type="scipy")
        n_samples = int(np.ceil(n * SR / orig_sr))
        ys = librosa.util.fix_length(ys, size=n_samples, axis=-1).T
        audio_f32 = ys
    num_frames = audio_f32.shape[0] // FRAME
    return np.ascontiguousarray(audio_f32[: num_frames * FRAME], dtype=np.float32)


def _active_frac(act: np.ndarray, a: int, b: int) -> float:
    x = act[a:b].astype(np.float32)
    n_sec = len(x) // 25
    if n_sec == 0:
        return 0.0
    sec_rms = np.sqrt((x[: n_sec * 25].reshape(n_sec, 25) ** 2).mean(axis=1))
    return float(np.mean(sec_rms > 0.01))


def _has_active_window(act: np.ndarray, win_frames: int, min_start: int = 0, end_pad: int = 0) -> bool:
    hi = len(act) - end_pad
    if hi - min_start < win_frames:
        return False
    x = act[min_start:hi].astype(np.float32)
    n_sec = len(x) // 25
    if n_sec == 0:
        return False
    sec_rms = np.sqrt((x[: n_sec * 25].reshape(n_sec, 25) ** 2).mean(axis=1))
    is_on = (sec_rms > 0.01).astype(np.int32)
    win_sec = win_frames // 25
    if len(is_on) < win_sec:
        return False
    csum = np.concatenate([[0], np.cumsum(is_on)])
    counts = csum[win_sec:] - csum[:-win_sec]
    return bool(np.max(counts) >= MIN_ACTIVE * win_sec)


def _cpu_worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from magenta_rt import musiccoca

    globals()["_MC"] = musiccoca.MusicCoCa()


def _musiccoca_active_clips(mc, wav_48k: np.ndarray, act: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute MusicCoCa RVQ tokens ONLY for active 10 s clips (matches embed_batch_audio on those clips)."""
    from magenta_rt import audio

    mc_sr = mc.config.sample_rate
    clip_samples = mc.config.clip_length_samples
    mono_16k = audio.Waveform(wav_48k, SR).as_mono(strategy="average").resample(mc_sr).samples[:, 0]
    n_clips = math.ceil(len(mono_16k) / clip_samples) if len(mono_16k) > 0 else 0
    sty = np.zeros((n_clips, mc.config.rvq_depth), dtype=np.int16)
    active_idxs = [c for c in range(n_clips) if _active_frac(act, c * CLIP, (c + 1) * CLIP) >= MIN_ACTIVE]
    if not active_idxs:
        return sty, 0

    clips = np.zeros((len(active_idxs), clip_samples), dtype=np.float32)
    for j, c in enumerate(active_idxs):
        s = c * clip_samples
        seg = mono_16k[s : s + clip_samples]
        clips[j, : len(seg)] = seg
    embs = mc._embed_batch_clips(clips)
    toks = mc.tokenize(embs).astype(np.int16)
    for j, c in enumerate(active_idxs):
        sty[c] = toks[j]
    return sty, len(active_idxs)


def _cpu_prep_track(job: dict) -> dict:
    """CPU stage: read stems, resample full mix + active target stems, compute active-clip MusicCoCa."""
    t0 = time.perf_counter()
    track_dir = Path(job["track_dir"])
    present = set(job["written_stems"])

    stems_raw: dict[str, np.ndarray] = {}
    sr_ref: int | None = None
    lengths: list[int] = []
    for slot in ALL_SLOTS:
        p = track_dir / f"{slot}.mp3"
        if slot in present and p.exists():
            arr, sr = _read_mp3_stereo_f32(p)
            sr_ref = sr_ref or sr
            stems_raw[slot] = arr
            lengths.append(arr.shape[0])

    if not lengths or sr_ref is None:
        return {
            "song_id": job["song_id"],
            "album": job["album"],
            "track": job["track"],
            "track_dir": str(track_dir),
            "duration_sec": 0.0,
            "full_mix_48k": None,
            "streams": [],
            "skipped": list(TARGET_SLOTS),
            "cpu_sec": round(time.perf_counter() - t0, 3),
            "mc_clips": 0,
        }

    n_min = min(lengths)
    full_mix_native = np.zeros((n_min, 2), dtype=np.float32)
    for arr in stems_raw.values():
        full_mix_native += arr[:n_min]

    full_mix_48k = _resample_48k_frames(full_mix_native, sr_ref)
    del full_mix_native
    n_samples_48 = full_mix_48k.shape[0]
    n_frames = n_samples_48 // FRAME

    mc = globals()["_MC"]
    streams: list[dict] = []
    skipped: list[str] = []
    total_clips = 0

    for slot in TARGET_SLOTS:
        raw = stems_raw.get(slot)
        if raw is None:
            skipped.append(slot)
            continue
        tgt_48k = _resample_48k_frames(raw[:n_min], sr_ref)
        if tgt_48k.shape[0] > n_samples_48:
            tgt_48k = tgt_48k[:n_samples_48]
        elif tgt_48k.shape[0] < n_samples_48:
            tgt_48k = np.pad(tgt_48k, ((0, n_samples_48 - tgt_48k.shape[0]), (0, 0)))

        act = np.sqrt((tgt_48k.reshape(n_frames, FRAME, 2) ** 2).mean(axis=(1, 2))).astype(np.float16)
        has_crop = _has_active_window(act, CROP_T, min_start=MAX_OFFSET + EDGE, end_pad=EDGE)
        has_clip = _has_active_window(act, CLIP, min_start=0, end_pad=0)
        if not (has_crop and has_clip):
            skipped.append(slot)
            continue

        sty, n_act_clips = _musiccoca_active_clips(mc, tgt_48k, act)
        if n_act_clips == 0:
            skipped.append(slot)
            continue
        total_clips += n_act_clips
        streams.append(
            {
                "slot": slot,
                "role": SLOT_TO_ROLE[slot],
                "tgt_48k": tgt_48k,
                "act": act,
                "sty": sty,
                "active_clips": n_act_clips,
            }
        )

    del stems_raw
    return {
        "song_id": job["song_id"],
        "album": job["album"],
        "track": job["track"],
        "track_dir": str(track_dir),
        "duration_sec": round(n_samples_48 / SR, 3),
        "full_mix_48k": full_mix_48k if streams else None,
        "streams": streams,
        "skipped": skipped,
        "cpu_sec": round(time.perf_counter() - t0, 3),
        "mc_clips": total_clips,
    }


def encode_batched_gpu(wav_48k: np.ndarray, fn_full) -> np.ndarray:
    """Encode (N_frames * 1920, 2) float32 stereo using spectrostream_encoder.mlxfn with 1 s left context."""
    import mlx.core as mx

    n_frames = wav_48k.shape[0] // FRAME
    if n_frames == 0:
        return np.zeros((0, 12), dtype=np.int16)

    chunk_samples = CHUNK_FRAMES * FRAME
    parts: list[np.ndarray] = []
    start = 0
    while start < n_frames:
        ctx_start = 0 if start == 0 else start - OVERLAP_FRAMES
        skip = start - ctx_start
        seg = wav_48k[ctx_start * FRAME : (ctx_start + CHUNK_FRAMES) * FRAME]
        if seg.shape[0] < chunk_samples:
            seg = np.pad(seg, ((0, chunk_samples - seg.shape[0]), (0, 0)))
        out = fn_full(mx.array(seg[None, ...]))
        mx.eval(out)
        arr = np.array(out[0])[0, :, :12]  # (700, 12)
        take = min(CHUNK_FRAMES - skip, n_frames - start)
        parts.append(arr[skip : skip + take].astype(np.int16))
        start += take
    return np.concatenate(parts, axis=0)


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _gpu_finish_track(res: dict, out: Path, fn_full) -> dict:
    from magenta_rt.config import ROLE_NAMES

    t0 = time.perf_counter()
    song_id = res["song_id"]
    full_mix = res["full_mix_48k"]
    emitted: list[str] = []
    total_bytes = 0

    for st in res["streams"]:
        slot = st["slot"]
        role = st["role"]
        tgt_w = st["tgt_48k"]
        inp_w = full_mix - tgt_w
        tgt_tok = encode_batched_gpu(tgt_w, fn_full)
        inp_tok = encode_batched_gpu(inp_w, fn_full)[:, :8]
        act = st["act"][: len(tgt_tok)]
        sty = st["sty"]

        final_npz = out / f"{song_id}__{slot}.npz"
        tmp_npz = out / f"{song_id}__{slot}.tmp.npz"
        np.savez(
            tmp_npz,
            tgt=tgt_tok,
            inp=inp_tok,
            sty=sty,
            role=np.int32(ROLE_NAMES.index(role)),
            act=act,
        )
        os.replace(tmp_npz, final_npz)
        total_bytes += final_npz.stat().st_size
        emitted.append(slot)

    meta = {
        "song_id": song_id,
        "album": res["album"],
        "track": res["track"],
        "track_dir": res["track_dir"],
        "duration_sec": res["duration_sec"],
        "emitted": emitted,
        "skipped": res["skipped"],
        "mc_clips": res["mc_clips"],
        "bytes": total_bytes,
        "cpu_sec": res["cpu_sec"],
        "gpu_sec": round(time.perf_counter() - t0, 3),
    }
    _atomic_write_json(out / ".done" / f"{song_id}.json", meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / ".done").mkdir(parents=True, exist_ok=True)

    done_files = sorted(args.root.rglob(".deformer_done.json"))
    print(f"Scanning {len(done_files)} tracks under {args.root}...", flush=True)
    with ThreadPoolExecutor(16) as pool:
        records = list(pool.map(_probe_track, done_files))

    kept: list[dict] = []
    excluded: list[dict] = []
    used_slugs: set[str] = set()
    for rec in records:
        reason = filter_reason(rec)
        if reason is not None:
            excluded.append(
                {
                    "album": rec["album"],
                    "track": rec["track"],
                    "artist": rec["artist"],
                    "title": rec["title"],
                    "duration_sec": rec["duration_sec"],
                    "reason": reason,
                }
            )
        else:
            rec["song_id"] = make_song_id(rec["album"], rec["track"], used_slugs)
            kept.append(rec)

    kept_hours = sum(r["duration_sec"] for r in kept) / 3600.0
    excl_hours = sum(r["duration_sec"] for r in excluded) / 3600.0
    manifest = {
        "total": len(records),
        "kept": len(kept),
        "kept_hours": round(kept_hours, 2),
        "excluded": len(excluded),
        "excluded_hours": round(excl_hours, 2),
        "excluded_tracks": excluded,
    }
    _atomic_write_json(out / "filter_manifest.json", manifest)
    print(
        f"Filter complete: total={len(records)} | kept={len(kept)} ({kept_hours:.2f} h) "
        f"| excluded={len(excluded)} ({excl_hours:.2f} h) -> {out / 'filter_manifest.json'}",
        flush=True,
    )
    if args.dry_run:
        return 0

    all_pending = [r for r in kept if not (out / ".done" / f"{r['song_id']}.json").exists()]
    already = len(kept) - len(all_pending)
    pending = all_pending[: args.limit] if args.limit is not None else all_pending
    print(
        f"Prep queue: already_done={already} | pending={len(pending)} "
        f"| cpu_workers={args.workers} | gpu=spectrostream_encoder.mlxfn (chunk={CHUNK_FRAMES}, overlap={OVERLAP_FRAMES})",
        flush=True,
    )
    if not pending:
        return 0

    # Initialize RTX 5090 SpectroStream encoder exclusively in the main process
    import mlx.core as mx
    from magenta_rt import paths

    mx.set_default_device(mx.gpu)
    fn_full = mx.import_function(str(paths.spectrostream_dir() / "spectrostream_encoder.mlxfn"))
    # Warmup one dummy call
    _ = fn_full(mx.zeros((1, CHUNK_FRAMES * FRAME, 2), dtype=mx.float32))
    mx.eval(_)
    print("GPU SpectroStream encoder warmed up.", flush=True)

    t0 = time.perf_counter()
    tot_audio = 0.0
    tot_bytes = 0
    tot_streams = 0
    slot_counts = {s: 0 for s in TARGET_SLOTS}
    done_count = 0

    ctx = mp.get_context("spawn")
    max_in_flight = max(2, min(args.workers + 2, 14))
    it = iter(pending)
    in_flight = set()

    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(pending)),
        mp_context=ctx,
        initializer=_cpu_worker_init,
    ) as pool:
        for _ in range(max_in_flight):
            job = next(it, None)
            if job is None:
                break
            in_flight.add(pool.submit(_cpu_prep_track, job))

        while in_flight:
            finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in finished:
                # Immediately replenish worker queue so CPUs stay saturated during GPU encoding
                nxt = next(it, None)
                if nxt is not None:
                    in_flight.add(pool.submit(_cpu_prep_track, nxt))
                res = fut.result()
                meta = _gpu_finish_track(res, out, fn_full)
                del res

                done_count += 1
                dur = float(meta["duration_sec"])
                tot_audio += dur
                tot_bytes += meta["bytes"]
                tot_streams += len(meta["emitted"])
                for s in meta["emitted"]:
                    slot_counts[s] += 1
                wall = time.perf_counter() - t0
                rt = tot_audio / wall if wall > 0 else 0.0
                eta = (len(pending) - done_count) * (wall / done_count)
                print(
                    f"  [{done_count}/{len(pending)}] {meta['song_id']} | dur={dur:.1f}s "
                    f"| streams={len(meta['emitted'])}/8 ({','.join(meta['emitted']) or 'NONE'}) "
                    f"| clips={meta['mc_clips']} | cpu={meta['cpu_sec']:.1f}s gpu={meta['gpu_sec']:.2f}s "
                    f"| agg={rt:.1f}xRT | ETA={eta/60:.1f}m",
                    flush=True,
                )

    wall = time.perf_counter() - t0
    print(
        f"Prep done: tracks={done_count} streams={tot_streams} audio={tot_audio/3600:.2f}h "
        f"size={tot_bytes/1e6:.1f}MB wall={wall/60:.1f}m slots={slot_counts}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

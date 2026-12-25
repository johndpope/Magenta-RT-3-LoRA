#!/usr/bin/env bash
set -euo pipefail

WAIT_9K_PID="${1:-894500}"
PREP_PID="${2:-0}"
LORA_REPO="/home/johndpope/Documents/GitHub/Magenta-RT-3-LoRA"
HARNESS_REPO="/home/johndpope/Documents/GitHub/song-harness"
OUT_DIR="${LORA_REPO}/runs/thomas_newman_compose"
DEMO_BP="${OUT_DIR}/demo_blueprint.json"
DEMO_OUT="${OUT_DIR}/demo_song"

ts() { date "+%Y-%m-%d %H:%M:%S"; }

echo "[$(ts)] Waiting for 9k waiter PID=${WAIT_9K_PID} and comp prep PID=${PREP_PID}..."
if [[ "${WAIT_9K_PID}" != "0" ]]; then
  while kill -0 "${WAIT_9K_PID}" 2>/dev/null; do
    sleep 20
  done
  echo "[$(ts)] 9k waiter PID=${WAIT_9K_PID} exited."
fi

if [[ "${PREP_PID}" != "0" ]]; then
  while kill -0 "${PREP_PID}" 2>/dev/null; do
    sleep 15
  done
  echo "[$(ts)] Composition prep PID=${PREP_PID} exited."
fi

cd "${LORA_REPO}"
N_COMP=$(find data/thomas_newman_comp -maxdepth 1 -name '*.npz' | wc -l | tr -d ' ')
echo "[$(ts)] Found ${N_COMP} composition .npz files."
if [[ "${N_COMP}" -lt 900 ]]; then
  echo "[$(ts)] ERROR: Expected >=900 composition .npz files, got ${N_COMP}" >&2
  tail -n 20 runs/prep_composition.log >&2 || true
  exit 1
fi
if [[ ! -f "runs/thomas_newman_r32/adapters.safetensors" ]]; then
  echo "[$(ts)] ERROR: Missing runs/thomas_newman_r32/adapters.safetensors" >&2
  exit 1
fi

echo "[$(ts)] Stage 1: Training Option 3.2 CompositionAdapter + LoRA (4000 steps, warm-start 3k)..."
mkdir -p "${OUT_DIR}"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/bin/python -u mrt_compose.py train \
    data/thomas_newman data/thomas_newman_comp "${OUT_DIR}" \
    --init-adapters runs/thomas_newman_r32/adapters.safetensors \
    --steps 4000 --B 1 --grad-accum 2 --rank 32 --alpha 64 --lr 5e-5 --warmup 100 \
    --val-songs 12 --val-batches 24 --eval-every 400

echo "[$(ts)] Stage 2: Writing demo Thomas Newman-style blueprint -> ${DEMO_BP}"
cat > "${DEMO_BP}" <<'JSON'
{
  "title": "Rain Over Pacifica (Newman Style Study)",
  "key": "D minor",
  "bpm": 88,
  "layers": ["piano", "strings", "wind", "bass", "pitched_perc"],
  "gains": {
    "piano": 0.90,
    "strings": 0.78,
    "wind": 0.80,
    "bass": 0.75,
    "pitched_perc": 0.65
  },
  "sections": [
    {
      "name": "Intro",
      "bars": 4,
      "chords": ["Dm9", "Bbmaj7", "Dm9", "Asus4"],
      "energy": {"piano": 4, "strings": 0, "wind": 0, "bass": 0, "pitched_perc": 2}
    },
    {
      "name": "A",
      "bars": 8,
      "chords": ["Dm9", "Fmaj7", "Gm7", "Asus4", "Bbmaj7", "C", "Dm9", "A7"],
      "energy": {"piano": 5, "strings": 5, "wind": 4, "bass": 3, "pitched_perc": 3}
    },
    {
      "name": "B",
      "bars": 8,
      "chords": ["Gm7", "C7", "Fmaj7", "Bbmaj7", "Em7b5", "A7", "Dm9", "Dm9"],
      "energy": {"piano": 6, "strings": 7, "wind": 6, "bass": 5, "pitched_perc": 4}
    },
    {
      "name": "Outro",
      "bars": 4,
      "chords": ["Bbmaj7", "Gm7", "Asus4", "Dm9"],
      "energy": {"piano": 3, "strings": 4, "wind": 2, "bass": 2, "pitched_perc": 1}
    }
  ]
}
JSON

echo "[$(ts)] Stage 3: Composing original multi-track demo song (ALL 3 LoRAs merged in bf16!)..."
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/bin/python -u mrt_compose.py compose \
    "${OUT_DIR}" "${DEMO_BP}" "${DEMO_OUT}" \
    --lead-frames 6 --temperature 0.95 --top-k 30 --seed 42

echo "[$(ts)] Stage 4: Measuring music-theory alignment of demo_song/mix.wav..."
cd "${HARNESS_REPO}"
.venv/bin/python - "${DEMO_OUT}/mix.wav" "${DEMO_OUT}/music_theory_check.json" <<'PY'
import json, sys
from pathlib import Path
from song_harness import song_map

wav = Path(sys.argv[1])
out = Path(sys.argv[2])
g = song_map.grid(wav)
keys = song_map.key_candidates(g["measured"], n=3)
cands = song_map.half_bar_candidates(wav, g)
chords = [r["top"][0][1] for r in cands]
res = {
    "target_key": "D minor",
    "target_bpm": 88.0,
    "measured_bpm": round(float(g["bpm"]), 2),
    "measured_keys_top3": keys,
    "diatonic_share_target_key": round(song_map.diatonic_share("D minor", chords), 4),
    "chords_sample": chords[:16],
}
out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
print("=== Music Theory Verification ===")
print(json.dumps(res, indent=2))
PY

echo "[$(ts)] DONE: Option 3.2 CompositionAdapter training + demo song complete."

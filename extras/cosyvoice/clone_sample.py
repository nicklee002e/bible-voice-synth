"""CosyVoice 3 로 '목소리 복제' 시험 합성.

참고 음성(PROMPT_WAV, 30초 이하)과 그 음성에서 실제로 읽은 문장(PROMPT_TEXT)을 주면,
LINES(JSON: {"scenes": [[줄, 줄, ...], ...]}) 의 문장을 그 목소리로 읽는다.

MODES:
  scene — 장면의 줄을 한 번에 이어서 읽힘 (모델이 쉼을 정함)
  line  — 줄마다 따로 읽히고 줄 사이 LINE_GAP 초, 장면 사이 SCENE_GAP 초 무음
결과: OUT/<mode>_speed<값>.wav + report.json (걸린 시간, 분당 음절 수)
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

COSY = os.environ.get("COSY_DIR", "cosyvoice_src")
sys.path.insert(0, COSY)
sys.path.insert(0, os.path.join(COSY, "third_party", "Matcha-TTS"))

import torch  # noqa: E402

# 러너에서 torch 가 기본 1스레드로 잡혀 매우 느림 → 코어 수만큼 쓴다
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", os.cpu_count() or 2)))
print(f"[cosy] cpu={os.cpu_count()} torch_threads={torch.get_num_threads()}", flush=True)

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402

PROMPT_WAV = os.environ["PROMPT_WAV"]
PROMPT_TEXT = os.environ["PROMPT_TEXT"].strip()
_DATA = json.loads(Path(os.environ["LINES"]).read_text(encoding="utf-8"))
LINES = _DATA["scenes"]
IDS = _DATA.get("ids", [])
# 여러 러너로 나눠 돌릴 때: SHARDS 개로 나눈 것 중 SHARD 번째(0부터) 장면만 (번호 % SHARDS == SHARD)
SHARDS, SHARD = int(os.environ.get("SHARDS", "1") or 1), int(os.environ.get("SHARD", "0") or 0)
if SHARDS > 1:
    keep = [i for i in range(len(LINES)) if i % SHARDS == SHARD]
    LINES = [LINES[i] for i in keep]
    IDS = [IDS[i] for i in keep] if IDS else [f"{i + 1:03d}" for i in keep]
SPEEDS = [float(s) for s in os.environ.get("SPEEDS", "1.0").split(",") if s.strip()]
MODES = [m.strip() for m in os.environ.get("MODES", "scene,line").split(",") if m.strip()]
MODEL_DIR = os.environ.get("MODEL_DIR", "pretrained_models/Fun-CosyVoice3-0.5B")
OUT = Path(os.environ.get("OUT", "out/cosyvoice"))
LINE_GAP = float(os.environ.get("LINE_GAP", "0.25"))
SCENE_GAP = float(os.environ.get("SCENE_GAP", "1.1"))
PREFIX = "You are a helpful assistant.<|endofprompt|>"

OUT.mkdir(parents=True, exist_ok=True)


def syllables(t: str) -> int:
    return len(re.findall("[가-힣]", t))


t0 = time.time()
model = AutoModel(model_dir=MODEL_DIR)
sr = model.sample_rate
if os.environ.get("LLM_INT8") == "1":
    # CPU 에서 가장 오래 걸리는 언어모델(LLM)의 Linear 층을 8비트로 → 빨라지는지 시험
    model.model.llm = torch.quantization.quantize_dynamic(model.model.llm, {torch.nn.Linear}, dtype=torch.qint8)
    print("[cosy] LLM int8 적용", flush=True)
if os.environ.get("FLOW_INT8") == "1":
    model.model.flow = torch.quantization.quantize_dynamic(model.model.flow, {torch.nn.Linear}, dtype=torch.qint8)
    print("[cosy] flow int8 적용", flush=True)
load_sec = time.time() - t0
print(f"[cosy] 모델 준비 {load_sec:.0f}초, sample_rate={sr}", flush=True)


def say(text: str, speed: float) -> np.ndarray:
    parts = []
    for out in model.inference_zero_shot(text, PREFIX + PROMPT_TEXT, PROMPT_WAV,
                                         stream=False, speed=speed, text_frontend=False):
        parts.append(out["tts_speech"].squeeze(0).cpu().numpy())
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def silence(sec: float) -> np.ndarray:
    return np.zeros(int(sr * sec), dtype=np.float32)


SAVE_PARTS = os.environ.get("SAVE_PARTS", "") == "1"

report = {"prompt_wav": PROMPT_WAV, "prompt_text": PROMPT_TEXT, "model_load_sec": round(load_sec, 1), "runs": []}
total_syl = sum(syllables(l) for sc in LINES for l in sc)

for mode in MODES:
    for speed in SPEEDS:
        start = time.time()
        pieces, speech_sec = [], 0.0
        for si, scene in enumerate(LINES):
            if si:
                pieces.append(silence(SCENE_GAP))
            if mode == "scene":
                a = say(" ".join(scene), speed)
                pieces.append(a)
                if SAVE_PARTS:  # 장면마다 따로 저장 (자막 시각 맞추기용)
                    pid = IDS[si] if si < len(IDS) else f"{si + 1:02d}"
                    (OUT / "parts").mkdir(exist_ok=True)
                    sf.write(OUT / "parts" / f"{pid}_speed{speed:g}.wav", a, sr, subtype="PCM_16")
                speech_sec += len(a) / sr
            else:
                for li, line in enumerate(scene):
                    if li:
                        pieces.append(silence(LINE_GAP))
                    a = say(line, speed)
                    pieces.append(a)
                    speech_sec += len(a) / sr
        audio = np.concatenate(pieces)
        name = f"{mode}_speed{speed:g}.wav"
        sf.write(OUT / name, audio, sr, subtype="PCM_16")
        took = time.time() - start
        run = {
            "file": name, "mode": mode, "speed": speed,
            "audio_sec": round(len(audio) / sr, 2), "speech_only_sec": round(speech_sec, 2),
            "syllables": total_syl,
            "syllables_per_min_speech": round(total_syl / speech_sec * 60) if speech_sec else None,
            "compute_sec": round(took, 1), "rtf": round(took / max(speech_sec, 0.01), 2),
        }
        report["runs"].append(run)
        print(f"[cosy] {run}", flush=True)

(OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))

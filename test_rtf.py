import time
import httpx
import soundfile as sf
from pathlib import Path

SERVER = "http://192.168.68.125:8000"
AUDIO = Path("test.wav")  # same clip for all tests

MODELS = [
    # "mlx-community/Qwen3-ASR-0.6b-6bit",
    "mlx-community/parakeet-tdt-0.6b-v2",
    "mlx-community/whisper-large-v3-turbo-asr-fp16",
    # optional:
    "mlx-community/GLM-ASR-Nano-2512-8bit",
]

dur_s = sf.info(str(AUDIO)).duration

with httpx.Client(timeout=600.0) as client:
    for m in MODELS:
        t0 = time.time()
        with AUDIO.open("rb") as f:
            r = client.post(
                f"{SERVER}/v1/audio/transcriptions",
                files={"file": (AUDIO.name, f, "audio/wav")},
                data={"model": m},
            )
        r.raise_for_status()
        text = r.json().get("text", "")
        dt = time.time() - t0
        rtf = dt / dur_s
        print(f"{m:45}  time={dt:6.2f}s  audio={dur_s:6.2f}s  RTF={rtf:5.2f}x  chars={len(text)}")
        print("TRANSCRIPTION: ")
        print(text)
        print("")
        print("----")
        print("")

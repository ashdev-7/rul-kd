"""Import the ElevenLabs clips (made on the website, see make_clip_sheet.py) into video/build/audio as 48 kHz WAVs.

    python video/import_clips.py

Reads video/build/eleven/mp3/<section>_<id>.mp3 (copied from Downloads in generation order, one per slide in
narration_elevenlabs.SLIDES), trims silence at both ends to 0.10 s, and writes video/build/audio/<section>_<id>.wav,
the names build_video.py and capture_demo.py use. The Windows-voice clips are moved once to build/audio_zira.
"""
import os
import shutil
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from narration_elevenlabs import SLIDES  # noqa: E402

B = os.path.join(HERE, "build")
SRC, AUD, ZIRA = os.path.join(B, "eleven", "mp3"), os.path.join(B, "audio"), os.path.join(B, "audio_zira")
SR, KEEP = 48000, 0.10

if os.path.isdir(AUD) and not os.path.isdir(ZIRA):
    shutil.move(AUD, ZIRA)
os.makedirs(AUD, exist_ok=True)
import imageio_ffmpeg  # noqa: E402
FF = imageio_ffmpeg.get_ffmpeg_exe()

for sec, sid, _ in SLIDES:
    n = f"{sec}_{sid}"
    raw = subprocess.run([FF, "-loglevel", "error", "-i", os.path.join(SRC, n + ".mp3"), "-ac", "1", "-ar", str(SR),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.int16)
    env = np.abs(a.astype(np.int32))
    win = SR // 100                                             # 10 ms frames
    fr = env[: len(env) // win * win].reshape(-1, win).max(1)
    loud = np.where(fr > 0.02 * 32768)[0]
    i0 = max(0, loud[0] * win - int(KEEP * SR))
    i1 = min(len(a), (loud[-1] + 1) * win + int(KEEP * SR))
    with wave.open(os.path.join(AUD, n + ".wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes(a[i0:i1].tobytes())
    print(f"{n:18s} {len(a) / SR:6.2f} s -> {(i1 - i0) / SR:6.2f} s")

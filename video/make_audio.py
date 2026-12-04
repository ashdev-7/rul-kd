"""Synthesise one WAV per slide with the Windows speech voice, and report section durations against the limits.

    python video/make_audio.py [--voice "Microsoft Zira Desktop"] [--rate 0]
"""
import argparse
import os
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from narration import SECTIONS, SLIDES  # noqa: E402

OUT = os.path.join(HERE, "build", "audio")


def synth(text, path, voice, rate):
    txt = path + ".txt"
    with open(txt, "w", encoding="utf-8") as f:
        f.write(text)
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$s.SelectVoice('{voice}'); $s.Rate = {rate};"
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(48000, "
        "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono);"
        f"$s.SetOutputToWaveFile('{path}', $fmt);"
        f"$s.Speak([IO.File]::ReadAllText('{txt}')); $s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    os.remove(txt)


def duration(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="Microsoft Zira Desktop")
    ap.add_argument("--rate", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    per_section = {}
    for sec, sid, text in SLIDES:
        path = os.path.join(OUT, f"{sec}_{sid}.wav")
        synth(text, path, a.voice, a.rate)
        d = duration(path)
        per_section[sec] = per_section.get(sec, 0) + d
        print(f"  {sec} {sid:14s} {d:6.1f} s")
    total = 0
    for sec, (name, lo, hi) in SECTIONS.items():
        d = per_section[sec]
        total += d
        print(f"section {sec} {name:24s} speech {d:6.1f} s   limit {lo}-{hi} s")
    print(f"total speech {total / 60:.2f} min")


if __name__ == "__main__":
    main()

"""Soundtrack for the 40 s reel: a quiet music bed plus sound effects cut to the timeline.

Everything is synthesized here with NumPy/SciPy (no samples, no licences), so the audio is
reproducible like the frames. Cues follow the timeline in video/skills.md and the keyframes
in reel.js:

    0-4.6     cards deal in (whoosh + tap per card) over a swelling Am9 pad
    4.6-8.6   hidden information: Q slides away, K flips; darker Fmaj7 pad, low drone
    8.6-19.6  Kuhn: 4 bars Am-F-C-G with a soft arpeggio; an accelerating clock tick while
              the iteration counter runs (9.9-16.1 s); a bell when the bluff locks in (16.25 s)
    19.6-30.6 Leduc race: same progression, plus bass pulse and shaker; accent on "115x" (28.35 s)
    30.6-36.6 three numbers, one soft hit each (30.7, 32.6, 34.5 s)
    36.6-40   end card: cards deal back in, the progression resolves on Am9, fade to silence

Usage:
    python video/soundtrack.py                  # -> video/out/soundtrack.wav
    python video/soundtrack.py --mux            # also muxes it into every reel mp4 in the repo
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video" / "out"
SR = 48_000
DUR = 40.0
N = int(SR * DUR)
rng = np.random.default_rng(7)

BAR = 2.75                  # 4 bars fill each 11 s scene exactly (87.3 bpm)
BEAT = BAR / 4


def hz(note: str) -> float:
    names = {"C": -9, "C#": -8, "D": -7, "Eb": -6, "E": -5, "F": -4, "F#": -3, "G": -2, "Ab": -1, "A": 0, "Bb": 1, "B": 2}
    name, octave = note[:-1], int(note[-1])
    return 440.0 * 2 ** ((names[name] + 12 * (octave - 4)) / 12)


def t_axis(n: int) -> np.ndarray:
    return np.arange(n) / SR


def add(buf: np.ndarray, start: float, sig: np.ndarray, pan: float = 0.0) -> None:
    """Mix a mono signal into the stereo buffer at `start` seconds (equal-power pan, -1..1)."""
    i = int(start * SR)
    if i >= N:
        return
    sig = sig[: N - i]
    th = (pan + 1) * np.pi / 4
    buf[i:i + len(sig), 0] += np.cos(th) * sig
    buf[i:i + len(sig), 1] += np.sin(th) * sig


def lp(x: np.ndarray, fc: float, order: int = 2) -> np.ndarray:
    return sosfilt(butter(order, fc, "low", fs=SR, output="sos"), x)


def bp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)


def hp(x: np.ndarray, fc: float) -> np.ndarray:
    return sosfilt(butter(2, fc, "high", fs=SR, output="sos"), x)


# ---------------------------------------------------------------- instruments
def pad(notes: list[str], dur: float, gain: float = 0.05, attack: float = 1.2, release: float = 1.6,
        bright: float = 1400) -> np.ndarray:
    """Warm pad: detuned saw-ish partials per note, low-passed, slow envelope."""
    n = int((dur + release) * SR)
    t = t_axis(n)
    x = np.zeros(n)
    for note in notes:
        f = hz(note)
        for det in (-0.12, 0.0, 0.13):
            ff = f * 2 ** (det / 12)
            ph = rng.uniform(0, 2 * np.pi)
            for k in range(1, 7):
                x += np.sin(2 * np.pi * ff * k * t + ph * k) / k ** 1.3
    x = lp(x, bright)
    env = np.minimum(1, t / attack) * np.clip((dur + release - t) / release, 0, 1)
    env *= 1 + 0.04 * np.sin(2 * np.pi * 0.21 * t)        # slow breathing
    return gain * x * env / (len(notes) * 3)


def pluck(note: str, gain: float = 0.12, decay: float = 0.9, bright: float = 1.0) -> np.ndarray:
    """Soft mallet / kalimba pluck."""
    f = hz(note)
    n = int(decay * 4 * SR)
    t = t_axis(n)
    x = (np.sin(2 * np.pi * f * t) + 0.35 * bright * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 9)
         + 0.12 * bright * np.sin(2 * np.pi * 4.01 * f * t) * np.exp(-t * 18))
    env = np.minimum(1, t / 0.004) * np.exp(-t / decay)
    return gain * x * env


def bell(notes: list[str], gain: float = 0.12, decay: float = 2.6) -> np.ndarray:
    """Inharmonic bell for the two 'moments' (bluff lock-in, 115x)."""
    n = int(decay * 4 * SR)
    t = t_axis(n)
    x = np.zeros(n)
    for note in notes:
        f = hz(note)
        for ratio, amp, d in ((1, 1, 1), (2.0, 0.25, 0.6), (2.76, 0.3, 0.45), (5.4, 0.08, 0.25)):
            x += amp * np.sin(2 * np.pi * f * ratio * t) * np.exp(-t / (decay * d))
    return gain * x * np.minimum(1, t / 0.002) / len(notes)


def bass(note: str, dur: float, gain: float = 0.16) -> np.ndarray:
    f = hz(note)
    n = int((dur + 0.08) * SR)
    t = t_axis(n)
    x = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)
    env = np.minimum(1, t / 0.01) * np.exp(-t / (dur * 0.9)) * np.clip((dur + 0.08 - t) / 0.08, 0, 1)
    return gain * x * env


def noise_burst(dur: float, lo: float, hi: float, gain: float, attack: float = 0.002, curve: float = 1.0) -> np.ndarray:
    n = int(dur * SR)
    t = t_axis(n)
    x = bp(rng.standard_normal(n), lo, hi)
    env = np.minimum(1, t / attack) * (1 - t / dur) ** (3 * curve)
    return gain * x * env


def whoosh(dur: float, gain: float = 0.08, lo: float = 300, hi: float = 5000) -> np.ndarray:
    """Card flying through air: noise whose band sweeps up, swelling then cut."""
    n = int(dur * SR)
    t = t_axis(n)
    x = np.zeros(n)
    w = rng.standard_normal(n)
    steps = 12
    for s in range(steps):
        a, b = s * n // steps, (s + 1) * n // steps
        c = lo * (hi / lo) ** (s / (steps - 1))
        x[a:b] = bp(w, c * 0.6, min(c * 1.6, SR / 2 - 100))[a:b]
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.5
    return gain * x * env


def tap(gain: float = 0.18) -> np.ndarray:
    """Card landing on felt: short low thump plus a papery click."""
    n = int(0.25 * SR)
    t = t_axis(n)
    thump = np.sin(2 * np.pi * 110 * t * (1 - 0.3 * t)) * np.exp(-t / 0.045)
    click = hp(rng.standard_normal(n), 2500) * np.exp(-t / 0.006)
    return gain * (0.8 * thump + 0.35 * click)


def flip(gain: float = 0.12) -> np.ndarray:
    """Card turning over: two quick papery swishes."""
    a = noise_burst(0.09, 1500, 7000, gain, attack=0.01, curve=0.6)
    b = noise_burst(0.12, 1200, 6000, gain * 0.8, attack=0.01, curve=0.6)
    out = np.zeros(int(0.3 * SR))
    out[: len(a)] += a
    out[int(0.11 * SR): int(0.11 * SR) + len(b)] += b
    return out


def tick(gain: float = 0.05) -> np.ndarray:
    """Soft wooden clock tick (filtered noise, no pitched tone, so fast ticks never buzz)."""
    n = int(0.04 * SR)
    t = t_axis(n)
    body = bp(rng.standard_normal(n), 1200, 2600) * np.exp(-t / 0.006)
    return gain * 2.2 * body


def boom(gain: float = 0.3) -> np.ndarray:
    n = int(1.6 * SR)
    t = t_axis(n)
    f = 58 * (1 + 0.6 * np.exp(-t / 0.05))
    return gain * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.45) * np.minimum(1, t / 0.004)


def reverb(x: np.ndarray, seconds: float = 2.4, wet: float = 0.25) -> np.ndarray:
    n = int(seconds * SR)
    t = t_axis(n)
    out = np.empty_like(x)
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-t * 6.9 / seconds)
        ir = lp(ir, 5000)
        ir /= np.sqrt(np.sum(ir ** 2))
        out[:, ch] = x[:, ch] + wet * fftconvolve(x[:, ch], ir)[: len(x)]
    return out


# ---------------------------------------------------------------- score
def build() -> np.ndarray:
    music = np.zeros((N, 2))
    sfx = np.zeros((N, 2))

    # pads
    add(music, 0.0, pad(["A2", "E3", "G3", "B3", "C4"], 4.4, gain=0.09, attack=1.6))
    add(music, 4.5, pad(["F2", "C3", "E3", "A3"], 4.0, gain=0.08, attack=0.9, bright=900))
    add(music, 4.5, bass("F1", 4.0, gain=0.1))
    prog = [(["A2", "E3", "G3", "C4"], "A1", ["A3", "C4", "E4", "G4", "B4", "G4", "E4", "C4"]),
            (["F2", "C3", "E3", "A3"], "F1", ["F3", "A3", "C4", "E4", "A4", "E4", "C4", "A3"]),
            (["C3", "E3", "G3", "B3"], "C2", ["C4", "E4", "G4", "B4", "D5", "B4", "G4", "E4"]),
            (["G2", "D3", "G3", "B3"], "G1", ["G3", "B3", "D4", "F#4", "A4", "F#4", "D4", "B3"])]
    for scene, start in ((1, 8.6), (2, 19.6)):
        for b, (chord, root, arp) in enumerate(prog):
            t0 = start + b * BAR
            add(music, t0, pad(chord, BAR, gain=0.07 if scene == 1 else 0.065, attack=0.5, release=1.0))
            for k, note in enumerate(arp):
                g = (0.055 if scene == 1 else 0.06) * (1.0 if k % 2 == 0 else 0.7)
                add(music, t0 + k * BEAT / 2, pluck(note, gain=g, decay=0.5), pan=0.35 * np.sin(k * 1.3))
            if scene == 2:
                for k in range(8):
                    add(music, t0 + k * BEAT / 2, bass(root if k % 4 != 3 else root[:-1] + str(int(root[-1]) + 1), BEAT / 2 * 0.9, gain=0.12))
                    add(music, t0 + k * BEAT / 2 + BEAT / 4, noise_burst(0.06, 5000, 12000, 0.025 if k % 2 else 0.04, attack=0.004), pan=0.4)
    # numbers section: sustained pad, a soft hit per number
    add(music, 30.6, pad(["F2", "C3", "E3", "A3"], 3.9, gain=0.05, attack=0.4))
    add(music, 34.45, pad(["G2", "D3", "G3", "B3"], 2.1, gain=0.05, attack=0.3))
    for a, notes in ((30.7, ["A4", "E5"]), (32.6, ["C5", "G5"]), (34.5, ["E5", "B5"])):
        add(sfx, a, boom(0.16))
        for i, nt in enumerate(notes):
            add(music, a + 0.02 * i, pluck(nt, gain=0.09, decay=1.2, bright=0.6), pan=-0.2 + 0.4 * i)
    # end: resolve
    add(music, 36.6, pad(["A2", "E3", "G3", "B3", "C4", "E4"], 2.5, gain=0.06, attack=0.6, release=1.0))
    add(music, 36.6, bass("A1", 2.5, gain=0.08))
    for i, nt in enumerate(["A3", "E4", "B4", "C5", "E5"]):
        add(music, 37.0 + 0.11 * i, pluck(nt, gain=0.06, decay=1.4), pan=-0.5 + 0.25 * i)

    # card sound effects (timings from the tJ/tQ/tK keyframes in reel.js)
    for start, land, pan in ((0.05, 1.15, -0.3), (0.17, 1.27, 0.0), (0.29, 1.39, 0.3)):
        add(sfx, start + 0.15, whoosh(land - start - 0.15, gain=0.05), pan=pan + 0.3)
        add(sfx, land - 0.02, tap(0.16), pan=pan)
    add(sfx, 4.65, whoosh(0.8, gain=0.05, lo=900, hi=300), pan=0.0)    # Q slides away
    add(sfx, 4.62, whoosh(0.75, gain=0.035, lo=400, hi=2000), pan=-0.1)  # J and K regroup
    add(sfx, 5.6, flip(0.11), pan=0.2)                                     # K flips face down
    add(sfx, 6.15, tap(0.09), pan=0.2)
    add(sfx, 8.65, whoosh(0.85, gain=0.045, lo=2500, hi=600), pan=-0.4)  # cards shrink to the rows
    add(sfx, 9.45, tap(0.07), pan=-0.4)
    # the iteration clock: ticks accelerate as the counter runs from 1 to 20,000 in log-time
    t, dt = 9.9, 0.30
    while t < 16.1:
        add(sfx, t, tick(0.035 + 0.02 * (t - 9.9) / 6.2), pan=0.15)
        t += dt
        dt = max(0.075, dt * 0.9)
    # the bluff locks in
    add(music, 16.25, bell(["A5", "E6"], gain=0.14))
    add(sfx, 16.25, boom(0.12))
    # Leduc race: curves start drawing, then the 115x bracket
    add(sfx, 20.1, whoosh(0.8, gain=0.03, lo=300, hi=3000), pan=-0.5)
    add(sfx, 28.35, boom(0.22))
    add(music, 28.35, bell(["A5", "C6", "E6"], gain=0.12, decay=2.0))
    # end card deal
    for start, land, pan in ((36.6, 37.55, -0.3), (36.72, 37.67, 0.0), (36.84, 37.79, 0.3)):
        add(sfx, start + 0.1, whoosh(land - start - 0.1, gain=0.04), pan=pan + 0.3)
        add(sfx, land - 0.02, tap(0.12), pan=pan)

    mix = reverb(music, 2.6, 0.32) + reverb(sfx, 1.2, 0.12)
    # fade to silence with the picture (39.2-39.92 s) and keep the very start clean
    t = t_axis(N)
    mix *= np.clip((39.95 - t) / 0.9, 0, 1)[:, None]
    mix *= np.clip(t / 0.02, 0, 1)[:, None]
    peak = np.max(np.abs(mix))
    return mix / peak * 0.89


def mux(wav: Path) -> None:
    targets = [ROOT / "video" / "out" / "bluff_loop_1080p.mp4", ROOT / "video" / "out" / "bluff_loop_720p.mp4",
               ROOT / "demo" / "bluff_loop.mp4", ROOT / "site" / "bluff_loop.mp4"]
    for mp4 in targets:
        if not mp4.exists():
            continue
        tmp = mp4.with_suffix(".tmp.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-i", str(wav),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                        "-af", "loudnorm=I=-18:TP=-1.5:LRA=11", "-ar", "48000",
                        "-shortest", "-movflags", "+faststart", "-map_metadata", "-1", str(tmp)], check=True)
        tmp.replace(mp4)
        print("muxed", mp4.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mux", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mix = build()
    wav = OUT / "soundtrack.wav"
    wavfile.write(wav, SR, (mix * 32767).astype(np.int16))
    print(f"wrote {wav.relative_to(ROOT)} ({DUR:.0f} s, {SR} Hz stereo)")
    if args.mux:
        mux(wav)


if __name__ == "__main__":
    sys.exit(main())

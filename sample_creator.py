from __future__ import annotations

import argparse
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


EXPECTED_STEMS = ["drums", "bass", "other", "vocals"]


@dataclass
class Stem:
    name: str
    audio: np.ndarray
    sr: int


@dataclass
class LoopCandidate:
    bars: int
    start_sample: int
    length_samples: int
    score: float


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read audio as float32 stereo array of shape (samples, 2)."""
    audio, sr = sf.read(path, always_2d=True)
    audio = audio.astype(np.float32)

    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]

    return audio, sr


def write_audio(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = peak_normalize(audio, target=0.98)
    sf.write(path, audio, sr)


def peak_normalize(audio: np.ndarray, target: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak < 1e-9:
        return audio
    return (audio / peak * target).astype(np.float32)


def rms(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    return np.mean(audio, axis=1)


def fade_in(audio: np.ndarray, seconds: float, sr: int) -> np.ndarray:
    out = audio.copy()
    n = min(len(out), int(seconds * sr))
    if n <= 0:
        return out
    env = np.ones((len(out), 1), dtype=np.float32)
    env[:n, 0] = np.linspace(0, 1, n, dtype=np.float32)
    return out * env


def fade_out(audio: np.ndarray, seconds: float, sr: int) -> np.ndarray:
    out = audio.copy()
    n = min(len(out), int(seconds * sr))
    if n <= 0:
        return out
    env = np.ones((len(out), 1), dtype=np.float32)
    env[-n:, 0] = np.linspace(1, 0, n, dtype=np.float32)
    return out * env


def fade_edges(audio: np.ndarray, seconds: float, sr: int) -> np.ndarray:
    return fade_out(fade_in(audio, seconds, sr), seconds, sr)


def lowpass_onepole(audio: np.ndarray, cutoff: float, sr: int) -> np.ndarray:
    """Apply a simple one-pole low-pass filter."""
    cutoff = max(20.0, min(float(cutoff), sr / 2 - 100.0))
    rc = 1.0 / (2.0 * np.pi * cutoff)
    dt = 1.0 / sr
    alpha = dt / (rc + dt)

    y = np.zeros_like(audio)
    if len(audio) == 0:
        return y

    y[0] = audio[0]
    for i in range(1, len(audio)):
        y[i] = y[i - 1] + alpha * (audio[i] - y[i - 1])
    return y.astype(np.float32)


def highpass_simple(audio: np.ndarray, cutoff: float, sr: int) -> np.ndarray:
    return (audio - lowpass_onepole(audio, cutoff, sr)).astype(np.float32)


def saturate(audio: np.ndarray, drive: float = 1.25) -> np.ndarray:
    return np.tanh(audio * drive).astype(np.float32)


def make_vinyl_noise(
    n: int, sr: int, amount: float = 0.01, seed: int = 7
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    noise = rng.normal(0, 1, size=(n, 2)).astype(np.float32)
    noise = lowpass_onepole(noise, cutoff=2500, sr=sr)

    crackles = np.zeros((n, 2), dtype=np.float32)
    num_crackles = max(1, int(n / sr * 2.0))

    for _ in range(num_crackles):
        if n <= 200:
            break
        idx = int(rng.integers(0, n - 200))
        length = int(rng.integers(20, 160))
        amp = float(rng.uniform(0.015, 0.06))
        click = rng.normal(0, 1, size=(length, 2)).astype(np.float32) * amp
        click *= np.exp(-np.linspace(0, 6, length, dtype=np.float32))[:, None]
        end = min(idx + length, n)
        crackles[idx:end] += click[: end - idx]

    return (amount * noise + crackles).astype(np.float32)


def add_audio(
    buf: np.ndarray, src: np.ndarray, start_sample: int, gain: float = 1.0
) -> None:
    if start_sample >= len(buf):
        return

    src_start = 0
    if start_sample < 0:
        src_start = -start_sample
        start_sample = 0

    end_sample = min(start_sample + (len(src) - src_start), len(buf))
    src_end = src_start + (end_sample - start_sample)

    if src_end <= src_start:
        return

    buf[start_sample:end_sample] += gain * src[src_start:src_end]


def find_stem_file(stem_dir: Path, stem_name: str) -> Path | None:
    """Find drums.wav / drum.wav / anything containing stem name."""
    candidates = []

    exact = stem_dir / f"{stem_name}.wav"
    if exact.exists():
        return exact

    for p in stem_dir.glob("*.wav"):
        low = p.stem.lower()
        if stem_name in low or (stem_name == "drums" and "drum" in low):
            candidates.append(p)

    return candidates[0] if candidates else None


def load_stems(stem_dir: Path) -> dict[str, Stem]:
    stems: dict[str, Stem] = {}

    for name in EXPECTED_STEMS:
        path = find_stem_file(stem_dir, name)
        if path is None:
            warnings.warn(
                f"Could not find {name}.wav in {stem_dir}",
                stacklevel=2,
            )
            continue

        audio, sr = read_audio(path)
        stems[name] = Stem(name=name, audio=audio, sr=sr)

    if not stems:
        raise FileNotFoundError(f"No Demucs-style WAV stems found in: {stem_dir}")

    sample_rates = {s.sr for s in stems.values()}
    if len(sample_rates) != 1:
        raise ValueError(f"Stem sample rates differ: {sample_rates}. Resample them first.")

    return stems


def loop_length_samples(bpm: float, bars: int, sr: int, beats_per_bar: int = 4) -> int:
    seconds = bars * beats_per_bar * 60.0 / bpm
    return int(round(seconds * sr))


def score_loop_region(audio: np.ndarray, start: int, length: int, sr: int) -> float:
    """Score whether a region is useful as a loop."""
    end = start + length
    if start < 0 or end > len(audio):
        return -1e9

    region = audio[start:end]
    m = mono(region)

    energy = rms(m)

    frame = max(512, int(0.05 * sr))
    hop = frame
    frame_rms = []
    max_i = max(1, len(m) - frame)
    for i in range(0, max_i, hop):
        frame_rms.append(rms(m[i : i + frame]))
    frame_rms = np.array(frame_rms, dtype=np.float32)

    if len(frame_rms) == 0 or float(np.mean(frame_rms)) < 1e-7:
        stability = 0.0
    else:
        stability = 1.0 / (1.0 + float(np.std(frame_rms) / (np.mean(frame_rms) + 1e-9)))

    edge = min(int(0.05 * sr), len(region) // 8)
    if edge <= 0:
        boundary_penalty = 1.0
    else:
        boundary_gap = float(np.mean(np.abs(region[:edge] - region[-edge:])))
        boundary_penalty = boundary_gap

    score = (energy * 2.0) + (stability * 0.5) - (boundary_penalty * 0.8)
    return float(score)


def find_best_loop(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    bars: int,
    search_start_sec: float = 0.0,
    search_end_sec: float | None = None,
) -> LoopCandidate:
    length = loop_length_samples(bpm, bars, sr)

    if len(audio) < length:
        raise ValueError(f"Audio shorter than requested {bars}-bar loop.")

    search_start = int(search_start_sec * sr)
    search_end = len(audio) if search_end_sec is None else int(search_end_sec * sr)
    search_start = max(0, min(search_start, len(audio) - length))
    search_end = max(search_start + length, min(search_end, len(audio)))

    beat_len = int(round(60.0 / bpm * sr))
    step = max(1, beat_len // 2)

    best_start = search_start
    best_score = -1e9

    for start in range(search_start, search_end - length + 1, step):
        score = score_loop_region(audio, start, length, sr)
        if score > best_score:
            best_score = score
            best_start = start

    return LoopCandidate(
        bars=bars,
        start_sample=best_start,
        length_samples=length,
        score=best_score,
    )


def slice_loop(audio: np.ndarray, candidate: LoopCandidate, sr: int) -> np.ndarray:
    start = candidate.start_sample
    end = start + candidate.length_samples
    clip = audio[start:end].copy()
    clip = fade_edges(clip, seconds=0.012, sr=sr)
    return peak_normalize(clip, target=0.90)


def export_loop_pack(
    stems: dict[str, Stem],
    out_dir: Path,
    bpm: float,
    loop_bars: list[int],
    search_start_sec: float,
    search_end_sec: float | None,
) -> dict[tuple[str, int], np.ndarray]:
    sr = next(iter(stems.values())).sr
    loops_dir = out_dir / "sample_pack" / "loops"
    loops_dir.mkdir(parents=True, exist_ok=True)

    exported: dict[tuple[str, int], np.ndarray] = {}

    for name, stem in stems.items():
        for bars in loop_bars:
            if len(stem.audio) < loop_length_samples(bpm, bars, sr):
                continue

            candidate = find_best_loop(
                stem.audio,
                sr,
                bpm=bpm,
                bars=bars,
                search_start_sec=search_start_sec,
                search_end_sec=search_end_sec,
            )
            clip = slice_loop(stem.audio, candidate, sr)
            exported[(name, bars)] = clip

            start_sec = candidate.start_sample / sr
            out_path = loops_dir / f"{name}_{bars}bars_start_{start_sec:.2f}s.wav"
            write_audio(out_path, clip, sr)

    return exported


def export_chops(
    loops: dict[tuple[str, int], np.ndarray],
    out_dir: Path,
    bpm: float,
    sr: int,
    chop_beats: float = 1.0,
    max_chops_per_stem: int = 16,
) -> None:
    chops_dir = out_dir / "sample_pack" / "chops"
    chops_dir.mkdir(parents=True, exist_ok=True)

    beat_samples = int(round(60.0 / bpm * sr))
    chop_len = max(1, int(round(chop_beats * beat_samples)))

    stems_seen = sorted({name for (name, bars) in loops.keys()})

    for stem_name in stems_seen:
        choices = [(bars, clip) for (name, bars), clip in loops.items() if name == stem_name]
        choices.sort(reverse=True, key=lambda x: x[0])
        if not choices:
            continue

        _, loop = choices[0]
        num_chops = min(max_chops_per_stem, len(loop) // chop_len)

        for i in range(num_chops):
            start = i * chop_len
            chop = loop[start : start + chop_len].copy()
            if len(chop) < chop_len:
                continue
            chop = fade_edges(chop, seconds=0.006, sr=sr)
            chop = peak_normalize(chop, target=0.90)
            write_audio(chops_dir / f"{stem_name}_chop_{i:02d}.wav", chop, sr)



def choose_loop(
    loops: dict[tuple[str, int], np.ndarray],
    name: str,
    preferred_bars: int = 8,
) -> np.ndarray | None:
    if (name, preferred_bars) in loops:
        return loops[(name, preferred_bars)]

    candidates = [
        (bars, clip)
        for (stem_name, bars), clip in loops.items()
        if stem_name == name
    ]
    if not candidates:
        return None

    candidates.sort(reverse=True, key=lambda x: x[0])
    return candidates[0][1]


def make_arrangement(
    loops: dict[tuple[str, int], np.ndarray],
    sr: int,
    target_seconds: float,
) -> np.ndarray:
    drums = choose_loop(loops, "drums", preferred_bars=8)
    other = choose_loop(loops, "other", preferred_bars=8)
    bass = choose_loop(loops, "bass", preferred_bars=8)
    vocals = choose_loop(loops, "vocals", preferred_bars=8)

    if other is None and drums is None:
        raise ValueError("Need at least an 'other' or 'drums' loop to make an arrangement.")

    anchor = other if other is not None else drums
    assert anchor is not None
    loop_len = len(anchor)

    total_len = int(round(target_seconds * sr))
    total_loops = int(math.ceil(total_len / loop_len))
    out = np.zeros((total_len, 2), dtype=np.float32)

    filtered_other = lowpass_onepole(other, cutoff=1300, sr=sr) if other is not None else None
    muffled_drums = lowpass_onepole(drums, cutoff=1800, sr=sr) if drums is not None else None

    for i in range(total_loops):
        start = i * loop_len

        if i == 0:
            if filtered_other is not None:
                add_audio(out, fade_in(filtered_other, 1.2, sr), start, gain=0.82)
            elif drums is not None:
                add_audio(out, lowpass_onepole(drums, cutoff=1200, sr=sr), start, gain=0.35)

        elif i == 1:
            if filtered_other is not None:
                add_audio(out, filtered_other, start, gain=0.88)
            if muffled_drums is not None:
                add_audio(out, muffled_drums, start, gain=0.28)

        elif i == max(2, total_loops // 2):
            if other is not None:
                dropout = lowpass_onepole(other, cutoff=1700, sr=sr)
                add_audio(out, dropout, start, gain=0.85)

                chop_len = int(0.25 * sr)
                chop_start = int(len(other) * 0.72)
                chop = other[chop_start : chop_start + chop_len]
                for k in range(8):
                    add_audio(out, chop, start + chop_start + k * chop_len, gain=0.35)

        elif i >= total_loops - 2:
            if other is not None:
                add_audio(out, other, start, gain=0.82)
            if drums is not None:
                add_audio(out, drums, start, gain=0.55)
            if bass is not None:
                add_audio(out, bass, start, gain=0.30)

        else:
            if other is not None:
                add_audio(out, other, start, gain=0.88)
            if drums is not None:
                add_audio(out, drums, start, gain=0.74)
            if bass is not None:
                add_audio(out, bass, start, gain=0.35)

            if vocals is not None and i % 4 == 0:
                vocal_texture = highpass_simple(vocals, cutoff=450, sr=sr)
                add_audio(out, vocal_texture, start, gain=0.15)

            if muffled_drums is not None and i % 4 == 3:
                add_audio(out, muffled_drums, start, gain=0.13)

    out += make_vinyl_noise(total_len, sr, amount=0.010)
    out = saturate(out, drive=1.25)
    out = fade_out(out, seconds=min(6.0, target_seconds / 5), sr=sr)
    out = peak_normalize(out, target=0.92)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a sample pack and arrangement from Demucs stems."
    )
    parser.add_argument(
        "--stem-dir",
        type=Path,
        required=True,
        help="Folder containing drums.wav, bass.wav, other.wav, and vocals.wav",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory where generated audio will be written",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        required=True,
        help="Tempo of the source track",
    )
    parser.add_argument(
        "--target-seconds",
        type=float,
        default=90.0,
        help="Length of the generated arrangement",
    )
    parser.add_argument(
        "--search-start-sec",
        type=float,
        default=0.0,
        help="Start loop search after this timestamp",
    )
    parser.add_argument(
        "--search-end-sec",
        type=float,
        default=None,
        help="Stop loop search at this timestamp",
    )
    parser.add_argument(
        "--loop-bars",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Loop lengths to export, measured in bars",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    stems = load_stems(args.stem_dir)
    sr = next(iter(stems.values())).sr

    loops = export_loop_pack(
        stems=stems,
        out_dir=args.out_dir,
        bpm=args.bpm,
        loop_bars=args.loop_bars,
        search_start_sec=args.search_start_sec,
        search_end_sec=args.search_end_sec,
    )
    export_chops(loops, args.out_dir, bpm=args.bpm, sr=sr)

    arrangement = make_arrangement(
        loops=loops,
        sr=sr,
        target_seconds=args.target_seconds,
    )
    write_audio(args.out_dir / "arrangement.wav", arrangement, sr)

    print(f"Generated files in {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()

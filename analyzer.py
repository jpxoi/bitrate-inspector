"""
Fake 320 kbps MP3 Detector
Analyzes audio files using spectral analysis to detect upsampled/transcoded files
that claim a higher bitrate than their actual content supports.
"""

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from mutagen import File as MutagenFile
from mutagen.mp3 import MP3
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn
from rich.table import Table

# --- Constants ---
SUPPORTED_EXTENSIONS = {
    ".mp3",
    ".aac",
    ".flac",
    ".wav",
    ".m4a",
    ".ogg",
    ".wma",
    ".opus",
}
SAMPLE_RATE = 44100
FFT_SIZE = 8192
HOP_SIZE = 4096  # 50% overlap
BAND_WIDTH_HZ = 500  # Width of frequency bands for analysis
SIGNAL_MARGIN_DB = 10  # dB above noise floor to consider as signal

# Bitrate ↔ expected cutoff frequency mapping (for LAME-style MP3 encoders)
BITRATE_CUTOFF_MAP = [
    (320, 19500),
    (256, 18000),
    (192, 16000),
    (160, 15500),
    (128, 15000),
    (96, 13000),
    (64, 11000),
]


@dataclass
class AnalysisResult:
    file_path: str
    filename: str
    artist: str
    title: str
    album: str
    duration_sec: float
    claimed_bitrate: int
    cutoff_hz: float
    estimated_bitrate: int
    status: str  # "OK", "SUSPECT", "FAKE"


# --- Audio Decoding ---


def decode_audio(file_path: Path) -> tuple[np.ndarray, int]:
    """Decode audio file to raw PCM using ffmpeg. Returns (samples, sample_rate)."""
    cmd = [
        "ffmpeg",
        "-i",
        str(file_path),
        "-vn",  # no video
        "-ac",
        "1",  # mono
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",  # signed 16-bit little-endian PCM
        "-loglevel",
        "error",
        "pipe:1",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
        raw = result.stdout
        if len(raw) < FFT_SIZE * 2:
            raise ValueError(f"Audio too short to analyze: {file_path.name}")
        # Convert raw bytes to numpy array of int16, then normalize to float32
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return samples, SAMPLE_RATE
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed on {file_path.name}: {e.stderr.decode()}")


# --- Spectral Analysis ---


def compute_spectrum(
    samples: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute averaged power spectrum in dB using overlapping FFT windows.
    Returns (frequencies, power_db).
    """
    # Apply Hann window for better spectral leakage control
    window = np.hanning(FFT_SIZE)
    num_chunks = max(1, (len(samples) - FFT_SIZE) // HOP_SIZE + 1)

    # Limit to a reasonable number of chunks (analyze ~30 seconds max center)
    max_chunks = (30 * sample_rate) // HOP_SIZE
    if num_chunks > max_chunks:
        # Take chunks from the middle of the song for better representation
        center = len(samples) // 2
        half_span = (max_chunks * HOP_SIZE + FFT_SIZE) // 2
        start = max(0, center - half_span)
        samples = samples[start : start + 2 * half_span]
        num_chunks = min(max_chunks, (len(samples) - FFT_SIZE) // HOP_SIZE + 1)

    power_sum = np.zeros(FFT_SIZE // 2 + 1)

    for i in range(num_chunks):
        offset = i * HOP_SIZE
        chunk = samples[offset : offset + FFT_SIZE]
        if len(chunk) < FFT_SIZE:
            break
        windowed = chunk * window
        spectrum = np.fft.rfft(windowed)
        power = np.abs(spectrum) ** 2
        power_sum += power

    power_avg = power_sum / num_chunks
    # Convert to dB, avoid log(0)
    power_db = 10 * np.log10(np.maximum(power_avg, 1e-20))
    frequencies = np.fft.rfftfreq(FFT_SIZE, d=1.0 / sample_rate)

    return frequencies, power_db


def _compute_band_energies(
    frequencies: np.ndarray, power_db: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Divide spectrum into fixed-width frequency bands and compute average
    energy in each band. Returns (band_centers, band_energies_db).
    """
    band_centers = []
    band_energies = []
    for f_center in np.arange(BAND_WIDTH_HZ, SAMPLE_RATE / 2, BAND_WIDTH_HZ):
        mask = (frequencies >= f_center - BAND_WIDTH_HZ / 2) & (
            frequencies < f_center + BAND_WIDTH_HZ / 2
        )
        if np.any(mask):
            band_centers.append(f_center)
            band_energies.append(float(np.mean(power_db[mask])))
    return np.array(band_centers), np.array(band_energies)


def detect_cutoff(frequencies: np.ndarray, power_db: np.ndarray) -> float:
    """
    Detect the effective spectral cutoff frequency using two complementary
    methods and returning the more conservative (higher) estimate:

    1. **Noise-floor method**: Estimate the noise floor from the top of the
       spectrum (21–22 kHz), then walk downward to find the highest frequency
       band whose energy is meaningfully above that floor.

    2. **Gradient / cliff method**: Compute the energy gradient between
       adjacent bands. In the 10–21 kHz region, find the steepest negative
       gradient. If it is significantly steeper than the natural roll-off in
       the 1–10 kHz region, treat that frequency as a brick-wall cutoff.

    The final reported cutoff is the *maximum* of both methods, so natural
    spectral roll-off alone never triggers a false positive.
    """
    band_freqs, band_powers = _compute_band_energies(frequencies, power_db)

    if len(band_freqs) == 0:
        return 0.0

    # ── Method 1: Noise-floor walk-down ──────────────────────────────────
    # Estimate noise floor from the very top of the audible range
    # (21 – 22 kHz). Even genuine 320 kbps MP3s have almost no content here
    # because encoders apply a low-pass around 20 kHz.
    noise_mask = band_freqs >= 21000
    if np.any(noise_mask):
        noise_floor = float(np.median(band_powers[noise_mask]))
    else:
        noise_floor = float(np.min(band_powers))

    signal_threshold = noise_floor + SIGNAL_MARGIN_DB

    # Walk from ~20.5 kHz downward; first band above threshold is the cutoff
    cutoff_nf = float(band_freqs[0])  # fallback: lowest band
    high_mask = band_freqs <= 20500
    high_freqs = band_freqs[high_mask]
    high_powers = band_powers[high_mask]
    for i in range(len(high_freqs) - 1, -1, -1):
        if high_powers[i] > signal_threshold:
            cutoff_nf = float(high_freqs[i])
            break

    # ── Method 2: Gradient / cliff detection ─────────────────────────────
    gradients = np.diff(band_powers)  # dB change per band step

    # Natural roll-off slope in 1–10 kHz (reference for "normal")
    low_mask = (band_freqs[1:] >= 1000) & (band_freqs[1:] <= 10000)
    if np.any(low_mask):
        natural_slope = float(np.mean(gradients[low_mask]))
    else:
        natural_slope = 0.0

    # Look for steep cliffs in the 10–21 kHz region
    cliff_mask = (band_freqs[1:] >= 10000) & (band_freqs[1:] <= 21000)
    cutoff_cliff = float(SAMPLE_RATE / 2)  # default: no cliff found

    if np.any(cliff_mask):
        cliff_grads = gradients[cliff_mask]
        cliff_freqs = band_freqs[1:][cliff_mask]

        steepest_idx = int(np.argmin(cliff_grads))
        steepest_drop = cliff_grads[steepest_idx]

        # A cliff must be substantially steeper than the natural roll-off
        # and at least 5 dB/band in absolute terms.
        cliff_threshold = min(natural_slope * 3, -5.0)
        if steepest_drop < cliff_threshold:
            cutoff_cliff = float(cliff_freqs[steepest_idx])

    # ── Combine both methods ─────────────────────────────────────────────
    # Use the higher of the two estimates so that natural roll-off alone
    # doesn't produce false positives.
    return max(cutoff_nf, cutoff_cliff)


def estimate_bitrate(cutoff_hz: float) -> int:
    """Map cutoff frequency to estimated equivalent MP3 bitrate."""
    for bitrate, cutoff_threshold in BITRATE_CUTOFF_MAP:
        if cutoff_hz >= cutoff_threshold:
            return bitrate
    return 32  # Very low quality


# --- Metadata ---


def get_metadata(file_path: Path) -> dict:
    """Extract metadata from an audio file using mutagen."""
    info = {
        "artist": "Unknown",
        "title": file_path.stem,
        "album": "Unknown",
        "claimed_bitrate": 0,
        "duration_sec": 0.0,
    }

    try:
        audio = MutagenFile(file_path, easy=True)
        if audio is None:
            # Try to get bitrate from ffprobe as fallback
            info["claimed_bitrate"] = _get_bitrate_ffprobe(file_path)
            return info

        # Extract tags
        if audio.tags:
            info["artist"] = _get_tag(audio.tags, ["artist", "ARTIST", "TPE1"])
            info["title"] = _get_tag(
                audio.tags, ["title", "TITLE", "TIT2"], default=file_path.stem
            )
            info["album"] = _get_tag(audio.tags, ["album", "ALBUM", "TALB"])

        # Extract audio info
        if hasattr(audio, "info") and audio.info:
            if hasattr(audio.info, "bitrate") and audio.info.bitrate:
                info["claimed_bitrate"] = int(audio.info.bitrate / 1000)  # bps → kbps
            if hasattr(audio.info, "length") and audio.info.length:
                info["duration_sec"] = round(audio.info.length, 1)

        # For MP3, also try the non-easy interface for more accurate bitrate
        if file_path.suffix.lower() == ".mp3":
            try:
                mp3 = MP3(file_path)
                mp3_info = mp3.info
                if mp3_info is not None:
                    bitrate = getattr(mp3_info, "bitrate", 0)
                    length = getattr(mp3_info, "length", 0.0)
                    if bitrate:
                        info["claimed_bitrate"] = int(bitrate / 1000)
                    if length:
                        info["duration_sec"] = round(length, 1)
            except Exception:
                pass

    except Exception:
        info["claimed_bitrate"] = _get_bitrate_ffprobe(file_path)

    return info


def _get_tag(tags: dict, keys: list[str], default: str = "Unknown") -> str:
    """Try multiple tag keys, return the first one found."""
    for key in keys:
        val = tags.get(key)
        if val:
            if isinstance(val, list):
                return str(val[0])
            return str(val)
    return default


def _get_bitrate_ffprobe(file_path: Path) -> int:
    """Fallback: get bitrate using ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=bit_rate",
                "-of",
                "csv=p=0",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        bitrate_str = result.stdout.strip()
        if bitrate_str and bitrate_str != "N/A":
            return int(bitrate_str) // 1000
    except Exception:
        pass
    return 0


# --- Analysis Pipeline ---

# Extensions that are always lossless (unambiguous)
_ALWAYS_LOSSLESS_EXT = {".flac", ".wav", ".aiff", ".alac"}

# Extensions that *might* be lossless (need codec detection)
_AMBIGUOUS_EXT = {".m4a"}  # can be AAC (lossy) or ALAC (lossless)


def _is_lossless_file(file_path: Path) -> bool:
    """
    Determine if an audio file is lossless.

    For unambiguous extensions (.flac, .wav, .aiff) returns True immediately.
    For .m4a files, uses ffprobe to check the actual codec — only ALAC is
    lossless; AAC is lossy.
    """
    ext = file_path.suffix.lower()
    if ext in _ALWAYS_LOSSLESS_EXT:
        return True
    if ext not in _AMBIGUOUS_EXT:
        return False

    # Use ffprobe to detect the actual codec
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "csv=p=0",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        codec = result.stdout.strip().lower()
        return codec == "alac"
    except Exception:
        # If ffprobe fails, fall back to bitrate heuristic:
        # ALAC typically has bitrate > 500 kbps
        return False


def analyze_file(file_path: Path) -> AnalysisResult | None:
    """Run the full analysis pipeline on a single audio file."""
    try:
        meta = get_metadata(file_path)
        samples, sr = decode_audio(file_path)
        freqs, power_db = compute_spectrum(samples, sr)
        cutoff = detect_cutoff(freqs, power_db)
        est_bitrate = estimate_bitrate(cutoff)

        claimed = meta["claimed_bitrate"]

        # Determine if file is lossless to avoid false FAKE flags
        # (lossless formats naturally have claimed bitrate >> 320)
        is_lossless = _is_lossless_file(file_path)
        compare_bitrate = min(claimed, 320) if is_lossless else claimed

        # Determine status
        if claimed == 0:
            status = "N/A"
        elif compare_bitrate <= est_bitrate + 32:
            status = "OK"
        elif compare_bitrate - est_bitrate >= 128:
            status = "FAKE"
        else:
            status = "SUSPECT"

        return AnalysisResult(
            file_path=str(file_path),
            filename=file_path.name,
            artist=meta["artist"],
            title=meta["title"],
            album=meta["album"],
            duration_sec=meta["duration_sec"],
            claimed_bitrate=claimed,
            cutoff_hz=round(cutoff, 0),
            estimated_bitrate=est_bitrate,
            status=status,
        )
    except Exception as e:
        console = Console(stderr=True)
        console.print(f"  [dim red]⚠ Error analyzing {file_path.name}: {e}[/]")
        return None


# --- Output ---


def display_results(results: list[AnalysisResult], console: Console) -> None:
    """Display analysis results in a rich terminal table."""
    table = Table(
        title="🎵 Audio Quality Analysis",
        caption=f"{len(results)} files analyzed",
        show_lines=True,
    )

    table.add_column("File", style="cyan", max_width=35, no_wrap=True)
    table.add_column("Artist", style="dim", max_width=20, no_wrap=True)
    table.add_column("Title", style="white", max_width=25, no_wrap=True)
    table.add_column("Duration", justify="right", style="dim")
    table.add_column("Claimed", justify="right", style="bold")
    table.add_column("Cutoff", justify="right")
    table.add_column("Estimated", justify="right")
    table.add_column("Status", justify="center")

    # Sort: FAKEs first, then SUSPECTs, then OK
    status_order = {"FAKE": 0, "SUSPECT": 1, "N/A": 2, "OK": 3}
    results_sorted = sorted(results, key=lambda r: status_order.get(r.status, 4))

    for r in results_sorted:
        status_style = {
            "OK": "[green]🟢 OK[/]",
            "SUSPECT": "[yellow]🟡 SUSPECT[/]",
            "FAKE": "[red]🔴 FAKE[/]",
            "N/A": "[dim]⚪ N/A[/]",
        }
        duration_str = (
            f"{int(r.duration_sec // 60)}:{int(r.duration_sec % 60):02d}"
            if r.duration_sec > 0
            else "—"
        )
        claimed_str = f"{r.claimed_bitrate} kbps" if r.claimed_bitrate > 0 else "—"
        cutoff_str = f"{r.cutoff_hz / 1000:.1f} kHz"
        est_str = f"{r.estimated_bitrate} kbps"

        table.add_row(
            r.filename,
            r.artist,
            r.title,
            duration_str,
            claimed_str,
            cutoff_str,
            est_str,
            status_style.get(r.status, r.status),
        )

    console.print()
    console.print(table)

    # Summary
    fakes = sum(1 for r in results if r.status == "FAKE")
    suspects = sum(1 for r in results if r.status == "SUSPECT")
    ok = sum(1 for r in results if r.status == "OK")
    console.print()
    if fakes > 0:
        console.print(
            f"  [bold red]🔴 {fakes} fake file(s) detected[/] — "
            "These files claim a high bitrate but have limited spectral content."
        )
    if suspects > 0:
        console.print(
            f"  [bold yellow]🟡 {suspects} suspicious file(s)[/] — "
            "These files may have been slightly upsampled."
        )
    if ok > 0:
        console.print(f"  [bold green]🟢 {ok} file(s) look genuine[/]")
    console.print()


def export_csv(results: list[AnalysisResult], output_path: Path) -> None:
    """Export analysis results to a CSV file."""
    fieldnames = [f.name for f in fields(AnalysisResult)]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {f.name: getattr(r, f.name) for f in fields(AnalysisResult)}
            writer.writerow(row)


# --- CLI ---


def scan_directory(directory: Path) -> list[Path]:
    """Recursively find all supported audio files in a directory."""
    audio_files = []
    for root, _, filenames in __import__("os").walk(directory):
        for fname in sorted(filenames):
            fpath = Path(root) / fname
            if fpath.suffix.lower() in SUPPORTED_EXTENSIONS:
                audio_files.append(fpath)
    return audio_files


def main():
    parser = argparse.ArgumentParser(
        description="🎵 Fake 320 kbps MP3 Detector — Analyze audio files for upsampled/transcoded quality",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run python analyzer.py ~/Music
  uv run python analyzer.py ~/Downloads --csv results.csv
  uv run python analyzer.py ~/Music --only-fakes
        """,
    )
    parser.add_argument(
        "directory",
        type=Path,
        help="Directory to scan for audio files (recursive)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Export results to a CSV file",
    )
    parser.add_argument(
        "--only-fakes",
        action="store_true",
        help="Only display files flagged as FAKE or SUSPECT",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of parallel workers (default: number of CPU cores)",
    )

    args = parser.parse_args()
    console = Console()

    if not args.directory.is_dir():
        console.print(f"[red]Error: '{args.directory}' is not a valid directory.[/]")
        sys.exit(1)

    # Scan for audio files
    console.print(
        f"\n[bold]🔍 Scanning [cyan]{args.directory}[/cyan] for audio files...[/]\n"
    )
    audio_files = scan_directory(args.directory)

    if not audio_files:
        console.print("[yellow]No supported audio files found.[/]")
        sys.exit(0)

    console.print(f"  Found [bold]{len(audio_files)}[/] audio file(s). Analyzing...\n")

    # Analyze files in parallel
    num_workers = min(args.workers, len(audio_files))
    console.print(f"  Using [bold]{num_workers}[/] parallel workers\n")

    results: list[AnalysisResult] = []
    with Progress(
        TextColumn("[bold green]Analyzing"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TextColumn("[cyan]{task.fields[current_file]}"),
        console=console,
    ) as progress:
        task_id = progress.add_task(
            "Analyzing", total=len(audio_files), current_file=""
        )
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            future_to_path = {
                executor.submit(analyze_file, fp): fp for fp in audio_files
            }
            for future in as_completed(future_to_path):
                fp = future_to_path[future]
                progress.update(task_id, advance=1, current_file=fp.name)
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                except Exception:
                    pass

    if not results:
        console.print("[yellow]No files could be analyzed successfully.[/]")
        sys.exit(0)

    # Filter if --only-fakes
    display_results_list = results
    if args.only_fakes:
        display_results_list = [r for r in results if r.status in ("FAKE", "SUSPECT")]
        if not display_results_list:
            console.print(
                "[bold green]🎉 No fake or suspicious files found! All files look genuine.[/]\n"
            )
            sys.exit(0)

    # Display results
    display_results(display_results_list, console)

    # Export CSV (always export all results, not just filtered)
    if args.csv:
        export_csv(results, args.csv)
        console.print(f"  [dim]📄 Results exported to [bold]{args.csv}[/][/]\n")


if __name__ == "__main__":
    main()

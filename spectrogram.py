"""
Spectrogram Generator
Generate spectrogram images for audio files — either a single file or
batch-process FAKE/SUSPECT entries from an analyzer.py CSV export.

Usage:
    uv run spectrogram.py single <audio_file> [--output <path>] [--size WxH]
    uv run spectrogram.py batch  <csv_file>   [--output <dir>]  [--workers N]
"""

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn

SCRIPT_DIR = Path(__file__).parent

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


# --- Core ---


def generate_spectrogram(
    file_path: str,
    output_path: Path,
    size: str = "1920x512",
) -> tuple[bool, str, str]:
    """
    Generate a spectrogram PNG for a single audio file using ffmpeg.
    Returns (success, filename, error_message).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(file_path),
        "-lavfi",
        f"showspectrumpic=s={size}:legend=1:color=intensity",
        "-loglevel",
        "error",
        str(output_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True, Path(file_path).name, ""
    except subprocess.CalledProcessError as e:
        return False, Path(file_path).name, e.stderr.decode().strip()


# --- Single-file mode ---


def cmd_single(args: argparse.Namespace) -> None:
    """Generate a spectrogram for a single audio file."""
    console = Console()
    audio_file: Path = args.audio_file.resolve()

    if not audio_file.is_file():
        console.print(f"[red]Error: '{audio_file}' is not a valid file.[/]")
        sys.exit(1)

    if audio_file.suffix.lower() not in SUPPORTED_EXTENSIONS:
        console.print(
            f"[red]Error: Unsupported format '{audio_file.suffix}'.[/]\n"
            f"  Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
        sys.exit(1)

    # Determine output path
    if args.output:
        output_path: Path = args.output.resolve()
    else:
        safe_stem = audio_file.stem.replace(" ", "_")
        output_path = SCRIPT_DIR / f"{safe_stem}_spectrogram.png"

    console.print(
        f"\n[bold]🖼️  Generating spectrogram for [cyan]{audio_file.name}[/cyan]...[/]\n"
    )

    ok, _, err = generate_spectrogram(str(audio_file), output_path, size=args.size)
    if ok:
        console.print(
            f"  [bold green]✅ Spectrogram saved[/] → [cyan]{output_path}[/]\n"
        )
    else:
        console.print(f"  [bold red]❌ Failed:[/] {err}\n")
        sys.exit(1)


# --- Batch mode ---


def cmd_batch(args: argparse.Namespace) -> None:
    """Batch-generate spectrograms for FAKE/SUSPECT files from a CSV."""
    console = Console()

    if not args.csv_file.is_file():
        console.print(f"[red]Error: '{args.csv_file}' not found.[/]")
        sys.exit(1)

    # Read CSV and filter for FAKE/SUSPECT
    flagged: list[dict] = []
    with open(args.csv_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") in ("FAKE", "SUSPECT"):
                flagged.append(row)

    if not flagged:
        console.print(
            "\n[bold green]🎉 No FAKE or SUSPECT files in the CSV. Nothing to do.[/]\n"
        )
        sys.exit(0)

    fakes = sum(1 for r in flagged if r["status"] == "FAKE")
    suspects = sum(1 for r in flagged if r["status"] == "SUSPECT")
    console.print(
        f"\n[bold]🖼️  Generating spectrograms for "
        f"[red]{fakes} fake[/] + [yellow]{suspects} suspect[/] "
        f"= [bold]{len(flagged)}[/] files[/]\n"
    )

    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"  Output: [cyan]{output_dir}[/]\n")

    # Build (input_path, output_path) pairs
    jobs: list[tuple[str, Path]] = []
    for row in flagged:
        file_path = row["file_path"]
        artist = row.get("artist", "Unknown").replace("/", "-")
        title = row.get("title", Path(file_path).stem).replace("/", "-")
        status = row["status"]
        safe_name = f"{status}_{artist}_{title}".replace(" ", "_")[:120]
        jobs.append((file_path, output_dir / f"{safe_name}.png"))

    # Generate spectrograms in parallel
    num_workers = min(args.workers, len(jobs))
    success_count = 0
    fail_count = 0

    with Progress(
        TextColumn("[bold green]Generating"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TextColumn("[cyan]{task.fields[current_file]}"),
        console=console,
    ) as progress:
        task_id = progress.add_task("Generating", total=len(jobs), current_file="")
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            future_to_name = {
                executor.submit(generate_spectrogram, fp, op): fp for fp, op in jobs
            }
            for future in as_completed(future_to_name):
                fp = future_to_name[future]
                fname = Path(fp).name
                progress.update(task_id, advance=1, current_file=fname)
                try:
                    ok, _, _ = future.result()
                    if ok:
                        success_count += 1
                    else:
                        fail_count += 1
                except Exception:
                    fail_count += 1

    console.print()
    if success_count:
        console.print(
            f"  [bold green]✅ {success_count} spectrogram(s) generated[/] → [cyan]{output_dir}[/]"
        )
    if fail_count:
        console.print(f"  [bold red]❌ {fail_count} file(s) failed[/]")
    console.print()


# --- CLI ---


def main() -> None:
    parser = argparse.ArgumentParser(
        description="🖼️  Spectrogram Generator — single file or batch from CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run spectrogram.py single song.mp3
  uv run spectrogram.py single track.flac -o my_spec.png
  uv run spectrogram.py single beat.wav --size 2560x720
  uv run spectrogram.py batch results.csv
  uv run spectrogram.py batch results.csv --output ./my_spectrograms
        """,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- single ---
    sp_single = subparsers.add_parser(
        "single",
        help="Generate a spectrogram for a single audio file",
    )
    sp_single.add_argument(
        "audio_file",
        type=Path,
        help="Audio file to generate a spectrogram for",
    )
    sp_single.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output PNG path (default: <script_dir>/<filename>_spectrogram.png)",
    )
    sp_single.add_argument(
        "--size",
        "-s",
        type=str,
        default="1920x512",
        help="Spectrogram image size as WxH (default: 1920x512)",
    )
    sp_single.set_defaults(func=cmd_single)

    # --- batch ---
    sp_batch = subparsers.add_parser(
        "batch",
        help="Batch-generate spectrograms for FAKE/SUSPECT files from a CSV",
    )
    sp_batch.add_argument(
        "csv_file",
        type=Path,
        help="CSV file generated by analyzer.py",
    )
    sp_batch.add_argument(
        "--output",
        "-o",
        type=Path,
        default=SCRIPT_DIR / "spectrograms",
        help=f"Output directory for spectrograms (default: {SCRIPT_DIR / 'spectrograms'})",
    )
    sp_batch.add_argument(
        "--workers",
        "-w",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of parallel workers (default: number of CPU cores)",
    )
    sp_batch.set_defaults(func=cmd_batch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

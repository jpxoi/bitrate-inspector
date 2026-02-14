# 🎵 Bitrate Inspector

> Detect fake high-bitrate audio files using spectral analysis.

Ever download a "320 kbps" MP3 that sounds muddy? It was probably a low-bitrate file re-encoded at a higher bitrate. **Bitrate Inspector** catches these fakes by analyzing the actual spectral content of your audio files — because a genuine 320 kbps MP3 has audio content up to ~20 kHz, while a transcoded one cuts off much earlier.

## How It Works

```mermaid
graph LR
    A[Audio File] --> B[FFmpeg Decode]
    B --> C[FFT Spectral Analysis]
    C --> D[Cutoff Detection]
    D --> E[Bitrate Estimation]
    E --> F{Compare vs Claimed}
    F -->|Match| G[🟢 OK]
    F -->|Slight mismatch| H[🟡 SUSPECT]
    F -->|Large gap| I[🔴 FAKE]
```

The analyzer decodes audio to raw PCM via **ffmpeg**, computes an averaged power spectrum using overlapping FFT windows, then detects the effective spectral cutoff frequency using two complementary methods:

1. **Noise-floor method** — estimates the noise floor from the top of the spectrum and walks downward to find where real content ends.
2. **Gradient/cliff method** — detects brick-wall cutoffs by finding steep spectral drop-offs in the 10–21 kHz region.

The detected cutoff is mapped to an estimated real bitrate and compared to the file's claimed bitrate.

## Supported Formats

`.mp3` · `.aac` · `.flac` · `.wav` · `.m4a` · `.ogg` · `.wma` · `.opus`

Lossless formats (FLAC, WAV, ALAC) are handled correctly — their naturally high claimed bitrates won't trigger false positives.

## Requirements

- **Python 3.14+**
- **ffmpeg** and **ffprobe** installed and available in `PATH`
- [**uv**](https://docs.astral.sh/uv/) (recommended) for dependency management

## Quick Start

```bash
# Clone the repo
git clone https://github.com/jpxoi/bitrate-inspector.git
cd bitrate-inspector

# Analyze a folder of audio files
uv run analyzer.py ~/Music

# Export results to CSV
uv run analyzer.py ~/Music --csv results.csv

# Only show fake/suspect files
uv run analyzer.py ~/Music --only-fakes
```

## Usage

### Analyzer

Scan a directory recursively for audio files and detect fakes:

```bash
uv run analyzer.py <directory> [options]
```

| Option          | Description                   |
|-----------------|-------------------------------|
| `--csv <path>`  | Export results to a CSV file  |
| `--only-fakes`  | Only display FAKE and SUSPECT |
| `--workers <n>` | Number of parallel workers    |

**Output example:**

```bash
🔍 Scanning ~/Music for audio files...

  Found 42 audio file(s). Analyzing...

                        🎵 Audio Quality Analysis
┌─────────────────┬────────┬───────────┬──────────┬─────────┬───────────┬───────────┬──────────┐
│ File            │ Artist │ Title     │ Duration │ Claimed │ Cutoff    │ Estimated │ Status   │
├─────────────────┼────────┼───────────┼──────────┼─────────┼───────────┼───────────┼──────────┤
│ song.mp3        │ Artist │ Song      │ 3:45     │ 320 kbps│ 16.0 kHz  │ 192 kbps  │ 🔴 FAKE  │
│ track.mp3       │ Band   │ Track     │ 4:12     │ 320 kbps│ 20.0 kHz  │ 320 kbps  │ 🟢 OK    │
└─────────────────┴────────┴───────────┴──────────┴─────────┴───────────┴───────────┴──────────┘
```

### Spectrogram Generator

Generate visual spectrograms to see the spectral content yourself:

```bash
# Single file
uv run spectrogram.py single song.mp3
uv run spectrogram.py single track.flac -o custom_name.png --size 2560x720

# Batch — generate spectrograms for all FAKE/SUSPECT files from a CSV
uv run spectrogram.py batch results.csv
uv run spectrogram.py batch results.csv -o ./my_spectrograms -w 8
```

## Project Structure

```txt
├── analyzer.py       # Main analysis engine and CLI
├── spectrogram.py    # Spectrogram generator (single + batch)
├── pyproject.toml    # Project metadata and dependencies
└── .gitignore
```

## Bitrate ↔ Cutoff Reference

These are the expected spectral cutoffs for standard LAME-encoded MP3s:

| Bitrate | Expected Cutoff |
|---------|-----------------|
| 320 kbps| ~19.5 kHz       |
| 256 kbps| ~18.0 kHz       |
| 192 kbps| ~16.0 kHz       |
| 160 kbps| ~15.5 kHz       |
| 128 kbps| ~15.0 kHz       |
| 96 kbps | ~13.0 kHz       |
| 64 kbps | ~11.0 kHz       |

## License

MIT

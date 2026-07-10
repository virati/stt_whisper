# stt-whisper

Speak into your laptop mic and get the text back, using [Whisper](https://github.com/openai/whisper)
(via [faster-whisper](https://github.com/SYSTRAN/faster-whisper)) and managed with [uv](https://docs.astral.sh/uv/).

## Setup

Install the PortAudio system library (needed by `sounddevice` for mic access):

```bash
# Fedora
sudo dnf install portaudio

# Debian/Ubuntu
sudo apt install libportaudio2

# macOS
brew install portaudio
```

Python deps are already declared in `pyproject.toml`; `uv` installs them on first run.

## Usage

### Push-to-talk (default)

```bash
uv run main.py
```

- Press **Enter** to start recording.
- Speak into the mic.
- Press **Enter** again to stop — the transcription is printed.
- **Ctrl-C** to quit.

### Live / continuous

```bash
uv run main.py --live
```

Just start talking. Each phrase is transcribed automatically after a short
(~1 s) pause — no Enter needed. **Ctrl-C** to quit.

The first run downloads the Whisper model (default `base.en`, ~150 MB) and caches it.

### Options

```bash
uv run main.py --model small.en        # more accurate, slower
uv run main.py --model tiny.en         # fastest, least accurate
uv run main.py --device cuda --compute-type float16   # use an NVIDIA GPU
```

Model sizes (English-only variants end in `.en`): `tiny`, `base`, `small`, `medium`, `large-v3`.

"""Speak into your laptop mic, get text back — powered by Whisper.

Two modes:
  * push-to-talk (default): Enter to start, speak, Enter to stop, get text.
  * live (--live): keep talking; each phrase is transcribed after a short pause.

Ctrl-C to quit.
"""

import argparse
import queue
import sys
import threading

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono audio.
CHANNELS = 1
BLOCK_SIZE = 4000  # ~0.25 s of audio per callback block.

# Live-mode voice-activity tuning.
SILENCE_RMS = 0.01  # Blocks quieter than this count as silence.
SILENCE_BLOCKS = 4  # Consecutive silent blocks (~1 s) that end a phrase.
MIN_SPEECH_BLOCKS = 2  # Ignore phrases shorter than this (stray noise).


def record_until_enter() -> np.ndarray:
    """Record from the default mic until the user presses Enter."""
    frames: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, _frames, _time, status):
        if status:
            print(status, file=sys.stderr)
        frames.put(indata.copy())

    stop = threading.Event()

    def wait_for_enter():
        input()
        stop.set()

    threading.Thread(target=wait_for_enter, daemon=True).start()

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32", callback=callback
    ):
        print("🎙️  Recording... press Enter to stop.")
        stop.wait()

    chunks = []
    while not frames.empty():
        chunks.append(frames.get())

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks, axis=0).flatten()


def transcribe(model: WhisperModel, audio: np.ndarray) -> str:
    segments, _info = model.transcribe(audio, language="en")
    return " ".join(segment.text.strip() for segment in segments).strip()


def run_live(model: WhisperModel) -> None:
    """Continuously listen; transcribe each phrase after a brief pause."""
    blocks: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, _frames, _time, status):
        if status:
            print(status, file=sys.stderr)
        blocks.put(indata.copy())

    buffer: list[np.ndarray] = []
    silent_run = 0

    print("🎙️  Live mode — just start talking. Ctrl-C to quit.\n")
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=callback,
    ):
        while True:
            block = blocks.get().flatten()
            rms = float(np.sqrt(np.mean(block**2)))

            if rms >= SILENCE_RMS:
                buffer.append(block)
                silent_run = 0
            elif buffer:
                buffer.append(block)  # Keep trailing silence for context.
                silent_run += 1
                if silent_run >= SILENCE_BLOCKS:
                    if len(buffer) >= MIN_SPEECH_BLOCKS + SILENCE_BLOCKS:
                        audio = np.concatenate(buffer)
                        text = transcribe(model, audio)
                        if text:
                            print(f"📝 {text}")
                    buffer = []
                    silent_run = 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Whisper mic-to-text")
    parser.add_argument(
        "--model",
        default="base.en",
        help="Whisper model size (e.g. tiny.en, base.en, small.en, medium, large-v3)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Compute device: 'cpu' or 'cuda'",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="Quantization: int8 (CPU), float16 (GPU), float32, ...",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Continuous mode: transcribe each phrase after a short pause (no Enter).",
    )
    args = parser.parse_args()

    print(f"Loading Whisper model '{args.model}' (first run downloads it)...")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    try:
        if args.live:
            run_live(model)
            return

        print("Ready. Press Enter to start recording (Ctrl-C to quit).")
        while True:
            input()  # Wait for the first Enter to start.
            audio = record_until_enter()
            if audio.size == 0:
                print("(no audio captured)")
                continue

            print("Transcribing...")
            text = transcribe(model, audio)
            print(f"\n📝 {text or '(nothing recognized)'}\n")
            print("Press Enter to record again (Ctrl-C to quit).")
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()

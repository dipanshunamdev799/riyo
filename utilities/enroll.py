"""
enroll.py — Run this ONCE to create your voice profile.
Usage:
    python enroll.py --files enroll_01.wav enroll_02.wav ... --out my_voice.npy
"""

import argparse
import numpy as np
from pathlib import Path
from resemblyzer import VoiceEncoder, preprocess_wav


def enroll(audio_files: list[str], output_path: str = "my_voice.npy") -> np.ndarray:
    encoder = VoiceEncoder()
    embeddings = []

    print(f"\n🎙️  Enrolling from {len(audio_files)} file(s)...\n")

    for path in audio_files:
        p = Path(path)
        if not p.exists():
            print(f"  ⚠️  Skipping (not found): {path}")
            continue

        try:
            wav = preprocess_wav(p)
            if len(wav) < 16000 * 2:           # must be at least 2 seconds
                print(f"  ⚠️  Skipping (too short): {path}")
                continue
            emb = encoder.embed_utterance(wav)
            embeddings.append(emb)
            print(f"  ✅  Processed: {path}")
        except Exception as e:
            print(f"  ❌  Error processing {path}: {e}")

    if not embeddings:
        raise ValueError("No valid audio files were processed. Enrollment failed.")

    # Average over all clips — more robust than any single embedding
    my_embedding = np.mean(embeddings, axis=0)
    np.save(output_path, my_embedding)

    print(f"\n✅  Voice profile saved → {output_path}")
    print(f"    ({len(embeddings)} clips averaged)\n")
    return my_embedding


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enroll your voice profile.")
    parser.add_argument("--files", nargs="+", required=True, help="WAV files to enroll from")
    parser.add_argument("--out", default="my_voice.npy", help="Output .npy file path")
    args = parser.parse_args()

    enroll(args.files, args.out)
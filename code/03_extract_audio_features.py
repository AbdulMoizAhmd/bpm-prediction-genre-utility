import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd


def add_summary_stats(name, values, features):
    """
    Store the mean and standard deviation of each feature row.
    """

    values = np.atleast_2d(values)

    for number, row in enumerate(values, start=1):

        features[f"{name}_{number:02d}_mean"] = float(
            np.nanmean(row)
        )

        features[f"{name}_{number:02d}_std"] = float(
            np.nanstd(row)
        )


def extract_audio_features(
    audio_path,
    sample_rate=22050,
    duration=30.0
):
    """
    Extract a small set of audio features from one audio file.
    """

    audio, sample_rate = librosa.load(
        audio_path,
        sr=sample_rate,
        mono=True,
        duration=duration
    )

    if len(audio) == 0:
        raise ValueError(
            f"Audio file is empty: {audio_path}"
        )

    features = {
        "file": str(audio_path)
    }

    # -----------------------------------------------------------
    # Rhythm information
    # -----------------------------------------------------------

    onset_strength = librosa.onset.onset_strength(
        y=audio,
        sr=sample_rate
    )

    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_strength,
        sr=sample_rate
    )

    features["librosa_tempo_bpm"] = float(
        np.asarray(tempo).reshape(-1)[0]
    )

    features["onset_strength_mean"] = float(
        np.mean(onset_strength)
    )

    features["onset_strength_std"] = float(
        np.std(onset_strength)
    )

    # Time between detected beats
    if len(beat_frames) >= 2:

        beat_times = librosa.frames_to_time(
            beat_frames,
            sr=sample_rate
        )

        beat_intervals = np.diff(
            beat_times
        )

        features["beat_interval_mean_s"] = float(
            np.mean(beat_intervals)
        )

        features["beat_interval_std_s"] = float(
            np.std(beat_intervals)
        )

    else:

        features["beat_interval_mean_s"] = np.nan
        features["beat_interval_std_s"] = np.nan

    # -----------------------------------------------------------
    # Audio descriptors
    # -----------------------------------------------------------

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=20
    )

    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sample_rate
    )

    rms = librosa.feature.rms(
        y=audio
    )

    zero_crossing_rate = (
        librosa.feature.zero_crossing_rate(
            audio
        )
    )

    spectral_centroid = (
        librosa.feature.spectral_centroid(
            y=audio,
            sr=sample_rate
        )
    )

    spectral_bandwidth = (
        librosa.feature.spectral_bandwidth(
            y=audio,
            sr=sample_rate
        )
    )

    spectral_rolloff = (
        librosa.feature.spectral_rolloff(
            y=audio,
            sr=sample_rate
        )
    )

    add_summary_stats(
        "mfcc",
        mfcc,
        features
    )

    add_summary_stats(
        "chroma",
        chroma,
        features
    )

    add_summary_stats(
        "rms",
        rms,
        features
    )

    add_summary_stats(
        "zcr",
        zero_crossing_rate,
        features
    )

    add_summary_stats(
        "spectral_centroid",
        spectral_centroid,
        features
    )

    add_summary_stats(
        "spectral_bandwidth",
        spectral_bandwidth,
        features
    )

    add_summary_stats(
        "spectral_rolloff",
        spectral_rolloff,
        features
    )

    return features


def find_audio_files(path):
    """
    Return supported audio files from either one file
    or a directory.
    """

    if path.is_file():
        return [path]

    supported_extensions = {
        ".mp3",
        ".wav",
        ".flac",
        ".ogg",
        ".m4a",
    }

    audio_files = [
        file
        for file in path.rglob("*")
        if file.suffix.lower()
        in supported_extensions
    ]

    return sorted(audio_files)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Extract audio features from MP3/WAV files"
        )
    )

    parser.add_argument(
        "audio",
        help="Audio file or directory"
    )

    parser.add_argument(
        "--out",
        default="audio_features.csv"
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=30.0
    )

    args = parser.parse_args()

    source = Path(
        args.audio
    )

    audio_files = find_audio_files(
        source
    )

    if not audio_files:
        raise SystemExit(
            "No supported audio files found."
        )

    rows = []

    for number, audio_file in enumerate(
        audio_files,
        start=1
    ):

        try:

            features = extract_audio_features(
                audio_file,
                duration=args.duration
            )

            rows.append(
                features
            )

            print(
                f"[{number}/{len(audio_files)}] "
                f"{audio_file.name}"
            )

        except Exception as error:

            print(
                f"Skipped {audio_file.name}: {error}"
            )

    feature_table = pd.DataFrame(
        rows
    )

    feature_table.to_csv(
        args.out,
        index=False
    )

    print()
    print(
        f"Saved features to {args.out}"
    )


if __name__ == "__main__":
    main()
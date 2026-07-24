"""
Rebuilds the training data folders using FER+ (crowd-relabeled) labels
instead of the original noisy single-annotator FER2013 labels.

Requires two CSVs, same row order (this is guaranteed by the FER+ release,
NOT by matching filenames from any pre-extracted image folder):
  --fer2013      the original fer2013.csv (columns: emotion, pixels, Usage)
  --ferplus      fer2013new.csv from https://github.com/microsoft/FERPlus
                 (columns: Usage, Image name, neutral, happiness, surprise,
                 sadness, anger, disgust, fear, contempt, unknown, NF)

Usage:
    python scripts/build_ferplus_dataset.py \
        --fer2013 data/ferplus_raw/fer2013.csv \
        --ferplus data/ferplus_raw/fer2013new.csv \
        --out data/raw_ferplus \
        --min-votes 5
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

# FER+ vote columns we keep. contempt/unknown/NF are dropped: contempt has no
# equivalent in the project's 7-class taxonomy, and unknown/NF mean the
# annotators couldn't agree on a real emotion or the crop wasn't a face.
EMOTION_COLUMNS = [
    "neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear"
]

# Map FER+ column name -> this project's CLASS_NAMES / folder naming
# (src/config.py CLASS_NAMES, lowercased to match the existing folder layout).
COLUMN_TO_CLASS = {
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happiness": "happy",
    "neutral": "neutral",
    "sadness": "sad",
    "surprise": "surprise",
}

USAGE_TO_SPLIT = {
    "Training": "train",
    "PublicTest": "val",
    "PrivateTest": "test",
}


def decode_pixels(pixel_string, size=48):
    pixels = np.array(pixel_string.split(), dtype=np.uint8)
    return pixels.reshape(size, size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fer2013",
        required=True,
        help="path to original fer2013.csv",
    )
    parser.add_argument(
        "--ferplus",
        required=True,
        help="path to fer2013new.csv"
    )
    parser.add_argument(
        "--out",
        default="data/raw_ferplus",
        help="output dataset root"
    )
    parser.add_argument(
        "--min-votes", type=int, default=5,
        help="minimum votes (out of 10) the winning label needs; rows below "
             "this are dropped as too ambiguous to trust"
    )
    args = parser.parse_args()

    fer = pd.read_csv(args.fer2013)
    ferplus = pd.read_csv(args.ferplus)

    if len(fer) != len(ferplus):
        raise ValueError(
            f"Row count mismatch: fer2013.csv has {len(fer)} rows, "
            f"fer2013new.csv has {len(ferplus)} rows. They must be the "
            f"original, unmodified files — FER+ labels are only valid "
            f"aligned by row index against the original fer2013.csv."
        )

    mismatched_usage = (
        fer["Usage"].values != ferplus["Usage"].values
        ).sum()
    if mismatched_usage:
        raise ValueError(
            f"{mismatched_usage} rows have mismatched Usage between the two "
            f"CSVs — they're not aligned. Re-download both files fresh."
        )

    counts = {
        split: {cls: 0 for cls in COLUMN_TO_CLASS.values()}
        for split in USAGE_TO_SPLIT.values()
    }
    dropped = 0

    for idx, row in ferplus.iterrows():
        votes = row[EMOTION_COLUMNS]
        winner_col = votes.idxmax()
        winner_votes = votes[winner_col]

        if winner_votes < args.min_votes:
            dropped += 1
            continue

        split = USAGE_TO_SPLIT[row["Usage"]]
        class_name = COLUMN_TO_CLASS[winner_col]

        out_dir = os.path.join(args.out, split, class_name)
        os.makedirs(out_dir, exist_ok=True)

        img_array = decode_pixels(fer.iloc[idx]["pixels"])
        img = Image.fromarray(img_array, mode="L")
        # grayscale in, RGB happens at load time
        img.save(os.path.join(out_dir, f"fer_{idx:08d}.jpg"), quality=95)

        counts[split][class_name] += 1

        if idx % 5000 == 0:
            print(f"...{idx}/{len(ferplus)} rows processed")

    print("\nDone.")
    print(
        f"Dropped {dropped} images with fewer than "
        f"{args.min_votes} agreeing votes."
    )
    for split, per_class in counts.items():
        total = sum(per_class.values())
        print(f"\n{split} ({total} images):")
        for cls, n in sorted(per_class.items()):
            print(f"  {cls:10s} {n}")


if __name__ == "__main__":
    main()

"""Download a small GenImage subset into images/<generator>/{train,test}/{real,fake}.

Source: Qwerty0193/genimage-processed on Hugging Face, a 224x224 JPEG version of
Tiny-GenImage (Zhu et al., GenImage). Research use only (CC BY-NC-SA 4.0).

One 700 MB zip is downloaded once and cached; only the selected images are
extracted. Usage:

    uv run python src/download_data.py
    uv run python src/download_data.py --generators biggan midjourney adm --train-per-class 300
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "Qwerty0193/genimage-processed"
ZIP_NAME = "processed_images.zip"
META_NAME = "metadata.parquet"

# Folder name -> generator name in the dataset.
GENERATORS = {
    "biggan": "BigGAN",
    "midjourney": "Midjourney",
    "stable_diffusion": "Stable Diffusion V1.5",
    "adm": "ADM",
    "glide": "GLIDE",
    "vqdm": "VQDM",
}

# All six generators in the dataset. The parts train on 1, 3 or 5
# of these; every folder holds the same 400/150 split.
DEFAULT_GENERATORS = [
    "biggan",
    "adm",
    "glide",
    "midjourney",
    "stable_diffusion",
    "vqdm",
]


def member_name(row: dict) -> str:
    """Map a metadata row to its path inside processed_images.zip."""
    label_folder = "nature" if row["label"] == 0 else "ai"
    stem = Path(row["file_path"]).stem
    return f"{row['split']}/{label_folder}/{row['generator']}/{stem}.jpg"


def existing_counts(output: Path, generator: str) -> dict[str, int]:
    return {
        f"{split}/{label}": len(
            list((output / generator / split / label).glob("*.jpg"))
        )
        for split in ("train", "test")
        for label in ("real", "fake")
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default="images", help="output folder")
    parser.add_argument(
        "--generators",
        nargs="+",
        default=DEFAULT_GENERATORS,
        choices=sorted(GENERATORS),
    )
    parser.add_argument("--train-per-class", type=int, default=400)
    parser.add_argument("--test-per-class", type=int, default=150)
    parser.add_argument(
        "--keep-cache", action="store_true", help="keep the 700 MB zip after extraction"
    )
    args = parser.parse_args()

    output = Path(args.out)
    cache = output / ".cache"
    targets = {"train": args.train_per_class, "test": args.test_per_class}

    todo = []
    for name in args.generators:
        counts = existing_counts(output, name)
        if any(
            counts[f"{split}/{label}"] < targets[split]
            for split in targets
            for label in ("real", "fake")
        ):
            todo.append(name)
        else:
            print(f"{name}: already complete, skipping")
    if not todo:
        print(f"nothing to do under {output}/")
        return

    print("downloading metadata ...")
    metadata_path = Path(
        hf_hub_download(REPO, META_NAME, repo_type="dataset", local_dir=str(cache))
    )
    rows = pq.read_table(metadata_path).to_pylist()

    print("downloading image archive (cached after the first run) ...")
    zip_path = Path(
        hf_hub_download(REPO, ZIP_NAME, repo_type="dataset", local_dir=str(cache))
    )

    with zipfile.ZipFile(zip_path) as archive:
        members = set(archive.namelist())
        for name in todo:
            dataset_name = GENERATORS[name]
            print(f"\n{name} ({dataset_name})")
            for split, target in targets.items():
                for label, folder in ((0, "real"), (1, "fake")):
                    candidates = sorted(
                        (
                            row
                            for row in rows
                            if row["generator"] == dataset_name
                            and row["split"] == split
                            and row["label"] == label
                        ),
                        key=lambda row: row["file_path"],
                    )
                    if len(candidates) < target:
                        print(
                            f"  warning: only {len(candidates)} {split}/{folder} images available"
                        )

                    destination = output / name / split / folder
                    destination.mkdir(parents=True, exist_ok=True)
                    for old_file in destination.glob("*.jpg"):
                        old_file.unlink()

                    saved = 0
                    for row in candidates:
                        if saved >= target:
                            break
                        member = member_name(row)
                        if member not in members:
                            continue
                        with archive.open(member) as source:
                            with (destination / f"{folder}_{saved:05d}.jpg").open(
                                "wb"
                            ) as target_file:
                                shutil.copyfileobj(source, target_file)
                        saved += 1
                    print(f"  {split}/{folder}: {saved} images")

    if not args.keep_cache:
        shutil.rmtree(cache, ignore_errors=True)
        print("\nremoved the cached zip")
    else:
        print(f"\nkept the cached zip in {cache}")

    print("\nimages on disk:")
    for name in args.generators:
        counts = existing_counts(output, name)
        summary = "  ".join(f"{key}={value}" for key, value in counts.items())
        print(f"  {name:<18} {summary}")


if __name__ == "__main__":
    main()

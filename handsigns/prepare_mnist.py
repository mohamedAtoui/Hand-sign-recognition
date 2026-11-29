"""Download a small, seeded, public ASL-MNIST subset at an immutable revision."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time
import urllib.request

REPOSITORY = "Voxel51/American-Sign-Language-MNIST"
REVISION = "c0a9f9973390ce7e708557f1c1a27465cce103b8"
BASE_URL = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/"


def download(url, path):
    if path.exists():
        return path.read_bytes()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                content = response.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".partial")
            temporary.write_bytes(content)
            temporary.replace(path)
            return content
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def prepare(
    out, cache, seed=7, train_per_class=40, validation_per_class=10, test_per_class=20
):
    if (out / "source.json").exists():
        raise FileExistsError(
            "prepared data already exists; use a new output directory"
        )
    metadata = download(BASE_URL + "samples.json", cache / "samples.json")
    samples = json.loads(metadata)["samples"]
    labels = sorted({row["ground_truth"]["label"] for row in samples})
    if len(labels) != 24 or "J" in labels or "Z" in labels:
        raise ValueError("unexpected ASL-MNIST class mapping")
    rng = random.Random(seed)
    selected = []
    for label in labels:
        training = [
            row
            for row in samples
            if row["ground_truth"]["label"] == label and "train" in row["tags"]
        ]
        testing = [
            row
            for row in samples
            if row["ground_truth"]["label"] == label and "test" in row["tags"]
        ]
        rng.shuffle(training)
        rng.shuffle(testing)
        if (
            len(training) < train_per_class + validation_per_class
            or len(testing) < test_per_class
        ):
            raise ValueError("requested subset exceeds a class's official partition")
        for split, rows in (
            ("train", training[:train_per_class]),
            (
                "validation",
                training[train_per_class : train_per_class + validation_per_class],
            ),
            ("test", testing[:test_per_class]),
        ):
            for row in rows:
                source_path = row["filepath"]
                selected.append(
                    {
                        "split": split,
                        "label": label,
                        "source_path": source_path,
                        "source_sample_id": row["_id"]["$oid"],
                        "path": str(Path(split) / label / Path(source_path).name),
                    }
                )
    config = {
        "seed": seed,
        "train_per_class": train_per_class,
        "validation_per_class": validation_per_class,
        "test_per_class": test_per_class,
    }
    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "config": config,
        "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
        "labels": labels,
        "selection": selected,
    }
    plan_path = out / "selection.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("existing subset selection differs")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")

    def fetch(row):
        content = download(BASE_URL + row["source_path"], out / row["path"])
        return {**row, "sha256": hashlib.sha256(content).hexdigest()}

    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, record in enumerate(pool.map(fetch, selected), start=1):
            records.append(record)
            if index % 100 == 0:
                print(f"Downloaded {index}/{len(selected)} images", flush=True)
    # No fit has happened; exact split duplicates fail before training.
    hashes = {}
    for row in records:
        previous = hashes.get(row["sha256"])
        if previous is not None and previous != row["split"]:
            raise ValueError("identical image content across selected partitions")
        hashes[row["sha256"]] = row["split"]
    source = {
        **plan,
        "selection": records,
        "original_dataset": "https://www.kaggle.com/datasets/datamunge/sign-language-mnist",
        "dataset_card": f"https://huggingface.co/datasets/{REPOSITORY}/blob/{REVISION}/README.md",
        "split_policy": "Stratified seeded train/validation from official train; test from official test. No signer IDs available.",
        "limitations": "Augmented/related captures may cross partitions; not subject-disjoint. JPEG conversion differs from original CSV pixels.",
    }
    (out / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    print(out / "source.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/asl-mnist-small"))
    parser.add_argument("--cache", type=Path, default=Path("data/download-cache"))
    args = parser.parse_args()
    prepare(args.out, args.cache)


if __name__ == "__main__":
    main()

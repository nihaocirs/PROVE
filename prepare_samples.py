"""Validate a PROVE-Bench export, split three-view frames, and write manifest/label files."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

VIEWS = ("left", "right", "wrist")
REFERENCE_MANIFESTS = (
    ("initial_image", "initial-manifest.jsonl"),
    ("object_reference", "object-reference-manifest.jsonl"),
    ("goal_image", "wm-goal-manifest.jsonl"),
)


def read_manifest(root: Path, name: str) -> dict:
    lines = (root / name).read_text(encoding="utf8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    indexed = {row["episode_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(name)
    return indexed


def fetch_verified(root: Path, item: dict) -> Path:
    path = (root / item["path"]).resolve()
    if root not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="Path to extracted PROVE-Bench directory")
    parser.add_argument("--out", type=Path, default=Path("samples"), help="Output directory")
    parser.add_argument("--limit", type=int, default=3, help="0 selects all six-frame episodes")
    args = parser.parse_args()

    root = args.benchmark.resolve()
    refs = {key: read_manifest(root, filename) for key, filename in REFERENCE_MANIFESTS}
    labels = read_manifest(root, "annotations/human-labels.jsonl")
    rows = read_manifest(root, "final-frames-manifest.jsonl")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    examples = []
    truth = []
    for eid, record in rows.items():
        if len(record["frames"]) != 6:
            continue
        if args.limit and record["native_success"] == (labels[eid]["human_label"] == "SUCCESS"):
            continue

        row = {key: record[key] for key in ("episode_id", "instruction", "task")}
        row.update({key: str(fetch_verified(root, manifest[eid])) for key, manifest in refs.items()})
        row["frames"] = []

        for frame_idx, frame in enumerate(record["frames"]):
            with Image.open(fetch_verified(root, frame)) as image:
                if image.size != (768, 256):
                    raise ValueError(image.size)
                views = {}
                for view_idx, view in enumerate(VIEWS):
                    rel_path = Path(str(len(examples)), f"{frame_idx}-{view}.png")
                    (out / rel_path).parent.mkdir(exist_ok=True)
                    crop_box = (256 * view_idx, 0, 256 * (view_idx + 1), 256)
                    image.crop(crop_box).save(out / rel_path)
                    views[view] = rel_path.as_posix()
            row["frames"].append({"relative_seconds": frame["relative_seconds"], "views": views})

        examples.append(row)
        truth.append({
            "episode_id": eid,
            "label": labels[eid]["human_label"],
            "native_success": record["native_success"],
        })
        if len(examples) == args.limit:
            break

    if not examples:
        raise ValueError("No eligible episodes")

    for name, data in (("manifest", examples), ("labels", truth)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2))
    print("Prepared", len(examples), "episodes")


if __name__ == "__main__":
    main()

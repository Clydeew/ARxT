"""Generate the deterministic RxT views from the supplied source archives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module, util
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch

from utils.val100_data import CVC_DIR, KVARIANT_DIR, author_splits, write_csv

SIZE = (1024, 1024)
RANGES = {"R2T": (1, 2), "R5T": (3, 5), "R10T": (5, 10)}
OPERATORS = {"motion_blur": "Motion-blur", "overexposure": "Overexposure",
             "local_defocus_blur": "defocus-blur", "hue": "Hue", "saturation": "Saturation",
             "contrast": "Contrast", "sharpness": "Sharpness", "brightness": "Brightness",
             "resolution": "Resolution", "jpeg": "JPEG", "jpeg2000": "JPEG2000"}
SIGNED = {"hue", "saturation", "contrast", "brightness"}
MOTION = ((10, 3), (24, 8), (40, 16), (70, 16), (100, 16), (100, 24),
          (120, 24), (120, 30), (150, 30), (200, 40))

def worker_init(upstream):
    global operators, original
    sys.path.insert(0, str(upstream))
    spec = util.spec_from_file_location("_jaspers_rxt_utils", Path(upstream) / "utils.py")
    operators = util.module_from_spec(spec)
    spec.loader.exec_module(operators)
    original = import_module("global_corruptions")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def apply(image, name, level, scratch):
    index = 9 + level if name in SIGNED and level > 0 else 10 + level if name in SIGNED else level - 1
    if name == "motion_blur":
        radius, sigma = MOTION[index]
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        with original.MotionImage(blob=buffer.getvalue()) as wand:
            wand.motion_blur(radius=radius, sigma=sigma, angle=np.random.uniform(-45, 45))
            # Force three channels even when the corrupted image is grayscale.
            raster = cv2.imdecode(np.frombuffer(wand.make_blob(), np.uint8), cv2.IMREAD_COLOR)
        return Image.fromarray(cv2.cvtColor(raster, cv2.COLOR_BGR2RGB))
    if name == "jpeg":
        transforms = (original.JPGcompression(str(scratch / "view.jpg"), index),)
    elif name == "jpeg2000":
        transform = original.JPG2000compression(str(scratch / "view.jp2"), index)
        transform.shape = image.size
        transforms = (transform,)
    else:
        transforms = operators.define_corruption(OPERATORS[name], index)
    for transform in transforms:
        image = transform(image)
    return image.convert("RGB")


def read_pair(archive, row):
    with Image.open(io.BytesIO(archive.read(row["image_member"]))) as source:
        image = source.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
    with Image.open(io.BytesIO(archive.read(row["mask_member"]))) as source:
        mask = source.convert("L").resize(SIZE, Image.Resampling.NEAREST)
    return image, mask.point(lambda pixel: 255 if pixel >= 128 else 0)


def clinicdb_rows(archive_path):
    import csv

    with ZipFile(archive_path) as archive:
        metadata = csv.DictReader(io.StringIO(archive.read("metadata.csv").decode("utf-8-sig")))
        rows = [dict(source_id=r["frame_id"], sequence_id=r["sequence_id"], split="test",
                     image_member=r["png_image_path"], mask_member=r["png_mask_path"]) for r in metadata]
    if len(rows) != 612 or {int(r["source_id"]) for r in rows} != set(range(1, 613)):
        raise ValueError("Expected CVC-ClinicDB archive metadata for frames 1–612")
    if len({row["sequence_id"] for row in rows}) != 29:
        raise ValueError("Expected all 29 CVC-ClinicDB sequences")
    return sorted(rows, key=lambda row: int(row["source_id"]))


def save_pair(image, mask, directory, filename):
    image_path = directory / "images" / filename
    mask_path = directory / "masks" / filename
    image.save(image_path, compress_level=1)
    mask.save(mask_path, compress_level=1)
    return image_path, mask_path


def generate_source(task):
    row, archive_path, clean, augmented, clinicdb = task
    source, split = row["source_id"], row["split"]
    with ZipFile(archive_path) as archive:
        image, mask = read_pair(archive, row)
        if clinicdb:
            clean_image, clean_mask = save_pair(image, mask, clean, f"{source}.png")
        else:
            for kind in ("image", "mask"):
                member = row[f"{kind}_member"]
                (clean / f"{kind}s" / f"{source}.jpg").write_bytes(archive.read(member))
            clean_image = clean / "images" / f"{source}.jpg"
            clean_mask = clean / "masks" / f"{source}.jpg"
    root = augmented.parent if clinicdb else augmented
    metadata = dict(source_id=source, split=split)
    if clinicdb:
        metadata["sequence_id"] = row["sequence_id"]
    clean_record = dict(**metadata, image_path=clean_image.relative_to(root).as_posix(),
                        mask_path=clean_mask.relative_to(root).as_posix()) if clinicdb else None
    records = []
    with tempfile.TemporaryDirectory(prefix="rxt-") as temporary:
        for group, (low, high) in RANGES.items():
            if group == "R10T" and split != "test":
                continue
            for variant in range(1, 6):
                key = f"0:{source}:{variant}" if group == "R10T" else f"0:{group}:{source}:{variant}"
                seed = int.from_bytes(sha256(key.encode()).digest()[:4], "big")
                rng = random.Random(seed)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                view = image.copy()
                corruptions = []
                for name in rng.sample(list(OPERATORS), rng.randint(1, 5)):
                    level = rng.randint(low, high)
                    if name in SIGNED:
                        level *= rng.choice((-1, 1))
                    corruptions.append({"type": name, "level": level})
                    view = apply(view, name, level, Path(temporary))
                if view.size != SIZE or view.mode != "RGB":
                    raise ValueError(f"Unexpected view shape for {source}/{group}/v{variant}")
                folder = augmented / group / f"v{variant}"
                image_path, mask_path = save_pair(view, mask, folder, f"{source}__v{variant:02d}.png")
                records.append(dict(test_set=group, **metadata, variant=variant, corruption_seed=seed,
                                    image_path=image_path.relative_to(root).as_posix(),
                                    mask_path=mask_path.relative_to(root).as_posix(),
                                    corruptions=json.dumps(corruptions),
                                    image_sha256=sha256(image_path.read_bytes()).hexdigest(),
                                    mask_sha256=sha256(mask_path.read_bytes()).hexdigest()))
    return clean_record, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("kvasir", "clinicdb"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--corruption-source", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.data_root.resolve()
    archive = args.archive.resolve(strict=True)
    upstream = args.corruption_source.resolve(strict=True)
    clinicdb = args.dataset == "clinicdb"
    if clinicdb:
        rows = clinicdb_rows(archive)
        root = root / CVC_DIR
        clean, augmented = root / "Clean/test", root / "Augmented"
    else:
        rows = [
            dict(source_id=source, split=split, image_member=f"Kvasir-SEG/images/{source}.jpg",
                 mask_member=f"Kvasir-SEG/masks/{source}.jpg")
            for split, ids in author_splits(root).items() for source in ids
        ]
        clean, augmented = root / "source/Kvasir-SEG", root / KVARIANT_DIR
    if augmented.exists() or clean.exists():
        raise FileExistsError("Use a new data root or move the existing generated data aside")
    for kind in ("images", "masks"):
        (clean / kind).mkdir(parents=True)
    for group in RANGES:
        for variant in range(1, 6):
            for kind in ("images", "masks"):
                (augmented / group / f"v{variant}" / kind).mkdir(parents=True)
    tasks = ((row, archive, clean, augmented, clinicdb) for row in rows)
    clean_records, records = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init, initargs=(upstream,)) as pool:
        for index, (clean_record, variants) in enumerate(pool.map(generate_source, tasks), 1):
            clean_records.append(clean_record)
            records.extend(variants)
            if index == 1 or index % 50 == 0:
                print(f"Generated {index}/{len(rows)} sources", flush=True)
    if clinicdb:
        write_csv(root / "test_manifest.csv", tuple(clean_records[0]), clean_records)
        (root / "test_list.txt").write_text("".join(f"{r['source_id']}.png\n" for r in clean_records))
    target = root if clinicdb else augmented
    write_csv(target / "robustness_manifest.csv", tuple(records[0]), records)
    print(f"Generated {len(records)} corrupted views", flush=True)


if __name__ == "__main__":
    main()

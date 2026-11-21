"""Source-level Kvasir splits and the fixed Val100 sampling protocol."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import random
from pathlib import Path

SEEDS = tuple(range(2222, 2227))
GROUPS = ("Clean", "R2T", "R5T")
TEST_GROUPS = (*GROUPS, "R10T")
EQUAL_PROBABILITIES = (1 / 3,) * len(GROUPS)
SPLIT_SEED = 2222
SPLIT_COUNTS = {"train": 800, "val": 100, "test": 100}
KVARIANT_DIR = "Kvasir_SEG_EMCAD_Split_R2T_R5T"
CVC_DIR = "CVC - CLinicDB_SEG_EMCAD"
FIELDS = ("split", "source_id", "subset", "variant", "image", "mask")
PAIR_FIELDS = FIELDS[1:]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def append_csv(path, rows):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def author_splits(data_root):
    splits = {}
    for split, count in SPLIT_COUNTS.items():
        path = data_root / "author_lists" / f"{split}_list_kvasir.txt"
        sources = [Path(line.strip()).stem for line in path.read_text().splitlines() if line.strip()]
        if len(sources) != count or len(set(sources)) != count:
            raise ValueError(f"Expected {count} distinct source IDs in {path}")
        splits[split] = sorted(sources)
    if len(set().union(*(set(ids) for ids in splits.values()))) != sum(SPLIT_COUNTS.values()):
        raise ValueError("A source ID appears in multiple Kvasir partitions")
    return splits


def audit_seed_tracking(data_root, splits):
    tracking = data_root / KVARIANT_DIR / "tracking/rxt_rebuild_20261118"
    paths = [tracking / f"val_test_seed_{seed}.csv" for seed in SEEDS]
    if not any(path.exists() for path in paths):
        return
    for seed, path in zip(SEEDS, paths):
        rows = read_csv(path)
        if {int(row["seed"]) for row in rows} != {seed}:
            raise ValueError(f"Incorrect seed in {path}")
        for split in ("val", "test"):
            if {row["source_id"] for row in rows if row["split"] == split} != set(splits[split]):
                raise ValueError(f"{split} sources for seed {seed} differ from the author split")


def load_kvasir(data_root):
    data_root = Path(data_root).resolve(strict=True)
    splits = author_splits(data_root)
    audit_seed_tracking(data_root, splits)
    clean = data_root / "source/Kvasir-SEG"
    augmented = data_root / KVARIANT_DIR
    owners = {}
    parts = {}
    for split, sources in splits.items():
        rows = []
        for source in sources:
            variants = [("Clean", "test" if split == "test" else "clean", clean, f"{source}.jpg")]
            groups = TEST_GROUPS if split == "test" else GROUPS
            variants.extend(
                (group, f"v{index}", augmented / group / f"v{index}", f"{source}__v{index:02d}.png")
                for group in groups[1:] for index in range(1, 6)
            )
            for group, variant, folder, name in variants:
                paths = [folder / kind / name for kind in ("images", "masks")]
                for path in paths:
                    resolved = path.resolve(strict=True)
                    if not resolved.is_file() or owners.setdefault(resolved, split) != split:
                        raise ValueError(f"Invalid or shared Kvasir file: {path}")
                rows.append(dict(zip(FIELDS, (split, source, group, variant, *map(str, paths)))))
        parts[split] = rows

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    for rows in parts.values():
        writer.writerows(rows)
    return parts, sha256(stream.getvalue().encode()).hexdigest()


def view_pool(rows):
    pool = defaultdict(lambda: defaultdict(list))
    for row in rows:
        pool[row["source_id"]][row["subset"]].append(row)
    return {
        source: {group: sorted(views, key=lambda row: row["variant"]) for group, views in groups.items()}
        for source, groups in sorted(pool.items())
    }


def sample_views(pool, seed, probabilities=EQUAL_PROBABILITIES):
    rng = random.Random(seed)
    return [
        rng.choice(variants[rng.choices(GROUPS, weights=probabilities, k=1)[0]])
        for variants in pool.values()
    ]


def validation_panel(rows):
    panel = sample_views(view_pool(rows), SPLIT_SEED)
    if len(panel) != SPLIT_COUNTS["val"]:
        raise ValueError("Expected one view per validation source")
    return panel

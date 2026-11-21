"""Score five frozen Val100 checkpoints on CVC-ClinicDB Clean and RxT."""

import argparse
from collections import defaultdict
import logging
from pathlib import Path
import statistics

import torch

from utils.val100_data import SEEDS, TEST_GROUPS, read_csv, write_csv
from utils.val100_engine import bind_emcad, loader, model_b0, score_images

IMAGE_FIELDS = ("seed", "augmentation", "variant", "source_id", "image", "dice", "corruptions")
SEED_FIELDS = ("seed", "augmentation", "variant", "n", "mean_dice")
SUMMARY_FIELDS = ("augmentation", "seeds", "mean_dice", "sd_across_seeds")


def load_clinicdb(root):
    clean = read_csv(root / "test_manifest.csv")
    augmented = read_csv(root / "robustness_manifest.csv")
    sources = {row["source_id"]: row["sequence_id"] for row in clean}
    if len(clean) != 612 or len(sources) != 612 or len(set(sources.values())) != 29:
        raise ValueError("Expected the 612 CVC-ClinicDB frames from 29 sequences")
    conditions = {("Clean", "test"): []}
    conditions.update({(group, f"v{index}"): [] for group in TEST_GROUPS[1:] for index in range(1, 6)})
    for records, is_clean in ((clean, True), (augmented, False)):
        for row in records:
            source = row["source_id"]
            group, variant = ("Clean", "test") if is_clean else (row["test_set"], f"v{row['variant']}")
            if row["split"] != "test" or sources.get(source) != row["sequence_id"] or (group, variant) not in conditions:
                raise ValueError(f"Unexpected CVC-ClinicDB manifest row for {source}")
            folder = root / "Clean/test" if is_clean else root / "Augmented" / group / variant
            image, mask = root / row["image_path"], root / row["mask_path"]
            if (
                image.parent != folder / "images" or mask.parent != folder / "masks"
                or image.name != mask.name or not image.is_file() or not mask.is_file()
            ):
                raise ValueError(f"Invalid test image–mask pair for {source}")
            conditions[group, variant].append(dict(
                source_id=source, subset=group, variant=variant, image=str(image), mask=str(mask),
                corruptions="[]" if is_clean else row["corruptions"],
            ))
    for condition, records in conditions.items():
        if (
            len(records) != 612 or {row["source_id"] for row in records} != sources.keys()
            or len({row["image"] for row in records}) != 612
        ):
            raise ValueError(f"Incomplete or repeated source coverage for {condition}")
        records.sort(key=lambda row: Path(row["image"]).name)
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinicdb-root", type=Path, required=True)
    parser.add_argument("--training-results", type=Path, required=True)
    parser.add_argument("--emcad-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    bind_emcad(args.emcad_source)
    completed = read_csv(args.training_results / "csv/test_by_seed.csv")
    if len(completed) != len(SEEDS) or {int(row["seed"]) for row in completed} != set(SEEDS):
        raise ValueError("Expected five completed training seeds")
    root = args.clinicdb_root.resolve(strict=True)
    conditions = load_clinicdb(root)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    log = logging.FileHandler(args.output / "inference.log")
    log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(log)
    out_csv = args.output / "csv"
    by_group = defaultdict(list)
    means = []
    model = model_b0().cuda()
    for seed in SEEDS:
        checkpoint = args.training_results / "runs" / f"seed_{seed}" / "best.pth"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        for (group, variant), records in conditions.items():
            batches = loader(records, seed, batch_size=8)
            scores = []
            predictions = args.output / "predictions" / str(seed)
            for row, dice, _, _ in score_images(model, batches, clinicdb=True, prediction_root=predictions):
                scores.append(dice)
                by_group[group].append(dict(
                    seed=seed, augmentation=group, variant=variant, source_id=row["source_id"],
                    image=Path(row["image"]).name, dice=dice, corruptions=row["corruptions"],
                ))
            means.append(dict(seed=seed, augmentation=group, variant=variant,
                              n=len(scores), mean_dice=statistics.mean(scores)))
            if variant == "v5":
                pooled = [r["dice"] for r in by_group[group] if r["seed"] == seed]
                means.append(dict(seed=seed, augmentation=group, variant="all",
                                  n=len(pooled), mean_dice=statistics.mean(pooled)))
            write_csv(out_csv / f"dice_per_image_{group.lower()}.csv", IMAGE_FIELDS, by_group[group])
            write_csv(out_csv / "dice_mean_by_seed.csv", SEED_FIELDS, means)
            logging.info("DONE seed=%d condition=%s/%s n=%d dice=%.6f",
                         seed, group, variant, len(scores), statistics.mean(scores))

    summary = []
    for group in TEST_GROUPS:
        values = [row["mean_dice"] for row in means
                  if row["augmentation"] == group and row["variant"] in ("test", "all")]
        summary.append(dict(augmentation=group, seeds=len(values), mean_dice=statistics.mean(values),
                            sd_across_seeds=statistics.stdev(values)))
    write_csv(out_csv / "dice_mean_across_seeds.csv", SUMMARY_FIELDS, summary)
    logging.info("ALL_SEEDS_COMPLETE rows=%d", sum(len(rows) for rows in by_group.values()))


if __name__ == "__main__":
    main()

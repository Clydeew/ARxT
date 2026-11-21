"""Shared EMCAD-B0 training and Val100 checkpoint selection."""

import argparse
from collections import Counter
from hashlib import sha256
import logging
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .val100_data import (
    GROUPS, PAIR_FIELDS, SEEDS, SPLIT_SEED, append_csv, load_kvasir, sample_views,
    validation_panel, view_pool, write_csv, write_json,
)
from .val100_engine import (
    BATCH_SIZE, SCALES, SIZE, WEIGHT_SHA256, bind_emcad, fit_batch, initialized_model, loader,
    score_kvasir, seed_all,
)

EPOCHS = 200
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-6


def train_epoch(model, optimizer, pool, seed, epoch, sampler, schedule, tracker=None):
    probabilities = sampler.probabilities if sampler else schedule(epoch, EPOCHS)
    selected = sample_views(pool, (seed << 32) + epoch, probabilities)
    batches = loader(selected, seed * 1000 + epoch, shuffle=True)
    counts = Counter(row["subset"] for row in selected)
    logging.info("SAMPLING seed=%d epoch=%d probabilities=%s counts=%s",
                 seed, epoch, dict(zip(GROUPS, probabilities)), dict(counts))

    ledger = []
    losses = {group: [] for group in GROUPS}
    total_loss = 0.0
    model.train()
    for step, (images, masks, indices) in enumerate(batches, 1):
        objective, feedback = fit_batch(model, optimizer, images, masks, sampler is not None)
        total_loss += objective * len(indices)
        for position, index in enumerate(indices.tolist()):
            row = selected[index]
            record = {"seed": seed, "epoch": epoch, "step": step, "position": len(ledger),
                      **{key: row[key] for key in PAIR_FIELDS}}
            if feedback is not None:
                value = feedback[position]
                losses[row["subset"]].append(value)
                record["structure_loss"] = value
            ledger.append(record)
        if step == 1 or step % 10 == 0 or step == len(batches):
            logging.info("TRAIN seed=%d epoch=%d/%d step=%d/%d loss=%.5f",
                         seed, epoch, EPOCHS, step, len(batches), objective)

    if len(ledger) != 800 or len({row["source_id"] for row in ledger}) != 800:
        raise ValueError("An epoch must visit one view per training source")
    if tracker is not None:
        append_csv(tracker / f"train_samples_seed_{seed}.csv", ledger)

    metrics = {"train/loss": total_loss / len(selected)}
    progress = None
    if sampler is not None:
        progress = sampler.update({group: float(np.mean(values)) for group, values in losses.items() if values})
        upcoming = sampler.probabilities
    else:
        upcoming = schedule(min(epoch + 1, EPOCHS), EPOCHS)
    for group, probability, next_probability in zip(GROUPS, probabilities, upcoming):
        metrics[f"sampler/{group}/count"] = counts[group]
        metrics[f"sampler/{group}/probability"] = probability
        metrics[f"sampler/{group}/next_probability"] = next_probability
        if sampler is not None:
            values = losses[group]
            metrics[f"sampler/{group}/mean_loss"] = float(np.mean(values)) if values else None
            older, recent, gain = progress[group] if progress is not None else (None, None, None)
            metrics[f"sampler/{group}/older_window_mean"] = older
            metrics[f"sampler/{group}/recent_window_mean"] = recent
            metrics[f"sampler/{group}/progress"] = gain
    return metrics


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run_seed(args, seed, parts, pool, panel, tracker, config, run, *, schedule, sampler_type):
    seed_all(seed)
    model, parameters = initialized_model(args.encoder_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=ETA_MIN)
    sampler = sampler_type() if sampler_type is not None else None
    if args.check:
        probabilities = sampler.probabilities if sampler else schedule(1, EPOCHS)
        selected = sample_views(pool, (seed << 32) + 1, probabilities)
        batches = loader(selected, seed * 1000 + 1, shuffle=True)
        images, masks, _ = next(iter(batches))
        model.train()
        fit_batch(model, optimizer, images, masks, sampler is not None)
        scheduler.step()
        metrics, _ = score_kvasir(model, loader(panel, seed))
        logging.info("PREFLIGHT_PASS parameters=%d validation_views=%d pooled_dice=%.6f",
                     parameters, len(panel), metrics["dice"])
        return

    run.summary["model_parameters"] = parameters
    directory = args.output / "runs" / f"seed_{seed}"
    directory.mkdir(parents=True)
    validation = loader(panel, seed)
    best, best_epoch = -1.0, 0
    start = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        lr = optimizer.param_groups[0]["lr"]
        training = train_epoch(model, optimizer, pool, seed, epoch, sampler, schedule, tracker)
        metrics, _ = score_kvasir(model, validation)
        dice = metrics["dice"]
        if not np.isfinite(dice):
            raise ValueError("Non-finite validation Dice")
        if dice > best:
            best, best_epoch = dice, epoch
            save_checkpoint(directory / "best.pth", model.state_dict())
        scheduler.step()
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                          scheduler=scheduler.state_dict(), epoch=epoch, seed=seed,
                          best_val_dice=best, best_epoch=best_epoch, config=config)
        if sampler is not None:
            checkpoint.update(sampler_history=sampler.history, next_probabilities=sampler.probabilities)
        save_checkpoint(directory / "last.pth", checkpoint)
        row = {"epoch": epoch, **training, "train/lr": lr, "val/dice": dice,
               "val/iou": metrics["iou"], "best/val_dice": best, "best/epoch": best_epoch}
        append_csv(tracker / f"metrics_seed_{seed}.csv", [{"seed": seed, **row}])
        run.log({key: value for key, value in row.items() if value is not None}, step=epoch)
        logging.info("EPOCH_COMPLETE seed=%d epoch=%d pooled_val_dice=%.5f", seed, epoch, dice)

    model.load_state_dict(torch.load(directory / "best.pth", map_location="cuda", weights_only=True))
    scores, records = score_kvasir(model, loader(parts["test"], seed), directory / "predictions")
    append_csv(tracker / f"test_per_image_seed_{seed}.csv", [{"seed": seed, **row} for row in records])
    scores = {f"test/{name}": score for name, score in scores.items()}
    result = dict(seed=seed, best_epoch=best_epoch, best_val_dice=best, **scores,
                  seconds=time.monotonic() - start, wandb_url=run.url)
    run.log(scores, step=EPOCHS + 1)
    run.summary.update(result)
    write_json(directory / "final_results.json", result)
    logging.info("SEED_COMPLETE seed=%d best_epoch=%d pooled_val_dice=%.5f", seed, best_epoch, best)
    return result


def main(method, project, description, *, schedule=None, sampler_type=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--emcad-source", type=Path, required=True)
    parser.add_argument("--encoder-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="disabled")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check and args.output is None:
        parser.error("--output is required for training")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(8)
    cv2.setNumThreads(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    bind_emcad(args.emcad_source)
    if sha256(args.encoder_weights.read_bytes()).hexdigest() != WEIGHT_SHA256:
        raise ValueError("Expected the ImageNet PVT-v2 B0 checkpoint used for Val100")
    parts, digest = load_kvasir(args.data_root)
    pool = view_pool(parts["train"])
    panel = validation_panel(parts["val"])
    config = dict(method=method, seeds=SEEDS, epochs=EPOCHS, input_resolution=[SIZE, SIZE],
                  batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                  cosine_eta_min=ETA_MIN, multi_scale_rates=SCALES, manifest_sha256=digest,
                  validation_panel_seed=SPLIT_SEED, validation_panel_counts=dict(Counter(r["subset"] for r in panel)),
                  validation_metric="Pooled mean Dice over 100 fixed views")
    if sampler_type is not None:
        config.update(sampler_type.config)
    logging.info("DATA_READY manifest_sha256=%s validation_panel=%s", digest, config["validation_panel_counts"])
    if args.check:
        run_seed(args, SEEDS[0], parts, pool, panel, None, config, None,
                 schedule=schedule, sampler_type=sampler_type)
        return

    import wandb

    args.output = args.output.resolve()
    tracker = args.output / "csv"
    tracker.mkdir(parents=True, exist_ok=False)
    log = logging.FileHandler(args.output / "training.log")
    log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(log)
    write_json(args.output / "config.json", config)
    write_csv(tracker / "validation_panel.csv", PAIR_FIELDS, [{key: row[key] for key in PAIR_FIELDS} for row in panel])
    records = []
    for seed in SEEDS:
        with wandb.init(project=project, group="five-seed-val100", name=f"{method}-seed-{seed}",
                        config={**config, "seed": seed}, mode=args.wandb_mode, dir=str(args.output),
                        save_code=False) as run:
            result = run_seed(args, seed, parts, pool, panel, tracker, config, run,
                              schedule=schedule, sampler_type=sampler_type)
        records.append(result)
        append_csv(tracker / "test_by_seed.csv", [result])
    summary = [
        dict(metric=key, mean=float(np.mean([r[key] for r in records])),
             std=float(np.std([r[key] for r in records], ddof=1)))
        for key in records[0] if key.startswith("test/")
    ]
    append_csv(tracker / "test_summary.csv", summary)
    logging.info("ALL_SEEDS_COMPLETE seeds=%s", list(SEEDS))

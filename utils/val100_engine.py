"""EMCAD-B0 training and binary mask evaluation."""

from collections import defaultdict
import inspect
import random
from pathlib import Path
import sys

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SIZE = 352
BATCH_SIZE = 16
SCALES = (0.75, 1.0, 1.25)
WEIGHT_SHA256 = "fbb931ad59ab4d64e3f4370991326803e3af882fcaa877b81550d368d1fbab1f"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def foreground(mask):
    return mask > 20 if mask.max() > 127 else mask >= 1


class ImagePairs(Dataset):
    def __init__(self, rows, seed):
        self.rows, self.seed = rows, seed
        options = {"seed": seed} if "seed" in inspect.signature(A.Compose).parameters else {}
        self.transform = A.Compose([
            A.Resize(SIZE, SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ], **options)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = cv2.imread(row["image"], cv2.IMREAD_COLOR)
        mask = cv2.imread(row["mask"], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise ValueError(f"Unreadable image–mask pair: {row['image']}")
        sample = self.transform(image=cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask=mask)
        return sample["image"], foreground(sample["mask"]).float().unsqueeze(0), index


def seed_loader_worker(_):
    dataset = torch.utils.data.get_worker_info().dataset
    random.seed(dataset.seed)
    np.random.seed(dataset.seed)
    torch.manual_seed(dataset.seed)
    if hasattr(dataset.transform, "set_random_seed"):
        dataset.transform.set_random_seed(dataset.seed)


def loader(rows, seed, *, shuffle=False, batch_size=BATCH_SIZE):
    return DataLoader(
        ImagePairs(rows, seed), batch_size=batch_size, shuffle=shuffle, num_workers=4,
        pin_memory=True, generator=torch.Generator().manual_seed(seed),
        worker_init_fn=seed_loader_worker,
    )


def model_b0():
    from lib.networks import EMCADNet

    return EMCADNet(
        num_classes=1, encoder="pvt_v2_b0", kernel_sizes=[1, 3, 5],
        expansion_factor=2, dw_parallel=True, add=True, lgag_ks=3, activation="relu6",
        pretrain=False,
    )


def bind_emcad(source):
    source = source.resolve(strict=True)
    if not (source / "lib/networks.py").is_file():
        raise ValueError(f"Expected the EMCAD implementation at {source}")
    sys.path.insert(0, str(source))


def initialized_model(encoder_weights):
    model = model_b0()
    state = torch.load(encoder_weights, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    expected = model.backbone.state_dict()
    model.backbone.load_state_dict({key: state[key] for key in expected}, strict=True)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != 3_916_795:
        raise ValueError(f"Unexpected PVT-EMCAD-B0 parameter count: {parameters}")
    return model.cuda(), parameters


def structure_terms(logits, mask, weights, weight_sum):
    bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    weighted_bce = (weights * bce).sum((2, 3)) / weight_sum
    probability = logits.sigmoid()
    intersection = (probability * mask * weights).sum((2, 3))
    union = ((probability + mask) * weights).sum((2, 3))
    return weighted_bce + 1 - (intersection + 1) / (union - intersection + 1)


def structure_loss(logits, mask):
    weights = 1 + 5 * (F.avg_pool2d(mask, 31, 1, 15) - mask).abs()
    return structure_terms(logits, mask, weights, weights.sum((2, 3))).mean()


def fit_batch(model, optimizer, images, masks, collect_feedback):
    images = images.cuda(non_blocking=True)
    masks = masks.cuda(non_blocking=True)
    for scale in SCALES:
        size = round(SIZE * scale / 32) * 32
        x = images if scale == 1 else F.interpolate(images, (size, size), mode="bilinear", align_corners=True)
        y = masks if scale == 1 else F.interpolate(masks, (size, size), mode="nearest")
        optimizer.zero_grad(set_to_none=True)
        outputs = model(x)
        heads = (*outputs, sum(outputs))
        if collect_feedback and scale == 1:
            weights = 1 + 5 * (F.avg_pool2d(y, 31, 1, 15) - y).abs()
            weight_sum = weights.sum((2, 3))
            terms = [structure_terms(head, y, weights, weight_sum) for head in heads]
            objective = sum(value.mean() for value in terms)
            feedback = sum(value.detach() for value in terms).flatten()
        else:
            objective = sum(structure_loss(head, y) for head in heads)
        if not torch.isfinite(objective):
            raise RuntimeError(f"Non-finite segmentation loss at scale {scale}")
        objective.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), 0.5)
        optimizer.step()
        if scale == 1:
            unit_loss = float(objective.detach())
    return unit_loss, feedback.cpu().tolist() if collect_feedback else None


@torch.no_grad()
def score_images(model, batches, *, clinicdb=False, prediction_root=None):
    """Score the final head using the dataset-specific reference mask path."""
    model.eval()
    for images, resized_masks, indices in batches:
        logits = model(images.cuda(non_blocking=True))[-1]
        for position, index in enumerate(indices.tolist()):
            row = batches.dataset.rows[index]
            native_mask = cv2.imread(row["mask"], cv2.IMREAD_GRAYSCALE)
            if clinicdb:
                # The CVC protocol upsamples the binary 352-pixel reference mask.
                target = F.interpolate(
                    resized_masks[position:position + 1].cuda(), native_mask.shape, mode="nearest",
                ).squeeze() >= 0.2
            else:
                target = torch.from_numpy(foreground(native_mask)).cuda()
            probability = F.interpolate(
                logits[position:position + 1], native_mask.shape, mode="bilinear", align_corners=False,
            ).sigmoid().squeeze()
            probability = (probability - probability.min()) / (probability.max() - probability.min() + 1e-8)
            predicted = (probability >= 0.5).float()
            target = target.float()
            intersection = (predicted * target).sum()
            combined = predicted.sum() + target.sum()
            dice = float((2 * intersection + 1e-6) / (combined + 1e-6))
            iou = float((intersection + 1e-6) / (combined - intersection + 1e-6))

            destination = None
            if prediction_root is not None:
                destination = prediction_root / row["subset"] / row["variant"] / (Path(row["image"]).stem + ".png")
                destination.parent.mkdir(parents=True, exist_ok=True)
                mask = (predicted.cpu().numpy() * 255).astype(np.uint8)
                if not cv2.imwrite(str(destination), mask):
                    raise OSError(f"Could not write {destination}")
            yield row, dice, iou, destination


def score_kvasir(model, batches, prediction_root=None):
    values = defaultdict(list)
    records = []
    for row, dice, iou, destination in score_images(model, batches, prediction_root=prediction_root):
        group = row["subset"]
        for metric, score in (("dice", dice), ("iou", iou)):
            values[metric].append(score)
            values[f"{group}/{metric}"].append(score)
        if destination is not None:
            records.append(dict(
                augmentation=group, variant=row["variant"], source_id=row["source_id"],
                image=row["image"], dice=dice, iou=iou, prediction_path=str(destination),
            ))
    return {metric: float(np.mean(scores)) for metric, scores in values.items()}, records

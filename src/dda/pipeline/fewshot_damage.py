"""Few-shot fine-tune of the damage model on one labelled area. `strict_head=True` (default)
freezes decoder + pyramid + fusion; only the two classifier heads train."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import rasterio
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import BinaryJaccardIndex, MulticlassF1Score

from dda.config import DINOV3_MEAN, DINOV3_STD, N_DAMAGE_CLASSES, load_config, normalize_damage_value
from dda.infer import resolve_ckpt
from dda.losses import IGNORE_INDEX
from dda.model import DinoV3DamageLit, damage_scores, load_damage_checkpoint, update_damage_metrics
from dda.pipeline.hub_utils import enable_offline_torch_hub_fallback

log = logging.getLogger(__name__)

TINY_DATASET_WARN_THRESHOLD = 20
MIN_PRE_COVERAGE_PCT = 90


@dataclass(frozen=True)
class FewshotDamageResult:
    n_train: int
    n_val: int
    monitor: str
    pretrained_score: float
    finetuned_score: float
    delta: float
    best_ckpt: Path
    output_dir: Path
    strict_head: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_train": self.n_train,
            "n_val": self.n_val,
            "monitor": self.monitor,
            "pretrained_score": self.pretrained_score,
            "finetuned_score": self.finetuned_score,
            "delta": self.delta,
            "best_ckpt": str(self.best_ckpt),
            "output_dir": str(self.output_dir),
            "strict_head": self.strict_head,
        }


def _read_labels(labels_geojson: Path) -> list[tuple[Any, int]]:
    import geopandas as gpd

    gdf = gpd.read_file(labels_geojson)
    if "damage" not in gdf.columns:
        raise ValueError(
            f"labels {labels_geojson} must have a `damage` column with values in "
            f"{{1,2,3,4}} or string names (no-damage/minor-damage/major-damage/destroyed)."
        )
    return [(row.geometry, normalize_damage_value(row.damage)) for row in gdf.itertuples()]


def _chip_area(
    pre_raster: Path,
    post_raster: Path,
    labels_geojson: Path,
    tile_size: int,
    stride: int,
) -> list[dict[str, Any]]:
    """Emit one dict per window that has a labelled building and enough pre coverage.

    Pre-coverage gate keeps siamese change from firing on empty pre tiles.
    """
    import geopandas as gpd

    labels = _read_labels(labels_geojson)
    with rasterio.open(post_raster) as post:
        height, width = post.height, post.width
        post_transform = post.transform
        post_crs = post.crs

        gdf = gpd.read_file(labels_geojson).to_crs(post_crs)
        shapes = [(g, code) for g, (_, code) in zip(gdf.geometry, labels, strict=True)]
        damage_raster = rasterize(
            shapes=shapes,
            out_shape=(height, width),
            transform=post_transform,
            fill=0,
            dtype="uint8",
        )
        log.info(
            "fewshot damage: rasterized %d labels into %dx%d damage raster (%s)",
            len(labels),
            height,
            width,
            {c: int((damage_raster == c).sum()) for c in [1, 2, 3, 4]},
        )

        chips: list[dict[str, Any]] = []
        with (
            rasterio.open(pre_raster) as pre_src,
            WarpedVRT(
                pre_src,
                crs=post_crs,
                transform=post_transform,
                width=width,
                height=height,
                resampling=Resampling.cubic,
            ) as pre_vrt,
        ):
            for y in range(0, height - tile_size + 1, stride):
                for x in range(0, width - tile_size + 1, stride):
                    dmg = damage_raster[y : y + tile_size, x : x + tile_size]
                    if int((dmg > 0).sum()) == 0:
                        continue
                    win = Window(x, y, tile_size, tile_size)  # ty: ignore[too-many-positional-arguments]
                    pre_tile = pre_vrt.read([1, 2, 3], window=win).astype(np.uint8)
                    if (pre_tile > 0).any(axis=0).mean() * 100 < MIN_PRE_COVERAGE_PCT:
                        continue
                    post_tile = post.read([1, 2, 3], window=win).astype(np.uint8)
                    chips.append({"post": post_tile, "pre": pre_tile, "damage": dmg.copy()})
    log.info("fewshot damage: kept %d chips (tile=%d, stride=%d)", len(chips), tile_size, stride)
    return chips


class _ChipDataset(Dataset):
    _MEAN = torch.tensor(DINOV3_MEAN, dtype=torch.float32).view(3, 1, 1)
    _STD = torch.tensor(DINOV3_STD, dtype=torch.float32).view(3, 1, 1)

    def __init__(self, items: list[dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:  # ty: ignore[invalid-method-override]
        it = self.items[i]
        post_t = ((torch.from_numpy(it["post"]).float() / 255.0) - self._MEAN) / self._STD
        pre_t = ((torch.from_numpy(it["pre"]).float() / 255.0) - self._MEAN) / self._STD
        dmg_np = it["damage"].astype(np.int64)
        damage = torch.full(dmg_np.shape, IGNORE_INDEX, dtype=torch.long)
        building = (dmg_np >= 1) & (dmg_np <= 4)
        damage[torch.from_numpy(building)] = torch.from_numpy(dmg_np[building] - 1)
        build_mask = torch.from_numpy(building.astype(np.float32))
        return {"post": post_t, "pre": pre_t, "damage": damage, "build_mask": build_mask}


def _split_windows(
    chips: list[dict[str, Any]], val_frac: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(chips))
    n_val = max(1, int(len(chips) * val_frac))
    val_items = [chips[i] for i in perm[:n_val]]
    train_items = [chips[i] for i in perm[n_val:]]
    return train_items, val_items


def _apply_strict_head_freeze(model: DinoV3DamageLit) -> tuple[int, int]:
    """Freeze pyramid + decoder + fusion so only loc_head + dmg_head remain trainable."""
    net = model.net
    for module in (net.decoder, net.pyramid):
        for p in module.parameters():
            p.requires_grad = False
    if net.fusion is not None:
        for p in net.fusion.parameters():
            p.requires_grad = False
    n_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in net.parameters() if not p.requires_grad)
    return n_trainable, n_frozen


def _load_damage_model(cfg, ckpt: Path | None) -> DinoV3DamageLit:
    """The damage model from `ckpt`, or the pinned pretrained checkpoint, with its frozen encoder."""
    enable_offline_torch_hub_fallback()
    pretrained_ckpt = str(ckpt) if ckpt else resolve_ckpt(cfg, None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_damage_checkpoint(pretrained_ckpt, cfg, device)


def evaluate_damage_windows(
    windows: list[dict[str, Any]], ckpt: Path | None = None, batch_size: int = 2
) -> dict[str, float]:
    """Damage macro and harmonic F1 over the scored classes, destroyed F1 and localization IoU of `ckpt` on
    `windows`."""
    model = _load_damage_model(load_config(None), ckpt)
    loader = DataLoader(_ChipDataset(windows), batch_size=min(batch_size, len(windows)), num_workers=0)
    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        inference_mode=False,
    )
    metrics = trainer.validate(model, dataloaders=loader, verbose=False)[0]
    return {
        name: float(metrics[f"val/{name}"]) for name in ("dmg_macro_f1", "dmg_f1", "destroyed_f1", "loc_iou")
    }


def damage_window_counts(
    windows: list[dict[str, Any]], ckpt: Path | None = None, batch_size: int = 2
) -> list[dict[str, int]]:
    """Per window, the pixel counts `evaluate_damage_windows` scores; sum for `damage_scores_from_counts`."""
    model = _load_damage_model(load_config(None), ckpt).eval()
    loc_iou = BinaryJaccardIndex().to(model.device)
    dmg_f1 = MulticlassF1Score(num_classes=N_DAMAGE_CLASSES, average=None).to(model.device)
    counts = []
    loader = DataLoader(_ChipDataset(windows), batch_size=min(batch_size, len(windows)), num_workers=0)
    with torch.no_grad():
        for loaded in loader:
            batch = {key: value.to(model.device) for key, value in loaded.items()}
            _, loc_logit, dmg_logits = model._step(batch)
            for i in range(len(loc_logit)):
                loc_iou.reset()
                dmg_f1.reset()
                window = {key: value[i : i + 1] for key, value in batch.items()}
                update_damage_metrics(loc_iou, dmg_f1, loc_logit[i : i + 1], dmg_logits[i : i + 1], window)
                confmat = loc_iou.confmat.tolist()  # rows are labels, columns predictions
                found = {"loc_tp": confmat[1][1], "loc_fp": confmat[0][1], "loc_fn": confmat[1][0]}
                for kind in ("tp", "fp", "fn"):
                    found |= {f"{kind}_{grade}": n for grade, n in enumerate(getattr(dmg_f1, kind).tolist())}
                counts.append(found)
    return counts


def damage_scores_from_counts(counts: Mapping[str, float]) -> dict[str, float]:
    """`evaluate_damage_windows` scores from summed `damage_window_counts`; ValueError without buildings."""

    def safe_divide(num: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
        return torch.where(denom != 0, num / denom, torch.zeros(()))

    tp, fp, fn = (
        torch.tensor([int(counts[f"{kind}_{grade}"]) for grade in range(N_DAMAGE_CLASSES)])
        for kind in ("tp", "fp", "fn")
    )
    # torchmetrics' float32 F1 and IoU arithmetic, 0 on an empty denominator.
    per_class = safe_divide(2.0 * tp, 2.0 * tp + 1.0 * fn + fp)
    loc_tp, loc_fp, loc_fn = (
        torch.tensor(int(counts[key])).float() for key in ("loc_tp", "loc_fp", "loc_fn")
    )
    scores = damage_scores(per_class, (tp + fp + fn) > 0)
    return {
        **{name: float(value) for name, value in scores.items()},
        "loc_iou": float(safe_divide(loc_tp, loc_fp + loc_fn + loc_tp)),
    }


def fit_damage(
    pre_raster: Path,
    post_raster: Path,
    labels_geojson: Path,
    out_dir: Path,
    ckpt: Path | None = None,
    epochs: int = 10,
    lr: float = 1e-4,
    tile_size: int = 512,
    stride: int = 384,
    val_frac: float = 0.3,
    patience: int = 3,
    batch_size: int = 2,
    strict_head: bool = True,
    seed: int = 42,
) -> FewshotDamageResult:
    """Fit the damage model to one area's labelled buildings.

    `strict_head=True` (default) is the real few-shot regime: only loc_head + dmg_head train.
    Labels GeoJSON must have a `damage` column with xBD integers 1..4 or string names.
    """
    pre_raster = Path(pre_raster).resolve()
    post_raster = Path(post_raster).resolve()
    labels_geojson = Path(labels_geojson).resolve()
    out_dir = Path(out_dir).resolve()
    for p in (pre_raster, post_raster, labels_geojson):
        if not p.exists():
            raise FileNotFoundError(str(p))
    out_dir.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(seed, workers=True)
    chips = _chip_area(pre_raster, post_raster, labels_geojson, tile_size, stride)
    if not chips:
        raise RuntimeError(
            "no valid chips: no window contained a labelled building with sufficient pre coverage"
        )
    if len(chips) < TINY_DATASET_WARN_THRESHOLD and not strict_head:
        log.warning(
            "fewshot damage: only %d chips and strict_head=False; the trainable decoder+heads "
            "surface will likely overfit. Pass strict_head=True (default) or supply more labels.",
            len(chips),
        )

    train_windows, val_windows = _split_windows(chips, val_frac=val_frac, seed=seed)
    log.info("fewshot damage: split %d train / %d val", len(train_windows), len(val_windows))
    return fit_damage_windows(
        train_windows,
        val_windows,
        out_dir,
        ckpt=ckpt,
        epochs=epochs,
        lr=lr,
        patience=patience,
        batch_size=batch_size,
        strict_head=strict_head,
        seed=seed,
    )


def fit_damage_windows(
    train_windows: list[dict[str, Any]],
    val_windows: list[dict[str, Any]],
    out_dir: Path,
    ckpt: Path | None = None,
    epochs: int = 10,
    lr: float = 1e-4,
    patience: int = 3,
    batch_size: int = 2,
    strict_head: bool = True,
    seed: int = 42,
    monitor: str = "dmg_macro_f1",
) -> FewshotDamageResult:
    """Fit on caller-split windows: `post` and `pre` are (3, H, W) uint8, `damage` is (H, W) uint8
    with 0 for background and xBD codes 1..4 inside buildings. The validation `monitor` score picks
    the checkpoint and stops training; `delta` compares the best and pretrained checkpoints, both scored
    at full precision."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(seed, workers=True)
    train_ds, val_ds = _ChipDataset(train_windows), _ChipDataset(val_windows)
    if len(train_ds) < 2 or len(val_ds) < 2:
        raise RuntimeError(
            f"fewshot damage needs at least 2 train + 2 val chips (BatchNorm collapses on "
            f"single-sample batches); got {len(train_ds)} train / {len(val_ds)} val. "
            "Reduce --tile-size / --stride to yield more chips, or supply more labels."
        )

    cfg = load_config(None)
    model = _load_damage_model(cfg, ckpt)
    model.lr = lr

    if strict_head:
        n_train_p, n_frozen_p = _apply_strict_head_freeze(model)
        log.info(
            "fewshot damage: strict_head=True; %.1fM trainable / %.1fM frozen params",
            n_train_p / 1e6,
            n_frozen_p / 1e6,
        )
    else:
        n_train_p = sum(p.numel() for p in model.net.parameters() if p.requires_grad)
        log.info(
            "fewshot damage: strict_head=False; %.1fM trainable params (decoder + heads)",
            n_train_p / 1e6,
        )

    train_bs = min(batch_size, len(train_ds))
    val_bs = min(batch_size, len(val_ds))
    train_loader = DataLoader(train_ds, batch_size=train_bs, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, num_workers=0)

    baseline_trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        inference_mode=False,
    )
    pre_metrics = baseline_trainer.validate(model, dataloaders=val_loader, verbose=False)[0]
    pre_score = float(pre_metrics[f"val/{monitor}"])

    ckpt_cb = ModelCheckpoint(
        dirpath=out_dir / "ckpts",
        filename=f"ft-{{epoch:02d}}-{{val/{monitor}:.4f}}",
        monitor=f"val/{monitor}",
        mode="max",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )
    early = EarlyStopping(monitor=f"val/{monitor}", mode="max", patience=patience)
    trainer = pl.Trainer(
        max_epochs=epochs,
        precision="32" if not torch.cuda.is_available() else cfg.precision,
        accelerator="auto",
        devices=1,
        gradient_clip_val=cfg.grad_clip,
        callbacks=[ckpt_cb, early],
        logger=CSVLogger(save_dir=str(out_dir), name="lightning"),
        log_every_n_steps=1,
        default_root_dir=str(out_dir),
        inference_mode=False,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    post_metrics = baseline_trainer.validate(
        model, dataloaders=val_loader, ckpt_path=ckpt_cb.best_model_path, verbose=False
    )[0]
    post_score = float(post_metrics[f"val/{monitor}"])
    delta = post_score - pre_score
    if delta < 0:
        log.warning(
            "fewshot damage: val %s regressed by %.4f (pre=%.4f, post=%.4f). "
            "Overfit signal: prefer the pretrained checkpoint over this fine-tuned one.",
            monitor,
            delta,
            pre_score,
            post_score,
        )
    return FewshotDamageResult(
        n_train=len(train_ds),
        n_val=len(val_ds),
        monitor=monitor,
        pretrained_score=pre_score,
        finetuned_score=post_score,
        delta=delta,
        best_ckpt=Path(ckpt_cb.best_model_path),
        output_dir=out_dir,
        strict_head=strict_head,
    )

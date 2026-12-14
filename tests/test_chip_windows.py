import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import from_bounds
from shapely.geometry import box

from dda.config import load_config
from dda.pipeline.chip_windows import area_inputs, parse_chip_name, windows_from_chips

ZOOM = 18
CHIP = 256
X, Y = 193232, 109610
CFG = load_config(None)


def _write_chip(
    directory: Path, x: int, y: int, seed: int, size: int = CHIP, zoom: int = ZOOM, blank: bool = False
) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    west, south, east, north = mercantile.bounds(x, y, zoom)
    name = f"OAM-{x}-{y}-{zoom}.tif"
    rng = np.random.default_rng(seed)
    pixels = rng.integers(40, 220, size=(3, size, size), dtype=np.uint8)
    with rasterio.open(
        directory / name,
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_bounds(west, south, east, north, size, size),
    ) as dst:
        dst.write(np.zeros_like(pixels) if blank else pixels)
    return name


def _tile_center_square(x: int, y: int, fraction: float = 0.2):
    west, south, east, north = mercantile.bounds(x, y, ZOOM)
    cx, cy = (west + east) / 2, (south + north) / 2
    half_w, half_h = (east - west) * fraction / 2, (north - south) * fraction / 2
    return box(cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def _labels(rows: Sequence[tuple[object, object]]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"damage": [damage for _, damage in rows]}, geometry=[g for g, _ in rows], crs="EPSG:4326"
    )


def test_parse_chip_name_reads_tile_coordinates():
    assert parse_chip_name("OAM-101-200-18.tif") == (101, 200, 18)
    with pytest.raises(ValueError, match="does not match"):
        parse_chip_name("tile_101_200.tif")


def test_windows_keep_only_labelled_blocks_with_labels_on_the_right_tile(tmp_path):
    tiles = [(X, Y), (X + 1, Y), (X + 4, Y)]
    names = [_write_chip(tmp_path / "post", x, y, seed=i) for i, (x, y) in enumerate(tiles)]
    for i, (x, y) in enumerate(tiles):
        _write_chip(tmp_path / "pre", x, y, seed=10 + i)
    labels = _labels([(_tile_center_square(X + 1, Y), "destroyed")])

    windows = windows_from_chips(tmp_path / "post", tmp_path / "pre", labels, names, CFG)

    assert len(windows) == 1
    window = windows[0]
    assert window["post"].shape == window["pre"].shape == (3, 2 * CHIP, 2 * CHIP)
    damage = window["damage"]
    assert set(np.unique(damage)) == {0, 4}
    assert damage[:CHIP, CHIP:].any()
    assert not damage[CHIP:, :].any() and not damage[:, :CHIP].any()


def test_windows_accept_integer_codes_and_reject_unknown_values(tmp_path):
    name = _write_chip(tmp_path / "post", X, Y, seed=1)
    _write_chip(tmp_path / "pre", X, Y, seed=2)
    square = _tile_center_square(X, Y)

    windows = windows_from_chips(tmp_path / "post", tmp_path / "pre", _labels([(square, 2)]), [name], CFG)
    assert set(np.unique(windows[0]["damage"])) == {0, 2}

    with pytest.raises(ValueError, match="unrecognised damage value"):
        windows_from_chips(tmp_path / "post", tmp_path / "pre", _labels([(square, "partial")]), [name], CFG)


def test_windows_fail_when_a_pre_chip_is_missing(tmp_path):
    name = _write_chip(tmp_path / "post", X, Y, seed=1)
    (tmp_path / "pre").mkdir()
    labels = _labels([(_tile_center_square(X, Y), "destroyed")])
    with pytest.raises(RasterioIOError):
        windows_from_chips(tmp_path / "post", tmp_path / "pre", labels, [name], CFG)


def test_windows_fail_when_a_pre_chip_is_offset_from_its_post_chip(tmp_path):
    name = _write_chip(tmp_path / "post", X, Y, seed=1)
    _write_chip(tmp_path / "pre", X, Y, seed=2)
    with rasterio.open(tmp_path / "pre" / name, "r+") as pre:
        pre.transform = pre.transform * rasterio.Affine.translation(CHIP / 2, 0)
    labels = _labels([(_tile_center_square(X, Y), "destroyed")])
    with pytest.raises(ValueError, match="same area"):
        windows_from_chips(tmp_path / "post", tmp_path / "pre", labels, [name], CFG)


def _area_chips(tmp_path: Path) -> None:
    """Post and pre chips at (X, Y) and (X + 1, Y)."""
    for x in (X, X + 1):
        _write_chip(tmp_path / "post", x, Y, seed=x)
        _write_chip(tmp_path / "pre", x, Y, seed=x + 10)


def test_area_inputs_mosaic_post_and_pre_chips_and_clip_buildings(tmp_path):
    _area_chips(tmp_path)
    west, south, _, _ = mercantile.bounds(X, Y, ZOOM)
    buildings_path = tmp_path / "buildings.geojson"
    inside = _tile_center_square(X, Y)
    far = box(west + 1, south + 1, west + 1.001, south + 1.001)
    _labels([(inside, "inside"), (far, "far")]).to_file(buildings_path, driver="GeoJSON")

    post_raster, pre_raster, buildings = area_inputs(
        tmp_path / "post", tmp_path / "pre", str(buildings_path), tmp_path / "work", CFG
    )

    with rasterio.open(post_raster) as post, rasterio.open(pre_raster) as pre:
        assert (post.width, post.height) == (pre.width, pre.height) == (2 * CHIP, CHIP)
        assert pre.bounds == post.bounds
        assert not np.array_equal(post.read(), pre.read())
    assert list(buildings["damage"]) == ["inside"]


def test_area_inputs_require_pre_chips(tmp_path):
    _write_chip(tmp_path / "post", X, Y, seed=1)
    (tmp_path / "pre").mkdir()
    with pytest.raises(FileNotFoundError, match=r"chips in .*/pre$"):
        area_inputs(tmp_path / "post", tmp_path / "pre", None, tmp_path / "work", CFG)


def test_area_inputs_without_pre_chips_return_no_pre_mosaic(tmp_path):
    _write_chip(tmp_path / "post", X, Y, seed=1)
    buildings_path = tmp_path / "buildings.geojson"
    _labels([(_tile_center_square(X, Y), "inside")]).to_file(buildings_path, driver="GeoJSON")

    post_raster, pre_raster, buildings = area_inputs(
        tmp_path / "post", None, str(buildings_path), tmp_path / "work", CFG
    )

    assert pre_raster is None
    assert post_raster.exists()
    assert list(buildings["damage"]) == ["inside"]


def test_area_inputs_clip_buildings_stored_in_a_projected_crs(tmp_path):
    _area_chips(tmp_path)
    west, south, _, _ = mercantile.bounds(X, Y, ZOOM)
    far = box(west + 1, south + 1, west + 1.001, south + 1.001)
    buildings_path = tmp_path / "buildings.gpkg"
    _labels([(_tile_center_square(X, Y), "inside"), (far, "far")]).to_crs("EPSG:3857").to_file(buildings_path)

    _, _, buildings = area_inputs(
        tmp_path / "post", tmp_path / "pre", str(buildings_path), tmp_path / "work", CFG
    )

    assert list(buildings["damage"]) == ["inside"]


def test_windows_skip_blocks_whose_labels_are_half_off_the_pre_imagery(tmp_path):
    names = [_write_chip(tmp_path / "post", x, Y, seed=x) for x in (X, X + 1)]
    _write_chip(tmp_path / "pre", X, Y, seed=10)
    _write_chip(tmp_path / "pre", X + 1, Y, seed=11, blank=True)
    _, south, boundary, north = mercantile.bounds(X, Y, ZOOM)
    half_width = (north - south) * 0.1
    straddling = box(boundary - half_width, south + half_width, boundary + half_width, north - half_width)
    labels = _labels([(straddling, "destroyed")])

    assert windows_from_chips(tmp_path / "post", tmp_path / "pre", labels, names, CFG) == []


def test_windows_mask_labels_that_fall_off_the_imagery(tmp_path):
    names = [_write_chip(tmp_path / "post", x, Y, seed=x) for x in (X, X + 1)]
    _write_chip(tmp_path / "pre", X, Y, seed=10)
    _write_chip(tmp_path / "pre", X + 1, Y, seed=11, blank=True)
    large_on_imagery = _tile_center_square(X, Y, fraction=0.6)
    small_off_imagery = _tile_center_square(X + 1, Y, fraction=0.1)
    labels = _labels([(large_on_imagery, "destroyed"), (small_off_imagery, "minor")])

    windows = windows_from_chips(tmp_path / "post", tmp_path / "pre", labels, names, CFG)

    assert len(windows) == 1
    damage = windows[0]["damage"]
    assert damage[:CHIP, :CHIP].max() == 4
    assert not damage[:, CHIP:].any()


def test_windows_place_a_lone_lower_right_tile_in_its_block_quadrant(tmp_path):
    name = _write_chip(tmp_path / "post", X + 1, Y + 1, seed=1)
    _write_chip(tmp_path / "pre", X + 1, Y + 1, seed=2)
    labels = _labels([(_tile_center_square(X + 1, Y + 1), "major")])

    windows = windows_from_chips(tmp_path / "post", tmp_path / "pre", labels, [name], CFG)

    damage = windows[0]["damage"]
    assert damage[CHIP:, CHIP:].max() == 3
    assert not damage[:CHIP, :].any() and not damage[:, :CHIP].any()


def test_windows_reject_chips_that_do_not_tile_the_model_window(tmp_path):
    name = _write_chip(tmp_path / "post", X, Y, seed=1, size=2 * CHIP)
    _write_chip(tmp_path / "pre", X, Y, seed=2, size=2 * CHIP)
    labels = _labels([(_tile_center_square(X, Y), "destroyed")])
    with pytest.raises(ValueError, match="2x2 blocks of 256 px chips"):
        windows_from_chips(tmp_path / "post", tmp_path / "pre", labels, [name], CFG)


@pytest.mark.slow
@pytest.mark.parametrize("monitor", ["dmg_macro_f1", "destroyed_f1"])
def test_windows_fine_tune_and_evaluate_with_the_damage_model(tmp_path, monitor):
    """Real fit on chip windows; downloads the damage checkpoint and the encoder."""
    from dda.pipeline.fewshot_damage import evaluate_damage_windows, fit_damage_windows

    names = []
    rows = []
    for block in range(8):
        x = X + 2 * block
        names.append(_write_chip(tmp_path / "post", x, Y, seed=block))
        _write_chip(tmp_path / "pre", x, Y, seed=100 + block)
        rows.append((_tile_center_square(x, Y), ("no-damage", "destroyed")[block % 2]))
    windows = windows_from_chips(tmp_path / "post", tmp_path / "pre", _labels(rows), names, CFG)
    assert len(windows) == 8

    result = fit_damage_windows(
        windows[:4], windows[4:], tmp_path / "out", epochs=1, batch_size=2, monitor=monitor
    )
    metrics = evaluate_damage_windows(windows[4:], result.best_ckpt)
    base_metrics = evaluate_damage_windows(windows[4:], None)

    assert result.best_ckpt.exists()
    assert result.finetuned_score == pytest.approx(metrics[monitor], abs=1e-4)
    assert result.pretrained_score == pytest.approx(base_metrics[monitor], abs=1e-4)
    assert set(metrics) == {"dmg_macro_f1", "dmg_f1", "destroyed_f1", "loc_iou"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values())


def test_inference_modules_import_without_the_training_stack():
    code = (
        "import sys, dda.onnx_infer, dda.pipeline.chip_windows; "
        "loaded = sorted({'torch', 'lightning', 'terratorch'} & set(sys.modules)); "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

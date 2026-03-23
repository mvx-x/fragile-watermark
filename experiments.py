from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import csv
import statistics
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from watermark_core import (
    DetectionResult,
    block_map_to_image,
    detect_and_recover,
    embed_watermark,
    load_grayscale_image,
    pixel_mask_to_block_map,
    psnr,
    recovery_statistics,
    save_grayscale_image,
    ssim_patchwise,
)


BBox = Tuple[int, int, int, int]
DEFAULT_IMAGE_NAMES: Tuple[str, ...] = (
    "baboon_gray.tif",
    "cameraman.tif",
    "lena_gray_512.tif",
    "peppers_gray.tif",
    "sailboat_gray.tif",
)


@dataclass
class AttackResult:
    name: str
    attacked_image: np.ndarray
    attack_mask: np.ndarray
    details: Dict[str, str]


@dataclass
class ImperceptibilityRecord:
    image_name: str
    psnr_db: float
    ssim: float
    embedding_time_avg_s: float
    extraction_time_avg_s: float
    clean_false_alarm_blocks: int


@dataclass
class AttackRecord:
    image_name: str
    attack_name: str
    attack_details: str
    embed_psnr_db: float
    embed_ssim: float
    attacked_psnr_db: float
    attacked_ssim: float
    recovered_psnr_db: float
    extraction_time_s: float
    tampered_blocks: int
    localized_blocks: int
    recovered_blocks: int
    localization_percent: float
    recovery_percent: float


def resolve_image_path(filename: str, base_dir: str | Path | None = None) -> Path:
    candidates: List[Path] = []
    if base_dir is not None:
        candidates.append(Path(base_dir) / filename)
    candidates.extend(
        [
            Path.cwd() / filename,
            Path(__file__).resolve().parent / filename,
            Path(__file__).resolve().parent.parent / filename,
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    searched = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Не найден файл {filename}. Проверены пути:\n{searched}")


def load_default_images(base_dir: str | Path | None = None) -> Dict[str, np.ndarray]:
    images: Dict[str, np.ndarray] = {}
    for filename in DEFAULT_IMAGE_NAMES:
        images[Path(filename).stem] = load_grayscale_image(resolve_image_path(filename, base_dir=base_dir))
    return images


def _empty_mask_like(image: np.ndarray) -> np.ndarray:
    return np.zeros_like(image, dtype=bool)


def _clamp_bbox(bbox: BBox, shape: Tuple[int, int]) -> BBox:
    height, width = shape
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), width))
    x2 = max(0, min(int(x2), width))
    y1 = max(0, min(int(y1), height))
    y2 = max(0, min(int(y2), height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Некорректная область атаки.")
    return x1, y1, x2, y2


def copy_paste_attack(target_image: np.ndarray, donor_image: np.ndarray, source_bbox: BBox, dest_xy: Tuple[int, int]) -> AttackResult:
    attacked = target_image.copy()
    mask = _empty_mask_like(target_image)

    x1, y1, x2, y2 = _clamp_bbox(source_bbox, donor_image.shape)
    patch = donor_image[y1:y2, x1:x2].copy()

    dest_x, dest_y = int(dest_xy[0]), int(dest_xy[1])
    dest_x2 = min(dest_x + patch.shape[1], target_image.shape[1])
    dest_y2 = min(dest_y + patch.shape[0], target_image.shape[0])
    patch = patch[: dest_y2 - dest_y, : dest_x2 - dest_x]

    attacked[dest_y:dest_y2, dest_x:dest_x2] = patch
    mask[dest_y:dest_y2, dest_x:dest_x2] = attacked[dest_y:dest_y2, dest_x:dest_x2] != target_image[dest_y:dest_y2, dest_x:dest_x2]
    return AttackResult(
        name="copy_paste",
        attacked_image=attacked,
        attack_mask=mask,
        details={
            "source_bbox": str((x1, y1, x2, y2)),
            "dest_xy": str((dest_x, dest_y)),
        },
    )


def crop_attack(image: np.ndarray, bbox: BBox, fill_value: int = 0) -> AttackResult:
    attacked = image.copy()
    x1, y1, x2, y2 = _clamp_bbox(bbox, image.shape)
    attacked[y1:y2, x1:x2] = np.uint8(fill_value)
    mask = attacked != image
    return AttackResult(
        name="crop",
        attacked_image=attacked,
        attack_mask=mask,
        details={"bbox": str((x1, y1, x2, y2)), "fill_value": str(fill_value)},
    )


def text_insertion_attack(
    image: np.ndarray,
    text: str,
    xy: Tuple[int, int],
    fill: int = 255,
    stroke_fill: int = 0,
    stroke_width: int = 1,
) -> AttackResult:
    pil_image = Image.fromarray(image, mode="L")
    before = np.asarray(pil_image, dtype=np.uint8)
    drawer = ImageDraw.Draw(pil_image)
    drawer.text(tuple(map(int, xy)), text, fill=int(fill), stroke_fill=int(stroke_fill), stroke_width=int(stroke_width))
    after = np.asarray(pil_image, dtype=np.uint8)
    return AttackResult(
        name="text_insertion",
        attacked_image=after,
        attack_mask=(after != before),
        details={"text": text, "xy": str(tuple(map(int, xy)))},
    )


def jpeg_attack(image: np.ndarray, quality: int = 75) -> AttackResult:
    if not (1 <= int(quality) <= 100):
        raise ValueError("Параметр quality должен лежать в диапазоне 1..100.")

    buffer = BytesIO()
    Image.fromarray(image, mode="L").save(buffer, format="JPEG", quality=int(quality), optimize=False)
    buffer.seek(0)
    attacked = np.asarray(Image.open(buffer).convert("L"), dtype=np.uint8)
    return AttackResult(
        name=f"jpeg_q{int(quality)}",
        attacked_image=attacked,
        attack_mask=(attacked != image),
        details={"quality": str(int(quality))},
    )


def gaussian_noise_attack(image: np.ndarray, sigma: float = 5.0, seed: int = 12345) -> AttackResult:
    if sigma < 0:
        raise ValueError("sigma не может быть отрицательным.")
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=image.shape)
    attacked = np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    return AttackResult(
        name=f"gaussian_noise_sigma{sigma:g}",
        attacked_image=attacked,
        attack_mask=(attacked != image),
        details={"sigma": f"{sigma:g}", "seed": str(seed)},
    )


def build_compact_attack_suite(target_image: np.ndarray, donor_image: np.ndarray) -> List[AttackResult]:
    return [
        copy_paste_attack(target_image, donor_image, source_bbox=(40, 40, 136, 136), dest_xy=(240, 220)),
        crop_attack(target_image, bbox=(170, 150, 310, 310), fill_value=0),
        text_insertion_attack(target_image, text="Fragile watermark", xy=(50, 60), fill=255, stroke_fill=0, stroke_width=1),
        jpeg_attack(target_image, quality=75),
        gaussian_noise_attack(target_image, sigma=5.0, seed=2026),
    ]


def benchmark_average_time(func: Callable[[], object], repeats: int = 10) -> Tuple[float, object]:
    if repeats <= 0:
        raise ValueError("repeats должен быть положительным.")
    timings: List[float] = []
    last_result: object | None = None
    for _ in range(repeats):
        start = __import__("time").perf_counter()
        last_result = func()
        timings.append(__import__("time").perf_counter() - start)
    assert last_result is not None
    return float(statistics.fmean(timings)), last_result


def save_detection_outputs(output_dir: str | Path, attack_result: AttackResult, detection_result: DetectionResult) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_grayscale_image(output_dir / "attacked.png", attack_result.attacked_image)
    save_grayscale_image(output_dir / "attack_mask.png", np.where(attack_result.attack_mask, 255, 0).astype(np.uint8))
    save_grayscale_image(output_dir / "tamper_map_first_level.png", block_map_to_image(detection_result.first_level_tamper_map))
    save_grayscale_image(output_dir / "tamper_map_double_level.png", block_map_to_image(detection_result.double_level_tamper_map))
    save_grayscale_image(output_dir / "recovered.png", detection_result.recovered)


def run_imperceptibility_experiments(
    images: Dict[str, np.ndarray],
    repeats: int = 10,
) -> List[ImperceptibilityRecord]:
    records: List[ImperceptibilityRecord] = []
    for image_name, image in images.items():
        embed_time_avg, embed_result = benchmark_average_time(lambda img=image: embed_watermark(img), repeats=repeats)
        detect_time_avg, clean_detection = benchmark_average_time(
            lambda wm=embed_result.watermarked.copy(): detect_and_recover(wm),
            repeats=repeats,
        )
        clean_false_alarm_blocks = int(clean_detection.double_level_tamper_map.sum())
        records.append(
            ImperceptibilityRecord(
                image_name=image_name,
                psnr_db=embed_result.psnr_db,
                ssim=embed_result.ssim,
                embedding_time_avg_s=embed_time_avg,
                extraction_time_avg_s=detect_time_avg,
                clean_false_alarm_blocks=clean_false_alarm_blocks,
            )
        )
    return records


def run_attack_experiments(
    images: Dict[str, np.ndarray],
    output_dir: str | Path,
) -> List[AttackRecord]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_names = list(images.keys())
    records: List[AttackRecord] = []

    for index, image_name in enumerate(image_names):
        original = images[image_name]
        donor_name = image_names[(index + 1) % len(image_names)]
        donor = images[donor_name]
        embed_result = embed_watermark(original)
        watermarked = embed_result.watermarked

        image_output_dir = output_dir / image_name
        image_output_dir.mkdir(parents=True, exist_ok=True)
        save_grayscale_image(image_output_dir / "watermarked.png", watermarked)

        for attack in build_compact_attack_suite(watermarked, donor):
            detection_result = detect_and_recover(attack.attacked_image)
            attack_dir = image_output_dir / attack.name
            save_detection_outputs(attack_dir, attack, detection_result)

            stats = recovery_statistics(attack.attack_mask, detection_result)
            records.append(
                AttackRecord(
                    image_name=image_name,
                    attack_name=attack.name,
                    attack_details=str(attack.details),
                    embed_psnr_db=embed_result.psnr_db,
                    embed_ssim=embed_result.ssim,
                    attacked_psnr_db=psnr(original, attack.attacked_image),
                    attacked_ssim=ssim_patchwise(original, attack.attacked_image, window_size=8),
                    recovered_psnr_db=psnr(original, detection_result.recovered),
                    extraction_time_s=detection_result.extraction_time_s,
                    tampered_blocks=int(stats["tampered_blocks"]),
                    localized_blocks=int(stats["localized_blocks"]),
                    recovered_blocks=int(stats["recovered_blocks"]),
                    localization_percent=float(stats["localization_percent"]),
                    recovery_percent=float(stats["recovery_percent"]),
                )
            )
    return records


def write_imperceptibility_csv(path: str | Path, records: Sequence[ImperceptibilityRecord]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "image_name",
                "psnr_db",
                "ssim",
                "embedding_time_avg_s",
                "extraction_time_avg_s",
                "clean_false_alarm_blocks",
            ]
        )
        for rec in records:
            writer.writerow(
                [
                    rec.image_name,
                    f"{rec.psnr_db:.6f}",
                    f"{rec.ssim:.6f}",
                    f"{rec.embedding_time_avg_s:.6f}",
                    f"{rec.extraction_time_avg_s:.6f}",
                    rec.clean_false_alarm_blocks,
                ]
            )
    return path


def write_attack_csv(path: str | Path, records: Sequence[AttackRecord]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "image_name",
                "attack_name",
                "attack_details",
                "embed_psnr_db",
                "embed_ssim",
                "attacked_psnr_db",
                "attacked_ssim",
                "recovered_psnr_db",
                "extraction_time_s",
                "tampered_blocks",
                "localized_blocks",
                "recovered_blocks",
                "localization_percent",
                "recovery_percent",
            ]
        )
        for rec in records:
            writer.writerow(
                [
                    rec.image_name,
                    rec.attack_name,
                    rec.attack_details,
                    f"{rec.embed_psnr_db:.6f}",
                    f"{rec.embed_ssim:.6f}",
                    f"{rec.attacked_psnr_db:.6f}",
                    f"{rec.attacked_ssim:.6f}",
                    f"{rec.recovered_psnr_db:.6f}",
                    f"{rec.extraction_time_s:.6f}",
                    rec.tampered_blocks,
                    rec.localized_blocks,
                    rec.recovered_blocks,
                    f"{rec.localization_percent:.4f}",
                    f"{rec.recovery_percent:.4f}",
                ]
            )
    return path


def run_all_experiments(
    output_dir: str | Path,
    repeats: int = 10,
    base_dir: str | Path | None = None,
) -> Dict[str, Path]:
    images = load_default_images(base_dir=base_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    imperceptibility_records = run_imperceptibility_experiments(images, repeats=repeats)
    imperceptibility_csv = write_imperceptibility_csv(output_dir / "imperceptibility.csv", imperceptibility_records)

    attack_records = run_attack_experiments(images, output_dir=output_dir / "attack_outputs")
    attacks_csv = write_attack_csv(output_dir / "attack_results.csv", attack_records)

    return {
        "imperceptibility_csv": imperceptibility_csv,
        "attack_results_csv": attacks_csv,
        "attack_outputs_dir": output_dir / "attack_outputs",
    }


def run_single_attack_demo(
    image_name: str,
    attack_name: str,
    output_dir: str | Path,
    base_dir: str | Path | None = None,
) -> AttackRecord:
    images = load_default_images(base_dir=base_dir)
    key = Path(image_name).stem
    if key not in images:
        available = ", ".join(sorted(images))
        raise ValueError(f"Изображение {image_name} не найдено. Доступны: {available}")

    image_names = list(images.keys())
    image_index = image_names.index(key)
    donor = images[image_names[(image_index + 1) % len(image_names)]]

    original = images[key]
    embed_result = embed_watermark(original)
    watermarked = embed_result.watermarked

    attack_name = attack_name.strip().lower()
    attack_builders: Dict[str, Callable[[], AttackResult]] = {
        "copy_paste": lambda: copy_paste_attack(watermarked, donor, (40, 40, 136, 136), (240, 220)),
        "crop": lambda: crop_attack(watermarked, (170, 150, 310, 310), fill_value=0),
        "text": lambda: text_insertion_attack(watermarked, "Fragile watermark", (50, 60), fill=255, stroke_fill=0, stroke_width=1),
        "jpeg": lambda: jpeg_attack(watermarked, quality=75),
        "noise": lambda: gaussian_noise_attack(watermarked, sigma=5.0, seed=2026),
    }
    if attack_name not in attack_builders:
        raise ValueError("Допустимые атаки: copy_paste, crop, text, jpeg, noise")

    attack = attack_builders[attack_name]()
    detection_result = detect_and_recover(attack.attacked_image)
    save_detection_outputs(output_dir, attack, detection_result)

    stats = recovery_statistics(attack.attack_mask, detection_result)
    return AttackRecord(
        image_name=key,
        attack_name=attack.name,
        attack_details=str(attack.details),
        embed_psnr_db=embed_result.psnr_db,
        embed_ssim=embed_result.ssim,
        attacked_psnr_db=psnr(original, attack.attacked_image),
        attacked_ssim=ssim_patchwise(original, attack.attacked_image, window_size=8),
        recovered_psnr_db=psnr(original, detection_result.recovered),
        extraction_time_s=detection_result.extraction_time_s,
        tampered_blocks=int(stats["tampered_blocks"]),
        localized_blocks=int(stats["localized_blocks"]),
        recovered_blocks=int(stats["recovered_blocks"]),
        localization_percent=float(stats["localization_percent"]),
        recovery_percent=float(stats["recovery_percent"]),
    )


if __name__ == "__main__":
    result_paths = run_all_experiments(output_dir=Path("results"), repeats=10)
    for name, path in result_paths.items():
        print(f"{name}: {path}")
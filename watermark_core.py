from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import math
import time

import numpy as np
from PIL import Image


BlockKey = Tuple[str, int, int]


P_COORDS: List[Tuple[int, int]] = [
    (0, 0), (1, 0), (2, 0), (3, 0),
    (0, 1), (1, 1), (2, 1), (3, 1),
    (0, 2), (1, 2), (2, 2), (3, 2),
    (0, 3), (1, 3), (2, 3), (3, 3),
]

LBP_NEIGHBOR_COORDS: List[Tuple[int, int]] = [
    (0, 0), (0, 1), (0, 2), (0, 3),
    (1, 3), (2, 3), (3, 3), (3, 2),
    (3, 1), (3, 0), (2, 0), (1, 0),
]

PARTNER_BY_QUADRANT = {"A": "B", "B": "A", "C": "D", "D": "C"}
PAIRINGS = (("A", "B"), ("C", "D"))


@dataclass
class EmbedResult:
    original: np.ndarray
    prepared: np.ndarray
    watermarked: np.ndarray
    psnr_db: float
    ssim: float
    embedding_time_s: float


@dataclass
class DetectionResult:
    attacked: np.ndarray
    recovered: np.ndarray
    first_level_tamper_map: np.ndarray
    double_level_tamper_map: np.ndarray
    first_level_auth_map: np.ndarray
    double_level_auth_map: np.ndarray
    recovered_block_map: np.ndarray
    extraction_time_s: float


@dataclass
class BlockState:
    block: np.ndarray
    generated_watermark_bits: List[int]
    extracted_self_bits: List[int]
    first_level_authentic: bool


def load_grayscale_image(path: str | Path) -> np.ndarray:
    try:
        image = Image.open(path).convert("L")
        array = np.asarray(image, dtype=np.uint8)
    except Exception:
        try:
            import contextlib
            import io
            import tifffile  # type: ignore
        except Exception as exc:
            raise RuntimeError("Не удалось открыть TIFF через Pillow, а tifffile недоступен.") from exc
        with contextlib.redirect_stderr(io.StringIO()):
            array = np.asarray(tifffile.imread(path), dtype=np.uint8)
        if array.ndim == 3:
            array = array[..., 0]
    validate_image_shape(array)
    return array


def save_grayscale_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8), mode="L").save(path)


def validate_image_shape(image: np.ndarray) -> None:
    if image.ndim != 2:
        raise ValueError("Ожидается полутоновое изображение (2D-массив).")
    height, width = image.shape
    if height % 8 != 0 or width % 8 != 0:
        raise ValueError(
            "Размер изображения должен делиться на 8, чтобы каждая четверть делилась на блоки 4x4."
        )


def zero_out_two_lsbs(image: np.ndarray) -> np.ndarray:
    return np.bitwise_and(image, np.uint8(0b11111100)).astype(np.uint8)


def psnr(image_a: np.ndarray, image_b: np.ndarray) -> float:
    diff = image_a.astype(np.float64) - image_b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def ssim_patchwise(image_a: np.ndarray, image_b: np.ndarray, window_size: int = 8) -> float:
    if image_a.shape != image_b.shape:
        raise ValueError("Для SSIM изображения должны иметь одинаковый размер.")
    if window_size <= 0:
        raise ValueError("window_size должен быть положительным.")

    height, width = image_a.shape
    trimmed_h = height - (height % window_size)
    trimmed_w = width - (width % window_size)
    if trimmed_h == 0 or trimmed_w == 0:
        raise ValueError("Слишком маленькое изображение для выбранного окна SSIM.")

    x = image_a[:trimmed_h, :trimmed_w].astype(np.float64)
    y = image_b[:trimmed_h, :trimmed_w].astype(np.float64)

    # Неперекрывающиеся окна фиксированного размера: ближе к формулировке статьи,
    # чем одна глобальная формула по всему изображению.
    h_blocks = trimmed_h // window_size
    w_blocks = trimmed_w // window_size
    xw = x.reshape(h_blocks, window_size, w_blocks, window_size).transpose(0, 2, 1, 3)
    yw = y.reshape(h_blocks, window_size, w_blocks, window_size).transpose(0, 2, 1, 3)

    mu_x = xw.mean(axis=(2, 3))
    mu_y = yw.mean(axis=(2, 3))
    sigma_x2 = ((xw - mu_x[:, :, None, None]) ** 2).mean(axis=(2, 3))
    sigma_y2 = ((yw - mu_y[:, :, None, None]) ** 2).mean(axis=(2, 3))
    sigma_xy = ((xw - mu_x[:, :, None, None]) * (yw - mu_y[:, :, None, None])).mean(axis=(2, 3))

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)

    ssim_map = numerator / denominator
    return float(ssim_map.mean())


def split_into_quadrants(image: np.ndarray) -> Dict[str, np.ndarray]:
    height, width = image.shape
    half_h, half_w = height // 2, width // 2
    return {
        "A": image[:half_h, :half_w].copy(),
        "C": image[:half_h, half_w:].copy(),
        "D": image[half_h:, :half_w].copy(),
        "B": image[half_h:, half_w:].copy(),
    }


def combine_quadrants(quadrants: Dict[str, np.ndarray]) -> np.ndarray:
    top = np.hstack((quadrants["A"], quadrants["C"]))
    bottom = np.hstack((quadrants["D"], quadrants["B"]))
    return np.vstack((top, bottom)).astype(np.uint8)


def int_to_bits(value: int, width: int) -> List[int]:
    return [((value >> shift) & 1) for shift in range(width - 1, -1, -1)]


def bits_to_int(bits: Iterable[int]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | (int(bit) & 1)
    return value


def compute_lbp_bits(block_4x4: np.ndarray) -> List[int]:
    inner_average = float(block_4x4[1:3, 1:3].mean())
    return [1 if int(block_4x4[r, c]) >= inner_average else 0 for r, c in LBP_NEIGHBOR_COORDS]


def generate_watermark_bits(block_4x4: np.ndarray) -> List[int]:
    pattern = compute_lbp_bits(block_4x4)
    return [pattern[i] ^ pattern[i + 6] for i in range(6)]


def generate_recovery_bits(block_4x4: np.ndarray) -> List[int]:
    parts = (
        block_4x4[0:2, 0:2],
        block_4x4[0:2, 2:4],
        block_4x4[2:4, 0:2],
        block_4x4[2:4, 2:4],
    )
    bits: List[int] = []
    for part in parts:
        avg = int(round(float(part.mean())))
        msb5 = avg >> 3
        bits.extend(int_to_bits(msb5, 5))
    return bits


def reconstruct_block_from_recovery_bits(bits20: List[int]) -> np.ndarray:
    if len(bits20) != 20:
        raise ValueError("Для восстановления требуется ровно 20 бит.")

    values = [bits_to_int(bits20[i:i + 5]) << 3 for i in range(0, 20, 5)]
    block = np.zeros((4, 4), dtype=np.uint8)
    block[0:2, 0:2] = np.uint8(values[0])
    block[0:2, 2:4] = np.uint8(values[1])
    block[2:4, 0:2] = np.uint8(values[2])
    block[2:4, 2:4] = np.uint8(values[3])
    return block


def _set_two_lsb(pixel_value: np.uint8, second_lsb_bit: int, first_lsb_bit: int) -> np.uint8:
    base = int(pixel_value) & 0b11111100
    return np.uint8(base | ((int(second_lsb_bit) & 1) << 1) | (int(first_lsb_bit) & 1))


def _write_bits_to_pixels(block: np.ndarray, pixel_numbers: List[int], bits: List[int]) -> np.ndarray:
    if len(bits) != 2 * len(pixel_numbers):
        raise ValueError("Количество бит должно быть вдвое больше количества пикселей-носителей.")

    out = block.copy()
    for index, pixel_number in enumerate(pixel_numbers):
        row, col = P_COORDS[pixel_number - 1]
        out[row, col] = _set_two_lsb(out[row, col], bits[2 * index], bits[2 * index + 1])
    return out


def _read_bits_from_pixels(block: np.ndarray, pixel_numbers: List[int]) -> List[int]:
    bits: List[int] = []
    for pixel_number in pixel_numbers:
        row, col = P_COORDS[pixel_number - 1]
        pixel = int(block[row, col])
        bits.append((pixel >> 1) & 1)
        bits.append(pixel & 1)
    return bits


def extract_self_watermark_bits(block: np.ndarray) -> List[int]:
    return _read_bits_from_pixels(block, [1, 2, 3])


def extract_partner_watermark_bits(block: np.ndarray) -> List[int]:
    return _read_bits_from_pixels(block, [4, 5, 6])


def extract_partner_recovery_bits(block: np.ndarray) -> List[int]:
    return _read_bits_from_pixels(block, [7, 8, 9, 10, 11, 12, 13, 14, 15, 16])


def _embed_self_watermark(block: np.ndarray, watermark_bits: List[int]) -> np.ndarray:
    return _write_bits_to_pixels(block, [1, 2, 3], watermark_bits)


def _embed_partner_info(block: np.ndarray, partner_watermark_bits: List[int], partner_recovery_bits: List[int]) -> np.ndarray:
    out = _write_bits_to_pixels(block, [4, 5, 6], partner_watermark_bits)
    out = _write_bits_to_pixels(out, [7, 8, 9, 10, 11, 12, 13, 14, 15, 16], partner_recovery_bits)
    return out


def embed_watermark(image: np.ndarray, ssim_window_size: int = 8) -> EmbedResult:
    validate_image_shape(image)
    start = time.perf_counter()

    prepared = zero_out_two_lsbs(image)
    quadrants = split_into_quadrants(prepared)
    output_quadrants = {name: quad.copy() for name, quad in quadrants.items()}
    q_height, q_width = quadrants["A"].shape

    for left_name, right_name in PAIRINGS:
        left_quad = quadrants[left_name]
        right_quad = quadrants[right_name]
        for row in range(0, q_height, 4):
            for col in range(0, q_width, 4):
                left_block = left_quad[row:row + 4, col:col + 4]
                right_block = right_quad[row:row + 4, col:col + 4]

                left_w = generate_watermark_bits(left_block)
                left_rec = generate_recovery_bits(left_block)
                right_w = generate_watermark_bits(right_block)
                right_rec = generate_recovery_bits(right_block)

                left_out = _embed_partner_info(_embed_self_watermark(left_block, left_w), right_w, right_rec)
                right_out = _embed_partner_info(_embed_self_watermark(right_block, right_w), left_w, left_rec)

                output_quadrants[left_name][row:row + 4, col:col + 4] = left_out
                output_quadrants[right_name][row:row + 4, col:col + 4] = right_out

    watermarked = combine_quadrants(output_quadrants)
    elapsed = time.perf_counter() - start
    return EmbedResult(
        original=image.copy(),
        prepared=prepared,
        watermarked=watermarked,
        psnr_db=psnr(image, watermarked),
        ssim=ssim_patchwise(image, watermarked, window_size=ssim_window_size),
        embedding_time_s=elapsed,
    )


def _collect_block_states(image: np.ndarray) -> Dict[BlockKey, BlockState]:
    quadrants = split_into_quadrants(image)
    states: Dict[BlockKey, BlockState] = {}
    q_height, q_width = quadrants["A"].shape

    for quadrant_name, quadrant in quadrants.items():
        for row in range(0, q_height, 4):
            for col in range(0, q_width, 4):
                block = quadrant[row:row + 4, col:col + 4].copy()
                extracted_bits = extract_self_watermark_bits(block)
                cleared_block = zero_out_two_lsbs(block)
                generated_bits = generate_watermark_bits(cleared_block)
                states[(quadrant_name, row // 4, col // 4)] = BlockState(
                    block=block,
                    generated_watermark_bits=generated_bits,
                    extracted_self_bits=extracted_bits,
                    first_level_authentic=(extracted_bits == generated_bits),
                )
    return states


def quadrant_block_to_global_index(
    quadrant_name: str,
    block_row: int,
    block_col: int,
    q_block_rows: int,
    q_block_cols: int,
) -> Tuple[int, int]:
    if quadrant_name == "A":
        return block_row, block_col
    if quadrant_name == "C":
        return block_row, q_block_cols + block_col
    if quadrant_name == "D":
        return q_block_rows + block_row, block_col
    if quadrant_name == "B":
        return q_block_rows + block_row, q_block_cols + block_col
    raise ValueError(f"Неизвестная четверть: {quadrant_name}")


def detect_and_recover(attacked_image: np.ndarray) -> DetectionResult:
    validate_image_shape(attacked_image)
    start = time.perf_counter()

    states = _collect_block_states(attacked_image)
    quadrants = split_into_quadrants(attacked_image)
    recovered_quadrants = {name: quad.copy() for name, quad in quadrants.items()}

    q_height, q_width = quadrants["A"].shape
    q_block_rows = q_height // 4
    q_block_cols = q_width // 4
    total_block_rows = attacked_image.shape[0] // 4
    total_block_cols = attacked_image.shape[1] // 4

    first_auth_map = np.zeros((total_block_rows, total_block_cols), dtype=bool)
    double_auth_map = np.zeros((total_block_rows, total_block_cols), dtype=bool)
    recovered_block_map = np.zeros((total_block_rows, total_block_cols), dtype=bool)

    for (quadrant_name, block_row, block_col), state in states.items():
        global_row, global_col = quadrant_block_to_global_index(
            quadrant_name, block_row, block_col, q_block_rows, q_block_cols
        )
        first_auth_map[global_row, global_col] = state.first_level_authentic

    for (quadrant_name, block_row, block_col), state in states.items():
        partner_key = (PARTNER_BY_QUADRANT[quadrant_name], block_row, block_col)
        partner_state = states[partner_key]

        double_authentic = False
        if state.first_level_authentic and partner_state.first_level_authentic:
            partner_embedded_bits = extract_partner_watermark_bits(partner_state.block)
            double_authentic = partner_embedded_bits == state.generated_watermark_bits

        global_row, global_col = quadrant_block_to_global_index(
            quadrant_name, block_row, block_col, q_block_rows, q_block_cols
        )
        double_auth_map[global_row, global_col] = double_authentic

        if (not double_authentic) and partner_state.first_level_authentic:
            recovery_bits = extract_partner_recovery_bits(partner_state.block)
            recovered_block = reconstruct_block_from_recovery_bits(recovery_bits)
            row0 = block_row * 4
            col0 = block_col * 4
            recovered_quadrants[quadrant_name][row0:row0 + 4, col0:col0 + 4] = recovered_block
            recovered_block_map[global_row, global_col] = True

    recovered = combine_quadrants(recovered_quadrants)
    elapsed = time.perf_counter() - start
    return DetectionResult(
        attacked=attacked_image.copy(),
        recovered=recovered,
        first_level_tamper_map=(~first_auth_map).astype(np.uint8),
        double_level_tamper_map=(~double_auth_map).astype(np.uint8),
        first_level_auth_map=first_auth_map,
        double_level_auth_map=double_auth_map,
        recovered_block_map=recovered_block_map,
        extraction_time_s=elapsed,
    )


def block_map_to_image(block_map: np.ndarray, block_size: int = 4, white_for_true: bool = True) -> np.ndarray:
    true_value = 255 if white_for_true else 0
    false_value = 0 if white_for_true else 255
    small = np.where(block_map, true_value, false_value).astype(np.uint8)
    return np.repeat(np.repeat(small, block_size, axis=0), block_size, axis=1)


def pixel_mask_to_block_map(mask: np.ndarray, block_size: int = 4) -> np.ndarray:
    height, width = mask.shape
    if height % block_size != 0 or width % block_size != 0:
        raise ValueError("Размер маски должен делиться на размер блока.")

    block_rows = height // block_size
    block_cols = width // block_size
    block_map = np.zeros((block_rows, block_cols), dtype=bool)
    for block_row in range(block_rows):
        for block_col in range(block_cols):
            region = mask[
                block_row * block_size:(block_row + 1) * block_size,
                block_col * block_size:(block_col + 1) * block_size,
            ]
            block_map[block_row, block_col] = bool(np.any(region))
    return block_map


def recovery_statistics(attack_mask: np.ndarray, detection_result: DetectionResult) -> Dict[str, float]:
    tampered_blocks_map = pixel_mask_to_block_map(attack_mask, block_size=4)
    tampered_blocks = int(tampered_blocks_map.sum())
    localized_blocks = int(np.logical_and(tampered_blocks_map, ~detection_result.double_level_auth_map).sum())
    recovered_blocks = int(np.logical_and(tampered_blocks_map, detection_result.recovered_block_map).sum())

    return {
        "tampered_blocks": tampered_blocks,
        "localized_blocks": localized_blocks,
        "recovered_blocks": recovered_blocks,
        "localization_percent": 100.0 * localized_blocks / tampered_blocks if tampered_blocks else 0.0,
        "recovery_percent": 100.0 * recovered_blocks / tampered_blocks if tampered_blocks else 0.0,
    }

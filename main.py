from __future__ import annotations

import argparse
from pathlib import Path

from experiments import DEFAULT_IMAGE_NAMES, run_all_experiments, run_single_attack_demo
from watermark_core import (
    block_map_to_image,
    detect_and_recover,
    embed_watermark,
    load_grayscale_image,
    save_grayscale_image,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Хрупкий ЦВЗ для изображений: встраивание, детектирование и эксперименты."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    embed_parser = subparsers.add_parser("embed", help="встроить ЦВЗ в одно изображение")
    embed_parser.add_argument("input", help="путь к исходному изображению")
    embed_parser.add_argument("output", help="куда сохранить watermarked.png")

    detect_parser = subparsers.add_parser("detect", help="проверить изображение и восстановить его")
    detect_parser.add_argument("input", help="путь к водяно-меченому или атакованному изображению")
    detect_parser.add_argument("output_dir", help="папка для результатов")

    demo_parser = subparsers.add_parser("demo", help="применить одну атаку к одному из 5 эталонных изображений")
    demo_parser.add_argument("image_name", help="например lena_gray_512.tif или lena_gray_512")
    demo_parser.add_argument("attack_name", choices=["copy_paste", "crop", "text", "jpeg", "noise"])
    demo_parser.add_argument("output_dir", help="папка для сохранения attacked/recovered/tamper maps")
    demo_parser.add_argument("--base-dir", default=None, help="папка, где лежат 5 эталонных изображений")

    exp_parser = subparsers.add_parser("experiments", help="запустить все эксперименты на 5 эталонных изображениях")
    exp_parser.add_argument("output_dir", help="папка для CSV и выходных изображений")
    exp_parser.add_argument("--repeats", type=int, default=10, help="сколько раз усреднять время для embed/detect")
    exp_parser.add_argument("--base-dir", default=None, help="папка, где лежат 5 эталонных изображений")

    return parser


def handle_embed(input_path: str, output_path: str) -> None:
    image = load_grayscale_image(input_path)
    result = embed_watermark(image)
    save_grayscale_image(output_path, result.watermarked)
    print(f"PSNR: {result.psnr_db:.4f} dB")
    print(f"SSIM: {result.ssim:.6f}")
    print(f"Время встраивания: {result.embedding_time_s:.4f} c")
    print(f"Файл сохранен: {output_path}")


def handle_detect(input_path: str, output_dir: str) -> None:
    image = load_grayscale_image(input_path)
    result = detect_and_recover(image)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_grayscale_image(out_dir / "recovered.png", result.recovered)
    save_grayscale_image(out_dir / "tamper_map_first_level.png", block_map_to_image(result.first_level_tamper_map))
    save_grayscale_image(out_dir / "tamper_map_double_level.png", block_map_to_image(result.double_level_tamper_map))

    print(f"Время извлечения/детектирования/восстановления: {result.extraction_time_s:.4f} c")
    print(f"Результаты сохранены в: {out_dir}")


def handle_demo(image_name: str, attack_name: str, output_dir: str, base_dir: str | None) -> None:
    record = run_single_attack_demo(
        image_name=image_name,
        attack_name=attack_name,
        output_dir=output_dir,
        base_dir=base_dir,
    )
    print(f"Изображение: {record.image_name}")
    print(f"Атака: {record.attack_name}")
    print(f"PSNR после встраивания: {record.embed_psnr_db:.4f} dB")
    print(f"SSIM после встраивания: {record.embed_ssim:.6f}")
    print(f"PSNR после атаки: {record.attacked_psnr_db:.4f} dB")
    print(f"SSIM после атаки: {record.attacked_ssim:.6f}")
    print(f"PSNR после восстановления: {record.recovered_psnr_db:.4f} dB")
    print(f"Tampered blocks: {record.tampered_blocks}")
    print(f"Localized blocks: {record.localized_blocks}")
    print(f"Recovered blocks: {record.recovered_blocks}")
    print(f"Localization %: {record.localization_percent:.2f}")
    print(f"Recovery %: {record.recovery_percent:.2f}")
    print(f"Файлы сохранены в: {output_dir}")


def handle_experiments(output_dir: str, repeats: int, base_dir: str | None) -> None:
    result_paths = run_all_experiments(output_dir=output_dir, repeats=repeats, base_dir=base_dir)
    print("Эксперименты завершены.")
    for name, path in result_paths.items():
        print(f"{name}: {path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "embed":
        handle_embed(args.input, args.output)
    elif args.command == "detect":
        handle_detect(args.input, args.output_dir)
    elif args.command == "demo":
        handle_demo(args.image_name, args.attack_name, args.output_dir, args.base_dir)
    elif args.command == "experiments":
        handle_experiments(args.output_dir, args.repeats, args.base_dir)
    else:
        parser.error("Неизвестная команда.")


if __name__ == "__main__":
    main()
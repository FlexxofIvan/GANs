import warnings
from pathlib import Path
import torch
from PIL import Image
import argparse
from data_transform import DataTransform
import yaml


def data_collect(data_path: Path, output_path: Path, config_path:Path) -> None:

    data_path = data_path.resolve()
    output_path = output_path.resolve()
    config_path = config_path.resolve()

    with open(config_path, "r") as conf:
        config_dict = yaml.safe_load(conf)
    transform = DataTransform(config_dict)

    output_path.mkdir(parents=True, exist_ok=True)


    for num, file in enumerate(data_path.rglob("*")):
        if file.is_file() and file.suffix.lower() in {'.jpeg', '.jpg', '.png'}:
            try:
                with Image.open(file) as img:
                    tensor = transform(img)
                    torch.save(tensor, output_path/f"tensor_cat_{num}.pt")
            except Exception as e:
                print(f"не удалось обработать {file}: {e}")
        else:
            warnings.warn(f"{file.suffix.lower()} - неподдерживаемый формат, додик")





if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="перегоняем картинки в тензоры")

    parser.add_argument("--data_path",
                        type=Path,
                        help="директория с картинками"
                        )

    parser.add_argument("--out_path",
                        type=Path,
                        help="куда грузим тензоры"
                        )

    parser.add_argument("--data_config",
                        type=Path,
                        help="конфиг для обработки картинок"
                        )

    args = parser.parse_args()

    data_collect(data_path=args.data_path, output_path=args.out_path, config_path=args.data_config)
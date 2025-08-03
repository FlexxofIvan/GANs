import hydra
from omegaconf import DictConfig
from hydra.utils import instantiate
from pathlib import Path

from modules.data_modules.data_utils import get_loader
from modules.cat_model import CatGAN
from trainers import GAN_trainer


@hydra.main(config_path="../configs", config_name="training", version_base="1.3")
def main(cfg: DictConfig):

    device = cfg.device

    model_kwargs = cfg.model_args
    model = CatGAN(**model_kwargs).to(device)

    epoch_num = cfg.epoch_num
    loss = instantiate(cfg.loss_fn)
    save_path = cfg.save_path
    load_path = cfg.load_path

    optimizer_gen = instantiate(cfg.optimizer_gen, params=model.generator.parameters())
    optimizer_dis = instantiate(cfg.optimizer_dis, params=model.discriminator.parameters())

    scheduler_gen = instantiate(cfg.scheduler_gen, optimizer_gen) if cfg.scheduler_gen else None
    scheduler_dis = instantiate(cfg.scheduler_dis, optimizer_dis) if cfg.scheduler_dis else None

    trainer_kwargs = {
        "epoch_num": epoch_num,
        "gan": model,
        "optimizer_gen": optimizer_gen,
        "optimizer_dis": optimizer_dis,
        "loss_fn": loss,
        "load_path": load_path,
        "save_path": save_path,
        "scheduler_gen": scheduler_gen,
        "scheduler_dis": scheduler_dis,
        "device": device
    }

    data_path = Path(cfg.data_path)
    dir_path = Path(__file__).resolve().parents[1]
    data_path = dir_path/data_path
    dataset = get_loader(tensors_path=data_path)
    trainer = GAN_trainer(**trainer_kwargs)
    trainer.fit(dataset)


if __name__ == '__main__':
    main()
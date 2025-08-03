import torch
import torchvision
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from modules.base_modules.base_trainer import Trainer
from cat_model import CatGAN
from pathlib import Path

import mlflow
import mlflow.pytorch


pics_num = 10


class GAN_trainer(Trainer):

    def __init__(self,
                 epoch_num: int,
                 gan: CatGAN,
                 optimizer_gen: Optimizer,
                 optimizer_dis: Optimizer,
                 loss_fn: type,
                 load_path: Path = None,
                 save_path: Path = None,
                 scheduler_dis: _LRScheduler = None,
                 scheduler_gen: _LRScheduler = None,
                 device: str = 'cuda:0'
                 ) -> None:
        super().__init__(epoch_num=epoch_num,
                         loss_fn=loss_fn,
                         model=gan,
                         device=device
                         )

        self.device = device

        self.gen_optim = optimizer_gen
        self.dis_optim = optimizer_dis

        self.gen_sch = scheduler_gen
        self.dis_sch = scheduler_dis

        self.save_path = Path(__file__).resolve().parents[1]/save_path ###proj dir + rel path
        if load_path:
            self.load_path =  Path(__file__).resolve().parents[1]/load_path


    def epoch_iter(self):
        for epoch in range(1, self.num_epoch + 1):
            self.model.eval()
            with torch.no_grad():
                noise = torch.randn(pics_num, self.model.generator.latent_dim).to(self.device)
                pics = self.model.gen(noise)
                pics = (pics + 1) / 2
                pics = torchvision.utils.make_grid(pics)
            self.model.train()
            yield epoch, pics




    def fit(self,
            train_data: torch.utils.data.DataLoader,
            test_data: torch.utils.data.DataLoader = None,
            ) -> None:

        with mlflow.start_run() as _:
            mlflow.log_param("epochs", self.num_epoch)
            mlflow.log_param("latent_dim", self.model.generator.latent_dim)
            mlflow.log_param("loss_fn", self.loss_fn.__class__.__name__)
            mlflow.log_param("optimizer_gen", self.gen_optim.__class__.__name__)
            mlflow.log_param("optimizer_dis", self.dis_optim.__class__.__name__)
            if self.gen_sch:
                mlflow.log_param("scheduler_gen", self.gen_sch.__class__.__name__)
            if self.dis_sch:
                mlflow.log_param("scheduler_dis", self.dis_sch.__class__.__name__)


            if self.load_path:
                self.load_model()


            smooth_prob_factor = 0.9
            true_prob = smooth_prob_factor * torch.ones(1, 1).to(self.device)
            false_prob =  torch.zeros(1, 1).to(self.device)


            for epoch, pics in self.epoch_iter():
                mlflow.log_image(pics.permute(1, 2, 0).cpu().numpy(), f"epoch_{epoch}.png")
                gen_loss_total = 0
                dis_loss_total = 0

                for batch_x in train_data:
                    batch_x = batch_x.to(self.device)

                    batch_size = batch_x.shape[0]
                    trues = true_prob.repeat(batch_size, 1)###ones
                    fales = false_prob.repeat(batch_size, 1)

                    noise = torch.randn(batch_x.size(0), self.model.generator.latent_dim).to(self.device)
                    false_cats = self.model(model_mode= "false_data", x=noise)

                    g_loss = self.loss_fn(false_cats, trues)
                    self.gen_optim.zero_grad()
                    g_loss.backward()
                    self.gen_optim.step()


                    prediction_real = self.model(model_mode="true_data", x=batch_x)
                    noise = torch.randn(batch_size, self.model.generator.latent_dim).to(self.device)
                    #false_review = self.model(model_mode="false_data", x=noise)

                    with torch.no_grad():
                        fake_imgs = self.model.gen(noise).detach()
                    false_review = self.model.discriminator(fake_imgs)


                    d_loss = (self.loss_fn(prediction_real, trues) + self.loss_fn(false_review, fales)) / 2
                    self.dis_optim.zero_grad()
                    d_loss.backward()
                    self.dis_optim.step()


                    dis_loss_total += d_loss.item()
                    gen_loss_total += g_loss.item()


                avg_g_loss = gen_loss_total / len(train_data)
                avg_d_loss = dis_loss_total / len(train_data)

                mlflow.log_metric("gen_loss", avg_g_loss, step=epoch)
                mlflow.log_metric("dis_loss", avg_d_loss, step=epoch)

                print(f"Epoch {epoch}: Generator Loss = {avg_g_loss:.4f}, Discriminator Loss = {avg_d_loss:.4f}")
                filename = Path(f"checkpoint{epoch}.pt")
                self.save_model(filename)

              #  input_example = torch.randn(1, self.model.generator.latent_dim, dtype=torch.float32).to(self.device).cpu().numpy()
              #  model_cpu = copy.deepcopy(self.model).cpu()
               # valid_model = WrappedCatGAN(catgan=model_cpu)
               # mlflow.pytorch.log_model(valid_model, name=f"model_epoch_{epoch}",  input_example=input_example)


            mlflow.pytorch.log_model(self.model, name="final_model")

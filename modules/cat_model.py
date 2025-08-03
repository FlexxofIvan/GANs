import torch
from torch import nn
from layers import ConvBlock, ResBlock


class CatGen(nn.Module):
    def __init__(self,
                 latent_dim: int,
                 init_channels: int = 1024,
                 init_size: int = 4,
                 prob: float = 0.1,
                 alpha: float = 0.0
                 ) -> None:
        super().__init__()

        self.init_channels = init_channels
        self.init_size = init_size
        self.latent_dim = latent_dim

        self.prob = prob
        self.img_act = nn.Tanh()
        self.alpha = alpha

        self.projection = nn.Sequential(nn.Linear(self.latent_dim,
                                                  self.init_channels * self.init_size * self.init_size),
                                        nn.Unflatten(1,
                                                     (self.init_channels, self.init_size, self.init_size)),
                                        nn.LeakyReLU(self.alpha)
                                        )


        self.tconv1 = ConvBlock(in_channels=self.init_channels,
                                out_channels='half',
                                mode='transpose',
                                kernel_size=4,
                                drop_prob=self.prob,
                                alpha=self.alpha)


        self.tconv2 = ConvBlock(in_channels=self.init_channels // 2,
                                out_channels='half',
                                mode='transpose',
                                kernel_size=4,
                                drop_prob=self.prob,
                                alpha=self.alpha)

        self.res2 = ResBlock(channels=self.init_channels//4, kernel_size=5, drop_prob=self.prob, alpha=self.alpha)


        self.tconv3 = ConvBlock(in_channels=self.init_channels // 4,
                                out_channels='half',
                                mode='transpose',
                                kernel_size=4,
                                drop_prob=self.prob,
                                alpha=self.alpha)

        self.res3 = ResBlock(channels=128, kernel_size=5, drop_prob=self.prob, alpha=self.alpha)


        self.tconv4 = ConvBlock(in_channels=self.init_channels // 8,
                                out_channels=3,
                                mode='transpose',
                                kernel_size=4,
                                drop_prob=self.prob,
                                alpha=self.alpha)


    def forward(self, x):

        x = self.projection(x)
        x = self.tconv1(x)

        x = self.tconv2(x)
        x = self.res2(x)

        x = self.tconv3(x)
        x = self.res3(x)

        x = self.tconv4(x)
        return self.img_act(x)




class CatDis(nn.Module):

    def __init__(self,
                 final_channels: int,
                 prob: float = 0.1,
                 alpha: float = 0.0
                 ):
        super().__init__()

        self.final_channels = final_channels

        self.alpha = alpha
        self.prob = prob

        self.conv1 = ConvBlock(in_channels=3,
                               out_channels=self.final_channels // 8,
                               mode='conv',
                               kernel_size=4,
                               drop_prob=self.prob,
                               alpha=self.alpha
                               )


        self.conv2 = ConvBlock(in_channels=self.final_channels // 8,
                               out_channels='double',
                               mode='conv',
                               kernel_size=4,
                               drop_prob=self.prob,
                               alpha=self.alpha
                               )

        self.res2 = ResBlock(channels=self.final_channels//4, kernel_size=5, drop_prob=self.prob, alpha=self.alpha)


        self.conv3 = ConvBlock(in_channels=self.final_channels // 4,
                               out_channels='double',
                               mode='conv',
                               kernel_size=4,
                               drop_prob=self.prob,
                               alpha=self.alpha
                               )

        self.res3 = ResBlock(channels=self.final_channels//2, kernel_size=5, drop_prob=self.prob, alpha=self.alpha)


        self.conv4 = ConvBlock(in_channels=self.final_channels//2,
                              out_channels='double',
                              mode='conv',
                              kernel_size=4,
                              drop_prob=self.prob,
                              alpha=self.alpha
                              )


        self.pool = nn.Sequential(nn.Conv2d(self.final_channels, 1, (4, 4)),
                                  nn.Flatten()
                                  )


    def forward(self, x):
        x = self.conv1(x)

        x = self.conv2(x)
        #x = self.res2(x)

        x = self.conv3(x)
       # x = self.res3(x)

        x = self.conv4(x)
        x = self.pool(x)
        return x


class CatGAN(nn.Module):
    def __init__(self,
                 latent_dim: int,
                 channels: int,
                 init_size: int,
                 prob: float,
                 alpha: float
                ):
        super().__init__()

        self.generator = CatGen(latent_dim=latent_dim,
                          init_channels=channels,
                          init_size=init_size,
                          prob=prob,
                          alpha=alpha
                          )
        self.discriminator = CatDis(final_channels=channels,
                          prob=prob,
                          alpha=alpha
                          )


    def forward(self, model_mode: str, x) -> torch.Tensor:
        if model_mode == 'false_data':
            x = self.generator(x)
            return self.discriminator(x)

        elif model_mode == 'true_data':
            return self.discriminator(x)

        else:
            raise ValueError(f"no model mode named {model_mode}")


    def gen(self, noise) -> torch.Tensor:
        return self.generator(noise)



class WrappedCatGAN(torch.nn.Module):
    def __init__(self, catgan: CatGAN):
        super().__init__()
        self.catgan = catgan
        self.mode = "false_data"

    def forward(self, x):
        return self.catgan.forward(self.mode, x)
import torch.nn as nn
import torch



class ResBlock(nn.Module):
    def __init__(self,
                 channels: int,
                 kernel_size: int = 5,
                 drop_prob: float = 0.1,
                 alpha: float = 0,
                 padding: int|str = 'same'):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.LeakyReLU(alpha),
            nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(alpha),
            nn.Dropout(p=drop_prob),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        return x + self.gamma * self.block(x)



class ConvBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 mode: str,
                 out_channels: int|str,
                 kernel_size: int = 4,
                 drop_prob: float = 0.1,
                 alpha: float = 0,
                 ):
        super().__init__()

        if isinstance(out_channels, str):
            if out_channels == 'half':
                out_channels = in_channels//2
            elif out_channels == 'double':
                out_channels = in_channels*2
            else:
                raise ValueError(f"no out channels named {out_channels}")

        if mode == 'transpose':
            self.block = nn.Sequential(nn.ConvTranspose2d(in_channels, out_channels,
                                                           kernel_size=kernel_size,
                                                           stride=2,
                                                           padding=1),
                                        nn.BatchNorm2d(out_channels),
                                        nn.LeakyReLU(alpha),
                                        nn.Dropout(p=drop_prob)
                                        )
        elif mode == 'conv':
            self.block = nn.Sequential(nn.Conv2d(in_channels, out_channels,
                                                          kernel_size=kernel_size,
                                                          stride=2,
                                                          padding=1),
                                    #   nn.BatchNorm2d(out_channels),
                                       #nn.InstanceNorm2d(out_channels),
                                       nn.LeakyReLU(alpha),
                                       nn.Dropout(p=drop_prob)
                                       )
        else:
            raise ValueError(f"no mode named {out_channels}")


    def forward(self, x):
        return self.block(x)



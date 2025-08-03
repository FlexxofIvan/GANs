import torch
from torchvision.transforms import transforms


class DataTransform:
    def __init__(self, config: dict):
        self.transform = transforms.Compose([
        transforms.Resize((config['h_size'], config['w_size'])),
        transforms.ToTensor(),
        transforms.Normalize(config['mean'], config['std'])
        ])

    def __call__(self, x: torch.tensor):
        return self.transform(x)



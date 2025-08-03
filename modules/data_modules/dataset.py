from pathlib import Path
import torch
from torch.utils.data import Dataset


class CatsDataset(Dataset):
    def __init__(self, data_dir: Path):
        self.tensor_files = [f for f in data_dir.iterdir() if (f.is_file() and f.suffix == ".pt")]

    def __len__(self):
        return len(self.tensor_files)

    def __getitem__(self, idx):
        return torch.load(self.tensor_files[idx])





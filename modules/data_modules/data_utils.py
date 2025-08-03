from pathlib import Path
from torch.utils.data import DataLoader
from modules.data_modules.dataset import CatsDataset

def get_loader(tensors_path: Path, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
    tensors_path = tensors_path.resolve()
    dataset = CatsDataset(tensors_path)
    return DataLoader(dataset, shuffle=shuffle, batch_size=batch_size)

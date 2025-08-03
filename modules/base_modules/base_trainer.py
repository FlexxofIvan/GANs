from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Optional
import torch
from torch import nn


class Trainer(ABC):
    def __init__(self,
                 epoch_num: int,
                 loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                 optimizer: Optional[torch.optim.Optimizer] = None,
                 model: Optional[nn.Module] = None,
                 scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                 save_path: Optional[Path] = None,
                 load_path: Optional[Path] = None,
                 device: str = 'cuda:0'
                 ) -> None:

        self.model = model
        self.optim = optimizer
        self.scheduler = scheduler
        self.num_epoch = epoch_num
        self.loss_fn = loss_fn
        self.save_path = save_path
        self.load_path = load_path
        self.device = torch.device(device)

    @abstractmethod
    def fit(self,
            train_data: torch.utils.data.DataLoader,
            test_data: Optional[torch.utils.data.DataLoader] = None) -> None:
        pass

    @abstractmethod
    def epoch_iter(self):
        for epoch in range(1, self.num_epoch + 1):
            yield epoch

    def load_model(self) -> None:
        if self.load_path is None:
            raise ValueError("Load path is not specified.")
        self.model.load_state_dict(torch.load(self.load_path, map_location=self.device))
        self.model.to(self.device)

    def save_model(self, file: Path) -> None:
        if self.save_path is None:
            raise ValueError("Save path is not specified.")
        torch.save(self.model.state_dict(), self.save_path/file)





import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

class nnUNetTrainerBalanced85(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset=False, device=device)
        self.num_epochs = 150
        self.initial_lr = 5e-5  
        
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.network.parameters(), 
                                      lr=self.initial_lr,
                                      weight_decay=3e-5,
                                      betas=(0.9, 0.999))  
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 
                                                                mode='max',
                                                                factor=0.7,
                                                                patience=5)
        return optimizer, scheduler

import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

class nnUNetTrainerBrainKidneyNoValidation(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset=False, device=device)
        self.num_epochs = 15
        self.initial_lr = 5e-5
        
    def initialize(self):
        super().initialize()
        self.num_val_epochs_per_validation = 999999
        self.num_epochs_per_validation = 999999
        
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.network.parameters(), 
                                      lr=self.initial_lr,
                                      weight_decay=3e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.num_epochs)
        return optimizer, scheduler
    
    def perform_actual_validation(self, save_probabilities: bool = False):
        self.logger.log_text("Skipping validation - no validation mode")
        return
        
    def save_checkpoint(self, filename: str = None) -> None:
        if filename is None:
            filename = f'checkpoint_epoch_{self.current_epoch}.pth'
        super().save_checkpoint(filename)
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
import numpy as np

class nnUNetTrainerCapture89(nnUNetTrainer):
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
    
    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        
        if hasattr(self, 'logger') and hasattr(self.logger, 'my_fantastic_logging'):
            logs = self.logger.my_fantastic_logging
            if 'train_pseudo_dice' in logs and len(logs['train_pseudo_dice']) > 0:
                pseudo_dice = logs['train_pseudo_dice'][-1]
                avg_dice = np.mean(pseudo_dice)
                
                if avg_dice > 0.85:
                    print(f"\nHigh performance detected: {pseudo_dice}, Average: {avg_dice:.4f}")
                    checkpoint_name = f"checkpoint_epoch_{self.current_epoch}_dice_{avg_dice:.4f}.pth"
                    self.save_checkpoint(checkpoint_name)
                    print(f"Saved: {checkpoint_name}")
                    
                    if avg_dice > 0.88:
                        self.save_checkpoint("checkpoint_best_high.pth")

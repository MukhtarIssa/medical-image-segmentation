from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from os.path import join
import torch
import numpy as np

class nnUNetTrainerNoUnpackFixed2(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset=False, device=device)
        self.patience = 50
        self.best_val_dice = 0
        self.epochs_without_improvement = 0
        self.min_improvement = 0.001
        self.organ_weights = {1: 1.5, 2: 0.8, 3: 1.0}
        print(f"Initialized trainer with early stopping (patience={self.patience})")
        print(f"Organ weights: {self.organ_weights}")
        print("Training from compressed .npz files")
    
    def on_train_epoch_end(self, *args, **kwargs):
        """Fixed early stopping with proper dice extraction"""
        super().on_train_epoch_end(*args, **kwargs)
        
        if hasattr(self.logger, 'my_fantastic_logging') and \
           'ema_fg_dice' in self.logger.my_fantastic_logging and \
           len(self.logger.my_fantastic_logging['ema_fg_dice']) > 0:
            
            current_val_dice = self.logger.my_fantastic_logging['ema_fg_dice'][-1]
            
            if current_val_dice > self.best_val_dice + self.min_improvement:
                print(f"\nValidation Dice improved: {self.best_val_dice:.4f} -> {current_val_dice:.4f}")
                self.best_val_dice = current_val_dice
                self.epochs_without_improvement = 0
                self.save_checkpoint(join(self.output_folder, "model_best.pth"))
            else:
                self.epochs_without_improvement += 1
                print(f"\nNo improvement for {self.epochs_without_improvement} epochs (best: {self.best_val_dice:.4f})")
                
            if self.epochs_without_improvement >= self.patience:
                print(f"\nEarly stopping triggered after {self.current_epoch} epochs!")
                print(f"Best validation Dice: {self.best_val_dice:.4f}")
                self.current_epoch = self.num_epochs

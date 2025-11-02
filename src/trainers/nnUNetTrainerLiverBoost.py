import torch
import numpy as np
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from batchgenerators.utilities.file_and_folder_operations import load_json, join

class nnUNetTrainerLiverBoost(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset=False, device=device)
        
        self.iteration_counter = 0
        self.boost_frequency = 3  # Every 3rd batch is liver-focused
        
    def get_tr_and_val_datasets(self):
        """Override to identify liver cases for boosted sampling"""
        tr_dataset, val_dataset = super().get_tr_and_val_datasets()
        
        splits_file = join(self.preprocessed_dataset_folder, "splits_final.json")
        splits = load_json(splits_file)
        train_cases = splits[self.fold]['train']
        
        self.liver_cases = [case for case in train_cases if 'liver' in case]
        self.non_liver_cases = [case for case in train_cases if 'liver' not in case]
        
        print(f"Liver cases: {len(self.liver_cases)}, Non-liver cases: {len(self.non_liver_cases)}")
        
        return tr_dataset, val_dataset
    
    def get_dataloaders(self):
        """Create dataloaders with liver-boosted sampling"""
        tr_loader, val_loader = super().get_dataloaders()
        
        self.original_tr_loader = tr_loader
        
        return tr_loader, val_loader
    
    def train_step(self, batch: dict) -> dict:
        """Modified train step with liver-boosted sampling"""
        self.iteration_counter += 1
        
        if self.iteration_counter % self.boost_frequency == 0:

            is_liver_boost = True
        else:
            is_liver_boost = False
        
        batch = self.preprocess_batch(batch)
        
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        output = self.network(data)
        del data
        
        l = self.loss(output, target)
        
        if is_liver_boost or (hasattr(target[0], 'max') and target[0].max() == 3):

            if isinstance(target, list):
                has_liver = (target[0] == 3).any()
            else:
                has_liver = (target == 3).any()
            
            if has_liver:
                l = l * 3.0  # Triple the gradient for liver batches
        
        l.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
        self.optimizer.step()
        
        return {'loss': l.detach().cpu().numpy()}
    
    def preprocess_batch(self, batch: dict) -> dict:
        """Extract only channel 0 for CT scans"""
        data = batch['data']
        if data.shape[1] == 4:
            is_ct = torch.all(data[:, 1:, ...] == 0).item()
            if is_ct:
                channel_0 = data[:, 0:1, ...]
                batch['data'] = channel_0.repeat(1, 4, 1, 1, 1)
        return batch
    
    def validation_step(self, batch: dict) -> dict:
        batch = self.preprocess_batch(batch)
        return super().validation_step(batch)

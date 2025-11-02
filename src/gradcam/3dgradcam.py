import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle

checkpoint_path = "/home/ubuntu/nnUNet_results/Dataset999_UnifiedTumor/nnUNetTrainerCapture89__nnUNetPlans__3d_fullres/fold_0/checkpoint_manual_b0.939_k0.937_l0.758_avg0.878.pth"
model_checkpoint = torch.load(checkpoint_path, map_location='cuda')

import sys
sys.path.append('/home/ubuntu/.local/lib/python3.10/site-packages')
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

trainer_name = model_checkpoint.get('trainer_name', 'nnUNetTrainerCapture89')
init_params = model_checkpoint.get('init_args', {})

class NetworkLoader:
    def __init__(self):
        self.device = torch.device('cuda')
        
    def build_network_from_checkpoint(self, checkpoint):
        from dynamic_network_architectures.architectures.unet import PlainConvUNet, ResidualEncoderUNet
        from dynamic_network_architectures.building_blocks.helper import get_matching_instancenorm
        
        model_weights = checkpoint['network_weights']
        
        has_skip_connections = any('skip' in k for k in model_weights.keys())
        
        if has_skip_connections:
            UNetClass = ResidualEncoderUNet
        else:
            UNetClass = PlainConvUNet
            
        network = UNetClass(
            input_channels=4,
            n_stages=6,
            features_per_stage=[32, 64, 128, 256, 320, 320],
            conv_op=torch.nn.Conv3d,
            kernel_sizes=[[3, 3, 3]] * 6,
            strides=[[1, 1, 1], [2, 2, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]],
            n_blocks_per_stage=[1, 3, 4, 6, 6, 6] if has_skip_connections else [2] * 6,
            num_classes=4,
            n_conv_per_stage_decoder=[1] * 5 if has_skip_connections else [2] * 5,
            conv_bias=True,
            norm_op=get_matching_instancenorm(torch.nn.Conv3d),
            norm_op_kwargs={'eps': 1e-5, 'affine': True},
            dropout_op=None,
            nonlin=torch.nn.LeakyReLU,
            nonlin_kwargs={'inplace': True},
            deep_supervision=True
        )
        
        loading_result = network.load_state_dict(model_weights, strict=False)
        
        return network

loader = NetworkLoader()
model = loader.build_network_from_checkpoint(model_checkpoint)
model = model.cuda()
model.eval()

class GradCAM3D:
    def __init__(self, model):
        self.model = model
        self.saved_gradients = []
        self.saved_activations = []
        self.hook_handles = []
        
        for stage_num, encoder_stage in enumerate(self.model.encoder.stages):
            for layer in encoder_stage.modules():
                if isinstance(layer, torch.nn.Conv3d):
                    forward_hook = layer.register_forward_hook(self.store_activation)
                    backward_hook = layer.register_backward_hook(self.store_gradient)
                    self.hook_handles.extend([forward_hook, backward_hook])
                    break
    
    def store_activation(self, module, input, output):
        self.saved_activations.append(output.detach())
    
    def store_gradient(self, module, grad_input, grad_output):
        self.saved_gradients.append(grad_output[0].detach())
    
    def create_3d_heatmap(self, input_vol, target_class, layer_index=-1):
        self.saved_gradients = []
        self.saved_activations = []
        
        input_vol.requires_grad_()
        model_output = self.model(input_vol)
        
        if isinstance(model_output, (list, tuple)):
            model_output = model_output[0]
        
        self.model.zero_grad()
        
        target_output = model_output[0, target_class]
        class_score = target_output.mean()
        class_score.backward()
        
        if self.saved_gradients and self.saved_activations:
            target_grad = self.saved_gradients[layer_index][0]
            target_activation = self.saved_activations[layer_index][0]
            
            importance_weights = target_grad.mean(dim=(1, 2, 3))
            
            heatmap_3d = torch.zeros(target_activation.shape[1:]).cuda()
            for channel_idx, weight in enumerate(importance_weights):
                heatmap_3d += weight * target_activation[channel_idx]
            
            heatmap_3d = torch.relu(heatmap_3d)
            if heatmap_3d.max() > 0:
                heatmap_3d = heatmap_3d / heatmap_3d.max()
            
            return heatmap_3d.cpu().numpy()
        else:
            return np.zeros((32, 32, 32))
    
    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()

gradcam = GradCAM3D(model)

test_samples = [
    ('Brain', '/home/ubuntu/nnUNet_preprocessed/Dataset999_UnifiedTumor/nnUNetPlans_3d_fullres/brain_000.npz', 1, 93.9),
    ('Kidney', '/home/ubuntu/nnUNet_preprocessed/Dataset999_UnifiedTumor/nnUNetPlans_3d_fullres/kidney_0000.npz', 2, 93.7),
    ('Liver', '/home/ubuntu/nnUNet_preprocessed/Dataset999_UnifiedTumor/nnUNetPlans_3d_fullres/liver_0000.npz', 3, 75.8)
]

main_fig = plt.figure(figsize=(20, 15))

for sample_idx, (organ_name, data_path, class_id, dice_score) in enumerate(test_samples):
    
    loaded_data = np.load(data_path)
    volume_data = loaded_data['data']
    ground_truth = loaded_data['seg']
    
    input_volume = torch.from_numpy(volume_data).float().unsqueeze(0).cuda()
    
    attention_volume = gradcam.create_3d_heatmap(input_volume, class_id, layer_index=-1)
    
    if attention_volume.shape != volume_data[0].shape:
        from scipy.ndimage import zoom
        scale_factors = np.array(volume_data[0].shape) / np.array(attention_volume.shape)
        attention_volume = zoom(attention_volume, scale_factors, order=1)
    
    if np.any(ground_truth > 0):
        tumor_locations = np.where(ground_truth.sum(axis=(0,1)) > 0)[0]
        middle_slice = tumor_locations[len(tumor_locations)//2] if len(tumor_locations) > 0 else volume_data.shape[3]//2
    else:
        middle_slice = volume_data.shape[3]//2
    
    ax1 = plt.subplot(3, 5, sample_idx*5 + 1)
    ax1.imshow(volume_data[0, :, :, middle_slice].T, cmap='gray')
    ax1.imshow(attention_volume[:, :, middle_slice].T, cmap='jet', alpha=0.4)
    ax1.set_title(f'{organ_name} - Axial\n({dice_score}% Dice)')
    ax1.axis('off')
    
    ax2 = plt.subplot(3, 5, sample_idx*5 + 2)
    center_x = volume_data.shape[1]//2
    ax2.imshow(volume_data[0, center_x, :, :].T, cmap='gray')
    ax2.imshow(attention_volume[center_x, :, :].T, cmap='jet', alpha=0.4)
    ax2.set_title('Sagittal')
    ax2.axis('off')
    
    ax3 = plt.subplot(3, 5, sample_idx*5 + 3)
    center_y = volume_data.shape[2]//2
    ax3.imshow(volume_data[0, :, center_y, :].T, cmap='gray')
    ax3.imshow(attention_volume[:, center_y, :].T, cmap='jet', alpha=0.4)
    ax3.set_title('Coronal')
    ax3.axis('off')
    
    ax4 = plt.subplot(3, 5, sample_idx*5 + 4)
    max_projection = np.max(attention_volume, axis=2)
    visualization = ax4.imshow(max_projection.T, cmap='jet')
    ax4.set_title('3D GradCAM MIP')
    ax4.axis('off')
    
    ax5 = plt.subplot(3, 5, sample_idx*5 + 5)
    ax5.imshow(volume_data[0, :, :, middle_slice].T, cmap='gray')
    if np.any(ground_truth[:, :, middle_slice] > 0):
        tumor_mask = np.ma.masked_where(ground_truth[:, :, middle_slice].T == 0, ground_truth[:, :, middle_slice].T)
        ax5.imshow(tumor_mask, cmap='Reds', alpha=0.5)
    ax5.set_title('Ground Truth')
    ax5.axis('off')

plt.suptitle('3D Attention Analysis - 87.8% Model on Real Tumor Samples', fontsize=20)
plt.tight_layout()
plt.savefig('3d_gradcam_analysis.png', dpi=300, bbox_inches='tight')

volume_fig, volume_axes = plt.subplots(1, 3, figsize=(15, 5))

for organ_idx, (organ_name, _, _, dice_score) in enumerate(test_samples):
    current_ax = volume_axes[organ_idx]
    
    num_slices = 5
    selected_slices = np.linspace(0, attention_volume.shape[2]-1, num_slices).astype(int)
    
    projection_map = np.zeros((attention_volume.shape[0], attention_volume.shape[1]))
    for slice_num, slice_idx in enumerate(selected_slices):
        weight_factor = (slice_num + 1) / num_slices
        projection_map += weight_factor * attention_volume[:, :, slice_idx]
    
    if projection_map.max() > 0:
        projection_map = projection_map / projection_map.max()
    
    current_ax.imshow(projection_map.T, cmap='hot')
    current_ax.set_title(f'{organ_name} 3D Attention\n({dice_score}% Dice)')
    current_ax.axis('off')

plt.suptitle('3D Attention Patterns by Organ Type', fontsize=16)
plt.tight_layout()
plt.savefig('3d_attention_volumes.png', dpi=300)

gradcam.remove_hooks()
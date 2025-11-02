# Model Checkpoints

Due to file size limitations, trained model checkpoints are hosted externally.

## Download Checkpoints

**Full project evidence including checkpoints**: 
https://www.dropbox.com/scl/fi/374ydp60cf6yc5rz6nbhe/supporting-evidence-20250823T060908Z-1-001.zip?rlkey=bc7s6w8w4hwokuf4y88knv9kh&st=tc48exru&dl=0

## Available Models

### Tri-Organ Model (Capture89)
- **Performance**: 87.8% average Dice
  - Brain: 93.9%
  - Kidney: 93.7%
  - Liver: 75.8%
- **File**: capture89_best.pth
- **Size**: Approximately 500MB
- **Training**: 100 epochs, AdamW optimizer (lr=5e-5)

### Brain-Kidney Model (Final)
- **Performance**: 93.15% average Dice
  - Brain: 92.51%
  - Kidney: 93.78%
- **File**: brain_kidney_final.pth
- **Size**: Approximately 450MB
- **Training**: 9 epochs, cosine annealing

## Usage
```python
import torch
from nnunet.network_architecture.generic_UNet import Generic_UNet

# Load model
model = Generic_UNet(...)
checkpoint = torch.load('capture89_best.pth')
model.load_state_dict(checkpoint['state_dict'])
model.eval()
```

## Contact

For questions about the checkpoints or to request specific model files, contact: Mukhtarissa27@outlook.com
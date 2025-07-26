# Unified Robot Policy: GR00T + ACT Integration

This directory contains the integration of NVIDIA's Isaac GR00T foundation model with the Human-Policy Action Chunking Transformer (ACT) to create a unified robot control system.

## Overview

The integration provides:

- **Data Bridge**: Converts Human-Policy HDF5 format to GR00T LeRobot format
- **Policy Fusion**: Intelligent switching between GR00T and ACT based on task requirements  
- **Unified Training**: Single pipeline to train both models and create fusion policies
- **Cross-Platform Support**: CPU, CUDA, and Apple Silicon (MPS) compatibility

## Architecture

```
Human Demonstrations (HDF5) 
    ↓
Data Bridge Converter
    ↓
LeRobot Format (Parquet)
    ↓
┌─────────────────┬─────────────────┐
│   GR00T Model   │   ACT Model     │
│   (Foundation)  │ (Demonstration) │
└─────────────────┴─────────────────┘
    ↓
Fusion Policy (Intelligent Switching)
    ↓
Unified Robot Control
```

## Quick Start

### 1. Convert Data Only

```bash
python train_fused.py --convert-data-only --device cpu
```

### 2. Full Training Pipeline

```bash
# Create configuration file
python train_fused.py --create-config my_config.yaml

# Run full pipeline
python train_fused.py --config my_config.yaml --device cpu
```

### 3. Test Fusion Policy

```python
from fusion_policy import create_fusion_policy, PolicyMode
import numpy as np

# Create fusion policy
config = {
    'act_config_path': 'CosmicBrain_HumanPolicy-main/hdt/configs/models/act_resnet.yaml',
    'device': 'cpu',
    'mode': PolicyMode.AUTO_SELECT
}
fusion_policy = create_fusion_policy(config)

# Test with sample observation
obs = {
    'qpos': np.random.randn(20),
    'images': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
    'instruction': 'pick up the red cup'
}
action = fusion_policy.predict_action(obs)
print(f"Predicted action: {action}")
```

## Components

### 1. Data Bridge (`data_bridge.py`)
Converts between data formats:
- **Input**: Human-Policy HDF5 (qpos, images, actions, is_pad)
- **Output**: GR00T LeRobot Parquet (observation.state, observation.images.ego_view, action)

### 2. Policy Fusion (`fusion_policy.py`)
Unified policy with operation modes:
- **GR00T Foundation**: Language-conditioned tasks and zero-shot behaviors
- **ACT Demonstration**: Precise demonstration replication
- **Hybrid**: Weighted combination of both models
- **Auto-Select**: Intelligent mode selection based on task requirements

### 3. Training Pipeline (`train_fused.py`)
Complete training workflow:
- Data conversion from HDF5 to LeRobot format
- ACT model training on original demonstrations
- GR00T model fine-tuning on converted data
- Fusion policy creation and testing

## Configuration

Edit `training_config.yaml` to customize training:

```yaml
device: 'cpu'  # 'cpu', 'cuda', or 'mps'

# Training stages
convert_data: true
train_act: true
train_gr00t: true
train_fusion: true

# Model-specific configurations
act_training:
  batch_size: 8
  num_epochs: 1000
  lr: 0.0001

gr00t_training:
  model_path: 'nvidia/GR00T-N1.5-3B'
  batch_size: 4
  num_epochs: 100
  lr: 0.00001
```

## Policy Modes

The fusion policy supports different operation modes:

1. **GROOT_FOUNDATION**: Uses GR00T for language-conditioned tasks
2. **ACT_DEMONSTRATION**: Uses ACT for precise demonstration replication
3. **HYBRID**: Combines both models with confidence-based weighting
4. **AUTO_SELECT**: Automatically chooses the best model based on input

## Data Format Conversion

### Human-Policy HDF5 Format
```python
{
    'qpos': [seq_len, state_dim],      # Joint positions
    'images': [seq_len, H, W, 3],      # Camera observations  
    'actions': [seq_len, action_dim],   # Target actions
    'is_pad': [seq_len],               # Padding mask
}
```

### GR00T LeRobot Format
```python
{
    'observation.state.joint_0': [value],
    'observation.images.ego_view': 'path/to/video.mp4',
    'action.joint_0': [value],
    'episode_index': [value],
    'frame_index': [value],
    'timestamp': [value]
}
```

## Intelligent Policy Selection

The fusion policy automatically selects the appropriate model based on:

- **Language Instructions**: GR00T for language-conditioned tasks
- **Visual Complexity**: GR00T for novel objects/scenes  
- **Learned Patterns**: ACT for familiar demonstration sequences
- **Confidence Scores**: Dynamic switching based on model confidence

## File Structure

```
unified-robot-policy/
├── data_bridge.py           # Data format conversion
├── fusion_policy.py         # Unified policy
├── train_fused.py          # Training pipeline
├── training_config.yaml    # Configuration
├── INTEGRATION_README.md   # This file
└── CosmicBrain_HumanPolicy-main/  # ACT implementation
```

## Integration Status

✅ **Completed Steps:**
1. Created unified-robot-policy directory structure
2. Copied CosmicBrain_HumanPolicy-main as base
3. Added GR00T model integration stubs
4. Created data bridge module (data_bridge.py)
5. Created policy fusion module (fusion_policy.py)
6. Created training pipeline integration (train_fused.py)

🔄 **Next Steps:**
7. Setup unified environment with dependencies
8. Test data conversion on actual HDF5 files
9. Test fusion policy with sample data
10. Run end-to-end training pipeline

This integration enables leveraging both foundation model capabilities and demonstration learning for enhanced robot control performance.
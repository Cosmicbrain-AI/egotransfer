# Video-to-LeRobot Conversion Pipeline

This comprehensive pipeline converts human demonstration videos from research papers into LeRobot-compatible action sequences using state-of-the-art action inference models.

## 🎯 Overview

The pipeline provides end-to-end conversion from raw video files to structured robot action data, enabling researchers to:

- Extract robot actions from human demonstration videos
- Convert research paper videos into training data
- Generate LeRobot-compatible datasets
- Support multiple robot embodiments and action spaces

## 🏗️ Architecture

```
Video Input → Video Processing → Action Inference → Data Formatting → LeRobot Output
     ↓              ↓                ↓                ↓               ↓
  .mp4/.avi    Frame extraction   HDT/GR00T        HDF5 → Parquet   Dataset ready
              Preprocessing       Models            Conversion       for training
```

### Core Components

1. **Video Processor** (`video_processor.py`): Handles video loading, preprocessing, and frame extraction
2. **Action Inference** (`action_inference.py`): Infers robot actions using HDT or GR00T models  
3. **Data Bridge** (`data_bridge.py`): Converts between data formats (HDF5 ↔ LeRobot)
4. **Pipeline** (`video_to_lerobot_pipeline.py`): Orchestrates the complete conversion process

## 🚀 Quick Start

### Basic Usage

```python
from video_to_lerobot_pipeline import VideoToLeRobotPipeline

# Initialize pipeline (uses dummy actions if no model provided)
pipeline = VideoToLeRobotPipeline(
    model_type="hdt",  # or "groot"
    output_dir="./lerobot_data"
)

# Convert a video
result = pipeline.process_video(
    video_path="demo_video.mp4",
    task_description="Object manipulation task",
    target_fps=10.0,
    max_duration=30.0
)

print(f"✅ Converted to: {result['lerobot_data_path']}")
```

### Command Line Usage

```bash
# Single video conversion
python video_to_lerobot_pipeline.py demo.mp4 --model_type hdt --output_dir ./output

# Multiple videos
python video_to_lerobot_pipeline.py *.mp4 --model_type groot --target_fps 15
```

### Using Real Models

```python
# HDT Model (Humanoid robots)
pipeline = VideoToLeRobotPipeline(
    model_type="hdt",
    model_path="./checkpoints/hdt_humanoid.ckpt",
    config_path="./config/hdt_config.yaml",
    device="cuda"
)

# GR00T Model (Multi-embodiment)
pipeline = VideoToLeRobotPipeline(
    model_type="groot",
    model_path="nvidia/GR00T-N1.5-3B",
    embodiment_tag="gr1",
    device="cuda"
)
```

## 🤖 Supported Models

### HDT (Human Diffusion Transformer)
- **Specialization**: Humanoid robots (H1, etc.)
- **Action Space**: 128-dimensional (full body + hands)
- **Input**: RGB images + joint positions
- **Output**: 64-step action sequences
- **Strengths**: High-fidelity human motion capture

### GR00T (Foundation Model)
- **Specialization**: Multi-embodiment robotics
- **Action Space**: Embodiment-specific (7-DOF arms, etc.)
- **Input**: Multi-camera RGB + state
- **Output**: 16-step action sequences  
- **Strengths**: Generalizable across robot types

## 📊 Data Flow

### Input Formats
- **Video**: MP4, AVI, MOV (any OpenCV-supported format)
- **Resolution**: Any (automatically resized)
- **FPS**: Any (resampled to target FPS)
- **Duration**: Any (can be limited)

### Processing Pipeline
1. **Video Loading**: Extract frames using OpenCV
2. **Preprocessing**: Resize, normalize, create multi-camera views
3. **Temporal Processing**: Keyframe extraction, subsampling
4. **Action Inference**: Model prediction with post-processing
5. **Data Alignment**: Sync actions with video frames
6. **Format Conversion**: HDF5 → LeRobot Parquet format

### Output Formats
- **LeRobot Dataset**: Parquet files with standard schema
- **Videos**: MP4 files with synchronized actions
- **Metadata**: JSON files with episode information
- **Action Sequences**: Numpy arrays with robot commands

## ⚙️ Configuration

### Pipeline Configuration (`config/pipeline_config.yaml`)

```yaml
model:
  type: "hdt"  # or "groot"
  hdt:
    model_path: "./checkpoints/hdt_model.ckpt"
    config_path: "./config/hdt_config.yaml"
  groot:
    model_path: "nvidia/GR00T-N1.5-3B"
    embodiment_tag: "gr1"

video:
  target_fps: 10.0
  max_duration: 30.0
  
action_processing:
  smoothing:
    enabled: true
    window_size: 3
  velocity_limits:
    enabled: true
    max_velocity: 2.0
```

### Model-Specific Settings

**HDT Configuration:**
```yaml
common:
  img_history_size: 1
  action_chunk_size: 64
  num_cameras: 2
  state_dim: 128
  action_dim: 128
```

**GR00T Configuration:**
```yaml
embodiment: "gr1"
denoising_steps: 4
action_horizon: 16
modality_config:
  video.ego_camera:
    shape: [224, 224, 3]
```

## 📚 Examples

### Example 1: Research Paper Video

```python
# Convert a manipulation demo from a robotics paper
result = pipeline.process_video(
    "paper_demo.mp4",
    task_description="Bimanual object manipulation",
    target_fps=15.0
)
```

### Example 2: Batch Processing

```python
# Process multiple demonstration videos
videos = ["demo1.mp4", "demo2.mp4", "demo3.mp4"]
descriptions = ["grasping", "placing", "tool_use"]

results = pipeline.process_multiple_videos(
    video_paths=videos,
    task_descriptions=descriptions
)

# Generate dataset summary
summary = pipeline.create_dataset_summary(results)
```

### Example 3: Custom Preprocessing

```python
from video_processor import VideoToActionPreprocessor

# Custom video preprocessing
preprocessor = VideoToActionPreprocessor(backend="hdt")
processed = preprocessor.process_video_file(
    "demo.mp4",
    target_fps=20.0,
    max_duration=60.0
)
```

### Example 4: Action Post-Processing

```python
from action_inference import ActionSequenceProcessor

# Custom action smoothing and limits
processor = ActionSequenceProcessor(
    smoothing_window=5,
    max_velocity=1.5,
    max_acceleration=3.0
)

smoothed_actions = processor.process_sequence(raw_actions)
```

## 🔧 Advanced Features

### Multi-Model Ensemble

```python
from action_inference import MultiModelActionInference

# Combine multiple models for better predictions
ensemble = MultiModelActionInference(
    models=[hdt_model, groot_model],
    weights=[0.7, 0.3]
)
```

### Quality Validation

```python
def validate_actions(actions):
    # Check for outliers, discontinuities, etc.
    is_valid = check_action_bounds(actions)
    is_smooth = check_smoothness(actions)
    return is_valid and is_smooth
```

### Custom Data Formats

```python
# Extend the pipeline for custom output formats
class CustomPipeline(VideoToLeRobotPipeline):
    def _convert_to_custom_format(self, data):
        # Custom conversion logic
        pass
```

## 📈 Performance Optimization

### GPU Acceleration
- Use CUDA for video processing and model inference
- Batch multiple video segments for efficiency
- Enable mixed precision (fp16) for faster inference

### Memory Management
- Stream video processing for large files
- Use temporal subsampling to reduce memory usage
- Implement frame caching for repeated processing

### Batch Processing
- Process multiple videos in parallel
- Use queue-based processing for large datasets
- Implement checkpointing for long-running jobs

## 🧪 Testing & Validation

### Unit Tests
```bash
python -m pytest tests/test_video_processor.py
python -m pytest tests/test_action_inference.py
python -m pytest tests/test_pipeline.py
```

### Integration Tests
```bash
python tests/integration_test.py --video test_data/demo.mp4
```

### Quality Checks
- Action continuity validation
- Video-action synchronization checks
- LeRobot format compliance verification

## 🔍 Debugging & Troubleshooting

### Common Issues

**1. Video Loading Errors**
```python
# Check video format and codec
import cv2
cap = cv2.VideoCapture("video.mp4")
print(f"Opened: {cap.isOpened()}")
print(f"FPS: {cap.get(cv2.CAP_PROP_FPS)}")
```

**2. Model Loading Issues**
```python
# Verify model files exist and are accessible
from pathlib import Path
model_path = Path("./checkpoints/model.ckpt")
print(f"Model exists: {model_path.exists()}")
print(f"Size: {model_path.stat().st_size if model_path.exists() else 'N/A'}")
```

**3. Action Inference Problems**
```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Check action bounds and statistics
print(f"Action mean: {np.mean(actions, axis=0)}")
print(f"Action std: {np.std(actions, axis=0)}")
print(f"Action range: [{np.min(actions):.3f}, {np.max(actions):.3f}]")
```

### Performance Profiling

```python
import time

# Profile pipeline components
start_time = time.time()
processed_data = preprocessor.process_video_file(video_path)
print(f"Preprocessing: {time.time() - start_time:.2f}s")

start_time = time.time()
actions = model.infer_actions(processed_data)
print(f"Inference: {time.time() - start_time:.2f}s")
```

## 🤝 Integration with LeRobot

### Dataset Structure
The pipeline generates LeRobot-compatible datasets with this structure:

```
lerobot_data/
├── data/
│   ├── episode_000000.parquet
│   ├── episode_000001.parquet
│   └── ...
├── videos/
│   ├── episode_000000.mp4
│   ├── episode_000001.mp4  
│   └── ...
├── meta.json
└── dataset_summary.json
```

### Loading in LeRobot

```python
from lerobot.datasets import LeRobotDataset

# Load converted dataset
dataset = LeRobotDataset("path/to/lerobot_data")

# Access episodes
for episode in dataset:
    observations = episode["observation"]
    actions = episode["action"]
    # Train your model...
```

## 📝 Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{video_to_lerobot_pipeline,
  title={Video-to-LeRobot Conversion Pipeline},
  author={Unified Robot Policy Contributors},
  year={2024},
  url={https://github.com/antopatrex1/unified-robot-policy}
}
```

## 🆘 Support

- **Issues**: [GitHub Issues](https://github.com/antopatrex1/unified-robot-policy/issues)
- **Documentation**: See `examples/` directory
- **Discussions**: [GitHub Discussions](https://github.com/antopatrex1/unified-robot-policy/discussions)

## 🎉 Examples in Action

Check out the `examples/` directory for:
- **Quick Start**: Basic conversion examples
- **Advanced Usage**: Complex scenarios and customization
- **Real-world Cases**: Processing actual research videos
- **Performance Tips**: Optimization techniques

---

**Ready to convert your videos to robot actions? Start with the [Quick Start Example](examples/quick_start_example.py)! 🚀**
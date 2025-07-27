#!/usr/bin/env python3
"""
Advanced Usage Examples for Video-to-LeRobot Pipeline

This module contains comprehensive examples showing advanced features
and customization options for the video conversion pipeline.

Author: Claude Code Assistant
"""

import sys
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List

# Add the repo root to Python path
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from video_to_lerobot_pipeline import VideoToLeRobotPipeline
from video_processor import VideoToActionPreprocessor
from action_inference import ActionInferenceFactory, MultiModelActionInference
from action_inference import ActionSequenceProcessor


def custom_preprocessing_example():
    """
    Example showing custom video preprocessing options
    """
    print("🎥 Custom Video Preprocessing Example")
    print("-" * 40)
    
    # Initialize preprocessor with custom settings
    preprocessor = VideoToActionPreprocessor(backend="hdt", device="cuda")
    
    # Process video with custom parameters
    video_path = "path/to/demo_video.mp4"
    
    if Path(video_path).exists():
        processed_data = preprocessor.process_video_file(
            video_path,
            target_fps=15.0,  # Higher FPS for detailed motion
            max_duration=45.0  # Longer duration
        )
        
        print(f"✅ Processed {processed_data['num_frames']} frames")
        print(f"📊 Original FPS: {processed_data['original_fps']}")
    else:
        print(f"⚠️  Video file not found: {video_path}")


def ensemble_action_inference_example():
    """
    Example using ensemble of multiple models for action inference
    """
    print("\n🤖 Ensemble Action Inference Example")
    print("-" * 42)
    
    try:
        # Create multiple models
        models = []
        
        # HDT model
        hdt_model = ActionInferenceFactory.create_inference_model(
            "hdt",
            model_path="./checkpoints/hdt_model_1.ckpt",
            config_path="./config/hdt_config.yaml"
        )
        models.append(hdt_model)
        
        # Another HDT model with different training
        hdt_model_2 = ActionInferenceFactory.create_inference_model(
            "hdt", 
            model_path="./checkpoints/hdt_model_2.ckpt",
            config_path="./config/hdt_config.yaml"
        )
        models.append(hdt_model_2)
        
        # Create ensemble with weighted averaging
        ensemble = MultiModelActionInference(
            models=models,
            weights=[0.6, 0.4]  # First model gets more weight
        )
        
        # Dummy observation for testing
        dummy_obs = {
            'images': np.random.randn(1, 1, 2, 3, 224, 308),  # HDT format
            'qpos': np.zeros(128)
        }
        
        # Get ensemble prediction
        actions = ensemble.infer_actions(dummy_obs)
        print(f"✅ Ensemble prediction shape: {actions.shape}")
        
    except Exception as e:
        print(f"⚠️  Ensemble example requires model checkpoints: {e}")


def custom_action_postprocessing_example():
    """
    Example showing custom action post-processing
    """
    print("\n⚙️  Custom Action Post-processing Example")
    print("-" * 45)
    
    # Create action processor with custom settings
    processor = ActionSequenceProcessor(
        smoothing_window=5,  # More aggressive smoothing
        max_velocity=1.5,    # Conservative velocity limits
        max_acceleration=3.0  # Conservative acceleration limits
    )
    
    # Generate sample action sequence
    num_frames = 50
    action_dim = 7
    
    # Create noisy action sequence
    t = np.linspace(0, 2*np.pi, num_frames)
    actions = np.zeros((num_frames, action_dim))
    
    for i in range(action_dim):
        # Base trajectory
        actions[:, i] = np.sin(t + i * np.pi/4)
        # Add noise
        actions[:, i] += 0.1 * np.random.randn(num_frames)
    
    print(f"📊 Original actions: {actions.shape}")
    print(f"   Max velocity: {np.max(np.diff(actions, axis=0)):.3f}")
    
    # Process actions
    processed = processor.process_sequence(actions, dt=0.1)
    
    print(f"✅ Processed actions: {processed.shape}")
    print(f"   Max velocity: {np.max(np.diff(processed, axis=0)):.3f}")


def config_based_pipeline_example():
    """
    Example using YAML configuration file
    """
    print("\n📄 Configuration-based Pipeline Example")
    print("-" * 45)
    
    # Load configuration
    config_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
    
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Extract configuration parameters
        model_config = config['model']
        video_config = config['video']
        output_config = config['output']
        
        # Initialize pipeline with config
        if model_config['type'] == 'hdt':
            pipeline = VideoToLeRobotPipeline(
                model_type="hdt",
                model_path=model_config['hdt']['model_path'],
                config_path=model_config['hdt']['config_path'],
                output_dir=output_config['base_dir']
            )
        elif model_config['type'] == 'groot':
            pipeline = VideoToLeRobotPipeline(
                model_type="groot",
                model_path=model_config['groot']['model_path'],
                embodiment_tag=model_config['groot']['embodiment_tag'],
                output_dir=output_config['base_dir']
            )
        
        print(f"✅ Pipeline configured from: {config_path}")
        print(f"🤖 Model type: {model_config['type']}")
        print(f"🎬 Target FPS: {video_config['target_fps']}")
        print(f"📁 Output dir: {output_config['base_dir']}")
        
    else:
        print(f"⚠️  Config file not found: {config_path}")


def real_world_research_video_example():
    """
    Example processing real research paper videos
    """
    print("\n🔬 Research Paper Video Processing Example")
    print("-" * 47)
    
    # Common research paper video scenarios
    scenarios = [
        {
            'name': 'Manipulation Task',
            'video': 'manipulation_demo.mp4',
            'description': 'Object manipulation and grasping from robotics paper',
            'duration': 20.0,
            'fps': 30.0
        },
        {
            'name': 'Bimanual Coordination',
            'video': 'bimanual_demo.mp4', 
            'description': 'Two-handed coordination task demonstration',
            'duration': 15.0,
            'fps': 60.0
        },
        {
            'name': 'Locomotion',
            'video': 'walking_demo.mp4',
            'description': 'Humanoid walking demonstration',
            'duration': 30.0,
            'fps': 24.0
        }
    ]
    
    # Process each scenario
    for scenario in scenarios:
        print(f"\n📹 Processing: {scenario['name']}")
        
        # Simulate processing (videos don't exist)
        simulated_result = {
            'episode_name': f"research_{scenario['name'].lower().replace(' ', '_')}",
            'task_description': scenario['description'],
            'estimated_frames': int(scenario['duration'] * 10),  # Assuming 10 FPS processing
            'processing_time': f"~{scenario['duration'] * 2:.1f}s"
        }
        
        print(f"   📝 Description: {simulated_result['task_description']}")
        print(f"   🎬 Estimated frames: {simulated_result['estimated_frames']}")
        print(f"   ⏱️  Est. processing time: {simulated_result['processing_time']}")


def quality_validation_example():
    """
    Example with data quality validation
    """
    print("\n✅ Data Quality Validation Example")
    print("-" * 40)
    
    def validate_action_sequence(actions: np.ndarray, 
                                action_bounds: Dict = None) -> Dict:
        """Validate action sequence quality"""
        
        validation_results = {
            'valid': True,
            'warnings': [],
            'errors': []
        }
        
        # Check for NaN or inf values
        if np.any(np.isnan(actions)) or np.any(np.isinf(actions)):
            validation_results['errors'].append("Actions contain NaN or infinite values")
            validation_results['valid'] = False
        
        # Check action bounds
        if action_bounds:
            for dim, (low, high) in action_bounds.items():
                if np.any(actions[:, dim] < low) or np.any(actions[:, dim] > high):
                    validation_results['warnings'].append(f"Actions exceed bounds for dimension {dim}")
        
        # Check for sudden jumps
        action_diffs = np.diff(actions, axis=0)
        max_diff = np.max(np.abs(action_diffs))
        if max_diff > 5.0:  # Threshold for sudden jumps
            validation_results['warnings'].append(f"Large action discontinuity detected: {max_diff:.3f}")
        
        # Check sequence length
        if len(actions) < 10:
            validation_results['warnings'].append("Action sequence is very short")
        
        return validation_results
    
    # Example validation
    sample_actions = np.random.randn(50, 7) * 0.5  # Sample 7-DOF actions
    
    validation = validate_action_sequence(
        sample_actions,
        action_bounds={
            0: (-2.0, 2.0),  # Joint 0 bounds
            1: (-1.5, 1.5),  # Joint 1 bounds
            # ... more joints
        }
    )
    
    print(f"✅ Validation result: {'PASS' if validation['valid'] else 'FAIL'}")
    if validation['warnings']:
        print("⚠️  Warnings:")
        for warning in validation['warnings']:
            print(f"   - {warning}")
    if validation['errors']:
        print("❌ Errors:")
        for error in validation['errors']:
            print(f"   - {error}")


def integration_with_lerobot_example():
    """
    Example showing integration with LeRobot datasets
    """
    print("\n🔗 LeRobot Integration Example")
    print("-" * 35)
    
    # Simulate LeRobot dataset structure
    lerobot_dataset_structure = {
        'episodes': [
            {
                'episode_index': 0,
                'task': 'pick_and_place',
                'length': 150,
                'success': True
            },
            {
                'episode_index': 1, 
                'task': 'bimanual_manipulation',
                'length': 200,
                'success': True
            }
        ],
        'observations': {
            'images': 'videos/episode_{episode_index}.mp4',
            'state': 'data/episode_{episode_index}_state.npy'
        },
        'actions': 'data/episode_{episode_index}_actions.npy'
    }
    
    print("📊 Example LeRobot dataset structure:")
    print(f"   Episodes: {len(lerobot_dataset_structure['episodes'])}")
    print(f"   Observations: {list(lerobot_dataset_structure['observations'].keys())}")
    print(f"   Actions: Available")
    
    # Show how converted data fits into this structure
    print("\n🔄 How our pipeline output integrates:")
    print("   ✅ Video frames → observation.images")
    print("   ✅ Inferred actions → actions")  
    print("   ✅ Episode metadata → episode info")
    print("   ✅ Parquet format → LeRobot compatible")


def performance_optimization_example():
    """
    Example showing performance optimization techniques
    """
    print("\n🚀 Performance Optimization Example")
    print("-" * 40)
    
    optimization_tips = [
        {
            'area': 'Video Processing',
            'techniques': [
                'Use lower resolution for action inference (224x224)',
                'Subsample frames temporally (every 3rd frame)',
                'Use GPU acceleration for transforms',
                'Batch process multiple videos'
            ]
        },
        {
            'area': 'Model Inference', 
            'techniques': [
                'Use half precision (fp16) for faster inference',
                'Batch multiple video segments together',
                'Use TensorRT optimization for production',
                'Cache model outputs for repeated inference'
            ]
        },
        {
            'area': 'Data I/O',
            'techniques': [
                'Use SSD storage for faster video loading',
                'Compress HDF5 data with gzip',
                'Use parallel processing for multiple videos',
                'Stream video processing to reduce memory usage'
            ]
        }
    ]
    
    for opt in optimization_tips:
        print(f"\n📈 {opt['area']}:")
        for technique in opt['techniques']:
            print(f"   • {technique}")
    
    # Example of optimized pipeline setup
    print(f"\n⚙️  Example optimized pipeline:")
    example_code = """
# Optimized for batch processing
pipeline = VideoToLeRobotPipeline(
    model_type="hdt",
    device="cuda",
    output_dir="./fast_output"
)

# Process with performance settings
results = pipeline.process_multiple_videos(
    video_paths=video_list,
    target_fps=10.0,     # Lower FPS for speed
    max_duration=20.0,   # Shorter clips
    batch_size=4         # Process multiple videos
)
"""
    print(example_code)


def main():
    """Run all advanced examples"""
    print("🔬 Advanced Video-to-LeRobot Pipeline Examples")
    print("=" * 55)
    
    examples = [
        custom_preprocessing_example,
        ensemble_action_inference_example,  
        custom_action_postprocessing_example,
        config_based_pipeline_example,
        real_world_research_video_example,
        quality_validation_example,
        integration_with_lerobot_example,
        performance_optimization_example
    ]
    
    for example_func in examples:
        try:
            example_func()
        except Exception as e:
            print(f"⚠️  Example failed: {e}")
        
        print()  # Add spacing between examples
    
    print("🎉 All advanced examples completed!")
    print("\n📚 For more information, check:")
    print("   • README.md - General overview")
    print("   • config/pipeline_config.yaml - Configuration options")
    print("   • video_to_lerobot_pipeline.py - Main pipeline code")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Quick Start Example: Convert Human Policy Video to LeRobot Actions

This example demonstrates the simplest way to convert a video from a human
policy paper into LeRobot format using the unified robot policy pipeline.

Author: Claude Code Assistant
"""

import sys
from pathlib import Path

# Add the repo root to Python path
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from video_to_lerobot_pipeline import VideoToLeRobotPipeline


def quick_convert_video(video_path: str, model_type: str = "hdt"):
    """
    Quick conversion of a single video to LeRobot format
    
    Args:
        video_path: Path to the input video file
        model_type: Type of model to use ("hdt" or "groot")
    """
    print("🎬 Starting Video-to-LeRobot Conversion...")
    print(f"📹 Input video: {video_path}")
    print(f"🤖 Model type: {model_type}")
    
    # Initialize the pipeline
    # Note: Without model_path, dummy actions will be generated
    pipeline = VideoToLeRobotPipeline(
        model_type=model_type,
        model_path=None,  # Use None for dummy actions
        output_dir="./output_lerobot_data"
    )
    
    try:
        # Process the video
        result = pipeline.process_video(
            video_path=video_path,
            task_description="Human demonstration from research paper",
            target_fps=10.0,
            max_duration=30.0  # Process first 30 seconds
        )
        
        if result['success']:
            print("\n✅ Conversion completed successfully!")
            print(f"📁 Episode name: {result['episode_name']}")
            print(f"🎬 Processed frames: {result['num_frames']}")
            print(f"🤖 Action sequence length: {result['action_sequence_length']}")
            print(f"💾 Output directory: {result['lerobot_data_path']}")
            
            # Print action space information
            if 'metadata' in result and 'action_space' in result['metadata']:
                action_space = result['metadata']['action_space']
                print(f"\n🎯 Action Space Info:")
                print(f"   - Dimensions: {action_space.get('action_dim', 'Unknown')}")
                print(f"   - Sequence length: {action_space.get('sequence_length', 'Unknown')}")
                print(f"   - Model type: {action_space.get('model_type', 'Unknown')}")
            
            return result
        else:
            print("❌ Conversion failed!")
            return None
            
    except Exception as e:
        print(f"❌ Error during conversion: {e}")
        return None


def example_with_real_model():
    """
    Example using a real trained model for action inference
    """
    print("\n" + "="*60)
    print("🔬 Advanced Example: Using Real Model for Action Inference")
    print("="*60)
    
    # Example with HDT model
    hdt_pipeline = VideoToLeRobotPipeline(
        model_type="hdt",
        model_path="./checkpoints/hdt_humanoid_model.ckpt",  # Your HDT checkpoint
        config_path="./config/hdt_config.yaml",  # HDT configuration
        device="cuda",
        output_dir="./output_hdt_data"
    )
    
    # Example with GR00T model
    groot_pipeline = VideoToLeRobotPipeline(
        model_type="groot", 
        model_path="nvidia/GR00T-N1.5-3B",  # HuggingFace model
        embodiment_tag="gr1",  # Robot type
        device="cuda",
        output_dir="./output_groot_data"
    )
    
    print("Models initialized. Use these pipelines with real video files.")


def batch_conversion_example():
    """
    Example of batch processing multiple videos
    """
    print("\n" + "="*60)
    print("📦 Batch Processing Example")
    print("="*60)
    
    # List of video files to process
    video_files = [
        "./videos/demo1.mp4",
        "./videos/demo2.mp4", 
        "./videos/demo3.mp4"
    ]
    
    # Corresponding task descriptions
    task_descriptions = [
        "Grasping and placing objects",
        "Bimanual manipulation task",
        "Tool use demonstration"
    ]
    
    # Initialize pipeline
    pipeline = VideoToLeRobotPipeline(
        model_type="hdt",
        output_dir="./batch_output"
    )
    
    # Process all videos
    results = pipeline.process_multiple_videos(
        video_paths=video_files,
        task_descriptions=task_descriptions,
        target_fps=10.0,
        max_duration=60.0
    )
    
    # Create dataset summary
    summary = pipeline.create_dataset_summary(results)
    
    print(f"📊 Processed {len(video_files)} videos")
    print(f"✅ {summary['dataset_info']['successful_episodes']} successful")
    print(f"❌ {summary['dataset_info']['failed_episodes']} failed")


def main():
    """Main function with different usage examples"""
    
    print("🚀 Video-to-LeRobot Conversion Examples")
    print("="*50)
    
    # Check if video file is provided as argument
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        model_type = sys.argv[2] if len(sys.argv) > 2 else "hdt"
        
        # Quick conversion
        result = quick_convert_video(video_path, model_type)
        
        if result:
            print("\n🎉 Video successfully converted to LeRobot format!")
            print(f"You can now use the data at: {result['lerobot_data_path']}")
        
    else:
        print("\n📖 Usage Examples:")
        print("-" * 30)
        
        print("\n1️⃣ Quick conversion with dummy actions:")
        print("   python quick_start_example.py path/to/video.mp4")
        print("   python quick_start_example.py path/to/video.mp4 hdt")
        print("   python quick_start_example.py path/to/video.mp4 groot")
        
        print("\n2️⃣ Using as Python module:")
        print("""
   from video_to_lerobot_pipeline import VideoToLeRobotPipeline
   
   pipeline = VideoToLeRobotPipeline(model_type="hdt")
   result = pipeline.process_video("demo.mp4")
   """)
        
        print("\n3️⃣ With real model for action inference:")
        print("""
   pipeline = VideoToLeRobotPipeline(
       model_type="hdt",
       model_path="./checkpoints/model.ckpt",
       config_path="./config/hdt_config.yaml"
   )
   """)
        
        # Show advanced examples
        example_with_real_model()
        
        print("\n📚 For more examples, check the examples/ directory!")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Demonstration: How to Use the Created LeRobot Datasets

This script shows how to load and use the LeRobot datasets created from human policy videos.
"""

import pandas as pd
import numpy as np
import json
import cv2
import matplotlib.pyplot as plt
from pathlib import Path


def load_lerobot_dataset(dataset_path: str):
    """Load a LeRobot dataset and return data components"""
    dataset_path = Path(dataset_path)
    
    # Load metadata
    meta_file = dataset_path / "meta.json"
    with open(meta_file, 'r') as f:
        metadata = json.load(f)
    
    # Load episode data
    data_files = list((dataset_path / "data").glob("*.parquet"))
    if not data_files:
        raise ValueError(f"No parquet files found in {dataset_path}/data/")
    
    episode_data = pd.read_parquet(data_files[0])
    
    # Load video if available
    video_files = list((dataset_path / "videos").glob("*.mp4"))
    video_frames = None
    if video_files:
        video_path = video_files[0]
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        cap.release()
        video_frames = np.array(frames)
    
    return {
        'metadata': metadata,
        'episode_data': episode_data,
        'video_frames': video_frames,
        'dataset_path': str(dataset_path)
    }


def analyze_dataset(dataset):
    """Analyze the structure and content of a dataset"""
    print(f"📊 Dataset Analysis: {dataset['metadata']['dataset_info']['name']}")
    print("-" * 50)
    
    # Basic info
    metadata = dataset['metadata']
    episode_data = dataset['episode_data']
    
    print(f"📋 Basic Information:")
    print(f"   • Name: {metadata['dataset_info']['name']}")
    print(f"   • Description: {metadata['dataset_info']['description']}")
    print(f"   • Total frames: {metadata['dataset_info']['total_frames']}")
    print(f"   • Episode count: {metadata['dataset_info']['episode_count']}")
    
    # Data structure
    print(f"\n📁 Data Structure:")
    print(f"   • Episode data shape: {episode_data.shape}")
    print(f"   • Columns: {len(episode_data.columns)}")
    
    # Action space
    action_cols = [col for col in episode_data.columns if col.startswith('action.')]
    state_cols = [col for col in episode_data.columns if col.startswith('observation.state.')]
    
    print(f"   • Action dimensions: {len(action_cols)}")
    print(f"   • State dimensions: {len(state_cols)}")
    
    # Video info
    if dataset['video_frames'] is not None:
        print(f"   • Video frames: {dataset['video_frames'].shape}")
        print(f"   • Video resolution: {dataset['video_frames'].shape[1:3]}")
    else:
        print(f"   • Video: Not available")
    
    # Action statistics
    if action_cols:
        action_data = episode_data[action_cols].values
        print(f"\n🎯 Action Statistics:")
        print(f"   • Action range: [{action_data.min():.3f}, {action_data.max():.3f}]")
        print(f"   • Action mean: {action_data.mean():.3f}")
        print(f"   • Action std: {action_data.std():.3f}")
    
    # State statistics  
    if state_cols:
        state_data = episode_data[state_cols].values
        print(f"\n🔧 State Statistics:")
        print(f"   • State range: [{state_data.min():.3f}, {state_data.max():.3f}]")
        print(f"   • State mean: {state_data.mean():.3f}")
        print(f"   • State std: {state_data.std():.3f}")
    
    return {
        'action_data': action_data if action_cols else None,
        'state_data': state_data if state_cols else None,
        'action_cols': action_cols,
        'state_cols': state_cols
    }


def visualize_dataset(dataset, analysis_results):
    """Create visualizations for the dataset"""
    print(f"\n📈 Creating visualizations...")
    
    action_data = analysis_results['action_data']
    state_data = analysis_results['state_data'] 
    video_frames = dataset['video_frames']
    
    # Create figure with subplots
    fig = plt.figure(figsize=(15, 10))
    
    # Plot 1: Action trajectories (first 6 dimensions)
    if action_data is not None:
        ax1 = plt.subplot(2, 3, 1)
        time_steps = np.arange(len(action_data))
        for i in range(min(6, action_data.shape[1])):
            plt.plot(time_steps, action_data[:, i], label=f'Joint {i}', alpha=0.7)
        plt.title('Action Trajectories (First 6 Joints)')
        plt.xlabel('Time Step')
        plt.ylabel('Action Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Plot 2: State trajectories (first 6 dimensions)
    if state_data is not None:
        ax2 = plt.subplot(2, 3, 2)
        for i in range(min(6, state_data.shape[1])):
            plt.plot(time_steps, state_data[:, i], label=f'Joint {i}', alpha=0.7)
        plt.title('State Trajectories (First 6 Joints)')
        plt.xlabel('Time Step')
        plt.ylabel('State Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Plot 3: Action distribution
    if action_data is not None:
        ax3 = plt.subplot(2, 3, 3)
        plt.hist(action_data.flatten(), bins=50, alpha=0.7, edgecolor='black')
        plt.title('Action Value Distribution')
        plt.xlabel('Action Value')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
    
    # Plot 4-6: Video frames (if available)
    if video_frames is not None and len(video_frames) > 0:
        # Show first, middle, and last frames
        frame_indices = [0, len(video_frames)//2, len(video_frames)-1]
        frame_titles = ['First Frame', 'Middle Frame', 'Last Frame']
        
        for i, (frame_idx, title) in enumerate(zip(frame_indices, frame_titles)):
            ax = plt.subplot(2, 3, 4+i)
            plt.imshow(video_frames[frame_idx])
            plt.title(f'{title} (t={frame_idx})')
            plt.axis('off')
    
    plt.tight_layout()
    
    # Save plot
    dataset_name = dataset['metadata']['dataset_info']['name']
    plot_file = f"lerobot_datasets/{dataset_name}_analysis.png"
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"📊 Saved visualization: {plot_file}")
    
    return plot_file


def demonstrate_training_usage(dataset):
    """Show how to use the dataset for training"""
    print(f"\n🎓 Training Usage Example:")
    print("-" * 30)
    
    episode_data = dataset['episode_data']
    
    # Extract features and targets
    action_cols = [col for col in episode_data.columns if col.startswith('action.')]
    state_cols = [col for col in episode_data.columns if col.startswith('observation.state.')]
    
    if state_cols and action_cols:
        states = episode_data[state_cols].values
        actions = episode_data[action_cols].values
        
        print(f"📊 Training Data Shapes:")
        print(f"   • States (observations): {states.shape}")
        print(f"   • Actions (targets): {actions.shape}")
        
        # Create simple temporal sequences
        sequence_length = 10
        if len(states) > sequence_length:
            print(f"\n🔄 Creating sequences (length={sequence_length}):")
            
            num_sequences = len(states) - sequence_length + 1
            state_sequences = []
            action_targets = []
            
            for i in range(num_sequences):
                state_seq = states[i:i+sequence_length]
                action_target = actions[i+sequence_length-1]  # Predict last action
                
                state_sequences.append(state_seq)
                action_targets.append(action_target)
            
            state_sequences = np.array(state_sequences)
            action_targets = np.array(action_targets)
            
            print(f"   • Input sequences: {state_sequences.shape}")
            print(f"   • Target actions: {action_targets.shape}")
            print(f"   • Number of training samples: {num_sequences}")
            
        # Example PyTorch dataset code
        print(f"\n💻 Example PyTorch Usage:")
        print("""
import torch
from torch.utils.data import Dataset, DataLoader

class LeRobotDataset(Dataset):
    def __init__(self, states, actions):
        self.states = torch.FloatTensor(states)
        self.actions = torch.FloatTensor(actions)
    
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx]

# Create dataset and dataloader
dataset = LeRobotDataset(state_sequences, action_targets)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Training loop
for states_batch, actions_batch in dataloader:
    # Forward pass through your model
    predictions = model(states_batch)
    loss = criterion(predictions, actions_batch)
    # ... rest of training loop
""")


def main():
    """Main demonstration function"""
    print("🚀 LeRobot Dataset Usage Demonstration")
    print("=" * 50)
    
    # Load both datasets
    datasets = [
        "lerobot_datasets/human_grasping",
        "lerobot_datasets/simulation_demo"
    ]
    
    for dataset_path in datasets:
        if Path(dataset_path).exists():
            print(f"\n🔍 Loading dataset: {dataset_path}")
            
            try:
                # Load dataset
                dataset = load_lerobot_dataset(dataset_path)
                
                # Analyze dataset
                analysis = analyze_dataset(dataset)
                
                # Create visualizations
                plot_file = visualize_dataset(dataset, analysis)
                
                # Show training usage
                demonstrate_training_usage(dataset)
                
                print(f"\n✅ Dataset processed successfully!")
                
            except Exception as e:
                print(f"❌ Error processing dataset: {e}")
        else:
            print(f"⚠️  Dataset not found: {dataset_path}")
    
    print(f"\n🎉 Demonstration complete!")
    print(f"\n📚 Next steps:")
    print(f"   • Use these datasets to train robot policies")
    print(f"   • Integrate with LeRobot training pipelines")
    print(f"   • Extend the conversion pipeline for your own videos")
    print(f"   • Experiment with different action inference models")


if __name__ == "__main__":
    main()
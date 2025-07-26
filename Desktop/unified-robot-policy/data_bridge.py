#!/usr/bin/env python3
"""
Data Bridge Module: Convert Human-Policy HDF5 format to GR00T LeRobot format

This module handles the conversion between:
- Human-Policy: HDF5 format with qpos, images, actions, is_pad
- GR00T: LeRobot Parquet format with observation.state, observation.images.ego_view, action

Author: CosmicBrain AI Integration
"""

import h5py
import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
import cv2
from PIL import Image
import imageio


class HumanPolicyToGR00T:
    """Converter from Human-Policy HDF5 format to GR00T LeRobot format"""
    
    def __init__(self, output_base_dir: str = "./converted_data"):
        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(exist_ok=True)
        
    def examine_hdf5_structure(self, hdf5_path: str) -> Dict[str, Any]:
        """Examine the structure of an HDF5 file"""
        structure = {}
        with h5py.File(hdf5_path, 'r') as f:
            def visit_func(name, obj):
                if isinstance(obj, h5py.Dataset):
                    structure[name] = {
                        'shape': obj.shape,
                        'dtype': obj.dtype,
                        'attrs': dict(obj.attrs)
                    }
            f.visititems(visit_func)
        return structure
    
    def convert_episode(self, hdf5_path: str, episode_idx: int, dataset_name: str) -> Dict[str, Any]:
        """Convert a single HDF5 episode to LeRobot format"""
        
        print(f"Converting episode {episode_idx} from {hdf5_path}")
        
        with h5py.File(hdf5_path, 'r') as f:
            # Extract data - adapt field names based on actual structure
            data_keys = list(f.keys())
            print(f"Available keys in HDF5: {data_keys}")
            
            # Try different possible key names
            qpos = None
            images = None
            actions = None
            is_pad = None
            
            # Common key variations
            state_keys = ['qpos', 'state', 'joint_positions', 'robot_state']
            image_keys = ['images', 'image', 'observations/images', 'obs/images']
            action_keys = ['actions', 'action', 'robot_actions']
            pad_keys = ['is_pad', 'padding_mask', 'mask']
            
            # Extract state/qpos
            for key in state_keys:
                if key in f:
                    qpos = f[key][:]
                    break
                    
            # Extract images
            for key in image_keys:
                if key in f:
                    images = f[key][:]
                    break
                    
            # Extract actions
            for key in action_keys:
                if key in f:
                    actions = f[key][:]
                    break
                    
            # Extract padding mask
            for key in pad_keys:
                if key in f:
                    is_pad = f[key][:]
                    break
            
            if qpos is None or actions is None:
                raise ValueError(f"Could not find required data in {hdf5_path}. Available keys: {data_keys}")
            
            # Get sequence length
            seq_len = len(qpos) if qpos is not None else len(actions)
            
            # Handle missing is_pad
            if is_pad is None:
                is_pad = np.zeros(seq_len, dtype=bool)
                
            print(f"Data shapes - qpos: {qpos.shape if qpos is not None else None}, "
                  f"actions: {actions.shape}, images: {images.shape if images is not None else None}")
            
            # Convert to LeRobot schema
            episode_data = {
                'episode_index': [episode_idx] * seq_len,
                'frame_index': list(range(seq_len)),
                'timestamp': [i * 0.1 for i in range(seq_len)],  # Assume 10Hz
                'next.done': [False] * (seq_len - 1) + [True],
            }
            
            # Add state data
            if qpos is not None:
                if len(qpos.shape) == 1:
                    qpos = qpos.reshape(-1, 1)
                for i in range(qpos.shape[1]):
                    episode_data[f'observation.state.joint_{i}'] = qpos[:, i]
            
            # Add action data
            if len(actions.shape) == 1:
                actions = actions.reshape(-1, 1)
            for i in range(actions.shape[1]):
                episode_data[f'action.joint_{i}'] = actions[:, i]
                
            # Add padding info
            episode_data['is_pad'] = is_pad.astype(bool)
            
            return episode_data, images
    
    def save_videos(self, images: np.ndarray, video_dir: Path, episode_idx: int):
        """Save images as video for LeRobot format"""
        if images is None:
            return None
            
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / f"episode_{episode_idx:06d}.mp4"
        
        # Handle different image formats
        if len(images.shape) == 4:  # (seq_len, height, width, channels)
            # Convert to uint8 if needed
            if images.dtype != np.uint8:
                if images.max() <= 1.0:
                    images = (images * 255).astype(np.uint8)
                else:
                    images = images.astype(np.uint8)
            
            # Save as video
            with imageio.get_writer(str(video_path), fps=10) as writer:
                for frame in images:
                    writer.append_data(frame)
                    
        return str(video_path)
    
    def create_modality_config(self, sample_data: Dict[str, Any], has_images: bool = False) -> Dict[str, Any]:
        """Create modality.json configuration"""
        
        # Extract dimensions from sample data
        state_keys = [k for k in sample_data.keys() if k.startswith('observation.state')]
        action_keys = [k for k in sample_data.keys() if k.startswith('action')]
        
        modality_config = {
            "observation": {
                "state": {
                    "dtype": "float32",
                    "shape": [len(state_keys)],
                    "names": [k.split('.')[-1] for k in state_keys]
                }
            },
            "action": {
                "dtype": "float32", 
                "shape": [len(action_keys)],
                "names": [k.split('.')[-1] for k in action_keys]
            }
        }
        
        if has_images:
            modality_config["observation"]["images"] = {
                "ego_view": {
                    "dtype": "video",
                    "shape": [480, 640, 3],  # Default shape, will be updated
                    "names": ["ego_view"]
                }
            }
            
        return modality_config
    
    def convert_dataset(self, input_dir: str, dataset_name: str = "human_policy_converted"):
        """Convert entire dataset from Human-Policy to GR00T format"""
        
        input_path = Path(input_dir)
        output_dir = self.output_base_dir / dataset_name
        
        # Create output structure
        data_dir = output_dir / "data" / "chunk-000"
        video_dir = output_dir / "videos" / "chunk-000" / "observation.images.ego_view"
        meta_dir = output_dir / "meta"
        
        for dir_path in [data_dir, video_dir, meta_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Find all HDF5 files
        hdf5_files = list(input_path.glob("**/*.hdf5"))
        if not hdf5_files:
            hdf5_files = list(input_path.glob("**/*.hdf5.hdf5"))  # Double extension
            
        print(f"Found {len(hdf5_files)} HDF5 files to convert")
        
        if not hdf5_files:
            print("No HDF5 files found. Please check the input directory.")
            return
        
        # Examine first file structure
        sample_structure = self.examine_hdf5_structure(str(hdf5_files[0]))
        print("Sample HDF5 structure:")
        for key, info in sample_structure.items():
            print(f"  {key}: {info}")
        
        all_episodes = []
        episode_metadata = []
        
        for episode_idx, hdf5_file in enumerate(hdf5_files[:10]):  # Limit to 10 for testing
            try:
                episode_data, images = self.convert_episode(str(hdf5_file), episode_idx, dataset_name)
                
                # Save episode data
                df = pd.DataFrame(episode_data)
                parquet_path = data_dir / f"episode_{episode_idx:06d}.parquet"
                df.to_parquet(parquet_path, index=False)
                
                # Save video if images exist
                video_path = None
                if images is not None:
                    video_path = self.save_videos(images, video_dir, episode_idx)
                
                # Episode metadata
                episode_metadata.append({
                    "episode_index": episode_idx,
                    "length": len(episode_data['frame_index']),
                    "timestamp": {
                        "min": min(episode_data['timestamp']),
                        "max": max(episode_data['timestamp'])
                    }
                })
                
                all_episodes.append(episode_data)
                print(f"Converted episode {episode_idx}")
                
            except Exception as e:
                print(f"Error converting {hdf5_file}: {e}")
                continue
        
        # Create metadata files
        if all_episodes:
            # episodes.jsonl
            with open(meta_dir / "episodes.jsonl", 'w') as f:
                for ep_meta in episode_metadata:
                    f.write(json.dumps(ep_meta) + '\n')
            
            # modality.json
            modality_config = self.create_modality_config(all_episodes[0], has_images=(images is not None))
            with open(meta_dir / "modality.json", 'w') as f:
                json.dump(modality_config, f, indent=2)
            
            # info.json
            info = {
                "codebase_version": "1.0.0",
                "total_episodes": len(all_episodes),
                "total_frames": sum(len(ep['frame_index']) for ep in all_episodes),
                "dataset_name": dataset_name,
                "conversion_source": "human-policy-hdf5"
            }
            with open(meta_dir / "info.json", 'w') as f:
                json.dump(info, f, indent=2)
            
            # tasks.jsonl (basic task info)
            task_info = {
                "task_index": 0,
                "task": "humanoid_manipulation",
                "videos": [{"path": f"videos/chunk-000/observation.images.ego_view/episode_{i:06d}.mp4"} 
                          for i in range(len(all_episodes)) if images is not None]
            }
            with open(meta_dir / "tasks.jsonl", 'w') as f:
                f.write(json.dumps(task_info) + '\n')
                
            print(f"\nConversion complete!")
            print(f"Output directory: {output_dir}")
            print(f"Converted {len(all_episodes)} episodes")
            print(f"Dataset can be loaded with GR00T LeRobotSingleDataset")


def main():
    """Test the conversion on sample data"""
    converter = HumanPolicyToGR00T()
    
    # Convert the 000-sim_test dataset
    input_dir = "data/recordings/processed/000-sim_test"
    if Path(input_dir).exists():
        converter.convert_dataset(input_dir, "human_policy_sim_test")
    else:
        print(f"Input directory {input_dir} not found")
        print("Available datasets:")
        data_dir = Path("data/recordings/processed")
        if data_dir.exists():
            for item in data_dir.iterdir():
                if item.is_dir():
                    print(f"  {item.name}")


if __name__ == "__main__":
    main()
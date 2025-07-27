#!/usr/bin/env python3
"""
Video Preprocessing Pipeline for Human Policy to LeRobot Conversion

This module handles video preprocessing from human policy papers,
preparing frames for action inference using HDT or GR00T models.

Author: Claude Code Assistant
"""

import cv2
import numpy as np
import torch
import torchvision.transforms.v2 as v2
from PIL import Image
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoProcessor:
    """
    Handles video preprocessing for different model backends (HDT, GR00T)
    """
    
    def __init__(self, backend: str = "hdt", device: str = "cuda"):
        """
        Initialize video processor
        
        Args:
            backend: Model backend ("hdt" or "groot")
            device: Computing device
        """
        self.backend = backend.lower()
        self.device = device
        
        if self.backend == "hdt":
            self._setup_hdt_transforms()
        elif self.backend == "groot":
            self._setup_groot_transforms()
        else:
            raise ValueError(f"Unsupported backend: {backend}")
    
    def _setup_hdt_transforms(self):
        """Setup HDT-specific image transforms"""
        # HDT expects 224x308 resolution (patch_h=16, patch_w=22)
        self.target_size = (224, 308)
        
        self.transform = v2.Compose([
            v2.Resize(self.target_size, antialias=True),
            v2.ToTensor(),
            v2.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet normalization
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        logger.info(f"HDT transforms initialized: target_size={self.target_size}")
    
    def _setup_groot_transforms(self):
        """Setup GR00T-specific image transforms"""
        # GR00T is more flexible with input sizes
        self.target_size = (224, 224)  # Standard size
        
        self.transform = v2.Compose([
            v2.Resize(self.target_size, antialias=True),
            v2.ToTensor(),
            v2.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        logger.info(f"GR00T transforms initialized: target_size={self.target_size}")
    
    def load_video(self, video_path: Union[str, Path]) -> Tuple[np.ndarray, float]:
        """
        Load video from file
        
        Args:
            video_path: Path to video file
            
        Returns:
            Tuple of (frames, fps) where frames shape is (T, H, W, 3)
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Loading video: {frame_count} frames at {fps} FPS")
        
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        
        cap.release()
        
        if not frames:
            raise ValueError("No frames loaded from video")
        
        frames = np.array(frames)  # Shape: (T, H, W, 3)
        logger.info(f"Loaded {len(frames)} frames with shape {frames.shape}")
        
        return frames, fps
    
    def preprocess_frames(self, frames: np.ndarray, 
                         subsample_factor: int = 1) -> torch.Tensor:
        """
        Preprocess video frames for model inference
        
        Args:
            frames: Raw frames with shape (T, H, W, 3)
            subsample_factor: Temporal subsampling factor
            
        Returns:
            Preprocessed frames tensor
        """
        # Temporal subsampling
        if subsample_factor > 1:
            frames = frames[::subsample_factor]
            logger.info(f"Subsampled to {len(frames)} frames")
        
        processed_frames = []
        
        for frame in frames:
            # Convert numpy to PIL Image
            pil_frame = Image.fromarray(frame.astype(np.uint8))
            
            # Apply transforms
            processed_frame = self.transform(pil_frame)
            processed_frames.append(processed_frame)
        
        # Stack frames: (T, C, H, W)
        processed_tensor = torch.stack(processed_frames)
        
        # For HDT: expects (B, num_cameras, C, H, W)
        # We'll add batch dim and simulate dual camera by duplicating
        if self.backend == "hdt":
            # Add batch dimension and duplicate for dual camera
            processed_tensor = processed_tensor.unsqueeze(0)  # (1, T, C, H, W)
            # Simulate dual camera by duplicating frames
            processed_tensor = processed_tensor.unsqueeze(2)  # (1, T, 1, C, H, W)
            processed_tensor = processed_tensor.repeat(1, 1, 2, 1, 1, 1)  # (1, T, 2, C, H, W)
        
        logger.info(f"Preprocessed frames shape: {processed_tensor.shape}")
        return processed_tensor.to(self.device)
    
    def create_dummy_cameras(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Create multi-camera views for GR00T by simulating different viewpoints
        
        Args:
            frames: Input frames tensor
            
        Returns:
            Dictionary with different camera views
        """
        if self.backend != "groot":
            raise ValueError("Multi-camera simulation only for GR00T backend")
        
        # Create different views by applying slight transformations
        ego_view = frames  # Original view as ego camera
        
        # Wrist camera: crop central region to simulate closer view
        h, w = frames.shape[-2:]
        crop_h, crop_w = h // 4, w // 4
        wrist_view = frames[..., crop_h:h-crop_h, crop_w:w-crop_w]
        wrist_view = torch.nn.functional.interpolate(
            wrist_view.view(-1, *wrist_view.shape[-3:]),
            size=(h, w), mode='bilinear', align_corners=False
        ).view(*frames.shape)
        
        # Third person: zoom out by padding (simulate distant view)
        padding = 20
        third_person = torch.nn.functional.pad(frames, (padding, padding, padding, padding))
        third_person = torch.nn.functional.interpolate(
            third_person.view(-1, *third_person.shape[-3:]),
            size=(h, w), mode='bilinear', align_corners=False
        ).view(*frames.shape)
        
        camera_views = {
            "ego_camera": ego_view,
            "wrist_camera": wrist_view, 
            "third_person_camera": third_person
        }
        
        logger.info(f"Created {len(camera_views)} camera views")
        return camera_views
    
    def extract_keyframes(self, frames: np.ndarray, 
                         num_keyframes: int = 10,
                         method: str = "uniform") -> np.ndarray:
        """
        Extract keyframes from video for action inference
        
        Args:
            frames: Input video frames
            num_keyframes: Number of keyframes to extract
            method: Extraction method ("uniform", "adaptive")
            
        Returns:
            Keyframes array
        """
        total_frames = len(frames)
        
        if method == "uniform":
            # Uniform temporal sampling
            indices = np.linspace(0, total_frames - 1, num_keyframes, dtype=int)
        elif method == "adaptive":
            # Simple adaptive sampling based on frame differences
            diffs = []
            for i in range(1, total_frames):
                diff = np.mean(np.abs(frames[i].astype(float) - frames[i-1].astype(float)))
                diffs.append(diff)
            
            # Select frames with highest motion
            diffs = np.array(diffs)
            motion_indices = np.argsort(diffs)[-num_keyframes//2:] + 1
            
            # Combine with uniform sampling for stability
            uniform_indices = np.linspace(0, total_frames - 1, num_keyframes//2, dtype=int)
            indices = np.concatenate([uniform_indices, motion_indices])
            indices = np.unique(indices)[:num_keyframes]
            indices.sort()
        else:
            raise ValueError(f"Unknown keyframe extraction method: {method}")
        
        keyframes = frames[indices]
        logger.info(f"Extracted {len(keyframes)} keyframes using {method} method")
        
        return keyframes
    
    def prepare_for_hdt(self, frames: np.ndarray, 
                       temporal_window: int = 1) -> torch.Tensor:
        """
        Prepare frames specifically for HDT model inference
        
        Args:
            frames: Input frames
            temporal_window: Number of frames to use for temporal context
            
        Returns:
            HDT-formatted tensor
        """
        if temporal_window > 1:
            # Extract keyframes for temporal context
            keyframes = self.extract_keyframes(frames, temporal_window)
        else:
            # Use single frame (last frame or middle frame)
            keyframes = frames[-1:] if len(frames) > 0 else frames
        
        processed = self.preprocess_frames(keyframes)
        
        # HDT expects: (batch_size, seq_len, num_cameras, C, H, W)
        # Reshape to match expected format
        batch_size, seq_len, num_cameras = 1, len(keyframes), 2
        processed = processed.view(batch_size, seq_len, num_cameras, *processed.shape[-3:])
        
        return processed
    
    def prepare_for_groot(self, frames: np.ndarray,
                         history_length: int = 8) -> Dict[str, torch.Tensor]:
        """
        Prepare frames for GR00T model inference
        
        Args:
            frames: Input frames
            history_length: Number of frames to use as history
            
        Returns:
            GR00T-formatted observation dictionary
        """
        # Extract recent frames as history
        if len(frames) >= history_length:
            recent_frames = frames[-history_length:]
        else:
            # Pad with repeated frames if not enough history
            recent_frames = frames
            while len(recent_frames) < history_length:
                recent_frames = np.concatenate([recent_frames, frames], axis=0)
            recent_frames = recent_frames[:history_length]
        
        # Preprocess frames
        processed = self.preprocess_frames(recent_frames)
        
        # Create multi-camera views
        camera_views = self.create_dummy_cameras(processed)
        
        # Format for GR00T: each camera is (T, H, W, C)
        observation = {}
        for camera_name, camera_tensor in camera_views.items():
            # Convert from (T, C, H, W) to (T, H, W, C) 
            camera_frames = camera_tensor.permute(0, 2, 3, 1)
            # Convert back to numpy for GR00T interface
            observation[f"video.{camera_name}"] = camera_frames.cpu().numpy()
        
        return observation


class VideoToActionPreprocessor:
    """
    High-level interface for video preprocessing before action inference
    """
    
    def __init__(self, backend: str = "hdt", device: str = "cuda"):
        self.processor = VideoProcessor(backend=backend, device=device)
        self.backend = backend
    
    def process_video_file(self, video_path: Union[str, Path],
                          target_fps: Optional[float] = None,
                          max_duration: Optional[float] = None) -> Dict:
        """
        Process video file and prepare for action inference
        
        Args:
            video_path: Path to video file
            target_fps: Target FPS for resampling
            max_duration: Maximum duration to process (seconds)
            
        Returns:
            Dictionary with processed data ready for model inference
        """
        # Load video
        frames, original_fps = self.processor.load_video(video_path)
        
        # Apply duration limit
        if max_duration is not None:
            max_frames = int(max_duration * original_fps)
            frames = frames[:max_frames]
            logger.info(f"Limited to {max_duration}s ({len(frames)} frames)")
        
        # Temporal resampling
        if target_fps is not None and target_fps != original_fps:
            subsample_factor = max(1, int(original_fps / target_fps))
            frames = frames[::subsample_factor]
            actual_fps = original_fps / subsample_factor
            logger.info(f"Resampled from {original_fps:.1f} to {actual_fps:.1f} FPS")
        
        # Prepare for specific backend
        if self.backend == "hdt":
            processed_data = {
                "images": self.processor.prepare_for_hdt(frames),
                "original_fps": original_fps,
                "num_frames": len(frames)
            }
        elif self.backend == "groot":
            observation = self.processor.prepare_for_groot(frames)
            processed_data = {
                "observation": observation,
                "original_fps": original_fps,
                "num_frames": len(frames)
            }
        
        return processed_data
    
    def process_frame_sequence(self, frames: np.ndarray) -> Dict:
        """
        Process a sequence of frames directly
        
        Args:
            frames: Frame sequence with shape (T, H, W, 3)
            
        Returns:
            Processed data dictionary
        """
        if self.backend == "hdt":
            processed_data = {
                "images": self.processor.prepare_for_hdt(frames)
            }
        elif self.backend == "groot":
            observation = self.processor.prepare_for_groot(frames)
            processed_data = {
                "observation": observation
            }
        
        return processed_data


# Utility functions for common video operations
def extract_frames_from_video(video_path: Union[str, Path], 
                            output_dir: Optional[Union[str, Path]] = None) -> List[np.ndarray]:
    """
    Extract all frames from a video file
    
    Args:
        video_path: Path to video file
        output_dir: Optional directory to save frames as images
        
    Returns:
        List of frame arrays
    """
    processor = VideoProcessor()
    frames, fps = processor.load_video(video_path)
    
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        for i, frame in enumerate(frames):
            frame_path = output_dir / f"frame_{i:06d}.jpg"
            cv2.imwrite(str(frame_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        
        logger.info(f"Saved {len(frames)} frames to {output_dir}")
    
    return frames


def create_video_from_frames(frames: List[np.ndarray], 
                           output_path: Union[str, Path],
                           fps: float = 30.0) -> None:
    """
    Create video from frame sequence
    
    Args:
        frames: List of frame arrays
        output_path: Output video path
        fps: Frames per second
    """
    if not frames:
        raise ValueError("No frames provided")
    
    output_path = Path(output_path)
    height, width = frames[0].shape[:2]
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    try:
        for frame in frames:
            # Convert RGB to BGR for OpenCV
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(bgr_frame)
    finally:
        writer.release()
    
    logger.info(f"Created video: {output_path} ({len(frames)} frames at {fps} FPS)")


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Process video for action inference")
    parser.add_argument("video_path", help="Path to input video")
    parser.add_argument("--backend", choices=["hdt", "groot"], default="hdt", 
                       help="Model backend")
    parser.add_argument("--output", help="Output directory for processed data")
    parser.add_argument("--fps", type=float, help="Target FPS for resampling")
    parser.add_argument("--max_duration", type=float, help="Maximum duration in seconds")
    
    args = parser.parse_args()
    
    # Process video
    preprocessor = VideoToActionPreprocessor(backend=args.backend)
    result = preprocessor.process_video_file(
        args.video_path,
        target_fps=args.fps,
        max_duration=args.max_duration
    )
    
    logger.info(f"Processed video with {result['num_frames']} frames")
    
    if args.output:
        import torch
        output_dir = Path(args.output)
        output_dir.mkdir(exist_ok=True)
        
        # Save processed data
        if args.backend == "hdt":
            torch.save(result["images"], output_dir / "processed_images.pt")
        elif args.backend == "groot":
            np.savez(output_dir / "processed_observation.npz", **result["observation"])
        
        logger.info(f"Saved processed data to {output_dir}")
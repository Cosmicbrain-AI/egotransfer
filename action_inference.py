#!/usr/bin/env python3
"""
Action Inference Module for Video-to-Robot Action Conversion

This module provides action inference capabilities using HDT and GR00T models
to predict robot actions from video demonstrations.

Author: Claude Code Assistant
"""

import torch
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import logging
from abc import ABC, abstractmethod

# HDT imports
try:
    from hdt.modeling.modeling_hdt import HumanDiffusionTransformer
    from hdt.policy import ACTPolicy
    import hdt.constants as hdt_constants
    HDT_AVAILABLE = True
except ImportError:
    HDT_AVAILABLE = False
    logging.warning("HDT modules not available")

# GR00T imports  
try:
    from gr00t_integration.model.policy import Gr00tPolicy
    from gr00t_integration.data.transform.video import VideoTransform
    GROOT_AVAILABLE = True
except ImportError:
    GROOT_AVAILABLE = False
    logging.warning("GR00T modules not available")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseActionInference(ABC):
    """Base class for action inference models"""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model_path = Path(model_path)
        self.device = device
        self.model = None
        self.is_loaded = False
    
    @abstractmethod
    def load_model(self) -> None:
        """Load the model from checkpoint"""
        pass
    
    @abstractmethod
    def infer_actions(self, observations: Dict) -> np.ndarray:
        """Infer actions from observations"""
        pass
    
    @abstractmethod
    def get_action_space_info(self) -> Dict:
        """Get information about the action space"""
        pass


class HDTActionInference(BaseActionInference):
    """
    Action inference using HDT (Human Diffusion Transformer) model
    """
    
    def __init__(self, model_path: str, config_path: Optional[str] = None, 
                 device: str = "cuda", action_chunk_size: int = 64):
        super().__init__(model_path, device)
        self.config_path = config_path
        self.action_chunk_size = action_chunk_size
        self.norm_stats = None
        
        if not HDT_AVAILABLE:
            raise ImportError("HDT modules not available. Please check installation.")
    
    def load_model(self) -> None:
        """Load HDT model and configuration"""
        logger.info(f"Loading HDT model from {self.model_path}")
        
        # Load configuration
        if self.config_path is None:
            # Try to find config in same directory
            config_candidates = [
                self.model_path.parent / "config.yaml",
                self.model_path.parent / "policy_config.yaml",
                self.model_path.parent / "training_config.yaml"
            ]
            for config_path in config_candidates:
                if config_path.exists():
                    self.config_path = config_path
                    break
            
            if self.config_path is None:
                raise FileNotFoundError("No configuration file found for HDT model")
        
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize model
        try:
            # Try ACTPolicy first (wrapper around HDT)
            self.model = ACTPolicy(
                policy_config=self.config,
                ckpt_path=str(self.model_path),
                device=self.device
            )
            logger.info("Loaded HDT model using ACTPolicy wrapper")
        except Exception as e:
            logger.warning(f"Failed to load with ACTPolicy: {e}")
            # Fallback to direct HDT loading
            self._load_hdt_directly()
        
        # Load normalization statistics
        self._load_normalization_stats()
        
        self.model.eval()
        self.is_loaded = True
        logger.info("HDT model loaded successfully")
    
    def _load_hdt_directly(self):
        """Load HDT model directly"""
        from hdt.modeling.modeling_siglip import make_visual_encoder
        
        # Create visual encoder
        visual_encoder, visual_preprocessor = make_visual_encoder(
            "RDT", {"visual_backbone": "MASKCLIP"}
        )
        
        # Initialize HDT model
        common_config = self.config.get("common", {})
        self.model = HumanDiffusionTransformer(
            action_dim=common_config.get("state_dim", 128),
            pred_horizon=common_config.get("action_chunk_size", 64),
            config=self.config,
            visual_encoder=visual_encoder,
            use_temporal_ensemble=False
        )
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Remove 'module.' prefix if present (for DataParallel models)
        state_dict = {}
        for key, value in checkpoint.items():
            new_key = key.replace("module.", "") if key.startswith("module.") else key
            state_dict[new_key] = value
        
        self.model.load_state_dict(state_dict, strict=True)
        self.model = self.model.to(self.device)
    
    def _load_normalization_stats(self):
        """Load normalization statistics for preprocessing/postprocessing"""
        stats_path = self.model_path.parent / "dataset_stats.pkl"
        
        if stats_path.exists():
            import pickle
            with open(stats_path, 'rb') as f:
                self.norm_stats = pickle.load(f)
            logger.info("Loaded normalization statistics")
        else:
            logger.warning("No normalization statistics found, using default values")
            # Create default stats
            self.norm_stats = {
                'qpos_mean': np.zeros(128),
                'qpos_std': np.ones(128),
                'action_mean': np.zeros(128),
                'action_std': np.ones(128)
            }
    
    def preprocess_qpos(self, qpos: np.ndarray) -> torch.Tensor:
        """Preprocess joint positions"""
        if self.norm_stats is not None:
            qpos = (qpos - self.norm_stats['qpos_mean']) / self.norm_stats['qpos_std']
        
        return torch.tensor(qpos, dtype=torch.float32, device=self.device)
    
    def postprocess_actions(self, actions: torch.Tensor) -> np.ndarray:
        """Postprocess predicted actions"""
        actions_np = actions.detach().cpu().numpy()
        
        if self.norm_stats is not None:
            actions_np = actions_np * self.norm_stats['action_std'] + self.norm_stats['action_mean']
        
        return actions_np
    
    def infer_actions(self, observations: Dict) -> np.ndarray:
        """
        Infer actions from observations using HDT model
        
        Args:
            observations: Dict containing:
                - 'images': Preprocessed images tensor (B, T, num_cameras, C, H, W)
                - 'qpos': Current joint positions (optional, will use zeros if not provided)
                
        Returns:
            Predicted actions array with shape (sequence_length, action_dim)
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        images = observations['images']
        
        # Get current joint positions or use zeros
        if 'qpos' in observations:
            qpos = observations['qpos']
        else:
            # Use zeros as default joint positions
            qpos = np.zeros(128)  # HDT default state dimension
            logger.warning("No qpos provided, using zeros")
        
        # Preprocess inputs
        qpos_tensor = self.preprocess_qpos(qpos)
        if qpos_tensor.dim() == 1:
            qpos_tensor = qpos_tensor.unsqueeze(0)  # Add batch dimension
        
        # Ensure images have correct shape for HDT
        if images.dim() == 6:  # (B, T, num_cameras, C, H, W)
            # Take last frame for current observation
            images = images[:, -1]  # (B, num_cameras, C, H, W)
        
        # Run inference
        with torch.no_grad():
            if hasattr(self.model, 'predict_action'):
                # Using ACTPolicy wrapper
                actions = self.model.predict_action(images, qpos_tensor)
            else:
                # Direct HDT model
                actions = self.model(images, qpos_tensor)
        
        # Postprocess actions
        actions_np = self.postprocess_actions(actions)
        
        # Remove batch dimension and return
        if actions_np.ndim == 3:
            actions_np = actions_np[0]  # (sequence_length, action_dim)
        
        logger.info(f"Inferred actions shape: {actions_np.shape}")
        return actions_np
    
    def get_action_space_info(self) -> Dict:
        """Get HDT action space information"""
        return {
            'action_dim': 128,
            'sequence_length': self.action_chunk_size,
            'action_space_description': {
                'head_pose': list(range(0, 9)),  # Position + 6D rotation
                'left_hand_keypoints': list(range(10, 28)),  # 3D keypoints
                'right_hand_pose': list(range(30, 39)),  # Position + 6D rotation
                'right_hand_keypoints': list(range(40, 58)),  # 3D keypoints  
                'left_hand_pose': list(range(80, 89)),  # Position + 6D rotation
                'joint_positions': list(range(100, 126))  # Robot joint positions
            },
            'coordinate_frame': 'world',
            'model_type': 'HDT'
        }


class GR00TActionInference(BaseActionInference):
    """
    Action inference using GR00T foundation model
    """
    
    def __init__(self, model_path: str = "nvidia/GR00T-N1.5-3B", 
                 embodiment_tag: str = "gr1", device: str = "cuda",
                 denoising_steps: int = 4):
        super().__init__(model_path, device)
        self.embodiment_tag = embodiment_tag
        self.denoising_steps = denoising_steps
        
        if not GROOT_AVAILABLE:
            raise ImportError("GR00T modules not available. Please check installation.")
    
    def load_model(self) -> None:
        """Load GR00T model"""
        logger.info(f"Loading GR00T model: {self.model_path}")
        
        # Create modality configuration
        modality_config = {
            "video.ego_camera": {
                "shape": [224, 224, 3],
                "names": ["height", "width", "channels"]
            },
            "video.wrist_camera": {
                "shape": [224, 224, 3], 
                "names": ["height", "width", "channels"]
            },
            "state.joint_positions": {
                "shape": [7],  # 7-DOF robot arm
                "names": ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
            }
        }
        
        # Create transform configuration
        transform_config = {
            "video": {
                "backend": "torchvision",
                "transforms": [
                    {"name": "Resize", "size": [224, 224]},
                    {"name": "Normalize", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
                ]
            }
        }
        
        # Initialize video transform
        modality_transform = VideoTransform(transform_config)
        
        # Load GR00T policy
        self.model = Gr00tPolicy(
            model_path=self.model_path,
            embodiment_tag=self.embodiment_tag,
            modality_config=modality_config,
            modality_transform=modality_transform,
            denoising_steps=self.denoising_steps
        )
        
        self.is_loaded = True
        logger.info("GR00T model loaded successfully")
    
    def infer_actions(self, observations: Dict) -> np.ndarray:
        """
        Infer actions using GR00T model
        
        Args:
            observations: Dict containing video observations with keys like:
                - 'video.ego_camera': Video frames (T, H, W, C)
                - 'video.wrist_camera': Wrist camera frames (T, H, W, C)
                - 'state.joint_positions': Current joint state (optional)
                
        Returns:
            Predicted actions array
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Add dummy state if not provided
        if 'state.joint_positions' not in observations:
            # Create dummy joint positions for 7-DOF arm
            dummy_state = np.zeros((1, 7))  # (T, joint_dim)
            observations['state.joint_positions'] = dummy_state
            logger.warning("No joint state provided, using zeros")
        
        # Run inference
        with torch.no_grad():
            action_dict = self.model.get_action(observations)
        
        actions = action_dict['action']
        
        logger.info(f"Inferred actions shape: {actions.shape}")
        return actions
    
    def get_action_space_info(self) -> Dict:
        """Get GR00T action space information"""
        return {
            'action_dim': 'embodiment_specific',
            'sequence_length': 16,  # Default horizon
            'embodiment_tag': self.embodiment_tag,
            'coordinate_frame': 'embodiment_specific',
            'model_type': 'GR00T',
            'denoising_steps': self.denoising_steps
        }


class ActionInferenceFactory:
    """Factory for creating action inference models"""
    
    @staticmethod
    def create_inference_model(model_type: str, **kwargs) -> BaseActionInference:
        """
        Create action inference model
        
        Args:
            model_type: Type of model ("hdt" or "groot")
            **kwargs: Additional arguments for model initialization
            
        Returns:
            Action inference model instance
        """
        model_type = model_type.lower()
        
        if model_type == "hdt":
            return HDTActionInference(**kwargs)
        elif model_type == "groot":
            return GR00TActionInference(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")


class MultiModelActionInference:
    """
    Ensemble action inference using multiple models
    """
    
    def __init__(self, models: List[BaseActionInference], 
                 weights: Optional[List[float]] = None):
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        
        if len(self.weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")
        
        # Load all models
        for model in self.models:
            if not model.is_loaded:
                model.load_model()
    
    def infer_actions(self, observations: Dict) -> np.ndarray:
        """
        Infer actions using ensemble of models
        
        Args:
            observations: Observation dictionary
            
        Returns:
            Weighted average of predicted actions
        """
        all_actions = []
        
        for model in self.models:
            actions = model.infer_actions(observations)
            all_actions.append(actions)
        
        # Handle different action shapes
        min_len = min(len(actions) for actions in all_actions)
        min_dim = min(actions.shape[-1] for actions in all_actions)
        
        # Truncate to common shape
        normalized_actions = []
        for actions in all_actions:
            truncated = actions[:min_len, :min_dim]
            normalized_actions.append(truncated)
        
        # Weighted average
        ensemble_actions = np.zeros_like(normalized_actions[0])
        for actions, weight in zip(normalized_actions, self.weights):
            ensemble_actions += weight * actions
        
        logger.info(f"Ensemble inference with {len(self.models)} models")
        return ensemble_actions


class ActionSequenceProcessor:
    """
    Post-process action sequences for robot execution
    """
    
    def __init__(self, smoothing_window: int = 3, 
                 max_velocity: Optional[float] = None,
                 max_acceleration: Optional[float] = None):
        self.smoothing_window = smoothing_window
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
    
    def smooth_actions(self, actions: np.ndarray) -> np.ndarray:
        """Apply temporal smoothing to action sequence"""
        if self.smoothing_window <= 1:
            return actions
        
        from scipy.ndimage import uniform_filter1d
        
        # Apply 1D smoothing along time axis
        smoothed = uniform_filter1d(actions, size=self.smoothing_window, axis=0)
        
        logger.info(f"Applied smoothing with window size {self.smoothing_window}")
        return smoothed
    
    def enforce_velocity_limits(self, actions: np.ndarray, dt: float = 0.1) -> np.ndarray:
        """Enforce velocity limits on action sequence"""
        if self.max_velocity is None:
            return actions
        
        limited_actions = actions.copy()
        
        for i in range(1, len(actions)):
            velocity = (actions[i] - actions[i-1]) / dt
            velocity_norm = np.linalg.norm(velocity)
            
            if velocity_norm > self.max_velocity:
                # Scale down the velocity
                scale_factor = self.max_velocity / velocity_norm
                limited_velocity = velocity * scale_factor
                limited_actions[i] = limited_actions[i-1] + limited_velocity * dt
        
        logger.info(f"Applied velocity limits: max_velocity={self.max_velocity}")
        return limited_actions
    
    def enforce_acceleration_limits(self, actions: np.ndarray, dt: float = 0.1) -> np.ndarray:
        """Enforce acceleration limits on action sequence"""
        if self.max_acceleration is None:
            return actions
        
        limited_actions = actions.copy()
        prev_velocity = np.zeros(actions.shape[1])
        
        for i in range(1, len(actions)):
            velocity = (actions[i] - actions[i-1]) / dt
            acceleration = (velocity - prev_velocity) / dt
            accel_norm = np.linalg.norm(acceleration)
            
            if accel_norm > self.max_acceleration:
                # Scale down the acceleration
                scale_factor = self.max_acceleration / accel_norm
                limited_acceleration = acceleration * scale_factor
                limited_velocity = prev_velocity + limited_acceleration * dt
                limited_actions[i] = limited_actions[i-1] + limited_velocity * dt
            
            prev_velocity = (limited_actions[i] - limited_actions[i-1]) / dt
        
        logger.info(f"Applied acceleration limits: max_acceleration={self.max_acceleration}")
        return limited_actions
    
    def process_sequence(self, actions: np.ndarray, dt: float = 0.1) -> np.ndarray:
        """Apply all post-processing steps"""
        processed = actions.copy()
        
        # Apply smoothing
        processed = self.smooth_actions(processed)
        
        # Apply velocity limits
        processed = self.enforce_velocity_limits(processed, dt)
        
        # Apply acceleration limits  
        processed = self.enforce_acceleration_limits(processed, dt)
        
        return processed


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Test action inference")
    parser.add_argument("--model_type", choices=["hdt", "groot"], required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--config_path", help="Config path for HDT")
    parser.add_argument("--embodiment", default="gr1", help="Embodiment tag for GR00T")
    
    args = parser.parse_args()
    
    # Create inference model
    if args.model_type == "hdt":
        model = HDTActionInference(
            model_path=args.model_path,
            config_path=args.config_path
        )
    else:
        model = GR00TActionInference(
            model_path=args.model_path,
            embodiment_tag=args.embodiment
        )
    
    # Load model
    model.load_model()
    
    # Print action space info
    info = model.get_action_space_info()
    print(f"Action space info: {info}")
    
    logger.info("Action inference test completed")
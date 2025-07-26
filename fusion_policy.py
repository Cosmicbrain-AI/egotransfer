#!/usr/bin/env python3
"""
Policy Fusion Module: Combine ACT and GR00T capabilities

This module creates a unified policy that can leverage:
- GR00T foundation model for language-conditioned tasks and zero-shot capabilities
- ACT (Action Chunking Transformer) for precise demonstration replication
- Intelligent switching between models based on task requirements

Author: CosmicBrain AI Integration
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Any, Optional, Union, Tuple
import yaml
from pathlib import Path
import logging

# GR00T imports
try:
    from gr00t_integration.model.policy import Gr00tPolicy
    from gr00t_integration.data.embodiment_tags import EmbodimentTag
    from gr00t_integration.data.dataset import ModalityConfig
except ImportError:
    print("GR00T integration not found. Install gr00t dependencies.")
    Gr00tPolicy = None
    EmbodimentTag = None

# Human-Policy ACT imports
try:
    from hdt.policy import ACTPolicy
    from hdt.constants import *
except ImportError:
    print("HDT/ACT policy not found. Check path to hdt module.")
    ACTPolicy = None


class PolicyMode:
    """Define different policy operation modes"""
    GROOT_FOUNDATION = "gr00t_foundation"
    ACT_DEMONSTRATION = "act_demonstration" 
    HYBRID = "hybrid"
    AUTO_SELECT = "auto_select"


class FusedRobotPolicy(nn.Module):
    """
    Unified robot policy combining GR00T foundation model with ACT demonstration learning
    
    This policy can operate in multiple modes:
    1. GR00T Foundation: For language-conditioned tasks and zero-shot behaviors
    2. ACT Demonstration: For precise replication of learned demonstrations
    3. Hybrid: Combines both models for enhanced performance
    4. Auto-Select: Automatically chooses the best model based on input
    """
    
    def __init__(
        self,
        gr00t_model_path: str = "nvidia/GR00T-N1.5-3B",
        act_config_path: Optional[str] = None,
        act_checkpoint_path: Optional[str] = None,
        embodiment_tag: str = "GR1",
        device: str = "cpu",
        mode: str = PolicyMode.AUTO_SELECT,
        confidence_threshold: float = 0.7
    ):
        super().__init__()
        
        self.device = device
        self.mode = mode
        self.confidence_threshold = confidence_threshold
        self.logger = logging.getLogger(__name__)
        
        # Initialize GR00T policy
        self.gr00t_policy = None
        if Gr00tPolicy is not None:
            try:
                self.gr00t_policy = Gr00tPolicy(
                    model_path=gr00t_model_path,
                    embodiment_tag=getattr(EmbodimentTag, embodiment_tag, EmbodimentTag.GR1),
                    device=device
                )
                self.logger.info("GR00T policy initialized successfully")
            except Exception as e:
                self.logger.warning(f"Failed to initialize GR00T policy: {e}")
        
        # Initialize ACT policy
        self.act_policy = None
        if ACTPolicy is not None and act_config_path:
            try:
                # Load ACT configuration
                with open(act_config_path, 'r') as f:
                    act_config = yaml.safe_load(f)
                
                self.act_policy = ACTPolicy(act_config)
                
                # Load checkpoint if provided
                if act_checkpoint_path and Path(act_checkpoint_path).exists():
                    checkpoint = torch.load(act_checkpoint_path, map_location=device)
                    self.act_policy.load_state_dict(checkpoint['model_state_dict'])
                    self.logger.info(f"ACT policy loaded from {act_checkpoint_path}")
                
                self.act_policy.to(device)
                self.act_policy.eval()
                
            except Exception as e:
                self.logger.warning(f"Failed to initialize ACT policy: {e}")
    
    def _has_language_instruction(self, observation: Dict[str, Any]) -> bool:
        """Check if observation contains language instruction"""
        language_keys = ['language', 'instruction', 'text', 'command']
        for key in language_keys:
            if key in observation and observation[key] is not None:
                if isinstance(observation[key], str) and len(observation[key].strip()) > 0:
                    return True
        return False
    
    def _estimate_confidence(self, observation: Dict[str, Any], policy_type: str) -> float:
        """Estimate confidence for a given policy type based on observation"""
        
        if policy_type == "gr00t":
            # GR00T is confident with language instructions and novel scenarios
            confidence = 0.5  # Base confidence
            
            if self._has_language_instruction(observation):
                confidence += 0.3
                
            # Check for visual complexity (novel objects, complex scenes)
            if 'images' in observation or 'image' in observation:
                confidence += 0.2
                
        elif policy_type == "act":
            # ACT is confident with familiar demonstration patterns
            confidence = 0.6  # Base confidence for learned behaviors
            
            # Reduce confidence if language instruction is present
            if self._has_language_instruction(observation):
                confidence -= 0.2
            
            # ACT is very confident for learned manipulation patterns
            if 'qpos' in observation or 'state' in observation:
                confidence += 0.2
                
        else:
            confidence = 0.5
            
        return np.clip(confidence, 0.0, 1.0)
    
    def _select_policy(self, observation: Dict[str, Any]) -> str:
        """Automatically select the best policy based on observation"""
        
        # Calculate confidence for each policy
        gr00t_confidence = self._estimate_confidence(observation, "gr00t")
        act_confidence = self._estimate_confidence(observation, "act")
        
        self.logger.debug(f"Policy confidences - GR00T: {gr00t_confidence:.3f}, ACT: {act_confidence:.3f}")
        
        # Select policy with highest confidence above threshold
        if gr00t_confidence > act_confidence and gr00t_confidence > self.confidence_threshold:
            return PolicyMode.GROOT_FOUNDATION
        elif act_confidence > self.confidence_threshold:
            return PolicyMode.ACT_DEMONSTRATION
        else:
            # Default to hybrid mode if neither is confident
            return PolicyMode.HYBRID
    
    def _format_observation_for_gr00t(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Format observation for GR00T policy"""
        formatted_obs = {}
        
        # Map common keys to GR00T format
        key_mapping = {
            'qpos': 'observation.state',
            'state': 'observation.state', 
            'images': 'observation.images.ego_view',
            'image': 'observation.images.ego_view',
            'language': 'instruction',
            'instruction': 'instruction',
            'text': 'instruction'
        }
        
        for orig_key, gr00t_key in key_mapping.items():
            if orig_key in observation:
                formatted_obs[gr00t_key] = observation[orig_key]
        
        return formatted_obs
    
    def _format_observation_for_act(self, observation: Dict[str, Any]) -> Tuple:
        """Format observation for ACT policy (expects specific tuple format)"""
        
        # ACT expects: (qpos, image, env_state, actions, is_pad, conditioning_dict)
        qpos = observation.get('qpos', observation.get('state', None))
        image = observation.get('images', observation.get('image', None))
        env_state = observation.get('env_state', None)
        
        # For inference, actions and is_pad are not needed
        actions = None
        is_pad = None
        conditioning_dict = {}
        
        if qpos is not None:
            qpos = torch.tensor(qpos, device=self.device).float()
            if len(qpos.shape) == 1:
                qpos = qpos.unsqueeze(0)  # Add batch dimension
        
        if image is not None:
            image = torch.tensor(image, device=self.device).float()
            if len(image.shape) == 3:
                image = image.unsqueeze(0)  # Add batch dimension
        
        return qpos, image, env_state, actions, is_pad, conditioning_dict
    
    def predict_action_gr00t(self, observation: Dict[str, Any]) -> np.ndarray:
        """Get action prediction from GR00T policy"""
        if self.gr00t_policy is None:
            raise RuntimeError("GR00T policy not initialized")
        
        formatted_obs = self._format_observation_for_gr00t(observation)
        action_chunk = self.gr00t_policy.get_action(formatted_obs)
        
        # Convert to numpy if needed
        if torch.is_tensor(action_chunk):
            action_chunk = action_chunk.detach().cpu().numpy()
            
        return action_chunk
    
    def predict_action_act(self, observation: Dict[str, Any]) -> np.ndarray:
        """Get action prediction from ACT policy"""
        if self.act_policy is None:
            raise RuntimeError("ACT policy not initialized")
        
        with torch.no_grad():
            qpos, image, env_state, actions, is_pad, conditioning_dict = self._format_observation_for_act(observation)
            
            # ACT forward pass
            action_pred = self.act_policy(qpos, image, env_state, actions, is_pad, conditioning_dict)
            
            # Extract action from prediction
            if isinstance(action_pred, dict):
                action_chunk = action_pred.get('action', action_pred.get('predictions', None))
            else:
                action_chunk = action_pred
            
            if torch.is_tensor(action_chunk):
                action_chunk = action_chunk.detach().cpu().numpy()
                
        return action_chunk
    
    def predict_action_hybrid(self, observation: Dict[str, Any]) -> np.ndarray:
        """Combine predictions from both policies"""
        
        # Get predictions from both policies
        gr00t_action = None
        act_action = None
        
        try:
            if self.gr00t_policy is not None:
                gr00t_action = self.predict_action_gr00t(observation)
        except Exception as e:
            self.logger.warning(f"GR00T prediction failed: {e}")
        
        try:
            if self.act_policy is not None:
                act_action = self.predict_action_act(observation)
        except Exception as e:
            self.logger.warning(f"ACT prediction failed: {e}")
        
        # Combine predictions based on confidence
        if gr00t_action is not None and act_action is not None:
            gr00t_conf = self._estimate_confidence(observation, "gr00t")
            act_conf = self._estimate_confidence(observation, "act")
            
            # Weighted combination
            total_conf = gr00t_conf + act_conf
            if total_conf > 0:
                gr00t_weight = gr00t_conf / total_conf
                act_weight = act_conf / total_conf
                
                # Ensure same shape for combination
                min_len = min(len(gr00t_action), len(act_action))
                combined_action = (
                    gr00t_weight * gr00t_action[:min_len] + 
                    act_weight * act_action[:min_len]
                )
                return combined_action
        
        # Fallback to single policy
        if gr00t_action is not None:
            return gr00t_action
        elif act_action is not None:
            return act_action
        else:
            raise RuntimeError("No policy available for prediction")
    
    def predict_action(
        self, 
        observation: Dict[str, Any], 
        language_instruction: Optional[str] = None,
        override_mode: Optional[str] = None
    ) -> np.ndarray:
        """
        Main action prediction method
        
        Args:
            observation: Robot observation dict with qpos, images, etc.
            language_instruction: Optional language instruction
            override_mode: Override automatic mode selection
            
        Returns:
            Predicted action array
        """
        
        # Add language instruction to observation if provided
        if language_instruction is not None:
            observation = observation.copy()
            observation['instruction'] = language_instruction
        
        # Determine which policy to use
        if override_mode:
            selected_mode = override_mode
        elif self.mode == PolicyMode.AUTO_SELECT:
            selected_mode = self._select_policy(observation)
        else:
            selected_mode = self.mode
        
        self.logger.debug(f"Using policy mode: {selected_mode}")
        
        # Execute prediction based on selected mode
        if selected_mode == PolicyMode.GROOT_FOUNDATION:
            return self.predict_action_gr00t(observation)
        elif selected_mode == PolicyMode.ACT_DEMONSTRATION:
            return self.predict_action_act(observation)
        elif selected_mode == PolicyMode.HYBRID:
            return self.predict_action_hybrid(observation)
        else:
            raise ValueError(f"Unknown policy mode: {selected_mode}")
    
    def get_policy_status(self) -> Dict[str, Any]:
        """Get status of all loaded policies"""
        return {
            'gr00t_loaded': self.gr00t_policy is not None,
            'act_loaded': self.act_policy is not None,
            'current_mode': self.mode,
            'device': self.device
        }


def create_fusion_policy(config: Dict[str, Any]) -> FusedRobotPolicy:
    """Factory function to create fusion policy from configuration"""
    
    return FusedRobotPolicy(
        gr00t_model_path=config.get('gr00t_model_path', 'nvidia/GR00T-N1.5-3B'),
        act_config_path=config.get('act_config_path', None),
        act_checkpoint_path=config.get('act_checkpoint_path', None),
        embodiment_tag=config.get('embodiment_tag', 'GR1'),
        device=config.get('device', 'cpu'),
        mode=config.get('mode', PolicyMode.AUTO_SELECT),
        confidence_threshold=config.get('confidence_threshold', 0.7)
    )


def main():
    """Test the fusion policy"""
    
    # Test configuration
    config = {
        'act_config_path': 'hdt/configs/models/act_resnet.yaml',
        'act_checkpoint_path': 'mujoco_sim_test_resnet_100cs_fast_ckpt/policy_last.ckpt',
        'device': 'cpu',
        'mode': PolicyMode.AUTO_SELECT
    }
    
    # Create fusion policy
    fusion_policy = create_fusion_policy(config)
    
    print("Policy Status:", fusion_policy.get_policy_status())
    
    # Test with sample observation
    sample_obs = {
        'qpos': np.random.randn(20),  # Sample joint positions
        'images': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),  # Sample image
    }
    
    try:
        # Test without language instruction
        action1 = fusion_policy.predict_action(sample_obs)
        print(f"Action without language: {action1.shape}")
        
        # Test with language instruction  
        action2 = fusion_policy.predict_action(sample_obs, language_instruction="pick up the red cup")
        print(f"Action with language: {action2.shape}")
        
    except Exception as e:
        print(f"Test failed: {e}")


if __name__ == "__main__":
    main()
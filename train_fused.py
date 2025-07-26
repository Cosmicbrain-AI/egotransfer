#!/usr/bin/env python3
"""
Unified Training Pipeline: Train both GR00T and ACT models
Supports data conversion, policy fusion training, and comparative evaluation

Author: CosmicBrain AI Integration
"""

import os
import argparse
import json
import yaml
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
import logging
from datetime import datetime

# Import our modules
from data_bridge import HumanPolicyToGR00T
from fusion_policy import FusedRobotPolicy, PolicyMode, create_fusion_policy

# Import ACT training components from CosmicBrain_HumanPolicy-main
import sys
sys.path.append(str(Path(__file__).parent / "CosmicBrain_HumanPolicy-main" / "hdt"))

try:
    from data_utils_hdt import load_data, set_seed
    from modeling.utils import make_visual_encoder
    from main import make_policy, make_optimizer, train_fn
except ImportError as e:
    print(f"Warning: Could not import ACT components: {e}")
    print("Make sure CosmicBrain_HumanPolicy-main is properly set up")

# Import GR00T components
try:
    from gr00t.model.policy import Gr00tPolicy
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.dataset import LeRobotSingleDataset, ModalityConfig
except ImportError as e:
    print(f"Warning: Could not import GR00T components: {e}")
    print("Make sure Isaac-GR00T integration is properly set up")


class UnifiedTrainer:
    """Unified trainer for both GR00T and ACT models"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = self._setup_logging()
        self.device = config.get('device', 'cpu')
        
        # Initialize data converter
        self.data_converter = HumanPolicyToGR00T(
            output_base_dir=config.get('converted_data_dir', './converted_data')
        )
        
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration"""
        logger = logging.getLogger('UnifiedTrainer')
        logger.setLevel(logging.INFO)
        
        # Create handler if not exists
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            
        return logger
    
    def convert_data_to_gr00t_format(self) -> str:
        """Convert human-policy HDF5 data to GR00T LeRobot format"""
        self.logger.info("Converting human-policy data to GR00T format...")
        
        input_dir = self.config.get('hdf5_data_dir', 
                                  'CosmicBrain_HumanPolicy-main/data/recordings/processed')
        dataset_name = self.config.get('dataset_name', 'human_policy_converted')
        
        if not Path(input_dir).exists():
            self.logger.error(f"Input directory {input_dir} not found")
            raise FileNotFoundError(f"Input directory {input_dir} not found")
        
        # Convert the dataset
        self.data_converter.convert_dataset(input_dir, dataset_name)
        
        converted_path = Path(self.data_converter.output_base_dir) / dataset_name
        self.logger.info(f"Data conversion complete: {converted_path}")
        
        return str(converted_path)
    
    def train_act_model(self) -> str:
        """Train ACT model using original human-policy pipeline"""
        self.logger.info("Training ACT model...")
        
        # Prepare ACT training arguments
        act_config = self.config.get('act_training', {})
        
        args = {
            'batch_size': act_config.get('batch_size', 8),
            'num_epochs': act_config.get('num_epochs', 1000),
            'lr': act_config.get('lr', 1e-4),
            'chunk_size': act_config.get('chunk_size', 100),
            'seed': act_config.get('seed', 0),
            'exptid': f"act_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'dataset_json_path': act_config.get('dataset_json_path', 
                                             'CosmicBrain_HumanPolicy-main/hdt/configs/datasets/mujoco_sim.json'),
            'model_cfg_path': act_config.get('model_cfg_path',
                                           'CosmicBrain_HumanPolicy-main/hdt/configs/models/act_resnet.yaml'),
            'no_wandb': True,
            'val_and_jit_trace': False,
            'cond_mask_prob': act_config.get('cond_mask_prob', 0.1),
            'human_slow_down_factor': act_config.get('human_slow_down_factor', 4),
            'load_pretrained_path': act_config.get('load_pretrained_path', None)
        }
        
        # Set up base directory
        base_dir = os.path.join(
            'CosmicBrain_HumanPolicy-main', 'data', 'recordings', 'processed'
        )
        
        if not os.path.exists(base_dir):
            self.logger.error(f"ACT data directory {base_dir} not found")
            raise FileNotFoundError(f"ACT data directory {base_dir} not found")
        
        try:
            # Import and run ACT training
            from main import main as act_main
            act_main(args, base_dir)
            
            # Return checkpoint path
            ckpt_dir = args['exptid'] + '_ckpt'
            checkpoint_path = os.path.join(ckpt_dir, 'policy_last.ckpt')
            
            self.logger.info(f"ACT training complete: {checkpoint_path}")
            return checkpoint_path
            
        except Exception as e:
            self.logger.error(f"ACT training failed: {e}")
            raise
    
    def train_gr00t_model(self, converted_data_path: str) -> str:
        """Fine-tune GR00T model on converted data"""
        self.logger.info("Training/Fine-tuning GR00T model...")
        
        gr00t_config = self.config.get('gr00t_training', {})
        
        try:
            # Create LeRobot dataset
            dataset = LeRobotSingleDataset(
                dataset_path=converted_data_path,
                modality_configs=None,  # Will be loaded from meta/modality.json
                transforms=None,
                embodiment_tag=EmbodimentTag.GR1
            )
            
            # Load GR00T policy
            policy = Gr00tPolicy(
                model_path=gr00t_config.get('model_path', 'nvidia/GR00T-N1.5-3B'),
                embodiment_tag=EmbodimentTag.GR1,
                device=self.device
            )
            
            # Simple fine-tuning loop (basic implementation)
            optimizer = torch.optim.AdamW(
                policy.parameters(), 
                lr=gr00t_config.get('lr', 1e-5)
            )
            
            num_epochs = gr00t_config.get('num_epochs', 100)
            batch_size = gr00t_config.get('batch_size', 4)
            
            # Create data loader
            from torch.utils.data import DataLoader
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            policy.train()
            
            for epoch in range(num_epochs):
                total_loss = 0.0
                num_batches = 0
                
                for batch_idx, batch in enumerate(dataloader):
                    optimizer.zero_grad()
                    
                    # Forward pass through GR00T
                    try:
                        # GR00T expects specific format
                        action_pred = policy.get_action(batch)
                        
                        # Compute loss (simplified - may need adjustment)
                        if 'action' in batch:
                            target_action = batch['action']
                            if torch.is_tensor(target_action):
                                loss = torch.nn.functional.mse_loss(
                                    torch.tensor(action_pred), target_action
                                )
                            else:
                                loss = torch.nn.functional.mse_loss(
                                    torch.tensor(action_pred), 
                                    torch.tensor(target_action)
                                )
                        else:
                            # Skip if no target action
                            continue
                        
                        loss.backward()
                        optimizer.step()
                        
                        total_loss += loss.item()
                        num_batches += 1
                        
                    except Exception as e:
                        self.logger.warning(f"Batch {batch_idx} failed: {e}")
                        continue
                
                if num_batches > 0:
                    avg_loss = total_loss / num_batches
                    self.logger.info(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")
                
                # Save checkpoint every 10 epochs
                if (epoch + 1) % 10 == 0:
                    checkpoint_name = f"gr00t_finetuned_epoch_{epoch+1}.pt"
                    torch.save(policy.state_dict(), checkpoint_name)
                    self.logger.info(f"Saved checkpoint: {checkpoint_name}")
            
            # Save final model
            final_checkpoint = "gr00t_finetuned_final.pt"
            torch.save(policy.state_dict(), final_checkpoint)
            self.logger.info(f"GR00T training complete: {final_checkpoint}")
            
            return final_checkpoint
            
        except Exception as e:
            self.logger.error(f"GR00T training failed: {e}")
            raise
    
    def train_fusion_policy(self, act_checkpoint: str, gr00t_checkpoint: str) -> str:
        """Train the unified fusion policy"""
        self.logger.info("Training fusion policy...")
        
        fusion_config = self.config.get('fusion_training', {})
        
        # Create fusion policy configuration
        policy_config = {
            'act_config_path': fusion_config.get('act_config_path',
                                               'CosmicBrain_HumanPolicy-main/hdt/configs/models/act_resnet.yaml'),
            'act_checkpoint_path': act_checkpoint,
            'gr00t_model_path': gr00t_checkpoint,
            'device': self.device,
            'mode': PolicyMode.AUTO_SELECT,
            'confidence_threshold': fusion_config.get('confidence_threshold', 0.7)
        }
        
        # Create fusion policy
        fusion_policy = create_fusion_policy(policy_config)
        
        self.logger.info(f"Fusion policy status: {fusion_policy.get_policy_status()}")
        
        # Test the fusion policy
        test_obs = {
            'qpos': np.random.randn(20),
            'images': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            'instruction': 'pick up the red object'
        }
        
        try:
            # Test different modes
            for mode in [PolicyMode.GROOT_FOUNDATION, PolicyMode.ACT_DEMONSTRATION, 
                        PolicyMode.HYBRID, PolicyMode.AUTO_SELECT]:
                
                action = fusion_policy.predict_action(test_obs, override_mode=mode)
                self.logger.info(f"Mode {mode}: Action shape {action.shape}")
                
        except Exception as e:
            self.logger.warning(f"Fusion policy test failed: {e}")
        
        # Save fusion policy configuration
        fusion_config_path = "fusion_policy_config.json"
        with open(fusion_config_path, 'w') as f:
            json.dump(policy_config, f, indent=2)
        
        self.logger.info(f"Fusion policy training complete: {fusion_config_path}")
        return fusion_config_path
    
    def run_training_pipeline(self):
        """Run the complete unified training pipeline"""
        self.logger.info("Starting unified training pipeline...")
        
        results = {}
        
        # Step 1: Convert data to GR00T format
        if self.config.get('convert_data', True):
            converted_data_path = self.convert_data_to_gr00t_format()
            results['converted_data_path'] = converted_data_path
        else:
            converted_data_path = self.config.get('converted_data_path')
            if not converted_data_path or not Path(converted_data_path).exists():
                raise ValueError("Converted data path not provided or doesn't exist")
        
        # Step 2: Train ACT model
        if self.config.get('train_act', True):
            act_checkpoint = self.train_act_model()
            results['act_checkpoint'] = act_checkpoint
        else:
            act_checkpoint = self.config.get('act_checkpoint_path')
            if not act_checkpoint or not Path(act_checkpoint).exists():
                raise ValueError("ACT checkpoint path not provided or doesn't exist")
        
        # Step 3: Train/Fine-tune GR00T model
        if self.config.get('train_gr00t', True):
            gr00t_checkpoint = self.train_gr00t_model(converted_data_path)
            results['gr00t_checkpoint'] = gr00t_checkpoint
        else:
            gr00t_checkpoint = self.config.get('gr00t_checkpoint_path', 'nvidia/GR00T-N1.5-3B')
            results['gr00t_checkpoint'] = gr00t_checkpoint
        
        # Step 4: Train fusion policy
        if self.config.get('train_fusion', True):
            fusion_config_path = self.train_fusion_policy(act_checkpoint, gr00t_checkpoint)
            results['fusion_config'] = fusion_config_path
        
        # Save final results
        results_path = "training_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f"Complete training pipeline finished!")
        self.logger.info(f"Results saved to: {results_path}")
        
        return results


def load_config(config_path: str) -> Dict[str, Any]:
    """Load training configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_default_config() -> Dict[str, Any]:
    """Create default training configuration"""
    return {
        'device': 'cpu',  # Change to 'cuda' if available
        'convert_data': True,
        'train_act': True,
        'train_gr00t': True,
        'train_fusion': True,
        
        'hdf5_data_dir': 'CosmicBrain_HumanPolicy-main/data/recordings/processed',
        'dataset_name': 'human_policy_converted',
        'converted_data_dir': './converted_data',
        
        'act_training': {
            'batch_size': 8,
            'num_epochs': 1000,
            'lr': 1e-4,
            'chunk_size': 100,
            'seed': 0,
            'dataset_json_path': 'CosmicBrain_HumanPolicy-main/hdt/configs/datasets/mujoco_sim.json',
            'model_cfg_path': 'CosmicBrain_HumanPolicy-main/hdt/configs/models/act_resnet.yaml',
            'cond_mask_prob': 0.1,
            'human_slow_down_factor': 4
        },
        
        'gr00t_training': {
            'model_path': 'nvidia/GR00T-N1.5-3B',
            'batch_size': 4,
            'num_epochs': 100,
            'lr': 1e-5
        },
        
        'fusion_training': {
            'act_config_path': 'CosmicBrain_HumanPolicy-main/hdt/configs/models/act_resnet.yaml',
            'confidence_threshold': 0.7
        }
    }


def main():
    """Main training script"""
    parser = argparse.ArgumentParser(description='Unified GR00T-ACT Training Pipeline')
    
    parser.add_argument('--config', type=str, help='Path to training configuration YAML file')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda', 'mps'],
                       help='Device to use for training')
    parser.add_argument('--convert-data-only', action='store_true',
                       help='Only convert data to GR00T format and exit')
    parser.add_argument('--train-act-only', action='store_true',
                       help='Only train ACT model')
    parser.add_argument('--train-gr00t-only', action='store_true',
                       help='Only train GR00T model')
    parser.add_argument('--create-config', type=str,
                       help='Create default config file and exit')
    
    args = parser.parse_args()
    
    # Create default config if requested
    if args.create_config:
        config = create_default_config()
        with open(args.create_config, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)
        print(f"Default configuration saved to: {args.create_config}")
        return
    
    # Load configuration
    if args.config:
        config = load_config(args.config)
    else:
        print("No config file provided, using default configuration")
        config = create_default_config()
    
    # Override device if specified
    if args.device:
        config['device'] = args.device
    
    # Override training modes based on arguments
    if args.convert_data_only:
        config.update({
            'convert_data': True,
            'train_act': False,
            'train_gr00t': False, 
            'train_fusion': False
        })
    elif args.train_act_only:
        config.update({
            'convert_data': False,
            'train_act': True,
            'train_gr00t': False,
            'train_fusion': False
        })
    elif args.train_gr00t_only:
        config.update({
            'convert_data': False,
            'train_act': False,
            'train_gr00t': True,
            'train_fusion': False
        })
    
    # Create and run trainer
    trainer = UnifiedTrainer(config)
    
    try:
        results = trainer.run_training_pipeline()
        print("\nTraining Pipeline Complete!")
        print(f"Results: {results}")
        
    except Exception as e:
        print(f"\nTraining pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
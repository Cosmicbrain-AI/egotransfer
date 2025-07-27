#!/usr/bin/env python3
"""
MuJoCo-Style Robot Action Visualizer

Creates physics-simulation style visualizations of the robot actions,
similar to what you'd see in MuJoCo or Isaac Sim.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, Rectangle
import pandas as pd
import cv2
from pathlib import Path
import json


class MuJoCoStyleVisualizer:
    """Create MuJoCo/Isaac Sim style robot visualizations"""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.load_data()
        self.setup_robot_model()
    
    def load_data(self):
        """Load LeRobot dataset"""
        data_files = list(self.dataset_path.glob("data/*.parquet"))
        self.data = pd.read_parquet(data_files[0])
        
        # Extract actions and states
        action_cols = [col for col in self.data.columns if col.startswith('action.')]
        state_cols = [col for col in self.data.columns if col.startswith('observation.state.')]
        
        self.actions = self.data[action_cols].values
        self.states = self.data[state_cols].values
        self.timestamps = self.data['timestamp'].values
        
        print(f"📊 Loaded {len(self.actions)} frames of robot data")
    
    def setup_robot_model(self):
        """Setup simplified robot model for visualization"""
        # Define robot structure similar to H1 humanoid
        self.robot_structure = {
            'base': {'pos': [0, 0, 1.0], 'size': 0.2},
            'head': {'pos': [0, 0, 1.7], 'size': 0.15, 'action_idx': [0, 1, 2]},
            
            # Arms
            'left_shoulder': {'pos': [-0.25, 0, 1.4], 'size': 0.08, 'action_idx': [80, 81, 82]},
            'left_elbow': {'pos': [-0.4, 0, 1.2], 'size': 0.06, 'action_idx': [83, 84, 85]},
            'left_hand': {'pos': [-0.55, 0, 1.1], 'size': 0.05, 'action_idx': [86, 87, 88]},
            
            'right_shoulder': {'pos': [0.25, 0, 1.4], 'size': 0.08, 'action_idx': [30, 31, 32]},
            'right_elbow': {'pos': [0.4, 0, 1.2], 'size': 0.06, 'action_idx': [33, 34, 35]},
            'right_hand': {'pos': [0.55, 0, 1.1], 'size': 0.05, 'action_idx': [36, 37, 38]},
            
            # Legs
            'left_hip': {'pos': [-0.1, 0, 0.8], 'size': 0.1, 'action_idx': [110, 111, 112]},
            'left_knee': {'pos': [-0.1, 0, 0.4], 'size': 0.08, 'action_idx': [115, 116, 117]},
            'left_foot': {'pos': [-0.1, 0, 0.05], 'size': 0.06, 'action_idx': [118, 119, 120]},
            
            'right_hip': {'pos': [0.1, 0, 0.8], 'size': 0.1, 'action_idx': [121, 122, 123]},
            'right_knee': {'pos': [0.1, 0, 0.4], 'size': 0.08, 'action_idx': [124, 125, 126]},
            'right_foot': {'pos': [0.1, 0, 0.05], 'size': 0.06, 'action_idx': [126, 127, 127]},
        }
        
        # Define connections for skeleton
        self.connections = [
            ('base', 'head'),
            ('base', 'left_shoulder'), ('left_shoulder', 'left_elbow'), ('left_elbow', 'left_hand'),
            ('base', 'right_shoulder'), ('right_shoulder', 'right_elbow'), ('right_elbow', 'right_hand'),
            ('base', 'left_hip'), ('left_hip', 'left_knee'), ('left_knee', 'left_foot'),
            ('base', 'right_hip'), ('right_hip', 'right_knee'), ('right_knee', 'right_foot'),
        ]
    
    def get_joint_position(self, joint_name, action_frame):
        """Calculate joint position based on actions"""
        joint_info = self.robot_structure[joint_name]
        base_pos = np.array(joint_info['pos'])
        
        if 'action_idx' in joint_info:
            action_indices = joint_info['action_idx']
            if all(idx < len(action_frame) for idx in action_indices):
                # Apply action as displacement
                displacement = np.array([action_frame[idx] for idx in action_indices]) * 0.3
                return base_pos + displacement
        
        return base_pos
    
    def create_physics_simulation_video(self, output_path: str = None):
        """Create physics simulation style video"""
        if output_path is None:
            output_path = self.dataset_path / "physics_simulation.mp4"
        
        # Setup video writer
        width, height = 800, 600
        fps = 10
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        print(f"🎬 Creating physics simulation video...")
        
        for frame_idx in range(len(self.actions)):
            # Create simulation frame
            sim_frame = self.create_simulation_frame(frame_idx, (width, height))
            out.write(sim_frame)
            
            if frame_idx % 20 == 0:
                print(f"  Frame {frame_idx}/{len(self.actions)}")
        
        out.release()
        print(f"✅ Physics simulation saved: {output_path}")
        return str(output_path)
    
    def create_simulation_frame(self, frame_idx, size):
        """Create a single simulation frame"""
        width, height = size
        
        # Create dark background (simulation style)
        frame = np.full((height, width, 3), (20, 20, 20), dtype=np.uint8)
        
        # Add grid (simulation floor)
        self.draw_grid(frame, width, height)
        
        # Calculate current joint positions
        current_action = self.actions[frame_idx]
        joint_positions = {}
        
        for joint_name in self.robot_structure:
            pos_3d = self.get_joint_position(joint_name, current_action)
            # Convert to 2D screen coordinates
            x = int((pos_3d[0] + 1) * width / 2)
            y = int((1 - pos_3d[2] / 2) * height)
            joint_positions[joint_name] = (x, y, pos_3d[2])
        
        # Draw robot skeleton
        self.draw_robot_skeleton(frame, joint_positions)
        
        # Draw joints
        self.draw_robot_joints(frame, joint_positions)
        
        # Add HUD information
        self.draw_hud(frame, frame_idx, current_action, width, height)
        
        return frame
    
    def draw_grid(self, frame, width, height):
        """Draw simulation floor grid"""
        grid_size = 40
        grid_color = (40, 40, 40)
        
        # Vertical lines
        for x in range(0, width, grid_size):
            cv2.line(frame, (x, height//2), (x, height), grid_color, 1)
        
        # Horizontal lines
        for y in range(height//2, height, grid_size):
            cv2.line(frame, (0, y), (width, y), grid_color, 1)
        
        # Central axes
        cv2.line(frame, (width//2, 0), (width//2, height), (60, 60, 60), 2)
        cv2.line(frame, (0, height//2), (width, height//2), (60, 60, 60), 2)
    
    def draw_robot_skeleton(self, frame, joint_positions):
        """Draw robot skeleton connections"""
        for joint1, joint2 in self.connections:
            if joint1 in joint_positions and joint2 in joint_positions:
                pos1 = joint_positions[joint1][:2]
                pos2 = joint_positions[joint2][:2]
                
                # Color based on connection type
                if 'hand' in joint1 or 'hand' in joint2:
                    color = (100, 255, 100)  # Green for hands
                elif 'head' in joint1 or 'head' in joint2:
                    color = (255, 100, 100)  # Red for head
                elif 'foot' in joint1 or 'foot' in joint2:
                    color = (100, 100, 255)  # Blue for feet
                else:
                    color = (200, 200, 200)  # White for body
                
                cv2.line(frame, pos1, pos2, color, 3)
    
    def draw_robot_joints(self, frame, joint_positions):
        """Draw robot joints as circles"""
        for joint_name, (x, y, z) in joint_positions.items():
            joint_info = self.robot_structure[joint_name]
            radius = int(joint_info['size'] * 100)
            
            # Color and size based on joint type
            if 'hand' in joint_name:
                color = (0, 255, 0)
                radius = max(8, radius)
            elif 'head' in joint_name:
                color = (0, 0, 255)
                radius = max(12, radius)
            elif 'base' in joint_name:
                color = (255, 255, 0)
                radius = max(15, radius)
            else:
                color = (255, 255, 255)
                radius = max(6, radius)
            
            cv2.circle(frame, (x, y), radius, color, -1)
            cv2.circle(frame, (x, y), radius, (0, 0, 0), 2)
    
    def draw_hud(self, frame, frame_idx, current_action, width, height):
        """Draw heads-up display information"""
        # Frame counter
        cv2.putText(frame, f"Frame: {frame_idx}/{len(self.actions)}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Time
        time_sec = self.timestamps[frame_idx]
        cv2.putText(frame, f"Time: {time_sec:.2f}s", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Action statistics
        action_norm = np.linalg.norm(current_action)
        cv2.putText(frame, f"Action Magnitude: {action_norm:.3f}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        
        # Active joints (those with significant action values)
        active_joints = np.where(np.abs(current_action) > 0.01)[0]
        cv2.putText(frame, f"Active Joints: {len(active_joints)}/128", 
                   (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        
        # Legend
        legend_y = height - 100
        cv2.putText(frame, "Legend:", (width - 150, legend_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.circle(frame, (width - 130, legend_y + 20), 6, (0, 255, 0), -1)
        cv2.putText(frame, "Hands", (width - 115, legend_y + 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.circle(frame, (width - 130, legend_y + 40), 8, (0, 0, 255), -1)
        cv2.putText(frame, "Head", (width - 115, legend_y + 45), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.circle(frame, (width - 130, legend_y + 60), 10, (255, 255, 0), -1)
        cv2.putText(frame, "Base", (width - 115, legend_y + 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def create_action_space_visualization(self, output_path: str = None):
        """Create visualization of the 128D action space"""
        if output_path is None:
            output_path = self.dataset_path / "action_space_viz.png"
        
        fig, axes = plt.subplots(4, 4, figsize=(16, 12))
        fig.suptitle('128D Action Space Visualization', fontsize=16)
        
        # Group actions by body part
        action_groups = {
            'Head (0-8)': range(0, 9),
            'Left Hand KP (10-27)': range(10, 28),
            'Right Hand Pose (30-38)': range(30, 39),
            'Right Hand KP (40-57)': range(40, 58),
            'Left Hand Pose (80-88)': range(80, 89),
            'Body Joints (100-127)': range(100, 128)
        }
        
        # Create heatmap of action activations
        for idx, (group_name, indices) in enumerate(action_groups.items()):
            if idx >= 16:
                break
                
            row, col = idx // 4, idx % 4
            ax = axes[row, col]
            
            # Extract actions for this group
            group_actions = self.actions[:, indices] if max(indices) < self.actions.shape[1] else []
            
            if len(group_actions) > 0:
                # Create heatmap
                im = ax.imshow(group_actions.T, aspect='auto', cmap='RdBu_r', 
                             vmin=-0.1, vmax=0.1)
                ax.set_title(group_name, fontsize=10)
                ax.set_xlabel('Time Steps')
                ax.set_ylabel('Action Dimensions')
                
                # Add colorbar
                plt.colorbar(im, ax=ax, shrink=0.8)
            else:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center', 
                       transform=ax.transAxes)
                ax.set_title(group_name, fontsize=10)
        
        # Remove empty subplots
        for idx in range(len(action_groups), 16):
            row, col = idx // 4, idx % 4
            axes[row, col].remove()
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"📊 Action space visualization saved: {output_path}")
        
        return str(output_path)
    
    def create_all_visualizations(self):
        """Create all MuJoCo-style visualizations"""
        results = {}
        
        try:
            results['physics_sim'] = self.create_physics_simulation_video()
        except Exception as e:
            print(f"⚠️  Failed to create physics simulation: {e}")
        
        try:
            results['action_space'] = self.create_action_space_visualization()
        except Exception as e:
            print(f"⚠️  Failed to create action space viz: {e}")
        
        return results


def create_mujoco_visualizations():
    """Create MuJoCo-style visualizations for all datasets"""
    datasets_dir = Path("lerobot_datasets")
    dataset_dirs = [d for d in datasets_dir.iterdir() if d.is_dir() and d.name != "__pycache__"]
    
    all_results = {}
    
    for dataset_dir in dataset_dirs:
        print(f"\n🎮 Creating MuJoCo-style visualizations: {dataset_dir.name}")
        print("=" * 55)
        
        try:
            visualizer = MuJoCoStyleVisualizer(dataset_dir)
            results = visualizer.create_all_visualizations()
            all_results[dataset_dir.name] = results
            
            print(f"✅ Completed MuJoCo visualizations for {dataset_dir.name}")
            
        except Exception as e:
            print(f"❌ Failed to process {dataset_dir.name}: {e}")
    
    return all_results


if __name__ == "__main__":
    print("🎮 MuJoCo-Style Robot Action Visualizer")
    print("=" * 50)
    
    results = create_mujoco_visualizations()
    
    print(f"\n🎉 MuJoCo-style visualizations complete!")
    print(f"\n📁 Generated files:")
    for dataset_name, dataset_results in results.items():
        print(f"\n  📊 {dataset_name}:")
        for viz_type, path in dataset_results.items():
            print(f"    • {viz_type}: {path}")
#!/usr/bin/env python3
"""
Visualize LeRobot Actions - Create Visual Animations

This script creates visual representations of the converted LeRobot actions,
showing how the robot would move based on the inferred actions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
import cv2
from pathlib import Path
import json


class LeRobotActionVisualizer:
    """Visualize LeRobot actions as animated robot movements"""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.load_dataset()
        
    def load_dataset(self):
        """Load the LeRobot dataset"""
        # Load parquet data
        data_file = self.dataset_path / "data" / "*.parquet"
        data_files = list(self.dataset_path.glob("data/*.parquet"))
        
        if not data_files:
            raise FileNotFoundError(f"No parquet files found in {self.dataset_path}/data/")
        
        self.data = pd.read_parquet(data_files[0])
        
        # Load metadata
        meta_file = self.dataset_path / "meta.json"
        with open(meta_file, 'r') as f:
            self.metadata = json.load(f)
        
        # Extract action and state columns
        self.action_cols = [col for col in self.data.columns if col.startswith('action.')]
        self.state_cols = [col for col in self.data.columns if col.startswith('observation.state.')]
        
        # Extract action and state data
        self.actions = self.data[self.action_cols].values
        self.states = self.data[self.state_cols].values
        self.timestamps = self.data['timestamp'].values
        
        print(f"📊 Loaded dataset: {len(self.actions)} frames")
        print(f"🤖 Action dimensions: {self.actions.shape[1]}")
        print(f"📡 State dimensions: {self.states.shape[1]}")
    
    def create_humanoid_skeleton(self):
        """Define a simplified humanoid skeleton structure"""
        # Define joint hierarchy for H1 humanoid robot
        # Based on HDT action space: head, torso, arms, hands
        joints = {
            'head': {'pos': [0, 0, 1.8], 'parent': None, 'indices': list(range(0, 9))},
            'torso': {'pos': [0, 0, 1.4], 'parent': None, 'indices': list(range(100, 110))},
            
            # Left arm chain
            'left_shoulder': {'pos': [-0.2, 0, 1.5], 'parent': 'torso', 'indices': list(range(80, 84))},
            'left_elbow': {'pos': [-0.4, 0, 1.3], 'parent': 'left_shoulder', 'indices': list(range(84, 87))},
            'left_hand': {'pos': [-0.6, 0, 1.3], 'parent': 'left_elbow', 'indices': list(range(10, 28))},
            
            # Right arm chain  
            'right_shoulder': {'pos': [0.2, 0, 1.5], 'parent': 'torso', 'indices': list(range(30, 34))},
            'right_elbow': {'pos': [0.4, 0, 1.3], 'parent': 'right_shoulder', 'indices': list(range(34, 37))},
            'right_hand': {'pos': [0.6, 0, 1.3], 'parent': 'right_elbow', 'indices': list(range(40, 58))},
            
            # Legs (simplified)
            'left_hip': {'pos': [-0.1, 0, 1.0], 'parent': 'torso', 'indices': list(range(110, 115))},
            'left_knee': {'pos': [-0.1, 0, 0.5], 'parent': 'left_hip', 'indices': list(range(115, 118))},
            'left_foot': {'pos': [-0.1, 0, 0.0], 'parent': 'left_knee', 'indices': list(range(118, 121))},
            
            'right_hip': {'pos': [0.1, 0, 1.0], 'parent': 'torso', 'indices': list(range(121, 124))},
            'right_knee': {'pos': [0.1, 0, 0.5], 'parent': 'right_hip', 'indices': list(range(124, 126))},
            'right_foot': {'pos': [0.1, 0, 0.0], 'parent': 'right_knee', 'indices': list(range(126, 128))},
        }
        
        return joints
    
    def compute_joint_positions(self, action_frame):
        """Compute 3D joint positions from action vector"""
        joints = self.create_humanoid_skeleton()
        positions = {}
        
        for joint_name, joint_info in joints.items():
            base_pos = np.array(joint_info['pos'])
            
            # Extract relevant action values for this joint
            indices = joint_info['indices']
            if indices and max(indices) < len(action_frame):
                joint_actions = action_frame[indices]
                
                # Apply action as displacement (simplified)
                if len(joint_actions) >= 3:
                    displacement = joint_actions[:3] * 0.5  # Scale factor
                    positions[joint_name] = base_pos + displacement
                else:
                    positions[joint_name] = base_pos
            else:
                positions[joint_name] = base_pos
        
        return positions
    
    def create_3d_animation(self, output_path: str = None):
        """Create 3D animation of robot movements"""
        if output_path is None:
            output_path = self.dataset_path / "robot_animation_3d.mp4"
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Setup plot
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([0, 2])
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.set_zlabel('Z (meters)')
        ax.set_title('Robot Action Visualization')
        
        # Initialize empty plot elements
        joints_plot, = ax.plot([], [], [], 'ro', markersize=8)
        skeleton_lines = []
        
        # Define skeleton connections
        connections = [
            ('head', 'torso'),
            ('torso', 'left_shoulder'), ('left_shoulder', 'left_elbow'), ('left_elbow', 'left_hand'),
            ('torso', 'right_shoulder'), ('right_shoulder', 'right_elbow'), ('right_elbow', 'right_hand'),
            ('torso', 'left_hip'), ('left_hip', 'left_knee'), ('left_knee', 'left_foot'),
            ('torso', 'right_hip'), ('right_hip', 'right_knee'), ('right_knee', 'right_foot')
        ]
        
        for _ in connections:
            line, = ax.plot([], [], [], 'b-', linewidth=2)
            skeleton_lines.append(line)
        
        def animate(frame_idx):
            if frame_idx >= len(self.actions):
                return [joints_plot] + skeleton_lines
            
            # Get joint positions for this frame
            positions = self.compute_joint_positions(self.actions[frame_idx])
            
            # Update joints
            xs, ys, zs = [], [], []
            for joint_name, pos in positions.items():
                xs.append(pos[0])
                ys.append(pos[1])
                zs.append(pos[2])
            
            joints_plot.set_data_3d(xs, ys, zs)
            
            # Update skeleton lines
            for i, (joint1, joint2) in enumerate(connections):
                if joint1 in positions and joint2 in positions:
                    pos1, pos2 = positions[joint1], positions[joint2]
                    skeleton_lines[i].set_data_3d(
                        [pos1[0], pos2[0]], 
                        [pos1[1], pos2[1]], 
                        [pos1[2], pos2[2]]
                    )
            
            # Update title with frame info
            ax.set_title(f'Robot Motion - Frame {frame_idx}/{len(self.actions)} (t={self.timestamps[frame_idx]:.1f}s)')
            
            return [joints_plot] + skeleton_lines
        
        # Create animation
        anim = animation.FuncAnimation(
            fig, animate, frames=len(self.actions), 
            interval=100, blit=False, repeat=True
        )
        
        # Save animation
        print(f"🎬 Creating 3D animation...")
        Writer = animation.writers['ffmpeg']
        writer = Writer(fps=10, metadata=dict(artist='LeRobot Visualizer'), bitrate=1800)
        anim.save(output_path, writer=writer)
        
        print(f"✅ 3D animation saved: {output_path}")
        return str(output_path)
    
    def create_action_trajectory_plots(self, output_path: str = None):
        """Create plots showing action trajectories over time"""
        if output_path is None:
            output_path = self.dataset_path / "action_trajectories.png"
        
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle('Robot Action Trajectories Over Time', fontsize=16)
        
        # Plot first 9 action dimensions
        for i in range(min(9, self.actions.shape[1])):
            row, col = i // 3, i % 3
            ax = axes[row, col]
            
            ax.plot(self.timestamps, self.actions[:, i], linewidth=2)
            ax.set_title(f'Action Dimension {i}')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Action Value')
            ax.grid(True, alpha=0.3)
            
            # Highlight key regions if available
            if i < 9:  # Head actions
                ax.set_facecolor('#fff0f0')
                ax.set_title(f'Head Action {i}')
            elif i < 28:  # Hand actions
                ax.set_facecolor('#f0fff0')
                ax.set_title(f'Hand Action {i-10}')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"📊 Action trajectories saved: {output_path}")
        
        return str(output_path)
    
    def create_comparative_video(self, output_path: str = None):
        """Create side-by-side video: original human demo + robot visualization"""
        if output_path is None:
            output_path = self.dataset_path / "comparative_demo.mp4"
        
        # Load original video
        video_files = list(self.dataset_path.glob("videos/*.mp4"))
        if not video_files:
            print("⚠️  No original video found for comparison")
            return None
        
        original_video_path = video_files[0]
        cap = cv2.VideoCapture(str(original_video_path))
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create output video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width * 2, height))
        
        print(f"🎬 Creating comparative video...")
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame_idx >= len(self.actions):
                break
            
            # Create robot visualization frame
            robot_frame = self.create_robot_frame(frame_idx, (width, height))
            
            # Combine frames side by side
            combined_frame = np.hstack([frame, robot_frame])
            
            # Add text overlay
            cv2.putText(combined_frame, f"Frame {frame_idx}/{len(self.actions)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(combined_frame, "Human Demo", 
                       (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(combined_frame, "Robot Actions", 
                       (width + 10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            out.write(combined_frame)
            frame_idx += 1
            
            if frame_idx % 20 == 0:
                print(f"  Processing frame {frame_idx}/{len(self.actions)}")
        
        cap.release()
        out.release()
        
        print(f"✅ Comparative video saved: {output_path}")
        return str(output_path)
    
    def create_robot_frame(self, frame_idx, size):
        """Create a single frame showing robot state"""
        width, height = size
        
        # Create blank frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Get joint positions
        positions = self.compute_joint_positions(self.actions[frame_idx])
        
        # Convert 3D positions to 2D screen coordinates
        screen_positions = {}
        for joint_name, pos in positions.items():
            # Simple orthographic projection
            x = int((pos[0] + 1) * width / 2)  # Map [-1,1] to [0,width]
            y = int((1 - pos[2]/2) * height / 2)  # Map [0,2] to [height,0]
            screen_positions[joint_name] = (x, y)
        
        # Draw skeleton
        connections = [
            ('head', 'torso'),
            ('torso', 'left_shoulder'), ('left_shoulder', 'left_elbow'), ('left_elbow', 'left_hand'),
            ('torso', 'right_shoulder'), ('right_shoulder', 'right_elbow'), ('right_elbow', 'right_hand'),
            ('torso', 'left_hip'), ('left_hip', 'left_knee'), ('left_knee', 'left_foot'),
            ('torso', 'right_hip'), ('right_hip', 'right_knee'), ('right_knee', 'right_foot')
        ]
        
        # Draw connections
        for joint1, joint2 in connections:
            if joint1 in screen_positions and joint2 in screen_positions:
                cv2.line(frame, screen_positions[joint1], screen_positions[joint2], (0, 255, 0), 2)
        
        # Draw joints
        for joint_name, (x, y) in screen_positions.items():
            color = (0, 0, 255) if 'hand' in joint_name else (255, 0, 0)
            cv2.circle(frame, (x, y), 5, color, -1)
        
        # Add action values as text
        action_text = f"Actions: [{self.actions[frame_idx, 0]:.2f}, {self.actions[frame_idx, 1]:.2f}, ...]"
        cv2.putText(frame, action_text, (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def create_all_visualizations(self):
        """Create all visualization types"""
        print(f"🎨 Creating visualizations for dataset: {self.dataset_path.name}")
        
        results = {}
        
        try:
            # 3D Animation
            results['3d_animation'] = self.create_3d_animation()
        except Exception as e:
            print(f"⚠️  Failed to create 3D animation: {e}")
        
        try:
            # Action trajectory plots
            results['trajectories'] = self.create_action_trajectory_plots()
        except Exception as e:
            print(f"⚠️  Failed to create trajectory plots: {e}")
        
        try:
            # Comparative video
            results['comparative'] = self.create_comparative_video()
        except Exception as e:
            print(f"⚠️  Failed to create comparative video: {e}")
        
        return results


def visualize_all_datasets():
    """Visualize all available LeRobot datasets"""
    datasets_dir = Path("lerobot_datasets")
    
    if not datasets_dir.exists():
        print("❌ No lerobot_datasets directory found")
        return
    
    dataset_dirs = [d for d in datasets_dir.iterdir() if d.is_dir() and d.name != "__pycache__"]
    
    all_results = {}
    
    for dataset_dir in dataset_dirs:
        print(f"\n🤖 Processing dataset: {dataset_dir.name}")
        print("=" * 50)
        
        try:
            visualizer = LeRobotActionVisualizer(dataset_dir)
            results = visualizer.create_all_visualizations()
            all_results[dataset_dir.name] = results
            
            print(f"✅ Completed visualizations for {dataset_dir.name}")
            
        except Exception as e:
            print(f"❌ Failed to process {dataset_dir.name}: {e}")
            all_results[dataset_dir.name] = {'error': str(e)}
    
    # Create summary
    print(f"\n📋 Visualization Summary:")
    print("=" * 30)
    
    for dataset_name, results in all_results.items():
        print(f"\n📁 {dataset_name}:")
        if 'error' in results:
            print(f"  ❌ Error: {results['error']}")
        else:
            for viz_type, path in results.items():
                if path:
                    print(f"  ✅ {viz_type}: {path}")
    
    return all_results


if __name__ == "__main__":
    print("🎬 LeRobot Action Visualizer")
    print("=" * 40)
    
    # Visualize all datasets
    results = visualize_all_datasets()
    
    print(f"\n🎉 Visualization complete!")
    print(f"📁 Check the dataset directories for generated videos and plots.")
    print(f"\n🎥 Generated files:")
    print(f"  • robot_animation_3d.mp4 - 3D robot skeleton animation")
    print(f"  • action_trajectories.png - Action value plots over time")
    print(f"  • comparative_demo.mp4 - Side-by-side human demo vs robot actions")
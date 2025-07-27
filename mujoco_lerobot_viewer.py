#!/usr/bin/env python3
"""
MuJoCo LeRobot Action Viewer

This script loads LeRobot actions and visualizes them in MuJoCo simulation
with a proper humanoid robot model.
"""

import numpy as np
import pandas as pd
import mujoco
import mujoco.viewer
from pathlib import Path
import time
import cv2
from typing import Dict, List, Optional
import xml.etree.ElementTree as ET


class MuJoCoLeRobotViewer:
    """MuJoCo viewer for LeRobot actions"""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.load_lerobot_data()
        self.create_robot_model()
        self.setup_simulation()
        
    def load_lerobot_data(self):
        """Load LeRobot dataset actions"""
        # Load action data
        data_files = list(self.dataset_path.glob("data/*.parquet"))
        if not data_files:
            raise FileNotFoundError(f"No parquet files found in {self.dataset_path}/data/")
            
        self.data = pd.read_parquet(data_files[0])
        
        # Extract actions
        self.action_cols = [col for col in self.data.columns if col.startswith('action.')]
        self.actions = self.data[self.action_cols].values
        self.timestamps = self.data['timestamp'].values
        
        print(f"📊 Loaded LeRobot data: {len(self.actions)} frames, {len(self.action_cols)} action dimensions")
        print(f"🎯 Action shape: {self.actions.shape}")
        
    def create_robot_model(self):
        """Create MuJoCo robot model (MJCF XML)"""
        # Create a simplified humanoid robot model
        robot_xml = '''
        <mujoco model="lerobot_humanoid">
            <compiler angle="radian" meshdir="." texturedir="."/>
            
            <option timestep="0.02" iterations="50" solver="PGS" gravity="0 0 -9.81"/>
            
            <visual>
                <global offwidth="1920" offheight="1080"/>
            </visual>
            
            <asset>
                <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.1 0.2 0.3" rgb2="0.2 0.3 0.4"/>
                <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.2"/>
                <material name="robot" rgba="0.7 0.7 0.7 1"/>
                <material name="joint" rgba="0.3 0.3 0.8 1"/>
            </asset>
            
            <worldbody>
                <!-- Ground plane -->
                <geom name="ground" type="plane" size="10 10 0.1" material="grid"/>
                
                <!-- Lighting -->
                <light pos="0 0 3" dir="0 0 -1" castshadow="false"/>
                <light pos="2 2 3" dir="0 0 -1" castshadow="false"/>
                
                <!-- Robot base -->
                <body name="base" pos="0 0 1.0">
                    <geom name="torso" type="capsule" size="0.15 0.3" material="robot"/>
                    <joint name="base_free" type="free"/>
                    
                    <!-- Head -->
                    <body name="head" pos="0 0 0.4">
                        <geom name="head_geom" type="sphere" size="0.12" material="joint"/>
                        <joint name="head_pan" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                        <joint name="head_tilt" type="hinge" axis="0 1 0" range="-0.78 0.78"/>
                    </body>
                    
                    <!-- Left arm -->
                    <body name="left_shoulder" pos="0 0.2 0.2">
                        <geom name="left_shoulder_geom" type="sphere" size="0.08" material="joint"/>
                        <joint name="left_shoulder_pitch" type="hinge" axis="0 1 0" range="-3.14 3.14"/>
                        <joint name="left_shoulder_roll" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                        <joint name="left_shoulder_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                        
                        <body name="left_upper_arm" pos="0 0.25 0">
                            <geom name="left_upper_arm_geom" type="capsule" size="0.05 0.15" material="robot"/>
                            
                            <body name="left_elbow" pos="0 0.25 0">
                                <geom name="left_elbow_geom" type="sphere" size="0.06" material="joint"/>
                                <joint name="left_elbow" type="hinge" axis="1 0 0" range="0 2.35"/>
                                
                                <body name="left_forearm" pos="0 0.2 0">
                                    <geom name="left_forearm_geom" type="capsule" size="0.04 0.12" material="robot"/>
                                    
                                    <body name="left_wrist" pos="0 0.2 0">
                                        <geom name="left_wrist_geom" type="sphere" size="0.05" material="joint"/>
                                        <joint name="left_wrist_pitch" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
                                        <joint name="left_wrist_roll" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                                        <joint name="left_wrist_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                                        
                                        <body name="left_hand" pos="0 0.1 0">
                                            <geom name="left_hand_geom" type="box" size="0.03 0.06 0.01" material="robot"/>
                                            
                                            <!-- Simplified fingers -->
                                            <body name="left_finger1" pos="0 0.06 0">
                                                <geom name="left_finger1_geom" type="capsule" size="0.01 0.02" material="joint"/>
                                                <joint name="left_finger1" type="hinge" axis="1 0 0" range="0 1.57"/>
                                            </body>
                                            <body name="left_finger2" pos="0.02 0.06 0">
                                                <geom name="left_finger2_geom" type="capsule" size="0.01 0.02" material="joint"/>
                                                <joint name="left_finger2" type="hinge" axis="1 0 0" range="0 1.57"/>
                                            </body>
                                            <body name="left_finger3" pos="-0.02 0.06 0">
                                                <geom name="left_finger3_geom" type="capsule" size="0.01 0.02" material="joint"/>
                                                <joint name="left_finger3" type="hinge" axis="1 0 0" range="0 1.57"/>
                                            </body>
                                        </body>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                    
                    <!-- Right arm (mirrored) -->
                    <body name="right_shoulder" pos="0 -0.2 0.2">
                        <geom name="right_shoulder_geom" type="sphere" size="0.08" material="joint"/>
                        <joint name="right_shoulder_pitch" type="hinge" axis="0 1 0" range="-3.14 3.14"/>
                        <joint name="right_shoulder_roll" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                        <joint name="right_shoulder_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                        
                        <body name="right_upper_arm" pos="0 -0.25 0">
                            <geom name="right_upper_arm_geom" type="capsule" size="0.05 0.15" material="robot"/>
                            
                            <body name="right_elbow" pos="0 -0.25 0">
                                <geom name="right_elbow_geom" type="sphere" size="0.06" material="joint"/>
                                <joint name="right_elbow" type="hinge" axis="1 0 0" range="0 2.35"/>
                                
                                <body name="right_forearm" pos="0 -0.2 0">
                                    <geom name="right_forearm_geom" type="capsule" size="0.04 0.12" material="robot"/>
                                    
                                    <body name="right_wrist" pos="0 -0.2 0">
                                        <geom name="right_wrist_geom" type="sphere" size="0.05" material="joint"/>
                                        <joint name="right_wrist_pitch" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
                                        <joint name="right_wrist_roll" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                                        <joint name="right_wrist_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                                        
                                        <body name="right_hand" pos="0 -0.1 0">
                                            <geom name="right_hand_geom" type="box" size="0.03 0.06 0.01" material="robot"/>
                                            
                                            <!-- Simplified fingers -->
                                            <body name="right_finger1" pos="0 -0.06 0">
                                                <geom name="right_finger1_geom" type="capsule" size="0.01 0.02" material="joint"/>
                                                <joint name="right_finger1" type="hinge" axis="1 0 0" range="0 1.57"/>
                                            </body>
                                            <body name="right_finger2" pos="0.02 -0.06 0">
                                                <geom name="right_finger2_geom" type="capsule" size="0.01 0.02" material="joint"/>
                                                <joint name="right_finger2" type="hinge" axis="1 0 0" range="0 1.57"/>
                                            </body>
                                            <body name="right_finger3" pos="-0.02 -0.06 0">
                                                <geom name="right_finger3_geom" type="capsule" size="0.01 0.02" material="joint"/>
                                                <joint name="right_finger3" type="hinge" axis="1 0 0" range="0 1.57"/>
                                            </body>
                                        </body>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                    
                    <!-- Legs (simplified) -->
                    <body name="left_hip" pos="0 0.1 -0.2">
                        <geom name="left_hip_geom" type="sphere" size="0.08" material="joint"/>
                        <joint name="left_hip_pitch" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
                        <joint name="left_hip_roll" type="hinge" axis="1 0 0" range="-0.78 0.78"/>
                        
                        <body name="left_thigh" pos="0 0 -0.2">
                            <geom name="left_thigh_geom" type="capsule" size="0.06 0.18" material="robot"/>
                            
                            <body name="left_knee" pos="0 0 -0.2">
                                <geom name="left_knee_geom" type="sphere" size="0.06" material="joint"/>
                                <joint name="left_knee" type="hinge" axis="0 1 0" range="0 2.35"/>
                                
                                <body name="left_shin" pos="0 0 -0.18">
                                    <geom name="left_shin_geom" type="capsule" size="0.05 0.16" material="robot"/>
                                    
                                    <body name="left_foot" pos="0 0 -0.18">
                                        <geom name="left_foot_geom" type="box" size="0.08 0.04 0.02" material="joint"/>
                                        <joint name="left_ankle_pitch" type="hinge" axis="0 1 0" range="-0.78 0.78"/>
                                        <joint name="left_ankle_roll" type="hinge" axis="1 0 0" range="-0.52 0.52"/>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                    
                    <body name="right_hip" pos="0 -0.1 -0.2">
                        <geom name="right_hip_geom" type="sphere" size="0.08" material="joint"/>
                        <joint name="right_hip_pitch" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
                        <joint name="right_hip_roll" type="hinge" axis="1 0 0" range="-0.78 0.78"/>
                        
                        <body name="right_thigh" pos="0 0 -0.2">
                            <geom name="right_thigh_geom" type="capsule" size="0.06 0.18" material="robot"/>
                            
                            <body name="right_knee" pos="0 0 -0.2">
                                <geom name="right_knee_geom" type="sphere" size="0.06" material="joint"/>
                                <joint name="right_knee" type="hinge" axis="0 1 0" range="0 2.35"/>
                                
                                <body name="right_shin" pos="0 0 -0.18">
                                    <geom name="right_shin_geom" type="capsule" size="0.05 0.16" material="robot"/>
                                    
                                    <body name="right_foot" pos="0 0 -0.18">
                                        <geom name="right_foot_geom" type="box" size="0.08 0.04 0.02" material="joint"/>
                                        <joint name="right_ankle_pitch" type="hinge" axis="0 1 0" range="-0.78 0.78"/>
                                        <joint name="right_ankle_roll" type="hinge" axis="1 0 0" range="-0.52 0.52"/>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                </body>
            </worldbody>
            
            <actuator>
                <!-- Head -->
                <motor name="head_pan_motor" joint="head_pan" gear="1"/>
                <motor name="head_tilt_motor" joint="head_tilt" gear="1"/>
                
                <!-- Left arm -->
                <motor name="left_shoulder_pitch_motor" joint="left_shoulder_pitch" gear="1"/>
                <motor name="left_shoulder_roll_motor" joint="left_shoulder_roll" gear="1"/>
                <motor name="left_shoulder_yaw_motor" joint="left_shoulder_yaw" gear="1"/>
                <motor name="left_elbow_motor" joint="left_elbow" gear="1"/>
                <motor name="left_wrist_pitch_motor" joint="left_wrist_pitch" gear="1"/>
                <motor name="left_wrist_roll_motor" joint="left_wrist_roll" gear="1"/>
                <motor name="left_wrist_yaw_motor" joint="left_wrist_yaw" gear="1"/>
                <motor name="left_finger1_motor" joint="left_finger1" gear="0.1"/>
                <motor name="left_finger2_motor" joint="left_finger2" gear="0.1"/>
                <motor name="left_finger3_motor" joint="left_finger3" gear="0.1"/>
                
                <!-- Right arm -->
                <motor name="right_shoulder_pitch_motor" joint="right_shoulder_pitch" gear="1"/>
                <motor name="right_shoulder_roll_motor" joint="right_shoulder_roll" gear="1"/>
                <motor name="right_shoulder_yaw_motor" joint="right_shoulder_yaw" gear="1"/>
                <motor name="right_elbow_motor" joint="right_elbow" gear="1"/>
                <motor name="right_wrist_pitch_motor" joint="right_wrist_pitch" gear="1"/>
                <motor name="right_wrist_roll_motor" joint="right_wrist_roll" gear="1"/>
                <motor name="right_wrist_yaw_motor" joint="right_wrist_yaw" gear="1"/>
                <motor name="right_finger1_motor" joint="right_finger1" gear="0.1"/>
                <motor name="right_finger2_motor" joint="right_finger2" gear="0.1"/>
                <motor name="right_finger3_motor" joint="right_finger3" gear="0.1"/>
                
                <!-- Legs -->
                <motor name="left_hip_pitch_motor" joint="left_hip_pitch" gear="1"/>
                <motor name="left_hip_roll_motor" joint="left_hip_roll" gear="1"/>
                <motor name="left_knee_motor" joint="left_knee" gear="1"/>
                <motor name="left_ankle_pitch_motor" joint="left_ankle_pitch" gear="1"/>
                <motor name="left_ankle_roll_motor" joint="left_ankle_roll" gear="1"/>
                
                <motor name="right_hip_pitch_motor" joint="right_hip_pitch" gear="1"/>
                <motor name="right_hip_roll_motor" joint="right_hip_roll" gear="1"/>
                <motor name="right_knee_motor" joint="right_knee" gear="1"/>
                <motor name="right_ankle_pitch_motor" joint="right_ankle_pitch" gear="1"/>
                <motor name="right_ankle_roll_motor" joint="right_ankle_roll" gear="1"/>
            </actuator>
        </mujoco>
        '''
        
        # Save robot model
        self.model_path = self.dataset_path / "robot_model.xml"
        with open(self.model_path, 'w') as f:
            f.write(robot_xml)
            
        print(f"🤖 Created MuJoCo robot model: {self.model_path}")
        
    def setup_simulation(self):
        """Setup MuJoCo simulation"""
        # Load model
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        
        # Get joint names and indices for mapping actions
        self.joint_names = [
            'head_pan', 'head_tilt',
            'left_shoulder_pitch', 'left_shoulder_roll', 'left_shoulder_yaw',
            'left_elbow', 'left_wrist_pitch', 'left_wrist_roll', 'left_wrist_yaw',
            'left_finger1', 'left_finger2', 'left_finger3',
            'right_shoulder_pitch', 'right_shoulder_roll', 'right_shoulder_yaw',
            'right_elbow', 'right_wrist_pitch', 'right_wrist_roll', 'right_wrist_yaw',
            'right_finger1', 'right_finger2', 'right_finger3',
            'left_hip_pitch', 'left_hip_roll', 'left_knee',
            'left_ankle_pitch', 'left_ankle_roll',
            'right_hip_pitch', 'right_hip_roll', 'right_knee',
            'right_ankle_pitch', 'right_ankle_roll'
        ]
        
        # Get joint indices
        self.joint_indices = []
        for name in self.joint_names:
            try:
                joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                self.joint_indices.append(joint_id)
            except:
                print(f"⚠️  Joint '{name}' not found in model")
                self.joint_indices.append(-1)
        
        print(f"🎯 MuJoCo simulation setup complete")
        print(f"📊 Model has {self.model.njnt} joints, {self.model.nu} actuators")
        
    def map_actions_to_joints(self, action_frame):
        """Map LeRobot actions to MuJoCo joint positions"""
        # Get the actual number of controllable joints (excluding free joint)
        n_joints = self.model.nq - 7  # Subtract 7 DOF from free joint
        target_positions = np.zeros(n_joints)
        
        # Scale actions (they're typically in [-1, 1] range)
        action_scale = 0.3
        
        print(f"🔧 Mapping {len(action_frame)} actions to {n_joints} joints")
        
        # Create safe mapping - only map available actions to available joints
        n_map = min(len(action_frame), n_joints)
        
        # Map head actions first (if available)
        if len(action_frame) >= 2 and n_joints >= 2:
            target_positions[0] = action_frame[0] * action_scale  # head_pan
            target_positions[1] = action_frame[1] * action_scale  # head_tilt
        
        # Map left arm actions (actions 80-86 for left hand pose in HDT)
        if len(action_frame) > 80 and n_joints > 5:
            target_positions[2] = action_frame[80] * action_scale   # left_shoulder_pitch
            target_positions[3] = action_frame[81] * action_scale   # left_shoulder_roll
            target_positions[4] = action_frame[82] * action_scale   # left_shoulder_yaw
            target_positions[5] = action_frame[83] * action_scale   # left_elbow
            
        # Map right arm actions (actions 30-36 for right hand pose in HDT)
        if len(action_frame) > 30 and n_joints > 9:
            target_positions[12] = action_frame[30] * action_scale  # right_shoulder_pitch
            target_positions[13] = action_frame[31] * action_scale  # right_shoulder_roll
            target_positions[14] = action_frame[32] * action_scale  # right_shoulder_yaw
            target_positions[15] = action_frame[33] * action_scale  # right_elbow
        
        # Map remaining actions to remaining joints safely
        remaining_start = 20
        for i in range(remaining_start, min(len(action_frame), remaining_start + (n_joints - remaining_start))):
            if i - remaining_start + remaining_start < n_joints:
                target_positions[i - remaining_start + remaining_start] = action_frame[i] * action_scale * 0.1  # Small movements
        
        return target_positions
        
    def run_interactive_viewer(self):
        """Run interactive MuJoCo viewer"""
        print(f"🎮 Starting MuJoCo Interactive Viewer...")
        print(f"📊 Loaded {len(self.actions)} action frames")
        print(f"🎯 Controls:")
        print(f"   - SPACE: Play/Pause")
        print(f"   - R: Reset to beginning")
        print(f"   - Mouse: Rotate camera")
        print(f"   - Scroll: Zoom")
        
        frame_idx = 0
        playing = False
        last_time = time.time()
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            # Reset simulation
            mujoco.mj_resetData(self.model, self.data)
            
            while viewer.is_running():
                step_start = time.time()
                
                # Handle keyboard input
                if hasattr(viewer, 'user_scn') and hasattr(viewer.user_scn, 'keypress'):
                    for key in viewer.user_scn.keypress:
                        if key == ord(' '):  # Space bar
                            playing = not playing
                            print(f"{'▶️  Playing' if playing else '⏸️  Paused'}")
                        elif key == ord('r') or key == ord('R'):  # Reset
                            frame_idx = 0
                            mujoco.mj_resetData(self.model, self.data)
                            print(f"🔄 Reset to frame 0")
                
                # Update robot pose if playing
                if playing and frame_idx < len(self.actions):
                    # Map actions to joint positions
                    target_positions = self.map_actions_to_joints(self.actions[frame_idx])
                    
                    # Set joint positions (skip free joint)
                    if len(target_positions) <= len(self.data.qpos) - 7:
                        self.data.qpos[7:7+len(target_positions)] = target_positions
                    
                    # Forward kinematics
                    mujoco.mj_forward(self.model, self.data)
                    
                    frame_idx += 1
                    if frame_idx >= len(self.actions):
                        print(f"🏁 Reached end of actions, pausing")
                        playing = False
                        
                # Step simulation
                mujoco.mj_step(self.model, self.data)
                
                # Display frame info
                if frame_idx % 10 == 0 or not playing:
                    action_info = f"Frame: {frame_idx}/{len(self.actions)}"
                    if frame_idx < len(self.actions):
                        action_mag = np.linalg.norm(self.actions[frame_idx])
                        action_info += f" | Action magnitude: {action_mag:.3f}"
                    
                    # Update viewer title (if possible)
                    try:
                        viewer.user_scn.ngeom = 0  # Clear previous text
                    except:
                        pass
                
                # Sync with real time
                time_until_next_step = self.model.opt.timestep - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
                    
                # Update viewer
                viewer.sync()
                
        print(f"👋 MuJoCo viewer closed")
        
    def record_video(self, output_path: str = None, fps: int = 30):
        """Record MuJoCo simulation to video"""
        if output_path is None:
            output_path = self.dataset_path / "mujoco_simulation.mp4"
        
        print(f"📹 Recording MuJoCo simulation video...")
        
        # Setup offscreen renderer with smaller resolution
        width, height = 640, 480
        
        # Reset simulation
        mujoco.mj_resetData(self.model, self.data)
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        # Create renderer
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        
        for frame_idx in range(len(self.actions)):
            # Map actions to joint positions
            target_positions = self.map_actions_to_joints(self.actions[frame_idx])
            
            # Set joint positions
            if len(target_positions) <= len(self.data.qpos) - 7:
                self.data.qpos[7:7+len(target_positions)] = target_positions
            
            # Forward kinematics
            mujoco.mj_forward(self.model, self.data)
            
            # Render frame
            renderer.update_scene(self.data)
            rgb_array = renderer.render()
            
            # Convert RGB to BGR for OpenCV
            bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
            
            # Add frame info overlay
            cv2.putText(bgr_array, f"Frame: {frame_idx}/{len(self.actions)}", 
                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            action_mag = np.linalg.norm(self.actions[frame_idx])
            cv2.putText(bgr_array, f"Action: {action_mag:.3f}", 
                       (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            cv2.putText(bgr_array, "MuJoCo LeRobot Simulation", 
                       (width - 300, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Write frame
            out.write(bgr_array)
            
            if frame_idx % 20 == 0:
                print(f"  Recorded frame {frame_idx}/{len(self.actions)}")
        
        out.release()
        renderer.close()
        
        print(f"✅ MuJoCo simulation video saved: {output_path}")
        return str(output_path)


def run_mujoco_viewer_for_all_datasets():
    """Run MuJoCo viewer for all datasets"""
    datasets_dir = Path("lerobot_datasets")
    dataset_dirs = [d for d in datasets_dir.iterdir() if d.is_dir() and d.name != "__pycache__"]
    
    print(f"🎮 Available datasets for MuJoCo viewing:")
    for i, dataset_dir in enumerate(dataset_dirs):
        print(f"  {i+1}. {dataset_dir.name}")
    
    # Let user choose or process all
    choice = input(f"\nEnter dataset number (1-{len(dataset_dirs)}) or 'all' for batch recording: ").strip().lower()
    
    if choice == 'all':
        # Record videos for all datasets
        for dataset_dir in dataset_dirs:
            print(f"\n🤖 Processing {dataset_dir.name}...")
            try:
                viewer = MuJoCoLeRobotViewer(dataset_dir)
                video_path = viewer.record_video()
                print(f"✅ Video saved: {video_path}")
            except Exception as e:
                print(f"❌ Error processing {dataset_dir.name}: {e}")
    else:
        # Interactive viewer for single dataset
        try:
            dataset_idx = int(choice) - 1
            if 0 <= dataset_idx < len(dataset_dirs):
                dataset_dir = dataset_dirs[dataset_idx]
                print(f"\n🎮 Launching MuJoCo viewer for {dataset_dir.name}...")
                viewer = MuJoCoLeRobotViewer(dataset_dir)
                viewer.run_interactive_viewer()
            else:
                print(f"❌ Invalid choice: {choice}")
        except ValueError:
            print(f"❌ Invalid input: {choice}")


if __name__ == "__main__":
    print("🤖 MuJoCo LeRobot Action Viewer")
    print("=" * 40)
    
    # Auto-process all datasets
    datasets_dir = Path("lerobot_datasets")
    dataset_dirs = [d for d in datasets_dir.iterdir() if d.is_dir() and d.name != "__pycache__"]
    
    print(f"📊 Found {len(dataset_dirs)} datasets: {[d.name for d in dataset_dirs]}")
    print(f"🎬 Creating MuJoCo simulation videos for all datasets...")
    
    results = {}
    for dataset_dir in dataset_dirs:
        print(f"\n🤖 Processing {dataset_dir.name}...")
        try:
            viewer = MuJoCoLeRobotViewer(dataset_dir)
            video_path = viewer.record_video()
            results[dataset_dir.name] = {'video_path': video_path, 'success': True}
            print(f"✅ Video saved: {video_path}")
        except Exception as e:
            print(f"❌ Error processing {dataset_dir.name}: {e}")
            results[dataset_dir.name] = {'error': str(e), 'success': False}
    
    print(f"\n🎉 MuJoCo Processing Complete!")
    print("=" * 40)
    for name, result in results.items():
        if result['success']:
            print(f"✅ {name}: {result['video_path']}")
        else:
            print(f"❌ {name}: {result['error']}")
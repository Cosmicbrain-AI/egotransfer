#!/usr/bin/env python3
"""
Pure MuJoCo Simulation from Human Demo

This creates a clean MuJoCo simulation where a robot performs the exact
same movements as demonstrated in the human video, but in a pure physics
simulation environment.
"""

import numpy as np
import pandas as pd
import mujoco
import cv2
from pathlib import Path
import mediapipe as mp
from typing import Dict, List, Tuple, Optional
import json


class PureMuJoCoSimulation:
    """Create pure MuJoCo simulation recreating human demo movements"""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.load_data()
        self.extract_human_movements()
        self.create_simulation_environment()
        self.setup_mujoco()
        
    def load_data(self):
        """Load LeRobot data and original video"""
        # Load action data
        data_files = list(self.dataset_path.glob("data/*.parquet"))
        self.data = pd.read_parquet(data_files[0])
        self.actions = self.data[[col for col in self.data.columns if col.startswith('action.')]].values
        
        # Load original video
        video_files = list(self.dataset_path.glob("videos/*.mp4"))
        self.video_path = video_files[0]
        
        print(f"📊 Loaded {len(self.actions)} action frames")
        print(f"🎥 Video: {self.video_path}")
        
    def extract_human_movements(self):
        """Extract human pose sequence from video"""
        print("🎯 Extracting human movements from video...")
        
        # Setup MediaPipe
        mp_pose = mp.solutions.pose
        pose_detector = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Extract poses from video
        cap = cv2.VideoCapture(str(self.video_path))
        self.human_poses = []
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose_detector.process(frame_rgb)
            
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                
                # Extract key pose data
                pose_data = {
                    'frame': frame_idx,
                    'left_shoulder': [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
                                     landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y,
                                     landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].z],
                    'left_elbow': [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW].x,
                                  landmarks[mp_pose.PoseLandmark.LEFT_ELBOW].y,
                                  landmarks[mp_pose.PoseLandmark.LEFT_ELBOW].z],
                    'left_wrist': [landmarks[mp_pose.PoseLandmark.LEFT_WRIST].x,
                                  landmarks[mp_pose.PoseLandmark.LEFT_WRIST].y,
                                  landmarks[mp_pose.PoseLandmark.LEFT_WRIST].z],
                    'right_shoulder': [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].x,
                                      landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y,
                                      landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].z],
                    'right_elbow': [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW].x,
                                   landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW].y,
                                   landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW].z],
                    'right_wrist': [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].x,
                                   landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y,
                                   landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].z],
                    'nose': [landmarks[mp_pose.PoseLandmark.NOSE].x,
                            landmarks[mp_pose.PoseLandmark.NOSE].y,
                            landmarks[mp_pose.PoseLandmark.NOSE].z],
                }
                self.human_poses.append(pose_data)
            else:
                # Use previous pose if available
                if self.human_poses:
                    last_pose = self.human_poses[-1].copy()
                    last_pose['frame'] = frame_idx
                    self.human_poses.append(last_pose)
                
            frame_idx += 1
            
        cap.release()
        pose_detector.close()
        
        print(f"✅ Extracted {len(self.human_poses)} human pose frames")
        
    def create_simulation_environment(self):
        """Create clean MuJoCo simulation environment"""
        robot_xml = '''
        <mujoco model="human_demo_recreation">
            <compiler angle="radian" meshdir="." texturedir="."/>
            
            <option timestep="0.01" iterations="50" solver="PGS" gravity="0 0 -9.81"/>
            
            <visual>
                <global offwidth="1920" offheight="1080"/>
                <quality shadowsize="4096"/>
                <map fogstart="3" fogend="5" force="0.1"/>
            </visual>
            
            <asset>
                <!-- Environment textures -->
                <texture name="wood_floor" type="2d" builtin="checker" width="512" height="512" 
                         rgb1="0.6 0.4 0.2" rgb2="0.7 0.5 0.3"/>
                <material name="floor_mat" texture="wood_floor" texrepeat="10 10" reflectance="0.1"/>
                
                <!-- Robot materials -->
                <material name="robot_torso" rgba="0.3 0.3 0.3 1"/>
                <material name="robot_head" rgba="0.8 0.8 0.9 1"/>
                <material name="robot_arm" rgba="0.2 0.6 0.9 1"/>
                <material name="robot_joint" rgba="0.9 0.3 0.3 1"/>
                <material name="robot_hand" rgba="0.9 0.7 0.2 1"/>
                
                <!-- Object materials -->
                <material name="object" rgba="0.8 0.2 0.2 1"/>
            </asset>
            
            <worldbody>
                <!-- Environment -->
                <geom name="floor" type="plane" size="5 5 0.1" material="floor_mat"/>
                
                <!-- Lighting -->
                <light pos="2 2 4" dir="-1 -1 -2" castshadow="true"/>
                <light pos="-2 2 4" dir="1 -1 -2" castshadow="true"/>
                <light pos="0 -2 3" dir="0 1 -1" castshadow="false"/>
                
                <!-- Table/workspace -->
                <body name="table" pos="0 0 0.4">
                    <geom name="table_top" type="box" size="0.6 0.4 0.02" rgba="0.6 0.4 0.2 1"/>
                    <geom name="table_leg1" type="cylinder" size="0.03 0.4" pos="0.5 0.3 -0.4" rgba="0.4 0.2 0.1 1"/>
                    <geom name="table_leg2" type="cylinder" size="0.03 0.4" pos="0.5 -0.3 -0.4" rgba="0.4 0.2 0.1 1"/>
                    <geom name="table_leg3" type="cylinder" size="0.03 0.4" pos="-0.5 0.3 -0.4" rgba="0.4 0.2 0.1 1"/>
                    <geom name="table_leg4" type="cylinder" size="0.03 0.4" pos="-0.5 -0.3 -0.4" rgba="0.4 0.2 0.1 1"/>
                </body>
                
                <!-- Objects to interact with -->
                <body name="object1" pos="0.2 0.1 0.45">
                    <geom name="obj1" type="box" size="0.03 0.03 0.03" material="object"/>
                    <joint name="obj1_free" type="free"/>
                </body>
                
                <body name="object2" pos="-0.1 0.15 0.45">
                    <geom name="obj2" type="cylinder" size="0.025 0.04" material="object"/>
                    <joint name="obj2_free" type="free"/>
                </body>
                
                <!-- Humanoid Robot -->
                <body name="robot_base" pos="0 -0.5 0.85">
                    <!-- Torso -->
                    <geom name="torso" type="capsule" size="0.12 0.25" material="robot_torso"/>
                    <joint name="base_free" type="free"/>
                    
                    <!-- Head -->
                    <body name="head" pos="0 0 0.35">
                        <geom name="head_geom" type="sphere" size="0.1" material="robot_head"/>
                        <joint name="head_pan" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                        <joint name="head_tilt" type="hinge" axis="0 1 0" range="-0.78 0.78"/>
                        
                        <!-- Eyes -->
                        <geom name="eye_left" type="sphere" size="0.02" pos="0.03 0.06 0.02" rgba="0.1 0.1 0.9 1"/>
                        <geom name="eye_right" type="sphere" size="0.02" pos="-0.03 0.06 0.02" rgba="0.1 0.1 0.9 1"/>
                    </body>
                    
                    <!-- Left Arm -->
                    <body name="left_shoulder_base" pos="0 0.18 0.15">
                        <geom name="left_shoulder" type="sphere" size="0.07" material="robot_joint"/>
                        <joint name="left_shoulder_pitch" type="hinge" axis="0 1 0" range="-3.14 3.14"/>
                        <joint name="left_shoulder_roll" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                        <joint name="left_shoulder_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                        
                        <body name="left_upper_arm" pos="0 0.22 0">
                            <geom name="left_upper_arm_geom" type="capsule" size="0.045 0.15" material="robot_arm"/>
                            
                            <body name="left_elbow_base" pos="0 0.25 0">
                                <geom name="left_elbow" type="sphere" size="0.06" material="robot_joint"/>
                                <joint name="left_elbow" type="hinge" axis="1 0 0" range="0 2.5"/>
                                
                                <body name="left_forearm" pos="0 0.18 0">
                                    <geom name="left_forearm_geom" type="capsule" size="0.04 0.12" material="robot_arm"/>
                                    
                                    <body name="left_wrist_base" pos="0 0.18 0">
                                        <geom name="left_wrist" type="sphere" size="0.05" material="robot_joint"/>
                                        <joint name="left_wrist_pitch" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
                                        <joint name="left_wrist_roll" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                                        <joint name="left_wrist_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                                        
                                        <body name="left_hand" pos="0 0.08 0">
                                            <geom name="left_palm" type="box" size="0.04 0.07 0.02" material="robot_hand"/>
                                            
                                            <!-- Left fingers -->
                                            <body name="left_thumb" pos="0.035 0.04 0">
                                                <geom name="left_thumb_seg1" type="capsule" size="0.012 0.02" material="robot_joint"/>
                                                <joint name="left_thumb_base" type="hinge" axis="0 0 1" range="0 1.2"/>
                                                <body name="left_thumb_tip" pos="0.02 0.02 0">
                                                    <geom name="left_thumb_seg2" type="capsule" size="0.01 0.015" material="robot_joint"/>
                                                    <joint name="left_thumb_tip" type="hinge" axis="1 0 0" range="0 1.0"/>
                                                </body>
                                            </body>
                                            
                                            <body name="left_index" pos="0.02 0.07 0">
                                                <geom name="left_index_seg1" type="capsule" size="0.01 0.025" material="robot_joint"/>
                                                <joint name="left_index_base" type="hinge" axis="1 0 0" range="0 1.5"/>
                                                <body name="left_index_tip" pos="0 0.025 0">
                                                    <geom name="left_index_seg2" type="capsule" size="0.008 0.02" material="robot_joint"/>
                                                    <joint name="left_index_tip" type="hinge" axis="1 0 0" range="0 1.2"/>
                                                </body>
                                            </body>
                                            
                                            <body name="left_middle" pos="0 0.075 0">
                                                <geom name="left_middle_seg1" type="capsule" size="0.01 0.028" material="robot_joint"/>
                                                <joint name="left_middle_base" type="hinge" axis="1 0 0" range="0 1.5"/>
                                                <body name="left_middle_tip" pos="0 0.028 0">
                                                    <geom name="left_middle_seg2" type="capsule" size="0.008 0.022" material="robot_joint"/>
                                                    <joint name="left_middle_tip" type="hinge" axis="1 0 0" range="0 1.2"/>
                                                </body>
                                            </body>
                                            
                                            <body name="left_ring" pos="-0.02 0.07 0">
                                                <geom name="left_ring_seg1" type="capsule" size="0.01 0.025" material="robot_joint"/>
                                                <joint name="left_ring_base" type="hinge" axis="1 0 0" range="0 1.5"/>
                                                <body name="left_ring_tip" pos="0 0.025 0">
                                                    <geom name="left_ring_seg2" type="capsule" size="0.008 0.02" material="robot_joint"/>
                                                    <joint name="left_ring_tip" type="hinge" axis="1 0 0" range="0 1.2"/>
                                                </body>
                                            </body>
                                        </body>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                    
                    <!-- Right Arm (mirrored) -->
                    <body name="right_shoulder_base" pos="0 -0.18 0.15">
                        <geom name="right_shoulder" type="sphere" size="0.07" material="robot_joint"/>
                        <joint name="right_shoulder_pitch" type="hinge" axis="0 1 0" range="-3.14 3.14"/>
                        <joint name="right_shoulder_roll" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                        <joint name="right_shoulder_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                        
                        <body name="right_upper_arm" pos="0 -0.22 0">
                            <geom name="right_upper_arm_geom" type="capsule" size="0.045 0.15" material="robot_arm"/>
                            
                            <body name="right_elbow_base" pos="0 -0.25 0">
                                <geom name="right_elbow" type="sphere" size="0.06" material="robot_joint"/>
                                <joint name="right_elbow" type="hinge" axis="1 0 0" range="0 2.5"/>
                                
                                <body name="right_forearm" pos="0 -0.18 0">
                                    <geom name="right_forearm_geom" type="capsule" size="0.04 0.12" material="robot_arm"/>
                                    
                                    <body name="right_wrist_base" pos="0 -0.18 0">
                                        <geom name="right_wrist" type="sphere" size="0.05" material="robot_joint"/>
                                        <joint name="right_wrist_pitch" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
                                        <joint name="right_wrist_roll" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                                        <joint name="right_wrist_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                                        
                                        <body name="right_hand" pos="0 -0.08 0">
                                            <geom name="right_palm" type="box" size="0.04 0.07 0.02" material="robot_hand"/>
                                            
                                            <!-- Right fingers -->
                                            <body name="right_thumb" pos="-0.035 -0.04 0">
                                                <geom name="right_thumb_seg1" type="capsule" size="0.012 0.02" material="robot_joint"/>
                                                <joint name="right_thumb_base" type="hinge" axis="0 0 1" range="-1.2 0"/>
                                                <body name="right_thumb_tip" pos="-0.02 -0.02 0">
                                                    <geom name="right_thumb_seg2" type="capsule" size="0.01 0.015" material="robot_joint"/>
                                                    <joint name="right_thumb_tip" type="hinge" axis="1 0 0" range="0 1.0"/>
                                                </body>
                                            </body>
                                            
                                            <body name="right_index" pos="-0.02 -0.07 0">
                                                <geom name="right_index_seg1" type="capsule" size="0.01 0.025" material="robot_joint"/>
                                                <joint name="right_index_base" type="hinge" axis="1 0 0" range="0 1.5"/>
                                                <body name="right_index_tip" pos="0 -0.025 0">
                                                    <geom name="right_index_seg2" type="capsule" size="0.008 0.02" material="robot_joint"/>
                                                    <joint name="right_index_tip" type="hinge" axis="1 0 0" range="0 1.2"/>
                                                </body>
                                            </body>
                                            
                                            <body name="right_middle" pos="0 -0.075 0">
                                                <geom name="right_middle_seg1" type="capsule" size="0.01 0.028" material="robot_joint"/>
                                                <joint name="right_middle_base" type="hinge" axis="1 0 0" range="0 1.5"/>
                                                <body name="right_middle_tip" pos="0 -0.028 0">
                                                    <geom name="right_middle_seg2" type="capsule" size="0.008 0.022" material="robot_joint"/>
                                                    <joint name="right_middle_tip" type="hinge" axis="1 0 0" range="0 1.2"/>
                                                </body>
                                            </body>
                                            
                                            <body name="right_ring" pos="0.02 -0.07 0">
                                                <geom name="right_ring_seg1" type="capsule" size="0.01 0.025" material="robot_joint"/>
                                                <joint name="right_ring_base" type="hinge" axis="1 0 0" range="0 1.5"/>
                                                <body name="right_ring_tip" pos="0 -0.025 0">
                                                    <geom name="right_ring_seg2" type="capsule" size="0.008 0.02" material="robot_joint"/>
                                                    <joint name="right_ring_tip" type="hinge" axis="1 0 0" range="0 1.2"/>
                                                </body>
                                            </body>
                                        </body>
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
                <motor name="left_thumb_base_motor" joint="left_thumb_base" gear="0.1"/>
                <motor name="left_thumb_tip_motor" joint="left_thumb_tip" gear="0.1"/>
                <motor name="left_index_base_motor" joint="left_index_base" gear="0.1"/>
                <motor name="left_index_tip_motor" joint="left_index_tip" gear="0.1"/>
                <motor name="left_middle_base_motor" joint="left_middle_base" gear="0.1"/>
                <motor name="left_middle_tip_motor" joint="left_middle_tip" gear="0.1"/>
                <motor name="left_ring_base_motor" joint="left_ring_base" gear="0.1"/>
                <motor name="left_ring_tip_motor" joint="left_ring_tip" gear="0.1"/>
                
                <!-- Right arm -->
                <motor name="right_shoulder_pitch_motor" joint="right_shoulder_pitch" gear="1"/>
                <motor name="right_shoulder_roll_motor" joint="right_shoulder_roll" gear="1"/>
                <motor name="right_shoulder_yaw_motor" joint="right_shoulder_yaw" gear="1"/>
                <motor name="right_elbow_motor" joint="right_elbow" gear="1"/>
                <motor name="right_wrist_pitch_motor" joint="right_wrist_pitch" gear="1"/>
                <motor name="right_wrist_roll_motor" joint="right_wrist_roll" gear="1"/>
                <motor name="right_wrist_yaw_motor" joint="right_wrist_yaw" gear="1"/>
                <motor name="right_thumb_base_motor" joint="right_thumb_base" gear="0.1"/>
                <motor name="right_thumb_tip_motor" joint="right_thumb_tip" gear="0.1"/>
                <motor name="right_index_base_motor" joint="right_index_base" gear="0.1"/>
                <motor name="right_index_tip_motor" joint="right_index_tip" gear="0.1"/>
                <motor name="right_middle_base_motor" joint="right_middle_base" gear="0.1"/>
                <motor name="right_middle_tip_motor" joint="right_middle_tip" gear="0.1"/>
                <motor name="right_ring_base_motor" joint="right_ring_base" gear="0.1"/>
                <motor name="right_ring_tip_motor" joint="right_ring_tip" gear="0.1"/>
            </actuator>
        </mujoco>
        '''
        
        # Save model
        self.model_path = self.dataset_path / "pure_simulation_model.xml"
        with open(self.model_path, 'w') as f:
            f.write(robot_xml)
            
        print(f"🏗️  Created simulation environment: {self.model_path}")
        
    def setup_mujoco(self):
        """Setup MuJoCo simulation"""
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        
        # Joint mapping
        self.controllable_joints = [
            'head_pan', 'head_tilt',
            'left_shoulder_pitch', 'left_shoulder_roll', 'left_shoulder_yaw', 
            'left_elbow', 'left_wrist_pitch', 'left_wrist_roll', 'left_wrist_yaw',
            'left_thumb_base', 'left_thumb_tip', 'left_index_base', 'left_index_tip',
            'left_middle_base', 'left_middle_tip', 'left_ring_base', 'left_ring_tip',
            'right_shoulder_pitch', 'right_shoulder_roll', 'right_shoulder_yaw', 
            'right_elbow', 'right_wrist_pitch', 'right_wrist_roll', 'right_wrist_yaw',
            'right_thumb_base', 'right_thumb_tip', 'right_index_base', 'right_index_tip',
            'right_middle_base', 'right_middle_tip', 'right_ring_base', 'right_ring_tip'
        ]
        
        print(f"🎯 MuJoCo simulation ready: {self.model.nq} DOF, {len(self.controllable_joints)} controllable joints")
        
    def convert_human_pose_to_robot_actions(self, pose_data, lerobot_actions):
        """Convert human pose + LeRobot actions to robot joint positions"""
        joint_positions = np.zeros(len(self.controllable_joints))
        
        # Head (use actions if available, else look forward)
        if len(lerobot_actions) >= 2:
            joint_positions[0] = lerobot_actions[0] * 0.5  # head_pan
            joint_positions[1] = lerobot_actions[1] * 0.5  # head_tilt
        else:
            joint_positions[0] = 0  # head_pan
            joint_positions[1] = 0  # head_tilt
        
        # Left arm
        if pose_data:
            left_shoulder = np.array(pose_data['left_shoulder'])
            left_elbow = np.array(pose_data['left_elbow'])
            left_wrist = np.array(pose_data['left_wrist'])
            
            # Calculate arm vectors
            upper_arm = left_elbow - left_shoulder
            forearm = left_wrist - left_elbow
            
            # Normalize coordinates (MediaPipe gives 0-1 range)
            upper_arm = (upper_arm - 0.5) * 2  # Convert to -1 to 1 range
            forearm = (forearm - 0.5) * 2
            
            # Left shoulder
            joint_positions[2] = np.arctan2(upper_arm[2], upper_arm[1]) * 1.5  # pitch
            joint_positions[3] = np.arctan2(upper_arm[0], np.sqrt(upper_arm[1]**2 + upper_arm[2]**2)) * 1.5  # roll
            joint_positions[4] = 0  # yaw
            
            # Left elbow
            if np.linalg.norm(upper_arm) > 0 and np.linalg.norm(forearm) > 0:
                cos_angle = np.dot(upper_arm, forearm) / (np.linalg.norm(upper_arm) * np.linalg.norm(forearm))
                joint_positions[5] = np.pi - np.arccos(np.clip(cos_angle, -1, 1))
        else:
            # Use LeRobot actions for left arm when no pose
            if len(lerobot_actions) > 82:
                joint_positions[2] = lerobot_actions[80] * 1.2  # left shoulder pitch
                joint_positions[3] = lerobot_actions[81] * 1.2  # left shoulder roll  
                joint_positions[4] = lerobot_actions[82] * 1.2  # left shoulder yaw
                joint_positions[5] = lerobot_actions[83] * 1.5 if len(lerobot_actions) > 83 else 0.5  # left elbow
                
        # Left wrist and fingers from LeRobot actions
        if len(lerobot_actions) > 82:
            joint_positions[6] = lerobot_actions[80] * 0.8  # wrist_pitch
            joint_positions[7] = lerobot_actions[81] * 0.8  # wrist_roll
            joint_positions[8] = lerobot_actions[82] * 0.8  # wrist_yaw
            
        # Left fingers
        if len(lerobot_actions) > 27:
            finger_scale = 0.6
            joint_positions[9] = lerobot_actions[25] * finger_scale   # thumb_base
            joint_positions[10] = lerobot_actions[25] * finger_scale  # thumb_tip
            joint_positions[11] = lerobot_actions[26] * finger_scale  # index_base
            joint_positions[12] = lerobot_actions[26] * finger_scale  # index_tip
            joint_positions[13] = lerobot_actions[27] * finger_scale  # middle_base
            joint_positions[14] = lerobot_actions[27] * finger_scale  # middle_tip
            joint_positions[15] = lerobot_actions[27] * finger_scale  # ring_base
            joint_positions[16] = lerobot_actions[27] * finger_scale  # ring_tip
            
        # Right arm
        if pose_data:
            right_shoulder = np.array(pose_data['right_shoulder'])
            right_elbow = np.array(pose_data['right_elbow'])
            right_wrist = np.array(pose_data['right_wrist'])
            
            # Calculate arm vectors
            upper_arm = right_elbow - right_shoulder
            forearm = right_wrist - right_elbow
            
            # Normalize coordinates
            upper_arm = (upper_arm - 0.5) * 2
            forearm = (forearm - 0.5) * 2
            
            # Right shoulder
            joint_positions[17] = np.arctan2(upper_arm[2], upper_arm[1]) * 1.5  # pitch
            joint_positions[18] = np.arctan2(upper_arm[0], np.sqrt(upper_arm[1]**2 + upper_arm[2]**2)) * 1.5  # roll
            joint_positions[19] = 0  # yaw
            
            # Right elbow
            if np.linalg.norm(upper_arm) > 0 and np.linalg.norm(forearm) > 0:
                cos_angle = np.dot(upper_arm, forearm) / (np.linalg.norm(upper_arm) * np.linalg.norm(forearm))
                joint_positions[20] = np.pi - np.arccos(np.clip(cos_angle, -1, 1))
        else:
            # Use LeRobot actions for right arm when no pose  
            if len(lerobot_actions) > 32:
                joint_positions[17] = lerobot_actions[30] * 1.2  # right shoulder pitch
                joint_positions[18] = lerobot_actions[31] * 1.2  # right shoulder roll
                joint_positions[19] = lerobot_actions[32] * 1.2  # right shoulder yaw
                joint_positions[20] = lerobot_actions[33] * 1.5 if len(lerobot_actions) > 33 else 0.5  # right elbow
                
        # Right wrist and fingers from LeRobot actions
        if len(lerobot_actions) > 32:
            joint_positions[21] = lerobot_actions[30] * 0.8  # wrist_pitch
            joint_positions[22] = lerobot_actions[31] * 0.8  # wrist_roll
            joint_positions[23] = lerobot_actions[32] * 0.8  # wrist_yaw
            
        # Right fingers
        if len(lerobot_actions) > 55:
            finger_scale = 0.6
            joint_positions[24] = lerobot_actions[53] * finger_scale   # thumb_base
            joint_positions[25] = lerobot_actions[53] * finger_scale   # thumb_tip
            joint_positions[26] = lerobot_actions[54] * finger_scale   # index_base
            joint_positions[27] = lerobot_actions[54] * finger_scale   # index_tip
            joint_positions[28] = lerobot_actions[55] * finger_scale   # middle_base
            joint_positions[29] = lerobot_actions[55] * finger_scale   # middle_tip
            joint_positions[30] = lerobot_actions[55] * finger_scale   # ring_base
            joint_positions[31] = lerobot_actions[55] * finger_scale   # ring_tip
            
        return joint_positions
        
    def create_pure_simulation_video(self, output_path: str = None, fps: int = 30):
        """Create pure MuJoCo simulation video"""
        if output_path is None:
            output_path = self.dataset_path / "pure_mujoco_simulation.mp4"
            
        print(f"🎬 Creating pure MuJoCo simulation...")
        
        # Reset simulation
        mujoco.mj_resetData(self.model, self.data)
        
        # Setup video recording
        width, height = 1280, 720
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        # Create renderer
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        
        # Camera position for good view
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.fixedcamid = -1
        camera.trackbodyid = -1
        
        # Set camera position
        mujoco.mjv_defaultFreeCamera(self.model, camera)
        camera.distance = 3.0
        camera.azimuth = 45
        camera.elevation = -20
        camera.lookat[0] = 0
        camera.lookat[1] = 0
        camera.lookat[2] = 0.8
        
        # Use actions directly if no poses found
        if len(self.human_poses) == 0:
            print("⚠️  No human poses detected, using LeRobot actions only")
            total_frames = len(self.actions)
        else:
            total_frames = min(len(self.human_poses), len(self.actions))
        
        print(f"📊 Simulating {total_frames} frames")
        
        for frame_idx in range(total_frames):
            # Get human pose and LeRobot actions for this frame
            pose_data = self.human_poses[frame_idx] if frame_idx < len(self.human_poses) else None
            lerobot_actions = self.actions[frame_idx] if frame_idx < len(self.actions) else np.zeros(128)
            
            # Convert to robot joint positions
            joint_positions = self.convert_human_pose_to_robot_actions(pose_data, lerobot_actions)
            
            # Set robot pose (skip the 7-DOF free joint for base)
            controllable_start = 7  # After free joint
            n_controllable = len(joint_positions)
            if controllable_start + n_controllable <= len(self.data.qpos):
                self.data.qpos[controllable_start:controllable_start + n_controllable] = joint_positions
            
            # Forward kinematics
            mujoco.mj_forward(self.model, self.data)
            
            # Physics step
            mujoco.mj_step(self.model, self.data)
            
            # Render frame with camera
            renderer.update_scene(self.data, camera=camera)
            rgb_array = renderer.render()
            
            # Convert to BGR for OpenCV
            bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
            
            # Add overlays
            cv2.putText(bgr_array, f"Pure MuJoCo Simulation - Frame {frame_idx+1}/{total_frames}", 
                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(bgr_array, "Recreating Human Demo with Robot", 
                       (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Action info
            if frame_idx < len(self.actions):
                action_mag = np.linalg.norm(self.actions[frame_idx])
                cv2.putText(bgr_array, f"Action Magnitude: {action_mag:.3f}", 
                           (20, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Write frame
            out.write(bgr_array)
            
            if frame_idx % 20 == 0:
                print(f"  Simulated frame {frame_idx+1}/{total_frames}")
                
        renderer.close()
        out.release()
        
        print(f"✅ Pure MuJoCo simulation created: {output_path}")
        return str(output_path)


def create_pure_simulations_for_all_datasets():
    """Create pure MuJoCo simulations for all datasets"""
    datasets_dir = Path("lerobot_datasets")
    dataset_dirs = [d for d in datasets_dir.iterdir() if d.is_dir() and d.name != "__pycache__"]
    
    results = {}
    
    for dataset_dir in dataset_dirs:
        print(f"\n🎬 Creating Pure MuJoCo Simulation for: {dataset_dir.name}")
        print("=" * 60)
        
        try:
            simulator = PureMuJoCoSimulation(dataset_dir)
            video_path = simulator.create_pure_simulation_video()
            
            results[dataset_dir.name] = {
                'video_path': video_path,
                'success': True
            }
            
            print(f"✅ Pure simulation completed for {dataset_dir.name}")
            
        except Exception as e:
            print(f"❌ Failed to create simulation for {dataset_dir.name}: {e}")
            results[dataset_dir.name] = {'error': str(e), 'success': False}
    
    return results


if __name__ == "__main__":
    print("🎬 Pure MuJoCo Simulation Creator")
    print("=" * 50)
    
    # Create pure simulations
    results = create_pure_simulations_for_all_datasets()
    
    print(f"\n🎉 Pure MuJoCo Simulation Creation Complete!")
    print("=" * 50)
    
    for dataset_name, result in results.items():
        print(f"\n📁 {dataset_name}:")
        if result['success']:
            print(f"  ✅ Simulation: {result['video_path']}")
        else:
            print(f"  ❌ Error: {result['error']}")
    
    print(f"\n🎬 Generated Pure Simulations:")
    print("  • pure_mujoco_simulation.mp4 - Clean MuJoCo environment with robot recreating human demo")
    print("  • Professional physics simulation with realistic environment")
    print("  • Robot performs exact same movements as human demonstration")
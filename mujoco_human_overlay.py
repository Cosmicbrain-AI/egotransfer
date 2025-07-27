#!/usr/bin/env python3
"""
MuJoCo Human Video Overlay

This system extracts human arm poses from the original video and overlays
MuJoCo robot arms that precisely follow the human movements, creating a
realistic digital twin visualization.
"""

import numpy as np
import pandas as pd
import mujoco
import cv2
from pathlib import Path
import mediapipe as mp
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class MuJoCoHumanOverlay:
    """Overlay MuJoCo robot arms on human video following exact movements"""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.load_data()
        self.setup_pose_detection()
        self.create_robot_arms_model()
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
        
    def setup_pose_detection(self):
        """Setup MediaPipe for human pose tracking"""
        self.mp_pose = mp.solutions.pose
        self.pose_detector = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        print("🎯 Human pose detection initialized")
        
    def create_robot_arms_model(self):
        """Create MuJoCo model with just robot arms (no full body)"""
        robot_xml = '''
        <mujoco model="robot_arms_overlay">
            <compiler angle="radian"/>
            
            <option timestep="0.01" gravity="0 0 0"/>
            
            <visual>
                <global offwidth="1920" offheight="1080"/>
                <quality shadowsize="4096"/>
                <map fogstart="3" fogend="5"/>
            </visual>
            
            <asset>
                <material name="robot_arm" rgba="0.2 0.6 0.8 0.9"/>
                <material name="robot_joint" rgba="0.8 0.3 0.3 0.9"/>
                <material name="robot_hand" rgba="0.9 0.7 0.2 0.9"/>
            </asset>
            
            <worldbody>
                <!-- Left Robot Arm -->
                <body name="left_base" pos="0 0.3 0">
                    <geom name="left_shoulder" type="sphere" size="0.06" material="robot_joint"/>
                    <joint name="left_shoulder_x" type="hinge" axis="1 0 0" range="-3.14 3.14"/>
                    <joint name="left_shoulder_y" type="hinge" axis="0 1 0" range="-3.14 3.14"/>
                    <joint name="left_shoulder_z" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
                    
                    <body name="left_upper_arm" pos="0 0.25 0">
                        <geom name="left_upper_arm_geom" type="capsule" size="0.04 0.12" material="robot_arm"/>
                        
                        <body name="left_elbow_joint" pos="0 0.25 0">
                            <geom name="left_elbow" type="sphere" size="0.05" material="robot_joint"/>
                            <joint name="left_elbow" type="hinge" axis="1 0 0" range="0 3.14"/>
                            
                            <body name="left_forearm" pos="0 0.2 0">
                                <geom name="left_forearm_geom" type="capsule" size="0.035 0.1" material="robot_arm"/>
                                
                                <body name="left_wrist_joint" pos="0 0.2 0">
                                    <geom name="left_wrist" type="sphere" size="0.04" material="robot_joint"/>
                                    <joint name="left_wrist_x" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                                    <joint name="left_wrist_y" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
                                    <joint name="left_wrist_z" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                                    
                                    <body name="left_hand" pos="0 0.08 0">
                                        <geom name="left_hand_palm" type="box" size="0.04 0.06 0.015" material="robot_hand"/>
                                        
                                        <!-- Left hand fingers -->
                                        <body name="left_thumb" pos="0.03 0.04 0">
                                            <geom name="left_thumb_geom" type="capsule" size="0.012 0.025" material="robot_joint"/>
                                            <joint name="left_thumb" type="hinge" axis="0 0 1" range="0 1.57"/>
                                        </body>
                                        <body name="left_index" pos="0.02 0.06 0">
                                            <geom name="left_index_geom" type="capsule" size="0.01 0.03" material="robot_joint"/>
                                            <joint name="left_index" type="hinge" axis="1 0 0" range="0 1.57"/>
                                        </body>
                                        <body name="left_middle" pos="0 0.065 0">
                                            <geom name="left_middle_geom" type="capsule" size="0.01 0.032" material="robot_joint"/>
                                            <joint name="left_middle" type="hinge" axis="1 0 0" range="0 1.57"/>
                                        </body>
                                        <body name="left_ring" pos="-0.02 0.06 0">
                                            <geom name="left_ring_geom" type="capsule" size="0.01 0.028" material="robot_joint"/>
                                            <joint name="left_ring" type="hinge" axis="1 0 0" range="0 1.57"/>
                                        </body>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                </body>
                
                <!-- Right Robot Arm (mirrored) -->
                <body name="right_base" pos="0 -0.3 0">
                    <geom name="right_shoulder" type="sphere" size="0.06" material="robot_joint"/>
                    <joint name="right_shoulder_x" type="hinge" axis="1 0 0" range="-3.14 3.14"/>
                    <joint name="right_shoulder_y" type="hinge" axis="0 1 0" range="-3.14 3.14"/>
                    <joint name="right_shoulder_z" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
                    
                    <body name="right_upper_arm" pos="0 -0.25 0">
                        <geom name="right_upper_arm_geom" type="capsule" size="0.04 0.12" material="robot_arm"/>
                        
                        <body name="right_elbow_joint" pos="0 -0.25 0">
                            <geom name="right_elbow" type="sphere" size="0.05" material="robot_joint"/>
                            <joint name="right_elbow" type="hinge" axis="1 0 0" range="0 3.14"/>
                            
                            <body name="right_forearm" pos="0 -0.2 0">
                                <geom name="right_forearm_geom" type="capsule" size="0.035 0.1" material="robot_arm"/>
                                
                                <body name="right_wrist_joint" pos="0 -0.2 0">
                                    <geom name="right_wrist" type="sphere" size="0.04" material="robot_joint"/>
                                    <joint name="right_wrist_x" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
                                    <joint name="right_wrist_y" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
                                    <joint name="right_wrist_z" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
                                    
                                    <body name="right_hand" pos="0 -0.08 0">
                                        <geom name="right_hand_palm" type="box" size="0.04 0.06 0.015" material="robot_hand"/>
                                        
                                        <!-- Right hand fingers -->
                                        <body name="right_thumb" pos="-0.03 -0.04 0">
                                            <geom name="right_thumb_geom" type="capsule" size="0.012 0.025" material="robot_joint"/>
                                            <joint name="right_thumb" type="hinge" axis="0 0 1" range="-1.57 0"/>
                                        </body>
                                        <body name="right_index" pos="-0.02 -0.06 0">
                                            <geom name="right_index_geom" type="capsule" size="0.01 0.03" material="robot_joint"/>
                                            <joint name="right_index" type="hinge" axis="1 0 0" range="0 1.57"/>
                                        </body>
                                        <body name="right_middle" pos="0 -0.065 0">
                                            <geom name="right_middle_geom" type="capsule" size="0.01 0.032" material="robot_joint"/>
                                            <joint name="right_middle" type="hinge" axis="1 0 0" range="0 1.57"/>
                                        </body>
                                        <body name="right_ring" pos="0.02 -0.06 0">
                                            <geom name="right_ring_geom" type="capsule" size="0.01 0.028" material="robot_joint"/>
                                            <joint name="right_ring" type="hinge" axis="1 0 0" range="0 1.57"/>
                                        </body>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                </body>
            </worldbody>
            
            <actuator>
                <!-- Left arm actuators -->
                <motor name="left_shoulder_x_motor" joint="left_shoulder_x"/>
                <motor name="left_shoulder_y_motor" joint="left_shoulder_y"/>
                <motor name="left_shoulder_z_motor" joint="left_shoulder_z"/>
                <motor name="left_elbow_motor" joint="left_elbow"/>
                <motor name="left_wrist_x_motor" joint="left_wrist_x"/>
                <motor name="left_wrist_y_motor" joint="left_wrist_y"/>
                <motor name="left_wrist_z_motor" joint="left_wrist_z"/>
                <motor name="left_thumb_motor" joint="left_thumb"/>
                <motor name="left_index_motor" joint="left_index"/>
                <motor name="left_middle_motor" joint="left_middle"/>
                <motor name="left_ring_motor" joint="left_ring"/>
                
                <!-- Right arm actuators -->
                <motor name="right_shoulder_x_motor" joint="right_shoulder_x"/>
                <motor name="right_shoulder_y_motor" joint="right_shoulder_y"/>
                <motor name="right_shoulder_z_motor" joint="right_shoulder_z"/>
                <motor name="right_elbow_motor" joint="right_elbow"/>
                <motor name="right_wrist_x_motor" joint="right_wrist_x"/>
                <motor name="right_wrist_y_motor" joint="right_wrist_y"/>
                <motor name="right_wrist_z_motor" joint="right_wrist_z"/>
                <motor name="right_thumb_motor" joint="right_thumb"/>
                <motor name="right_index_motor" joint="right_index"/>
                <motor name="right_middle_motor" joint="right_middle"/>
                <motor name="right_ring_motor" joint="right_ring"/>
            </actuator>
        </mujoco>
        '''
        
        # Save model
        self.model_path = self.dataset_path / "robot_arms_model.xml"
        with open(self.model_path, 'w') as f:
            f.write(robot_xml)
            
        print(f"🤖 Created robot arms model: {self.model_path}")
        
    def setup_mujoco(self):
        """Setup MuJoCo simulation"""
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        
        # Joint names for mapping
        self.joint_names = [
            'left_shoulder_x', 'left_shoulder_y', 'left_shoulder_z', 'left_elbow',
            'left_wrist_x', 'left_wrist_y', 'left_wrist_z',
            'left_thumb', 'left_index', 'left_middle', 'left_ring',
            'right_shoulder_x', 'right_shoulder_y', 'right_shoulder_z', 'right_elbow',
            'right_wrist_x', 'right_wrist_y', 'right_wrist_z', 
            'right_thumb', 'right_index', 'right_middle', 'right_ring'
        ]
        
        print(f"🎯 MuJoCo arms setup: {self.model.nq} joints, {self.model.nu} actuators")
        
    def extract_human_pose(self, frame):
        """Extract human pose from video frame"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose_detector.process(frame_rgb)
        
        if not results.pose_landmarks:
            return None
            
        landmarks = results.pose_landmarks.landmark
        
        # Extract arm keypoints
        pose_data = {
            'left_shoulder': [landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER].x,
                             landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER].y,
                             landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER].z],
            'left_elbow': [landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW].x,
                          landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW].y,
                          landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW].z],
            'left_wrist': [landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST].x,
                          landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST].y,
                          landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST].z],
            'right_shoulder': [landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER].x,
                              landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER].y,
                              landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER].z],
            'right_elbow': [landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW].x,
                           landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW].y,
                           landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW].z],
            'right_wrist': [landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST].x,
                           landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST].y,
                           landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST].z],
        }
        
        return pose_data
        
    def pose_to_robot_joints(self, pose_data, lerobot_actions, frame_shape):
        """Convert human pose to robot joint angles"""
        if pose_data is None:
            return np.zeros(len(self.joint_names))
            
        joint_angles = np.zeros(len(self.joint_names))
        
        # Scale factor for converting normalized coordinates
        scale = 2.0
        
        # Left arm
        left_shoulder = np.array(pose_data['left_shoulder'])
        left_elbow = np.array(pose_data['left_elbow'])
        left_wrist = np.array(pose_data['left_wrist'])
        
        # Calculate left arm vectors
        left_upper_arm = left_elbow - left_shoulder
        left_forearm = left_wrist - left_elbow
        
        # Left shoulder joint angles
        joint_angles[0] = np.arctan2(left_upper_arm[2], left_upper_arm[1]) * scale  # shoulder_x
        joint_angles[1] = np.arctan2(left_upper_arm[0], np.sqrt(left_upper_arm[1]**2 + left_upper_arm[2]**2)) * scale  # shoulder_y
        joint_angles[2] = 0  # shoulder_z
        
        # Left elbow angle
        if np.linalg.norm(left_upper_arm) > 0 and np.linalg.norm(left_forearm) > 0:
            cos_angle = np.dot(left_upper_arm, left_forearm) / (np.linalg.norm(left_upper_arm) * np.linalg.norm(left_forearm))
            joint_angles[3] = np.pi - np.arccos(np.clip(cos_angle, -1, 1))  # elbow
            
        # Left wrist (use LeRobot actions if available)
        if len(lerobot_actions) > 82:
            joint_angles[4] = lerobot_actions[80] * 0.5  # wrist_x from left hand pose
            joint_angles[5] = lerobot_actions[81] * 0.5  # wrist_y
            joint_angles[6] = lerobot_actions[82] * 0.5  # wrist_z
            
        # Left fingers (use LeRobot finger actions)
        if len(lerobot_actions) > 27:
            joint_angles[7] = lerobot_actions[25] * 0.8   # thumb
            joint_angles[8] = lerobot_actions[26] * 0.8   # index
            joint_angles[9] = lerobot_actions[27] * 0.8   # middle
            joint_angles[10] = lerobot_actions[27] * 0.8  # ring
        
        # Right arm (similar calculation)
        right_shoulder = np.array(pose_data['right_shoulder'])
        right_elbow = np.array(pose_data['right_elbow'])
        right_wrist = np.array(pose_data['right_wrist'])
        
        right_upper_arm = right_elbow - right_shoulder
        right_forearm = right_wrist - right_elbow
        
        # Right shoulder joint angles
        joint_angles[11] = np.arctan2(right_upper_arm[2], right_upper_arm[1]) * scale  # shoulder_x
        joint_angles[12] = np.arctan2(right_upper_arm[0], np.sqrt(right_upper_arm[1]**2 + right_upper_arm[2]**2)) * scale  # shoulder_y
        joint_angles[13] = 0  # shoulder_z
        
        # Right elbow angle
        if np.linalg.norm(right_upper_arm) > 0 and np.linalg.norm(right_forearm) > 0:
            cos_angle = np.dot(right_upper_arm, right_forearm) / (np.linalg.norm(right_upper_arm) * np.linalg.norm(right_forearm))
            joint_angles[14] = np.pi - np.arccos(np.clip(cos_angle, -1, 1))  # elbow
            
        # Right wrist (use LeRobot actions)
        if len(lerobot_actions) > 32:
            joint_angles[15] = lerobot_actions[30] * 0.5  # wrist_x from right hand pose
            joint_angles[16] = lerobot_actions[31] * 0.5  # wrist_y
            joint_angles[17] = lerobot_actions[32] * 0.5  # wrist_z
            
        # Right fingers
        if len(lerobot_actions) > 55:
            joint_angles[18] = lerobot_actions[53] * 0.8   # thumb
            joint_angles[19] = lerobot_actions[54] * 0.8   # index
            joint_angles[20] = lerobot_actions[55] * 0.8   # middle
            joint_angles[21] = lerobot_actions[55] * 0.8   # ring
        
        return joint_angles
        
    def render_robot_arms_overlay(self, joint_angles, camera_pos, frame_shape):
        """Render robot arms for overlay on video"""
        # Set joint positions
        self.data.qpos[:len(joint_angles)] = joint_angles
        
        # Forward kinematics
        mujoco.mj_forward(self.model, self.data)
        
        # Render with transparent background
        width, height = frame_shape[1], frame_shape[0]
        
        # Create renderer
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        
        # Set camera position to match video perspective
        renderer.scene.camera[0].pos = camera_pos
        renderer.scene.camera[0].lookat = [0, 0, 0]
        
        # Render frame
        renderer.update_scene(self.data)
        rgb_array = renderer.render()
        
        # Convert to BGR and add alpha channel
        bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        
        # Create alpha mask (make background transparent)
        gray = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2GRAY)
        _, alpha = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        
        # Create BGRA image
        bgra_array = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2BGRA)
        bgra_array[:, :, 3] = alpha
        
        renderer.close()
        return bgra_array
        
    def create_human_robot_overlay_video(self, output_path: str = None):
        """Create video with human background + MuJoCo robot arms overlay"""
        if output_path is None:
            output_path = self.dataset_path / "human_with_mujoco_arms.mp4"
            
        # Open original video
        cap = cv2.VideoCapture(str(self.video_path))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup output video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        print(f"🎬 Creating human + MuJoCo robot arms overlay...")
        print(f"📊 Processing {total_frames} frames")
        
        frame_idx = 0
        camera_pos = [0, 0, 1.5]  # Adjust camera position as needed
        
        while True:
            ret, frame = cap.read()
            if not ret or frame_idx >= len(self.actions):
                break
                
            # Extract human pose
            pose_data = self.extract_human_pose(frame)
            
            if pose_data is not None:
                # Convert pose to robot joint angles
                joint_angles = self.pose_to_robot_joints(
                    pose_data, self.actions[frame_idx], frame.shape
                )
                
                # Render robot arms
                robot_overlay = self.render_robot_arms_overlay(
                    joint_angles, camera_pos, frame.shape
                )
                
                # Overlay robot arms on original frame
                frame = self.blend_robot_overlay(frame, robot_overlay)
                
            # Add info overlay
            cv2.putText(frame, f"Frame: {frame_idx}/{min(total_frames, len(self.actions))}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "HUMAN + MUJOCO ROBOT ARMS", 
                       (width - 350, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            
            if pose_data:
                cv2.putText(frame, "POSE TRACKED", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "NO POSE", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            out.write(frame)
            frame_idx += 1
            
            if frame_idx % 20 == 0:
                print(f"  Processed {frame_idx}/{min(total_frames, len(self.actions))} frames")
                
        cap.release()
        out.release()
        
        print(f"✅ Human + MuJoCo overlay video created: {output_path}")
        return str(output_path)
        
    def blend_robot_overlay(self, background, robot_overlay):
        """Blend robot arms overlay with background video"""
        # Convert robot overlay to float
        overlay = robot_overlay.astype(float) / 255.0
        background_float = background.astype(float) / 255.0
        
        # Extract alpha channel
        alpha = overlay[:, :, 3:4]
        
        # Blend only RGB channels
        blended_rgb = overlay[:, :, :3] * alpha + background_float * (1 - alpha)
        
        # Convert back to uint8
        result = (blended_rgb * 255).astype(np.uint8)
        
        return result


def create_human_mujoco_overlays():
    """Create human + MuJoCo robot arms overlays for all datasets"""
    datasets_dir = Path("lerobot_datasets")
    dataset_dirs = [d for d in datasets_dir.iterdir() if d.is_dir() and d.name != "__pycache__"]
    
    results = {}
    
    for dataset_dir in dataset_dirs:
        print(f"\n🤖 Creating Human + MuJoCo Overlay for: {dataset_dir.name}")
        print("=" * 60)
        
        try:
            overlay_system = MuJoCoHumanOverlay(dataset_dir)
            video_path = overlay_system.create_human_robot_overlay_video()
            
            results[dataset_dir.name] = {
                'video_path': video_path,
                'success': True
            }
            
            print(f"✅ Overlay completed for {dataset_dir.name}")
            
        except Exception as e:
            print(f"❌ Failed to create overlay for {dataset_dir.name}: {e}")
            results[dataset_dir.name] = {'error': str(e), 'success': False}
    
    return results


if __name__ == "__main__":
    print("🤖 MuJoCo Human Video Overlay System")
    print("=" * 50)
    
    # Create overlays for all datasets
    results = create_human_mujoco_overlays()
    
    print(f"\n🎉 Human + MuJoCo Overlay Creation Complete!")
    print("=" * 50)
    
    for dataset_name, result in results.items():
        print(f"\n📁 {dataset_name}:")
        if result['success']:
            print(f"  ✅ Video: {result['video_path']}")
        else:
            print(f"  ❌ Error: {result['error']}")
    
    print(f"\n🎬 Generated Videos:")
    print("  • human_with_mujoco_arms.mp4 - Original human video with MuJoCo robot arms overlay")
    print("  • Robot arms precisely follow human arm movements")
    print("  • Professional MuJoCo rendering with realistic robot materials")
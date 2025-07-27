#!/usr/bin/env python3
"""
Digital Twin Hand Replacement for LeRobot

This script replaces human hands in the demonstration video with realistic
digital twin robot hands, creating an AR-style visualization showing how
the robot would perform the same task.
"""

import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
import mediapipe as mp
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


class DigitalTwinHandReplacer:
    """Replace human hands with digital twin robot hands in video"""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.load_dataset()
        self.setup_hand_detection()
        self.setup_robot_hand_model()
        
    def load_dataset(self):
        """Load LeRobot dataset with actions and video"""
        # Load action data
        data_files = list(self.dataset_path.glob("data/*.parquet"))
        self.data = pd.read_parquet(data_files[0])
        
        # Extract hand-related actions
        self.action_cols = [col for col in self.data.columns if col.startswith('action.')]
        self.actions = self.data[self.action_cols].values
        self.timestamps = self.data['timestamp'].values
        
        # Load original video
        video_files = list(self.dataset_path.glob("videos/*.mp4"))
        if not video_files:
            raise FileNotFoundError("No video file found in dataset")
        
        self.video_path = video_files[0]
        
        print(f"📊 Loaded dataset with {len(self.actions)} action frames")
        print(f"🎥 Video file: {self.video_path}")
    
    def setup_hand_detection(self):
        """Initialize MediaPipe hand detection"""
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Configure hand detection
        self.hands_detector = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        print("🖐️  Hand detection initialized")
    
    def setup_robot_hand_model(self):
        """Setup 3D robot hand model"""
        # Define robot hand structure (based on LeRobot action space)
        self.robot_hand_structure = {
            'left_hand': {
                'palm_center': [0, 0, 0],
                'fingers': {
                    'thumb': {
                        'joints': [(0, 0, 0), (2, 1, 1), (3, 2, 2), (4, 3, 3)],
                        'action_indices': [10, 11, 12]  # From HDT action space
                    },
                    'index': {
                        'joints': [(0, -1, 0), (0, -2, 1), (0, -3, 2), (0, -4, 3)],
                        'action_indices': [13, 14, 15]
                    },
                    'middle': {
                        'joints': [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 0, 3)],
                        'action_indices': [16, 17, 18]
                    },
                    'ring': {
                        'joints': [(0, 1, 0), (0, 2, 1), (0, 3, 2), (0, 4, 3)],
                        'action_indices': [19, 20, 21]
                    },
                    'pinky': {
                        'joints': [(0, 2, 0), (0, 3, 1), (0, 4, 2), (0, 5, 3)],
                        'action_indices': [22, 23, 24]
                    }
                },
                'wrist_action_indices': [80, 81, 82]  # Left hand pose from HDT
            },
            'right_hand': {
                'palm_center': [0, 0, 0],
                'fingers': {
                    'thumb': {
                        'joints': [(0, 0, 0), (-2, 1, 1), (-3, 2, 2), (-4, 3, 3)],
                        'action_indices': [40, 41, 42]
                    },
                    'index': {
                        'joints': [(0, -1, 0), (0, -2, 1), (0, -3, 2), (0, -4, 3)],
                        'action_indices': [43, 44, 45]
                    },
                    'middle': {
                        'joints': [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 0, 3)],
                        'action_indices': [46, 47, 48]
                    },
                    'ring': {
                        'joints': [(0, 1, 0), (0, 2, 1), (0, 3, 2), (0, 4, 3)],
                        'action_indices': [49, 50, 51]
                    },
                    'pinky': {
                        'joints': [(0, 2, 0), (0, 3, 1), (0, 4, 2), (0, 5, 3)],
                        'action_indices': [52, 53, 54]
                    }
                },
                'wrist_action_indices': [30, 31, 32]  # Right hand pose from HDT
            }
        }
        
        print("🤖 Robot hand model initialized")
    
    def detect_hands_in_frame(self, frame):
        """Detect human hands in video frame"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands_detector.process(frame_rgb)
        
        hand_data = []
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Get hand classification (left/right)
                hand_label = results.multi_handedness[idx].classification[0].label
                
                # Extract landmark coordinates
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])
                    z = landmark.z  # Relative depth
                    landmarks.append((x, y, z))
                
                hand_data.append({
                    'label': hand_label.lower(),
                    'landmarks': landmarks,
                    'bbox': self.get_hand_bbox(landmarks)
                })
        
        return hand_data
    
    def get_hand_bbox(self, landmarks):
        """Calculate bounding box for hand landmarks"""
        xs = [lm[0] for lm in landmarks]
        ys = [lm[1] for lm in landmarks]
        
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        # Add padding
        padding = 20
        return (x_min - padding, y_min - padding, 
                x_max + padding, y_max + padding)
    
    def compute_robot_hand_pose(self, action_frame, hand_type='left'):
        """Compute robot hand pose from action data"""
        hand_structure = self.robot_hand_structure[f'{hand_type}_hand']
        
        # Get wrist pose from actions
        wrist_indices = hand_structure['wrist_action_indices']
        wrist_actions = action_frame[wrist_indices] if max(wrist_indices) < len(action_frame) else [0, 0, 0]
        
        # Base hand position and orientation
        base_pose = {
            'position': np.array(wrist_actions) * 50,  # Scale for visibility
            'rotation': np.array([0, 0, 0])  # Simplified rotation
        }
        
        # Compute finger joint positions
        finger_poses = {}
        for finger_name, finger_data in hand_structure['fingers'].items():
            action_indices = finger_data['action_indices']
            if max(action_indices) < len(action_frame):
                finger_actions = action_frame[action_indices]
                
                # Apply actions to base joint positions
                base_joints = finger_data['joints']
                posed_joints = []
                
                for i, base_joint in enumerate(base_joints):
                    # Apply finger action as joint rotation/displacement
                    action_factor = finger_actions[min(i, len(finger_actions) - 1)] * 30
                    posed_joint = np.array(base_joint) + np.array([action_factor, 0, action_factor * 0.5])
                    posed_joints.append(posed_joint)
                
                finger_poses[finger_name] = posed_joints
            else:
                finger_poses[finger_name] = finger_data['joints']
        
        return base_pose, finger_poses
    
    def render_robot_hand_3d(self, base_pose, finger_poses, hand_size=(200, 200)):
        """Render robot hand as 3D model"""
        fig = plt.figure(figsize=(hand_size[0]/100, hand_size[1]/100), dpi=100)
        ax = fig.add_subplot(111, projection='3d')
        
        # Set up plot
        ax.set_xlim([-10, 10])
        ax.set_ylim([-10, 10])
        ax.set_zlim([-5, 15])
        ax.view_init(elev=20, azim=45)
        
        # Remove axes for clean look
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        
        # Apply base pose transformation
        base_pos = base_pose['position']
        
        # Draw palm (simplified as rectangular base)
        palm_vertices = np.array([
            [-3, -2, 0], [3, -2, 0], [3, 2, 0], [-3, 2, 0],  # Bottom
            [-3, -2, 1], [3, -2, 1], [3, 2, 1], [-3, 2, 1]   # Top
        ]) + base_pos
        
        # Define palm faces
        palm_faces = [
            [palm_vertices[0], palm_vertices[1], palm_vertices[2], palm_vertices[3]],  # Bottom
            [palm_vertices[4], palm_vertices[5], palm_vertices[6], palm_vertices[7]],  # Top
            [palm_vertices[0], palm_vertices[1], palm_vertices[5], palm_vertices[4]],  # Front
            [palm_vertices[2], palm_vertices[3], palm_vertices[7], palm_vertices[6]],  # Back
            [palm_vertices[1], palm_vertices[2], palm_vertices[6], palm_vertices[5]],  # Right
            [palm_vertices[0], palm_vertices[3], palm_vertices[7], palm_vertices[4]]   # Left
        ]
        
        # Draw palm
        palm_collection = Poly3DCollection(palm_faces, alpha=0.8, facecolor='lightgray', edgecolor='black')
        ax.add_collection3d(palm_collection)
        
        # Draw fingers
        finger_colors = {'thumb': 'red', 'index': 'blue', 'middle': 'green', 'ring': 'orange', 'pinky': 'purple'}
        
        for finger_name, joints in finger_poses.items():
            color = finger_colors.get(finger_name, 'gray')
            joints_3d = np.array(joints) + base_pos
            
            # Draw finger skeleton
            for i in range(len(joints_3d) - 1):
                ax.plot([joints_3d[i][0], joints_3d[i+1][0]], 
                       [joints_3d[i][1], joints_3d[i+1][1]], 
                       [joints_3d[i][2], joints_3d[i+1][2]], 
                       color=color, linewidth=3)
            
            # Draw finger joints
            for joint in joints_3d:
                ax.scatter(joint[0], joint[1], joint[2], color=color, s=50)
        
        # Convert plot to image
        fig.canvas.draw()
        
        # Get the RGBA buffer from the figure - fixed dimension handling
        try:
            w, h = fig.canvas.get_width_height()
            buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
            buf.shape = (h, w, 4)  # Note: height first, then width
            buf = np.roll(buf, 3, axis=2)  # ARGB to RGBA
        except ValueError as e:
            # Fallback: create simple colored rectangle if conversion fails
            print(f"Warning: Plot conversion failed ({e}), using simple hand representation")
            buf = np.ones((hand_size[1], hand_size[0], 4), dtype=np.uint8) * 128
            buf[:, :, 3] = 255  # Full alpha
        
        plt.close(fig)
        
        # Convert to BGR for OpenCV
        if buf.shape[2] == 4:  # RGBA
            robot_hand_img = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
        else:  # Fallback case
            robot_hand_img = buf
        
        robot_hand_img = cv2.resize(robot_hand_img, hand_size)
        
        return robot_hand_img
    
    def create_hand_mask(self, hand_landmarks, frame_shape):
        """Create mask for hand region"""
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        
        # Convert landmarks to contour
        points = [(int(lm[0]), int(lm[1])) for lm in hand_landmarks]
        hull = cv2.convexHull(np.array(points))
        
        # Fill the hand region
        cv2.fillPoly(mask, [hull], 255)
        
        # Apply Gaussian blur for smooth edges
        mask = cv2.GaussianBlur(mask, (15, 15), 0)
        
        return mask
    
    def blend_robot_hand(self, frame, robot_hand_img, bbox, mask):
        """Blend robot hand image with original frame"""
        x1, y1, x2, y2 = bbox
        
        # Ensure coordinates are within frame bounds
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(x1+1, min(x2, w))
        y2 = max(y1+1, min(y2, h))
        
        # Resize robot hand to fit bounding box
        bbox_w, bbox_h = x2 - x1, y2 - y1
        if bbox_w > 0 and bbox_h > 0:
            robot_hand_resized = cv2.resize(robot_hand_img, (bbox_w, bbox_h))
            
            # Resize mask to match bounding box
            mask_region = mask[y1:y2, x1:x2]
            if mask_region.size > 0:
                mask_resized = cv2.resize(mask_region, (bbox_w, bbox_h))
                mask_normalized = mask_resized.astype(np.float32) / 255.0
                
                # Apply mask to robot hand
                mask_3d = np.stack([mask_normalized] * 3, axis=2)
                
                # Blend robot hand with original frame
                frame_region = frame[y1:y2, x1:x2].astype(np.float32)
                robot_hand_masked = robot_hand_resized.astype(np.float32) * mask_3d
                frame_masked = frame_region * (1 - mask_3d)
                
                blended_region = (robot_hand_masked + frame_masked).astype(np.uint8)
                frame[y1:y2, x1:x2] = blended_region
        
        return frame
    
    def create_digital_twin_video(self, output_path: str = None):
        """Create final video with digital twin robot hands"""
        if output_path is None:
            output_path = self.dataset_path / "digital_twin_demo.mp4"
        
        # Open input video
        cap = cv2.VideoCapture(str(self.video_path))
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup output video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        print(f"🎬 Creating digital twin video...")
        print(f"📊 Processing {total_frames} frames at {fps} FPS")
        
        frame_idx = 0
        processed_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret or frame_idx >= len(self.actions):
                break
            
            # Detect hands in current frame
            hand_detections = self.detect_hands_in_frame(frame)
            
            # Process each detected hand
            for hand_data in hand_detections:
                hand_type = hand_data['label']  # 'left' or 'right'
                landmarks = hand_data['landmarks']
                bbox = hand_data['bbox']
                
                # Get robot hand pose from actions
                base_pose, finger_poses = self.compute_robot_hand_pose(
                    self.actions[frame_idx], hand_type
                )
                
                # Render robot hand
                robot_hand_img = self.render_robot_hand_3d(base_pose, finger_poses)
                
                # Create hand mask
                mask = self.create_hand_mask(landmarks, frame.shape)
                
                # Blend robot hand with frame
                frame = self.blend_robot_hand(frame, robot_hand_img, bbox, mask)
            
            # Add informational overlay
            self.add_info_overlay(frame, frame_idx, len(hand_detections))
            
            # Write frame
            out.write(frame)
            processed_frames += 1
            frame_idx += 1
            
            if frame_idx % 20 == 0:
                print(f"  Processed {frame_idx}/{min(total_frames, len(self.actions))} frames")
        
        cap.release()
        out.release()
        
        print(f"✅ Digital twin video created: {output_path}")
        print(f"📊 Processed {processed_frames} frames with robot hand replacement")
        
        return str(output_path)
    
    def add_info_overlay(self, frame, frame_idx, num_hands_detected):
        """Add informational overlay to frame"""
        # Frame info
        cv2.putText(frame, f"Frame: {frame_idx}/{len(self.actions)}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Time info
        time_sec = self.timestamps[frame_idx] if frame_idx < len(self.timestamps) else 0
        cv2.putText(frame, f"Time: {time_sec:.2f}s", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Hand detection info
        cv2.putText(frame, f"Robot Hands: {num_hands_detected}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Digital twin indicator
        cv2.putText(frame, "DIGITAL TWIN MODE", 
                   (frame.shape[1] - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Action magnitude
        if frame_idx < len(self.actions):
            action_mag = np.linalg.norm(self.actions[frame_idx])
            cv2.putText(frame, f"Action: {action_mag:.3f}", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    def create_comparison_video(self, output_path: str = None):
        """Create side-by-side comparison: original vs digital twin"""
        if output_path is None:
            output_path = self.dataset_path / "comparison_original_vs_digital_twin.mp4"
        
        # First create digital twin video
        digital_twin_path = self.create_digital_twin_video()
        
        # Open both videos
        cap_original = cv2.VideoCapture(str(self.video_path))
        cap_digital = cv2.VideoCapture(digital_twin_path)
        
        # Get video properties
        fps = int(cap_original.get(cv2.CAP_PROP_FPS))
        width = int(cap_original.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap_original.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup output video (double width for side-by-side)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width * 2, height))
        
        print(f"🎬 Creating comparison video...")
        
        frame_idx = 0
        while True:
            ret1, frame_original = cap_original.read()
            ret2, frame_digital = cap_digital.read()
            
            if not ret1 or not ret2:
                break
            
            # Add labels
            cv2.putText(frame_original, "ORIGINAL HUMAN", 
                       (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame_digital, "DIGITAL TWIN ROBOT", 
                       (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Combine frames side by side
            combined_frame = np.hstack([frame_original, frame_digital])
            
            # Add center divider
            cv2.line(combined_frame, (width, 0), (width, height), (255, 255, 255), 2)
            
            out.write(combined_frame)
            frame_idx += 1
            
            if frame_idx % 20 == 0:
                print(f"  Combined frame {frame_idx}")
        
        cap_original.release()
        cap_digital.release()
        out.release()
        
        print(f"✅ Comparison video created: {output_path}")
        return str(output_path)


def create_digital_twin_for_all_datasets():
    """Create digital twin videos for all datasets"""
    datasets_dir = Path("lerobot_datasets")
    dataset_dirs = [d for d in datasets_dir.iterdir() if d.is_dir() and d.name != "__pycache__"]
    
    results = {}
    
    for dataset_dir in dataset_dirs:
        print(f"\n🤖 Creating Digital Twin for: {dataset_dir.name}")
        print("=" * 50)
        
        try:
            replacer = DigitalTwinHandReplacer(dataset_dir)
            
            # Create digital twin video
            digital_twin_path = replacer.create_digital_twin_video()
            
            # Create comparison video
            comparison_path = replacer.create_comparison_video()
            
            results[dataset_dir.name] = {
                'digital_twin': digital_twin_path,
                'comparison': comparison_path,
                'success': True
            }
            
            print(f"✅ Digital twin completed for {dataset_dir.name}")
            
        except Exception as e:
            print(f"❌ Failed to create digital twin for {dataset_dir.name}: {e}")
            results[dataset_dir.name] = {'error': str(e), 'success': False}
    
    return results


if __name__ == "__main__":
    print("🤖 Digital Twin Hand Replacement System")
    print("=" * 50)
    
    # Install required package if needed
    try:
        import mediapipe
    except ImportError:
        print("📦 Installing MediaPipe for hand detection...")
        import subprocess
        subprocess.check_call(["pip", "install", "mediapipe"])
        import mediapipe as mp
    
    # Create digital twins for all datasets
    results = create_digital_twin_for_all_datasets()
    
    print(f"\n🎉 Digital Twin Creation Complete!")
    print("=" * 40)
    
    for dataset_name, result in results.items():
        print(f"\n📁 {dataset_name}:")
        if result['success']:
            print(f"  ✅ Digital Twin: {result['digital_twin']}")
            print(f"  ✅ Comparison: {result['comparison']}")
        else:
            print(f"  ❌ Error: {result['error']}")
    
    print(f"\n🎬 Generated Videos:")
    print("  • digital_twin_demo.mp4 - Human hands replaced with robot hands")
    print("  • comparison_original_vs_digital_twin.mp4 - Side-by-side comparison")
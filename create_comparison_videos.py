#!/usr/bin/env python3
"""
Create comprehensive comparison videos showing:
1. Original human video
2. Old digital twin (grey rectangles)
3. New realistic robot arm twin
"""

import cv2
import numpy as np
from pathlib import Path


def create_three_way_comparison(dataset_path: str):
    """Create 3-way comparison: Original | Old Twin | New Realistic Twin"""
    dataset_dir = Path(dataset_path)
    
    # Video paths
    original_video = list(dataset_dir.glob("videos/*.mp4"))[0]
    old_twin_video = dataset_dir / "digital_twin_demo.mp4"
    new_twin_video = dataset_dir / "realistic_robot_arm_twin.mp4"
    
    if not all([original_video.exists(), old_twin_video.exists(), new_twin_video.exists()]):
        print(f"❌ Missing video files in {dataset_dir.name}")
        return None
    
    # Open videos
    cap_original = cv2.VideoCapture(str(original_video))
    cap_old = cv2.VideoCapture(str(old_twin_video))
    cap_new = cv2.VideoCapture(str(new_twin_video))
    
    # Get properties
    fps = int(cap_original.get(cv2.CAP_PROP_FPS))
    width = int(cap_original.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_original.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Output video (3x width for side-by-side-by-side)
    output_path = dataset_dir / "complete_comparison.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width * 3, height))
    
    print(f"🎬 Creating 3-way comparison for {dataset_dir.name}...")
    
    frame_idx = 0
    while True:
        ret1, frame_original = cap_original.read()
        ret2, frame_old = cap_old.read()
        ret3, frame_new = cap_new.read()
        
        if not (ret1 and ret2 and ret3):
            break
        
        # Add labels
        label_height = 40
        label_color = (255, 255, 255)
        
        # Original
        cv2.rectangle(frame_original, (0, 0), (width, label_height), (0, 0, 0), -1)
        cv2.putText(frame_original, "ORIGINAL HUMAN", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, label_color, 2)
        
        # Old twin
        cv2.rectangle(frame_old, (0, 0), (width, label_height), (0, 0, 0), -1)
        cv2.putText(frame_old, "OLD: GREY RECTANGLES", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # New twin
        cv2.rectangle(frame_new, (0, 0), (width, label_height), (0, 0, 0), -1)
        cv2.putText(frame_new, "NEW: REALISTIC ROBOT ARMS", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Combine frames
        combined_frame = np.hstack([frame_original, frame_old, frame_new])
        
        # Add dividers
        cv2.line(combined_frame, (width, 0), (width, height), (255, 255, 255), 3)
        cv2.line(combined_frame, (width*2, 0), (width*2, height), (255, 255, 255), 3)
        
        # Add main title
        title_y = height - 20
        cv2.putText(combined_frame, f"DIGITAL TWIN COMPARISON - Frame {frame_idx}", 
                   (10, title_y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        
        out.write(combined_frame)
        frame_idx += 1
        
        if frame_idx % 20 == 0:
            print(f"  Combined frame {frame_idx}")
    
    cap_original.release()
    cap_old.release()
    cap_new.release()
    out.release()
    
    print(f"✅ 3-way comparison created: {output_path}")
    return str(output_path)


def create_before_after_comparison(dataset_path: str):
    """Create before/after comparison: Old vs New"""
    dataset_dir = Path(dataset_path)
    
    old_twin_video = dataset_dir / "digital_twin_demo.mp4"
    new_twin_video = dataset_dir / "realistic_robot_arm_twin.mp4"
    
    if not all([old_twin_video.exists(), new_twin_video.exists()]):
        print(f"❌ Missing twin videos in {dataset_dir.name}")
        return None
    
    # Open videos
    cap_old = cv2.VideoCapture(str(old_twin_video))
    cap_new = cv2.VideoCapture(str(new_twin_video))
    
    # Get properties
    fps = int(cap_old.get(cv2.CAP_PROP_FPS))
    width = int(cap_old.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_old.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Output video
    output_path = dataset_dir / "before_after_comparison.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width * 2, height))
    
    print(f"🔄 Creating before/after comparison for {dataset_dir.name}...")
    
    frame_idx = 0
    while True:
        ret1, frame_old = cap_old.read()
        ret2, frame_new = cap_new.read()
        
        if not (ret1 and ret2):
            break
        
        # Add large improvement indicators
        improvement_height = 60
        
        # Old (left side)
        cv2.rectangle(frame_old, (0, 0), (width, improvement_height), (0, 0, 139), -1)  # Dark red
        cv2.putText(frame_old, "BEFORE: SIMPLE GREY OVERLAY", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame_old, "❌ Not realistic", 
                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 2)
        
        # New (right side)
        cv2.rectangle(frame_new, (0, 0), (width, improvement_height), (0, 100, 0), -1)  # Dark green
        cv2.putText(frame_new, "AFTER: 3D ROBOT ARM TWIN", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame_new, "✅ Realistic robot geometry", 
                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
        
        # Combine frames
        combined_frame = np.hstack([frame_old, frame_new])
        
        # Add central arrow pointing from old to new
        arrow_start = (width - 30, height // 2)
        arrow_end = (width + 30, height // 2)
        cv2.arrowedLine(combined_frame, arrow_start, arrow_end, (255, 255, 0), 8, tipLength=0.3)
        cv2.putText(combined_frame, "UPGRADE", 
                   (width - 50, height // 2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        # Add frame counter
        cv2.putText(combined_frame, f"Frame: {frame_idx}", 
                   (width - 150, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        out.write(combined_frame)
        frame_idx += 1
        
        if frame_idx % 20 == 0:
            print(f"  Processed frame {frame_idx}")
    
    cap_old.release()
    cap_new.release()
    out.release()
    
    print(f"✅ Before/after comparison created: {output_path}")
    return str(output_path)


def main():
    """Create all comparison videos"""
    print("🎬 Creating Comprehensive Comparison Videos")
    print("=" * 50)
    
    datasets_dir = Path("lerobot_datasets")
    dataset_dirs = [d for d in datasets_dir.iterdir() if d.is_dir() and d.name != "__pycache__"]
    
    results = {}
    
    for dataset_dir in dataset_dirs:
        print(f"\n📁 Processing {dataset_dir.name}...")
        
        try:
            # Create 3-way comparison
            three_way_path = create_three_way_comparison(dataset_dir)
            
            # Create before/after comparison
            before_after_path = create_before_after_comparison(dataset_dir)
            
            results[dataset_dir.name] = {
                'three_way': three_way_path,
                'before_after': before_after_path,
                'success': True
            }
            
        except Exception as e:
            print(f"❌ Error processing {dataset_dir.name}: {e}")
            results[dataset_dir.name] = {'error': str(e), 'success': False}
    
    print(f"\n🎉 Comparison Video Creation Complete!")
    print("=" * 40)
    
    for dataset_name, result in results.items():
        print(f"\n📁 {dataset_name}:")
        if result['success']:
            print(f"  ✅ 3-Way Comparison: {result['three_way']}")
            print(f"  ✅ Before/After: {result['before_after']}")
        else:
            print(f"  ❌ Error: {result['error']}")


if __name__ == "__main__":
    main()
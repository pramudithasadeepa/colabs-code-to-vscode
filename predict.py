import argparse
import os
import numpy as np
import torch

from config import OUTPUT_DIR, ADJACENCY_PATH, CLASSES, NUM_CLASSES
from model import STGCN
from pose_estimation import extract_video_keypoints, ensure_pose_model, create_landmarker
from feature_extraction import build_stgcn_input

def predict_video(video_path):
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return

    print(f"Loading model and preparing for inference on {video_path}...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load adjacency matrix
    if not os.path.exists(ADJACENCY_PATH):
        print(f"Error: Adjacency matrix not found at {ADJACENCY_PATH}.")
        return
    A_tensor = torch.from_numpy(np.load(ADJACENCY_PATH)).float().to(device)
    
    # Load ST-GCN model
    model = STGCN(num_classes=NUM_CLASSES).to(device)
    model_weights_path = os.path.join(OUTPUT_DIR, 'best_stgcn_model.pth')
    if not os.path.exists(model_weights_path):
         print(f"Error: Model weights not found at {model_weights_path}. Train the model first.")
         return
    model.load_state_dict(
        torch.load(model_weights_path, map_location=device, weights_only=True)
    )
    model.eval()
    
    # Setup Pose landmarker
    print("Initializing MediaPipe PoseLandmarker...")
    model_path = ensure_pose_model()
    landmarker = create_landmarker(model_path)
    
    try:
        # Extract features
        print("Extracting pose keypoints from video...")
        kps, no_pose_ratio = extract_video_keypoints(video_path, landmarker=landmarker)
        if no_pose_ratio > 0.8:
            print(f"Warning: Low pose detection (no pose in {no_pose_ratio*100:.1f}% of frames).")
            
        print("Building ST-GCN input tensor...")
        tensor = build_stgcn_input(kps).to(device)
        
        # Inference
        print("Running model inference...")
        with torch.no_grad():
            logits = model(tensor, A_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_idx = logits.argmax(dim=1).item()
            pred_class = CLASSES[pred_idx]
            confidence = probs[0, pred_idx].item()
            
        print("\n" + "="*50)
        print("  INFERENCE RESULT")
        print("="*50)
        print(f"  Video       : {os.path.basename(video_path)}")
        print(f"  Prediction  : {pred_class}")
        print(f"  Confidence  : {confidence*100:.2f}%")
        print("="*50 + "\n")
        
        # Display probabilities for all classes
        print("Class Probabilities:")
        for i, cls in enumerate(CLASSES):
            print(f"  {cls:<12}: {probs[0, i].item()*100:.2f}%")
            
    finally:
        landmarker.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ST-GCN inference on a single video.")
    parser.add_argument("video_path", nargs='?', default=r"sample_video\V_102.mp4", type=str, help="Path to the video file")
    args = parser.parse_args()
    
    predict_video(args.video_path)

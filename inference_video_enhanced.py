import os
import cv2
from ultralytics import YOLO
from datetime import datetime
from database import HelmetDetectionDB
import config

# Initialize database
db = HelmetDetectionDB(config.DATABASE_PATH)

# Create output folders
os.makedirs(config.HELMET_FOLDER, exist_ok=True)
os.makedirs(config.NO_HELMET_FOLDER, exist_ok=True)

# Load the trained helmet detection model
model = YOLO(config.MODEL_PATH)

# Input video path
video_path = "input_video.mp4"

if not os.path.exists(video_path):
    print(f"⚠️ Video file '{video_path}' not found")
else:
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Output video path
    output_path = "output_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Processing video: {video_path}")
    print(f"Total frames: {total_frames}, FPS: {fps}")
    
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Run inference
        results = model(frame, verbose=False)
        
        # Track detections for this frame
        with_helmet_count = 0
        without_helmet_count = 0
        confidences = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = model.names[cls]
                
                confidences.append(conf)
                
                # Determine helmet status
                if "without" in class_name.lower() or "no" in class_name.lower():
                    color = (0, 0, 255)  # Red
                    without_helmet_count += 1
                else:
                    color = (0, 255, 0)  # Green
                    with_helmet_count += 1
                
                label = f"{class_name} {conf:.2f}"
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Write frame to output video
        out.write(frame)
        
        # Save frame to appropriate folder if detections found
        if with_helmet_count > 0 or without_helmet_count > 0:
            total_persons = with_helmet_count + without_helmet_count
            
            # If even one person without helmet, save to no_helmet folder
            if without_helmet_count > 0:
                helmet_status = "no_helmet"
                folder = config.NO_HELMET_FOLDER
            else:
                helmet_status = "helmet"
                folder = config.HELMET_FOLDER
            
            # Save frame
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            frame_filename = f"frame_{frame_count}_{timestamp}.jpg"
            frame_path = os.path.join(folder, frame_filename)
            cv2.imwrite(frame_path, frame)
            
            # Save to database
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
            detection_id = db.add_detection(
                image_path=frame_path,
                helmet_status=helmet_status,
                total_persons=total_persons,
                with_helmet=with_helmet_count,
                without_helmet=without_helmet_count,
                confidence_avg=avg_confidence,
                source_type='video'
            )
            
            # Send to webhook if enabled
            if config.WEBHOOK_ENABLED:
                webhook_data = {
                    "detection_id": detection_id,
                    "timestamp": datetime.now().isoformat(),
                    "frame_number": frame_count,
                    "image_path": frame_path,
                    "helmet_status": helmet_status,
                    "total_persons": total_persons,
                    "with_helmet": with_helmet_count,
                    "without_helmet": without_helmet_count,
                    "confidence_avg": avg_confidence
                }
                db.send_to_webhook(config.WEBHOOK_URL, webhook_data)
        
        # Progress update
        if frame_count % 30 == 0:
            print(f"Processed {frame_count}/{total_frames} frames ({frame_count/total_frames*100:.1f}%)")
    
    cap.release()
    out.release()
    
    print(f"\n✅ Video processing complete!")
    print(f"Output video: {output_path}")
    print(f"Database: {config.DATABASE_PATH}")

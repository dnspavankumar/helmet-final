import os
import glob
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

# Find test images
test_images = glob.glob("images/*.png") + glob.glob("images/*.jpg")

if not test_images:
    print("⚠️ No images found in 'images/' directory")
else:
    print(f"Found {len(test_images)} images")
    
    for img_path in test_images:
        print(f"Processing {img_path}...")
        results = model(img_path)
        
        # Load the image
        img = cv2.imread(img_path)
        
        # Track detections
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
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(img, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
                cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Determine overall status
        total_persons = with_helmet_count + without_helmet_count
        helmet_status = "helmet" if without_helmet_count == 0 and with_helmet_count > 0 else "no_helmet"
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        # Save to appropriate folder
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{os.path.basename(img_path)}"
        
        if helmet_status == "helmet":
            output_path = os.path.join(config.HELMET_FOLDER, filename)
        else:
            output_path = os.path.join(config.NO_HELMET_FOLDER, filename)
        
        cv2.imwrite(output_path, img)
        print(f"✅ Saved to {output_path}")
        
        # Save to database
        detection_id = db.add_detection(
            image_path=output_path,
            helmet_status=helmet_status,
            total_persons=total_persons,
            with_helmet=with_helmet_count,
            without_helmet=without_helmet_count,
            confidence_avg=avg_confidence,
            source_type='image'
        )
        
        # Send to webhook if enabled
        if config.WEBHOOK_ENABLED:
            webhook_data = {
                "detection_id": detection_id,
                "timestamp": datetime.now().isoformat(),
                "image_path": output_path,
                "helmet_status": helmet_status,
                "total_persons": total_persons,
                "with_helmet": with_helmet_count,
                "without_helmet": without_helmet_count,
                "confidence_avg": avg_confidence
            }
            db.send_to_webhook(config.WEBHOOK_URL, webhook_data)
    
    print("\n🎉 Inference complete!")
    print(f"Database: {config.DATABASE_PATH}")

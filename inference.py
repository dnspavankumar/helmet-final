import os
import glob
import cv2
from ultralytics import YOLO

# Load the trained helmet detection model
model = YOLO("best.pt")

# Find test images (adjust the path to where your images are located)
test_images = glob.glob("images/*.png") + glob.glob("images/*.jpg")

if not test_images:
    print("⚠️ No images found in 'images/' directory")
    print("Please create an 'images/' folder and add test images there")
else:
    print(f"Found {len(test_images)} images")
    
    # Run inference on images (limit to 5 for quick testing)
    for img_path in test_images[:5]:
        print(f"Processing {img_path}...")
        results = model(img_path)
        
        # Load the image
        img = cv2.imread(img_path)
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = model.names[cls]
                
                # Red for "without helmet", Green for "with helmet"
                if "without" in class_name.lower() or "no" in class_name.lower():
                    color = (0, 0, 255)  # Red - without helmet
                else:
                    color = (0, 255, 0)  # Green - with helmet
                
                label = f"{class_name} {conf:.2f}"
                
                # Draw bounding box
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # Draw label background
                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(img, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
                
                # Draw label text
                cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Save the result
        output_path = f"result_{os.path.basename(img_path)}"
        cv2.imwrite(output_path, img)
        print(f"✅ Saved result to {output_path}")
    
    print("\n🎉 Inference complete!")

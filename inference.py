import os
import glob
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
    
    # Run inference on images (limit to 3 for quick testing)
    for img_path in test_images[:4]:
        print(f"Processing {img_path}...")
        results = model(img_path)
        
        for result in results:
            # Save result with bounding boxes
            output_path = f"result_{os.path.basename(img_path)}"
            result.save(filename=output_path)
            print(f"✅ Saved result to {output_path}")
    
    print("\n🎉 Inference complete!")

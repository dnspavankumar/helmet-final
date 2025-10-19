# Configuration file for helmet detection system

# Webhook configuration (optional)
WEBHOOK_ENABLED = False
WEBHOOK_URL = "http://your-api-endpoint.com/helmet-detection"

# Database configuration
DATABASE_PATH = "helmet_detection.db"

# Output folders
HELMET_FOLDER = "output/helmet"
NO_HELMET_FOLDER = "output/no_helmet"

# Model configuration
MODEL_PATH = "best.pt"
CONFIDENCE_THRESHOLD = 0.5

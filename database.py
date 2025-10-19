import sqlite3
import os
from datetime import datetime
import json
import requests

class HelmetDetectionDB:
    def __init__(self, db_path="helmet_detection.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize the database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                image_path TEXT NOT NULL,
                helmet_status TEXT NOT NULL,
                total_persons INTEGER DEFAULT 0,
                with_helmet INTEGER DEFAULT 0,
                without_helmet INTEGER DEFAULT 0,
                confidence_avg REAL DEFAULT 0.0,
                source_type TEXT DEFAULT 'image'
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_detection(self, image_path, helmet_status, total_persons=0, 
                     with_helmet=0, without_helmet=0, confidence_avg=0.0, source_type='image'):
        """Add a detection record to the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO detections 
            (image_path, helmet_status, total_persons, with_helmet, without_helmet, confidence_avg, source_type)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (image_path, helmet_status, total_persons, with_helmet, without_helmet, confidence_avg, source_type))
        
        detection_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return detection_id
    
    def get_all_detections(self):
        """Retrieve all detection records"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM detections ORDER BY timestamp DESC')
        rows = cursor.fetchall()
        
        conn.close()
        return rows
    
    def send_to_webhook(self, webhook_url, data):
        """Send detection data to a configured webhook URL"""
        try:
            response = requests.post(webhook_url, json=data, timeout=5)
            return response.status_code == 200
        except Exception as e:
            print(f"Webhook error: {e}")
            return False

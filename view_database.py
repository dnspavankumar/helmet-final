import sqlite3
from datetime import datetime
import config

def view_detections():
    """View all detection records from the database"""
    conn = sqlite3.connect(config.DATABASE_PATH)
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM detections ORDER BY timestamp DESC')
    rows = cursor.fetchall()
    
    if not rows:
        print("No detection records found in database.")
        return
    
    print(f"\n{'='*100}")
    print(f"Total Records: {len(rows)}")
    print(f"{'='*100}\n")
    
    for row in rows:
        print(f"ID: {row[0]}")
        print(f"Timestamp: {row[1]}")
        print(f"Image Path: {row[2]}")
        print(f"Status: {row[3]}")
        print(f"Total Persons: {row[4]} (With Helmet: {row[5]}, Without Helmet: {row[6]})")
        print(f"Avg Confidence: {row[7]:.2f}")
        print(f"Source: {row[8]}")
        print(f"{'-'*100}\n")
    
    conn.close()

if __name__ == "__main__":
    view_detections()

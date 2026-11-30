#!/usr/bin/env python3
"""
Test script for AI image detection functionality
"""

import os
import sys
from ai.fake_detection import FakeReportDetector

def test_ai_detection():
    """Test AI image detection with sample images"""
    
    detector = FakeReportDetector()
    
    # Test with uploaded images
    uploads_dir = "uploads"
    if os.path.exists(uploads_dir):
        print("Testing AI detection on uploaded images:")
        print("-" * 50)
        
        for filename in os.listdir(uploads_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                image_path = os.path.join(uploads_dir, filename)
                
                # Test AI detection
                is_ai, ai_score = detector._check_ai_generated_image(image_path)
                
                print(f"File: {filename}")
                print(f"  AI Generated: {'YES' if is_ai else 'NO'}")
                print(f"  Confidence: {ai_score:.3f}")
                print()
    
    # Test fake detection with sample data
    print("Testing complete fake detection:")
    print("-" * 50)
    
    # Sample test cases
    test_cases = [
        {
            "text": "There is a pothole on main road",
            "image": "uploads/detect_0be392a2_gemini.png" if os.path.exists("uploads/detect_0be392a2_gemini.png") else None,
            "lat": "26.2183",
            "lng": "78.1828"
        },
        {
            "text": "Garbage collection issue",
            "image": None,
            "lat": "26.2124", 
            "lng": "78.1772"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"Test Case {i}:")
        is_fake, score, details = detector.is_fake(
            text=case["text"],
            image_path=case["image"],
            latitude=case["lat"],
            longitude=case["lng"],
            recent_reports=[]
        )
        
        print(f"  Text: {case['text']}")
        print(f"  Image: {case['image'] or 'None'}")
        print(f"  Result: {'FAKE' if is_fake else 'GENUINE'}")
        print(f"  Score: {score:.3f}")
        
        # Show detection details
        if details.get("ai_detection", {}).get("detected"):
            print(f"  AI Detection: {details['ai_detection']['score']:.3f}")
            print(f"  AI Reasons: {', '.join(details['ai_detection']['reasons'])}")
        if details.get("content_issues"):
            print(f"  Content Issues: {', '.join(details['content_issues'])}")
        print()
    
    # Show detection capabilities
    print("Detection System Info:")
    print("-" * 50)
    info = detector.get_detection_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    test_ai_detection()
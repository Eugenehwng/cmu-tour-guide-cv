"""
Standalone inference script for building recognition.
"""
import sys
import os
from model import BuildingRecognizer
from database import BuildingDB

def find_building(image_path: str, threshold: float = 0.7):
    """
    Find building from an image.
    
    Args:
        image_path: Path to query image
        threshold: Minimum similarity threshold
        
    Returns:
        Dictionary with building info and confidence
    """
    print(f"🔍 Processing image: {image_path}")
    
    # Load model
    print("🤖 Loading CLIP model...")
    recognizer = BuildingRecognizer()
    
    # Encode image
    print("📸 Encoding image...")
    embedding = recognizer.encode_image(image_path)
    
    # Search database
    print("🗄️  Searching database...")
    db = BuildingDB()
    results = db.search_similar(embedding.tolist(), limit=1, threshold=threshold)
    
    if not results:
        return {
            "building": "Unknown",
            "confidence": 0.0,
            "description": "No matching building found"
        }
    
    best_match = results[0]
    return {
        "building": best_match["name"],
        "confidence": round(best_match["similarity"], 4),
        "description": best_match.get("description", ""),
        "image_path": best_match.get("image_path")
    }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)
    
    result = find_building(image_path)
    
    print("\n" + "="*50)
    print(f"🏛️  Recognized: {result['building']}")
    print(f"📊 Confidence: {result['confidence']:.2%}")
    if result.get('description'):
        print(f"📝 Description: {result['description']}")
    print("="*50)

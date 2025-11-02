"""
FastAPI server for CMU Tour Guide building recognition.
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import os
from model import BuildingRecognizer
from database import BuildingDB

app = FastAPI(
    title="CMU Tour Guide CV API",
    description="Building recognition API using CLIP and pgvector",
    version="1.0.0"
)

# Enable CORS for React Native app
# In production, replace "*" with your app's specific origin
cors_origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model and database (lazy loading)
_recognizer = None
_db = None

def get_recognizer():
    """Lazy load the CLIP model."""
    global _recognizer
    if _recognizer is None:
        print("🤖 Loading CLIP model...")
        _recognizer = BuildingRecognizer()
    return _recognizer

def get_db():
    """Lazy load the database connection."""
    global _db
    if _db is None:
        _db = BuildingDB()
    return _db

@app.on_event("startup")
async def startup():
    """Initialize services on startup."""
    # Pre-load model
    get_recognizer()
    # Verify database connection
    db = get_db()
    try:
        db.setup_database()
    except Exception as e:
        print(f"⚠️  Database setup warning: {e}")

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "CMU Tour Guide CV API",
        "model": "CLIP ViT-B/32"
    }

@app.post("/search")
async def search_building(file: UploadFile = File(...)):
    """
    Search for a building by image.
    
    Args:
        file: Image file upload
        
    Returns:
        JSON with building name, description, and confidence score
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        try:
            # Encode image
            recognizer = get_recognizer()
            embedding = recognizer.encode_image(tmp_path)
            
            # Search database
            db = get_db()
            results = db.search_similar(embedding.tolist(), limit=1, threshold=0.6)
            
            if not results:
                return JSONResponse(content={
                    "building": "Unknown",
                    "confidence": 0.0,
                    "description": "No matching building found"
                })
            
            best_match = results[0]
            
            return JSONResponse(content={
                "building": best_match["name"],
                "confidence": round(best_match["similarity"], 4),
                "description": best_match.get("description", ""),
                "image_path": best_match.get("image_path")
            })
            
        finally:
            # Clean up temp file
            os.unlink(tmp_path)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/buildings")
async def list_buildings():
    """List all buildings in the database."""
    try:
        db = get_db()
        buildings = db.get_all_buildings()
        return JSONResponse(content={"buildings": buildings})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching buildings: {str(e)}")

@app.get("/health")
async def health_check():
    """Detailed health check."""
    try:
        db = get_db()
        buildings = db.get_all_buildings()
        return {
            "status": "healthy",
            "model_loaded": _recognizer is not None,
            "buildings_count": len(buildings)
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

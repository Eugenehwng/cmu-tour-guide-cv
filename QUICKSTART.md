# Quick Start

Get running in about 5 minutes.

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Start Database

```bash
docker-compose up -d postgres
```

Wait ~10 seconds for PostgreSQL to start.

## Step 3: Generate Embeddings

```bash
python src/generate_embeddings.py
```

This scans `data/` for building images, generates CLIP embeddings, and stores them in PostgreSQL.

## Step 4: Start API Server

```bash
uvicorn src.api_server:app --reload
```

## Step 5: Test It

```bash
# Test with a query image
python src/inference.py data/hunt_library/hunt1.jpg

# Or use the API
curl -X POST "http://localhost:8000/search" \
  -F "file=@data/hunt_library/hunt1.jpg"
```

## Directory Structure

```
data/
├── hunt_library/
│   ├── hunt1.jpg    # Add 3-10 images per building
│   └── hunt2.jpg
└── wean_hall/
    └── wean1.jpg
```

## Troubleshooting

**Database not connecting?**
```bash
docker-compose ps
docker-compose logs postgres
docker-compose restart postgres
```

**Model not loading?**
- CLIP downloads automatically on first use (~350MB)
- Make sure you have internet connection

**Low accuracy?**
- Add more images per building (5-10 recommended)
- Use clear, well-lit photos
- Capture from different angles

For more details, see [README.md](README.md).

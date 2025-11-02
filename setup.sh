#!/bin/bash

# Setup script for CMU Tour Guide CV Pipeline

set -e

echo "Setting up CMU Tour Guide CV Pipeline..."
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "Error: Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    echo "Error: Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

echo "Installing Python dependencies..."
pip install -r requirements.txt

echo ""
echo "Starting PostgreSQL with pgvector..."
docker-compose up -d postgres

echo ""
echo "Waiting for PostgreSQL to be ready..."
sleep 5

# Wait for PostgreSQL to be ready
until docker-compose exec -T postgres pg_isready -U cmu_tour > /dev/null 2>&1; do
    echo "Waiting for PostgreSQL..."
    sleep 2
done

echo ""
echo "PostgreSQL is ready!"
echo ""
echo "Setting up database schema..."
cd src
python -c "from database import BuildingDB; db = BuildingDB(); db.setup_database()"

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Add building images to the data/ directory"
echo "  2. Run: python src/generate_embeddings.py"
echo "  3. Start API server: uvicorn src.api_server:app --reload"
echo ""


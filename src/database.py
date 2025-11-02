"""
Database setup and operations for pgvector.
"""
import psycopg2
import os
from typing import List, Tuple, Optional

class BuildingDB:
    """PostgreSQL database with pgvector for building embeddings."""
    
    def __init__(self, connection_string: Optional[str] = None):
        """
        Initialize database connection.
        
        Args:
            connection_string: PostgreSQL connection string.
                              Defaults to environment variables or local defaults.
        """
        if connection_string is None:
            # Use environment variables or defaults
            self.conn_str = os.getenv(
                "DATABASE_URL",
                "postgresql://cmu_tour:cmu_tour_pass@localhost:5433/cmu_tour_db"
            )
        else:
            self.conn_str = connection_string
            
    def setup_database(self):
        """Create database schema with pgvector extension."""
        conn = psycopg2.connect(self.conn_str)
        cur = conn.cursor()
        
        try:
            # Enable pgvector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # Create buildings table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS buildings (
                    id SERIAL PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    description TEXT,
                    embedding vector(512),
                    image_path VARCHAR(500),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            # Create index for vector similarity search
            # Note: IVFFlat index requires at least some data. Create after data is loaded.
            # For now, we'll use a simpler GIN index or create IVFFlat later
            try:
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS buildings_embedding_idx 
                    ON buildings USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                """)
            except Exception:
                # If IVFFlat fails (e.g., no data yet), use a basic index
                # The index will be created after data is loaded
                pass
            
            # Create index on name for faster lookups
            cur.execute("""
                CREATE INDEX IF NOT EXISTS buildings_name_idx 
                ON buildings (name);
            """)
            
            conn.commit()
            print("✅ Database schema created successfully")
            
        except Exception as e:
            conn.rollback()
            print(f"❌ Error setting up database: {e}")
            raise
        finally:
            cur.close()
            conn.close()
    
    def insert_building(self, name: str, embedding: List[float], 
                       description: Optional[str] = None,
                       image_path: Optional[str] = None):
        """
        Insert a building with its embedding.
        
        Args:
            name: Building name
            embedding: Embedding vector (list of floats)
            description: Optional building description
            image_path: Optional path to reference image
        """
        conn = psycopg2.connect(self.conn_str)
        cur = conn.cursor()
        
        try:
            cur.execute("""
                INSERT INTO buildings (name, embedding, description, image_path)
                VALUES (%s, %s::vector, %s, %s)
            """, (name, str(embedding), description, image_path))
            
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise
        finally:
            cur.close()
            conn.close()
    
    def insert_buildings_batch(self, buildings: List[Tuple[str, List[float], Optional[str], Optional[str]]]):
        """
        Batch insert buildings for efficiency.
        
        Args:
            buildings: List of tuples (name, embedding, description, image_path)
        """
        conn = psycopg2.connect(self.conn_str)
        cur = conn.cursor()
        
        try:
            # Insert one by one since vector casting needs to be explicit
            for name, embedding, desc, img_path in buildings:
                cur.execute("""
                    INSERT INTO buildings (name, embedding, description, image_path)
                    VALUES (%s, %s::vector, %s, %s)
                """, (name, str(embedding), desc, img_path))
            
            conn.commit()
            print(f"✅ Inserted {len(buildings)} buildings")
        except Exception as e:
            conn.rollback()
            raise
        finally:
            cur.close()
            conn.close()
    
    def search_similar(self, embedding: List[float], limit: int = 5, 
                      threshold: float = 0.7) -> List[dict]:
        """
        Search for similar buildings using cosine similarity.
        
        Args:
            embedding: Query embedding vector
            limit: Maximum number of results
            threshold: Minimum similarity threshold (0-1)
            
        Returns:
            List of dictionaries with building info and similarity score
        """
        conn = psycopg2.connect(self.conn_str)
        cur = conn.cursor()
        
        try:
            # Use cosine distance (1 - cosine similarity)
            # Lower distance = higher similarity
            cur.execute("""
                SELECT 
                    name,
                    description,
                    image_path,
                    1 - (embedding <=> %s::vector) as similarity
                FROM buildings
                WHERE 1 - (embedding <=> %s::vector) >= %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """, (str(embedding), str(embedding), threshold, str(embedding), limit))
            
            results = []
            for row in cur.fetchall():
                results.append({
                    "name": row[0],
                    "description": row[1],
                    "image_path": row[2],
                    "similarity": float(row[3])
                })
            
            return results
            
        except Exception as e:
            raise
        finally:
            cur.close()
            conn.close()
    
    def get_all_buildings(self) -> List[dict]:
        """Get all buildings from database."""
        conn = psycopg2.connect(self.conn_str)
        cur = conn.cursor()
        
        try:
            cur.execute("SELECT id, name, description, image_path FROM buildings")
            
            results = []
            for row in cur.fetchall():
                results.append({
                    "id": row[0],
                    "name": row[1],
                    "description": row[2],
                    "image_path": row[3]
                })
            
            return results
            
        finally:
            cur.close()
            conn.close()
    
    def clear_buildings(self):
        """Clear all buildings from database."""
        conn = psycopg2.connect(self.conn_str)
        cur = conn.cursor()
        
        try:
            cur.execute("TRUNCATE TABLE buildings")
            conn.commit()
            print("✅ Cleared all buildings")
        finally:
            cur.close()
            conn.close()


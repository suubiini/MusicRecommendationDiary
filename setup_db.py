import duckdb
import argparse
import sys
import os

def setup_database(test_mode=False, local_dir=None):
    db_path = "spotify_features.db"
    
    print(f"Connecting to {db_path}...")
    con = duckdb.connect(db_path)
    
    # Check if table exists
    tables = con.execute("SHOW TABLES").df()
    if 'tracks' in tables['name'].values:
        print("Table 'tracks' already exists. Dropping it to rebuild...")
        con.execute("DROP TABLE tracks")
        
    print("Installing httpfs extension for DuckDB...")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    
    if test_mode:
        print("TEST MODE: Downloading only the first 50,000 rows for testing...")
        query = """
        CREATE TABLE tracks AS 
        SELECT id, name, popularity, valence, energy, danceability, liveness 
        FROM 'hf://datasets/ozefe/spotify_audio_features/data/spotify_audio_features_0.parquet'
        LIMIT 50000
        """
    elif local_dir:
        # Convert windows path to generic format that DuckDB likes
        safe_dir = local_dir.replace('\\', '/')
        print(f"LOCAL MODE: Loading all rows from local directory '{safe_dir}' (this is very fast!)...")
        query = f"""
        CREATE TABLE tracks AS 
        SELECT id, name, popularity, valence, energy, danceability, liveness 
        FROM '{safe_dir}/*.parquet'
        """
    else:
        print("PRODUCTION MODE: Downloading all 100M rows (this will take 15-30 mins and ~15GB space)...")
        # Ensure we only select the columns we need to save disk space
        query = """
        CREATE TABLE tracks AS 
        SELECT id, name, popularity, valence, energy, danceability, liveness 
        FROM 'hf://datasets/ozefe/spotify_audio_features/data/*.parquet'
        """
        
    print("Executing query... Please wait.")
    try:
        con.execute(query)
        
        print("Creating index on 'id' column for instant lookups...")
        con.execute("CREATE UNIQUE INDEX idx_track_id ON tracks (id)")
        
        count = con.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
        print(f"Success! {count} tracks have been loaded into {db_path}.")
        
    except Exception as e:
        print(f"Error building database: {e}")
        sys.exit(1)
    finally:
        con.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Download a small sample for testing")
    parser.add_argument("--local_dir", type=str, help="Path to local folder containing .parquet files (e.g. C:/Users/.../data)")
    args = parser.parse_args()
    
    setup_database(test_mode=args.test, local_dir=args.local_dir)

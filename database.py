from sqlalchemy import create_engine, Column, String, Integer, DateTime, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime
import json

SQLALCHEMY_DATABASE_URL = "sqlite:///./app_database.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"

    user_id = Column(String, primary_key=True, index=True)
    password_hash = Column(String, nullable=True)
    favorite_artists_json = Column(String, default="[]")
    favorite_genres_json = Column(String, default="[]")
    default_tags_json = Column(String, default="[]") 
    cached_artists_json = Column(String, default="[]")
    spotify_access_token = Column(String, nullable=True)
    spotify_refresh_token = Column(String, nullable=True)
    youtube_access_token = Column(String, nullable=True)
    youtube_refresh_token = Column(String, nullable=True)
    youtube_oauth_json = Column(String, nullable=True)

    def set_preferences(self, artists, genres, tags):
        self.favorite_artists_json = json.dumps(artists)
        self.favorite_genres_json = json.dumps(genres)
        self.default_tags_json = json.dumps(tags)

class ListeningHistory(Base):
    __tablename__ = "history"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(String, index=True)
    track_title = Column(String)
    track_artist = Column(String)
    track_url = Column(String)
    duration = Column(Integer, default=0)
    emotion_state = Column(String) 
    action = Column(String) 
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class UserTrackCache(Base):
    __tablename__ = "user_track_cache"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(String, index=True)
    track_id = Column(String, index=True) # Spotify ID
    track_title = Column(String)
    track_artist = Column(String) # Captured from Spotify API during sync
    valence = Column(Float)
    energy = Column(Float)
    danceability = Column(Float)
    liveness = Column(Float)
    popularity = Column(Integer)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class GlobalTrackCache(Base):
    __tablename__ = "global_track_cache"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    track_id = Column(String, unique=True, index=True)
    track_title = Column(String)
    track_artist = Column(String, index=True)
    valence = Column(Float)
    energy = Column(Float)
    danceability = Column(Float)
    liveness = Column(Float)
    popularity = Column(Integer)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class ArtistTrackCache(Base):
    __tablename__ = "artist_track_cache"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    artist_name_lower = Column(String, index=True)
    track_id = Column(String, index=True)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
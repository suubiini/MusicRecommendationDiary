# pyrefly: ignore [missing-import]
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from database import get_db, User, ListeningHistory, UserTrackCache, SessionLocal, Base, engine
import json
from pydantic import BaseModel
import httpx
import os
import asyncio
from dotenv import load_dotenv
import uvicorn
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import random
from fastapi.responses import RedirectResponse
import base64
import urllib.parse
import duckdb
import jwt
import bcrypt
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
import datetime
import time

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="api/login")

TOP_TAGS_CACHE = []

USE_QUANTIZED_MODEL = False

load_dotenv()

LASTFM_API_KEY = os.getenv("LASTFM_API_KEY")
SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")

SECRET_KEY = os.getenv("SECRET_KEY", "fallback_secret_key_123")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7  # 1 week

TOKENIZER_PATH = "./tokenizer"

if USE_QUANTIZED_MODEL:
    from optimum.onnxruntime import ORTModelForSequenceClassification
    MODEL_PATH = "models/onnx_model_int8"
    print("Using Quantized Model")
else:
    MODEL_PATH = "./models/fp32"
    print("Using UnQuantized Model")

# ============================================================
# Data Structures
# ============================================================
class OnboardRequest(BaseModel):
    user_id: str
    favorite_artists: list[str] = []
    favorite_genres: list[str] = []
    default_tags: list[str] = []

class HistoryRequest(BaseModel):
    user_id: str
    track_title: str
    track_artist: str
    track_url: str
    duration: int
    emotion_state: str
    action: str

class DiaryRequest(BaseModel):
    user_id: str
    text: str
    intent: str  # "match" or "shift"
    temperature: float = 0.5  # default 0.5
'''
temperature = 1.0: Makes the selection completely random (uniform distribution), treating low and high popularity songs equally.
temperature > 1.0: Actively favors low popularity songs. (e.g., 1.5 or 2.0 will give a massive boost to underground/hidden gems).
temperature < 1.0: Favors high popularity songs (what it was doing previously).
Expanded Candidate Pools: When temperature > 0.5, the engine now pulls a much larger pool of candidates (up to 200 instead of 50) before sampling, giving you a wider variety of songs each time.
'''

class Track(BaseModel):
    title: str
    artist: str
    url: str

class RecommendationResponse(BaseModel):
    emotion: str
    confidence: float
    intent: str
    tracks: list[Track]

class TextRequest(BaseModel):
    text: str

class UserAuth(BaseModel):
    username: str
    password: str

class SentimentResponse(BaseModel):
    label: str
    confidence: float
    all_scores: dict

# ============================================================
# Emotion Mappings
# ============================================================
EMOTION_TAG_MAP = {
    "LABEL_0": {
        "name": "분노 (Anger)",
        "match": ["angry", "heavy metal", "death metal", "hard rock", "punk", "screamo", "aggressive", "intense", "hardcore", "thrash metal", "grunge", "rap", "hip hop", "rage", "metalcore", "nu metal"],
        "shift": ["chillout", "ambient", "calm", "healing", "acoustic", "lo-fi", "soothing", "meditation", "peaceful", "relax", "soft", "classical", "quiet", "smooth"]
    },
    "LABEL_1": {
        "name": "슬픔 (Sadness)",
        "match": ["sad", "melancholy", "sadcore", "cry", "ballad", "emotional", "soul", "indie", "depressive", "bittersweet", "lonely", "melancholic", "heartbreak", "slow", "tearjerker", "gloom", "depressing"],
        "shift": ["happy", "sunshine", "upbeat", "indie pop", "dance", "pop", "fun", "energy", "energetic", "cheerful", "feel good", "party", "lively", "uplifting", "summer"]
    },
    "LABEL_2": {
        "name": "불안 (Anxiety)",
        "match": ["dark ambient", "sad", "anxious", "dark", "creepy", "atmospheric", "tense", "drone", "unsettling", "noise", "industrial", "chaotic", "intense", "experimental"],
        "shift": ["comfort", "warm", "lo-fi", "acoustic", "healing", "piano", "chill", "soothing", "ambient", "relax", "calm", "easy listening", "meditation", "peaceful", "gentle"]
    },
    "LABEL_3": {
        "name": "상처 (Hurt)",
        "match": ["heartbreak", "emotional", "sad", "breakup", "ballad", "tearjerker", "longing", "nostalgic", "acoustic", "sadcore", "soul", "blues", "melancholy", "missing you", "sorrow"],
        "shift": ["hopeful", "uplifting", "healing", "feel good", "acoustic", "sunshine", "warm", "comfort", "inspirational", "bright", "happy", "positive", "joy"]
    },
    "LABEL_4": {
        "name": "당황 (Embarrassment)",
        "match": ["indie", "alternative", "chaotic", "noise", "experimental", "quirky", "weird", "avant-garde", "raw", "eclectic", "fast", "punk", "ska"],
        "shift": ["ambient", "focus", "lo-fi", "relax", "chillout", "calm", "smooth", "jazz", "easy listening", "slow", "soft", "gentle", "piano", "acoustic"]
    },
    "LABEL_5": {
        "name": "기쁨 (Joy)",
        "match": ["happy", "upbeat", "feel good", "pop", "dance", "fun", "summer", "cheerful", "energetic", "party", "sunshine", "lively", "exciting", "electronic", "disco", "funk"],
        "shift": ["chill", "acoustic", "calm", "lo-fi", "relaxing", "smooth", "easy listening", "quiet", "soft", "ambient", "mellow", "sleep"]
    }
}

CUSTOM_LABELS = {
    "LABEL_0": "Anger",
    "LABEL_1": "Sadness",
    "LABEL_2": "Anxiety",
    "LABEL_3": "Hurt",
    "LABEL_4": "Embarrassment",
    "LABEL_5": "Joy"
}

EMOTION_SPOTIFY_MAP = {
    "LABEL_0": {  # Anger
        "match": {"min_energy": 0.7, "max_energy": 1.0, "min_valence": 0.0, "max_valence": 0.4},
        "shift": {"min_energy": 0.0, "max_energy": 0.4, "min_valence": 0.6, "max_valence": 1.0}
    },
    "LABEL_1": {  # Sadness
        "match": {"min_energy": 0.0, "max_energy": 0.4, "min_valence": 0.0, "max_valence": 0.4},
        "shift": {"min_energy": 0.6, "max_energy": 1.0, "min_valence": 0.7, "max_valence": 1.0}
    },
    "LABEL_2": {  # Anxiety
        "match": {"min_energy": 0.5, "max_energy": 0.8, "min_valence": 0.0, "max_valence": 0.4},
        "shift": {"min_energy": 0.0, "max_energy": 0.4, "min_valence": 0.6, "max_valence": 1.0}
    },
    "LABEL_3": {  # Hurt
        "match": {"min_energy": 0.0, "max_energy": 0.5, "min_valence": 0.0, "max_valence": 0.4},
        "shift": {"min_energy": 0.4, "max_energy": 0.7, "min_valence": 0.6, "max_valence": 1.0}
    },
    "LABEL_4": {  # Embarrassment
        "match": {"min_energy": 0.6, "max_energy": 1.0, "min_valence": 0.0, "max_valence": 0.5},
        "shift": {"min_energy": 0.0, "max_energy": 0.5, "min_valence": 0.6, "max_valence": 1.0}
    },
    "LABEL_5": {  # Joy
        "match": {"min_energy": 0.6, "max_energy": 1.0, "min_valence": 0.7, "max_valence": 1.0},
        "shift": {"min_energy": 0.0, "max_energy": 0.5, "min_valence": 0.5, "max_valence": 0.7}
    }
}

# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(title="ELECTRA Sentiment Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def serve_index():
    return FileResponse("index.html")


# ============================================================
# Auth
# ============================================================
def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.datetime.utcnow() + datetime.timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


async def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=401, detail="Invalid token")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

    user = db.query(User).filter(User.user_id == username).first()
    if user is None:
        raise HTTPException(status_code=401, detail="User not found")
    return user


@app.post("/api/register")
def register(user: UserAuth, db: Session = Depends(get_db)):
    if db.query(User).filter(User.user_id == user.username).first():
        raise HTTPException(status_code=400, detail="Username already registered")

    hashed_password = bcrypt.hashpw(user.password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
    new_user = User(user_id=user.username, password_hash=hashed_password)
    db.add(new_user)
    db.commit()
    return {"message": "User created successfully"}


@app.post("/api/login")
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.user_id == form_data.username).first()
    if not user or not user.password_hash:
        raise HTTPException(status_code=400, detail="Incorrect username or password")

    try:
        if not bcrypt.checkpw(form_data.password.encode('utf-8'), user.password_hash.encode('utf-8')):
            raise HTTPException(status_code=400, detail="Incorrect username or password")
    except ValueError:
        raise HTTPException(status_code=400, detail="Incorrect username or password")

    access_token = create_access_token(data={"sub": user.user_id})
    return {"access_token": access_token, "token_type": "bearer"}


@app.get("/api/users/me")
def get_me(current_user: User = Depends(get_current_user)):
    return {
        "user_id": current_user.user_id,
        "favorite_artists": json.loads(current_user.favorite_artists_json) if current_user.favorite_artists_json else [],
        "favorite_genres": json.loads(current_user.favorite_genres_json) if current_user.favorite_genres_json else []
    }


# ============================================================
# Spotify / YouTube OAuth (DISABLED - kept for future use)
# ============================================================
# @app.get("/auth/login")
# async def spotify_login(request: Request, user_id: str):
#     scope = "user-top-read"
#     auth_url = "https://accounts.spotify.com/authorize"
#     redirect_uri = str(request.url_for('spotify_callback'))
#     if "localhost" not in redirect_uri and "127.0.0.1" not in redirect_uri and redirect_uri.startswith("http://"):
#         redirect_uri = redirect_uri.replace("http://", "https://", 1)
#     params = {
#         "client_id": SPOTIFY_CLIENT_ID,
#         "response_type": "code",
#         "redirect_uri": redirect_uri,
#         "scope": scope,
#         "state": user_id
#     }
#     url = f"{auth_url}?{urllib.parse.urlencode(params)}"
#     return RedirectResponse(url)
#
# @app.get("/auth/callback")
# async def spotify_callback(request: Request, code: str, state: str, db: Session = Depends(get_db)):
#     ... (spotify callback logic)
#
# @app.get("/api/auth/youtube/device_code")
# def youtube_get_device_code(current_user: User = Depends(get_current_user)):
#     ... (youtube device code logic)
#
# @app.post("/api/auth/youtube/device_token")
# def youtube_get_device_token(req, db, current_user):
#     ... (youtube device token logic)


# ============================================================
# Model Loading
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    print(f"Loading tokenizer from {TOKENIZER_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    print(f"Loading model from {MODEL_PATH}...")
    if USE_QUANTIZED_MODEL:
        model = ORTModelForSequenceClassification.from_pretrained(MODEL_PATH)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        model.to(device)
        model.eval()
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    raise RuntimeError(f"Could not load model.") from e


# ============================================================
# Spotify Client Credentials Token (for searching)
# ============================================================
FALLBACK_SPOTIFY_TOKEN = None
FALLBACK_SPOTIFY_TOKEN_EXPIRES = 0


async def get_spotify_token():
    global FALLBACK_SPOTIFY_TOKEN, FALLBACK_SPOTIFY_TOKEN_EXPIRES
    if FALLBACK_SPOTIFY_TOKEN and time.time() < FALLBACK_SPOTIFY_TOKEN_EXPIRES:
        return FALLBACK_SPOTIFY_TOKEN

    async with httpx.AsyncClient() as client:
        auth_str = f"{SPOTIFY_CLIENT_ID}:{SPOTIFY_CLIENT_SECRET}"
        b64_auth = base64.b64encode(auth_str.encode()).decode()
        token_res = await client.post(
            "https://accounts.spotify.com/api/token",
            data={"grant_type": "client_credentials"},
            headers={
                "Authorization": f"Basic {b64_auth}",
                "Content-Type": "application/x-www-form-urlencoded"
            }
        )
        if token_res.status_code == 200:
            data = token_res.json()
            FALLBACK_SPOTIFY_TOKEN = data.get("access_token")
            FALLBACK_SPOTIFY_TOKEN_EXPIRES = time.time() + data.get("expires_in", 3600) - 60
            return FALLBACK_SPOTIFY_TOKEN
    return None


# ============================================================
# Last.fm Similar Tracks
# ============================================================
async def fetch_lastfm_similar_tracks(artist: str, track: str, limit: int = 30):
    if not LASTFM_API_KEY:
        return []
    url = "https://ws.audioscrobbler.com/2.0/"
    params = {
        "method": "track.getsimilar",
        "artist": artist,
        "track": track,
        "api_key": LASTFM_API_KEY,
        "format": "json",
        "limit": limit
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            res = await client.get(url, params=params)
            if res.status_code == 200:
                data = res.json()
                return data.get("similartracks", {}).get("track", [])
        except Exception as e:
            print(f"    [LASTFM] Error fetching similar tracks for '{artist} - {track}': {e}")
    return []


# ============================================================
# Startup
# ============================================================
@app.on_event("startup")
async def startup_event():
    global TOP_TAGS_CACHE
    # Load genre list from Last.fm (more reliable than deprecated Spotify genre-seeds)
    if LASTFM_API_KEY:
        print("Fetching Last.fm top tags for genre autocomplete...")
        url = "https://ws.audioscrobbler.com/2.0/"
        params = {
            "method": "chart.gettoptags",
            "api_key": LASTFM_API_KEY,
            "format": "json",
            "limit": 1000
        }
        headers = {"User-Agent": "DiaryMusicRecommender/1.0"}
        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                response = await client.get(url, params=params, headers=headers)
                response.raise_for_status()
                data = response.json()
                if "tags" in data and "tag" in data["tags"]:
                    TOP_TAGS_CACHE = [t["name"].lower() for t in data["tags"]["tag"]]
                    print(f"Loaded {len(TOP_TAGS_CACHE)} top tags for autocomplete.")
            except Exception as e:
                print(f"Error loading top tags: {e}")


# ============================================================
# Autocomplete APIs
# ============================================================
@app.get("/api/tags/autocomplete")
async def autocomplete_tags(q: str = ""):
    if not q:
        return {"tags": []}

    q_lower = q.lower()
    matches = [t for t in TOP_TAGS_CACHE if q_lower in t]
    matches.sort(key=lambda x: (not x.startswith(q_lower), x))
    return {"tags": matches[:10]}


@app.get("/api/artists/autocomplete")
async def autocomplete_artists(q: str = ""):
    if not q:
        return {"artists": []}

    try:
        def fetch():
            import spotapi
            p = spotapi.Public()
            # artist_search returns a generator, next() gets the first page of results
            results = next(p.artist_search(q), [])
            matches = []
            for item in results:
                try:
                    name = item['data']['profile']['name']
                    if name and name not in matches:
                        matches.append(name)
                except (KeyError, TypeError):
                    continue
            return matches[:10]
            
        loop = asyncio.get_event_loop()
        matches = await loop.run_in_executor(None, fetch)
        return {"artists": matches}
    except Exception as e:
        print(f"Error searching spotapi artists: {e}")
    return {"artists": []}


# ============================================================
# User Onboarding
# ============================================================
@app.post("/api/users/onboard")
def onboard_user(request: OnboardRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.user_id == request.user_id).first()
    if not user:
        user = User(user_id=request.user_id)
        db.add(user)

    user.set_preferences(request.favorite_artists, request.favorite_genres, request.default_tags)
    db.commit()
    return {"message": "User onboarded successfully."}


@app.post("/api/users/history")
def save_history(request: HistoryRequest, db: Session = Depends(get_db)):
    new_history = ListeningHistory(
        user_id=request.user_id, track_title=request.track_title, track_artist=request.track_artist,
        track_url=request.track_url, duration=request.duration, emotion_state=request.emotion_state,
        action=request.action
    )
    db.add(new_history)
    db.commit()
    return {"message": "History saved successfully"}


# ============================================================
# Per-User Track Cache Builder
# ============================================================
async def build_user_track_cache(user_id: str, fav_artists: list[str], db: Session):
    """
    For each favorite artist:
      1. Search Spotify for all their tracks (paginated, up to 50 per artist)
      2. For a sample of those tracks, call Last.fm similar tracks to expand the list
      3. Look up all collected track IDs in the 12GB DuckDB dataset to get audio features
      4. Save everything into the per-user UserTrackCache table
    """
    print(f"\n{'='*60}")
    print(f"[CACHE BUILD] Starting cache build for user '{user_id}'")
    print(f"[CACHE BUILD] Artists to process: {fav_artists}")
    print(f"{'='*60}")

    spotify_token = await get_spotify_token()
    if not spotify_token:
        print("[CACHE BUILD] ERROR: Could not get Spotify token!")
        return

    headers = {"Authorization": f"Bearer {spotify_token}"}
    
    # Collect all tracks: {spotify_id: {title, artist}}
    all_tracks = {}  

    # Helper functions to use spotapi for cache building
    async def get_spotapi_artist_info(artist_name):
        def fetch():
            import spotapi
            p = spotapi.Public()
            results = next(p.artist_search(artist_name), [])
            for item in results:
                try:
                    name = item['data']['profile']['name']
                    uri = item['data']['uri']
                    artist_id = uri.split(':')[-1]
                    return artist_id, name
                except (KeyError, IndexError, TypeError):
                    continue
            return None, None
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, fetch)

    async def get_spotapi_artist_tracks(actual_name, original_name):
        def fetch():
            import spotapi
            p = spotapi.Public()
            results = next(p.song_search(actual_name), [])
            tracks = []
            for item in results:
                try:
                    data = item['item']['data']
                    t_id = data['id']
                    t_name = data['name']
                    t_artist = data['artists']['items'][0]['profile']['name']
                    t_artists_all = [a['profile']['name'].lower() for a in data['artists']['items']]
                    if actual_name.lower() in t_artists_all or original_name.lower() in t_artists_all:
                        tracks.append({"id": t_id, "title": t_name, "artist": t_artist})
                except (KeyError, IndexError, TypeError):
                    pass
            return tracks[:50]
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, fetch)

    async def get_spotapi_track(s_title, s_artist):
        def fetch():
            import spotapi
            p = spotapi.Public()
            results = next(p.song_search(f"{s_title} {s_artist}"), [])
            for item in results:
                try:
                    data = item['item']['data']
                    t_id = data['id']
                    t_name = data['name']
                    t_artist = data['artists']['items'][0]['profile']['name']
                    return {"id": t_id, "title": t_name, "artist": t_artist}
                except (KeyError, IndexError, TypeError):
                    continue
            return None
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, fetch)

    # Step 1: Get tracks for each artist from Spotify using spotapi
    for artist_name in fav_artists:
        print(f"\n  [SPOTIFY] Searching tracks for artist: '{artist_name}'")
        try:
            artist_id, actual_name = await get_spotapi_artist_info(artist_name)
            if not artist_id:
                print(f"    [SPOTIFY] No artist found for '{artist_name}'")
                continue
                
            print(f"    [SPOTIFY] Found artist: '{actual_name}' (ID: {artist_id})")
            
            tracks = await get_spotapi_artist_tracks(actual_name, artist_name)
            added = 0
            for t in tracks:
                all_tracks[t["id"]] = {"title": t["title"], "artist": t["artist"]}
                added += 1
            
            print(f"    [SPOTIFY] Search complete: {len(tracks)} results, {added} matched artist")
            print(f"    [SPOTIFY] Total tracks collected so far: {len(all_tracks)}")
            
        except Exception as e:
            print(f"    [SPOTIFY] Error processing artist '{artist_name}': {e}")
            continue

    # Step 2: Expand with Last.fm similar tracks
    print(f"\n  [LASTFM] Expanding list with similar tracks...")
    sample_tracks = list(all_tracks.items())[:10]
    similar_names = []
    
    for track_id, track_info in sample_tracks:
        similar = await fetch_lastfm_similar_tracks(track_info["artist"], track_info["title"], limit=10)
        if similar:
            print(f"    [LASTFM] Found {len(similar)} similar tracks for '{track_info['artist']} - {track_info['title']}'")
            for s in similar:
                s_name = s.get("name", "")
                s_artist = s.get("artist", {}).get("name", "") if isinstance(s.get("artist"), dict) else str(s.get("artist", ""))
                if s_name and s_artist:
                    similar_names.append((s_artist, s_name))
        await asyncio.sleep(0.1)
    
    print(f"    [LASTFM] Total similar tracks to look up: {len(similar_names)}")
    
    # Search Spotify for the similar tracks to get their IDs
    # Only fetch similar tracks from Spotify if we don't have enough tracks from the artist (save API limits)
    if len(all_tracks) < 100:
        for s_artist, s_title in similar_names[:10]:
            try:
                t = await get_spotapi_track(s_title, s_artist)
                if t:
                    all_tracks[t["id"]] = {"title": t["title"], "artist": t["artist"]}
            except Exception as e:
                pass
    
    print(f"\n  [TOTAL] Collected {len(all_tracks)} unique tracks before DuckDB lookup")
    
    # Step 3: Look up audio features from DuckDB
    if not all_tracks:
        print("  [CACHE BUILD] No tracks found, skipping DuckDB lookup")
        return
    
    db_path = "spotify_features.db"
    tracks_with_features = []
    
    try:
        con = duckdb.connect(db_path, read_only=True)
        
        # Detect which columns exist
        cols_df = con.execute("DESCRIBE tracks").fetchall()
        col_names = [c[0] for c in cols_df]
        has_popularity = "popularity" in col_names
        print(f"  [DUCKDB] Available columns: {col_names}")
        
        select_cols = "id, name, valence, energy, danceability, liveness"
        if has_popularity:
            select_cols = "id, name, popularity, valence, energy, danceability, liveness"
        
        track_id_list = list(all_tracks.keys())
        
        # Query in batches of 500
        for i in range(0, len(track_id_list), 500):
            batch = track_id_list[i:i+500]
            id_list_str = ",".join([f"'{tid}'" for tid in batch])
            query = f"""
                SELECT {select_cols}
                FROM tracks
                WHERE id IN ({id_list_str})
            """
            result = con.execute(query).fetchall()
            for row in result:
                if has_popularity:
                    tracks_with_features.append({
                        "track_id": row[0],
                        "title": row[1] or all_tracks.get(row[0], {}).get("title", "Unknown"),
                        "artist": all_tracks.get(row[0], {}).get("artist", "Unknown"),
                        "popularity": row[2] or 0,
                        "valence": row[3],
                        "energy": row[4],
                        "danceability": row[5],
                        "liveness": row[6]
                    })
                else:
                    tracks_with_features.append({
                        "track_id": row[0],
                        "title": row[1] or all_tracks.get(row[0], {}).get("title", "Unknown"),
                        "artist": all_tracks.get(row[0], {}).get("artist", "Unknown"),
                        "popularity": 0,
                        "valence": row[2],
                        "energy": row[3],
                        "danceability": row[4],
                        "liveness": row[5]
                    })
        
        con.close()
        print(f"  [DUCKDB] Found audio features for {len(tracks_with_features)} out of {len(all_tracks)} tracks")
        
    except Exception as e:
        print(f"  [DUCKDB] Error looking up features: {e}")
        return
    
    # Step 4: Save to per-user cache (clear old cache first)
    existing_records = db.query(UserTrackCache.track_id).filter(UserTrackCache.user_id == user_id).all()
    existing_ids = set([r[0] for r in existing_records])
    print(f"  [DB] Existing cache entries: {len(existing_ids)}")
    
    added_count = 0
    for t in tracks_with_features:
        if t["track_id"] in existing_ids:
            continue
            
        cache_entry = UserTrackCache(
            user_id=user_id,
            track_id=t["track_id"],
            track_title=t["title"],
            track_artist=t["artist"],
            valence=t["valence"],
            energy=t["energy"],
            danceability=t["danceability"],
            liveness=t["liveness"],
            popularity=t["popularity"]
        )
        db.add(cache_entry)
        added_count += 1
    
    db.commit()
    print(f"  [DB] Saved {added_count} new tracks to user cache")
    print(f"{'='*60}\n")


# ============================================================
# Recommendation Endpoint
# ============================================================
def calculate_weight(popularity, temperature):
    popularity = popularity or 0
    if temperature <= 1.0:
        # 0.0 -> favors high pop heavily. 1.0 -> uniform
        return (popularity + 1) ** (2 * (1.0 - temperature))
    else:
        # > 1.0 -> favors low pop heavily
        return 1.0 / ((popularity + 1) ** (2 * (temperature - 1.0)))

def weighted_sample(population, weights, k):
    if not population: return []
    k = min(k, len(population))
    result = []
    pop = list(population)
    w = list(weights)
    for _ in range(k):
        if sum(w) <= 0:
            idx = random.choice(range(len(pop)))
        else:
            idx = random.choices(range(len(pop)), weights=w, k=1)[0]
        result.append(pop[idx])
        pop.pop(idx)
        w.pop(idx)
    return result

@app.post("/recommend", response_model=RecommendationResponse)
async def recommend_music(request: DiaryRequest, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Diary entry cannot be empty.")

    user = current_user
    fav_artists = json.loads(user.favorite_artists_json) if user.favorite_artists_json else []
    fav_genres = json.loads(user.favorite_genres_json) if user.favorite_genres_json else []
    cached_artists = json.loads(user.cached_artists_json) if user.cached_artists_json else []
    
    new_artists = list(set(fav_artists) - set(cached_artists))
    
    print(f"\n{'='*60}")
    print(f"[RECOMMEND] === New Recommendation Request ===")
    print(f"[RECOMMEND] User: {user.user_id}")
    print(f"[RECOMMEND] Favorite Artists: {fav_artists}")
    print(f"[RECOMMEND] New Artists to Cache: {new_artists}")
    print(f"[RECOMMEND] Favorite Genres: {fav_genres}")
    print(f"[RECOMMEND] Intent: {request.intent}")
    print(f"[RECOMMEND] Diary text: {request.text[:100]}...")

    # Step 1: Sentiment Analysis
    inputs = tokenizer(request.text, return_tensors="pt", truncation=True, max_length=512, padding=True)
    if not USE_QUANTIZED_MODEL:
        inputs = inputs.to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = F.softmax(outputs.logits, dim=-1)[0]
    predicted_class_id = torch.argmax(probabilities).item()
    confidence = probabilities[predicted_class_id].item()
    raw_label = model.config.id2label[predicted_class_id]

    emotion_data = EMOTION_TAG_MAP.get(raw_label, EMOTION_TAG_MAP["LABEL_0"])
    emotion_name = emotion_data["name"]

    emotion_bounds = EMOTION_SPOTIFY_MAP.get(raw_label, EMOTION_SPOTIFY_MAP["LABEL_0"])
    bounds = emotion_bounds["match"] if request.intent == "match" else emotion_bounds["shift"]

    min_e = bounds["min_energy"]
    max_e = bounds["max_energy"]
    min_v = bounds["min_valence"]
    max_v = bounds["max_valence"]

    print(f"\n[RECOMMEND] Detected emotion: {emotion_name} (confidence: {confidence:.2%})")
    print(f"[RECOMMEND] Valence filter: {min_v} - {max_v}")
    print(f"[RECOMMEND] Energy filter: {min_e} - {max_e}")

    tracks = []

    # Step 2: Try per-user cache first (if they have artists)
    if fav_artists:
        # Check if user has a cache
        cache_count = db.query(UserTrackCache).filter(UserTrackCache.user_id == user.user_id).count()
        print(f"\n[RECOMMEND] User has {cache_count} tracks in per-user cache")

        if cache_count == 0 or new_artists:
            if cache_count == 0:
                print("[RECOMMEND] No cache found, building it now...")
                await build_user_track_cache(user.user_id, fav_artists, db)
            else:
                print(f"[RECOMMEND] Expanding cache with new artists: {new_artists}...")
                await build_user_track_cache(user.user_id, new_artists, db)
                
            user.cached_artists_json = json.dumps(list(set(fav_artists)))
            db.commit()
            
            cache_count = db.query(UserTrackCache).filter(UserTrackCache.user_id == user.user_id).count()
            print(f"[RECOMMEND] Cache now has {cache_count} tracks")

        if cache_count > 0:
            # Query the per-user cache with valence/energy filter
            base_query = db.query(UserTrackCache).filter(
                UserTrackCache.user_id == user.user_id,
                UserTrackCache.valence >= min_v,
                UserTrackCache.valence <= max_v,
                UserTrackCache.energy >= min_e,
                UserTrackCache.energy <= max_e,
            )
            
            if request.temperature <= 0.5:
                filtered = base_query.order_by(UserTrackCache.popularity.desc()).limit(20).all()
            else:
                filtered = base_query.all()

            print(f"[RECOMMEND] Exact filter matched {len(filtered)} tracks from user cache")

            if len(filtered) < 5:
                # Relax filter: find closest matches by distance to the center of the target range
                print("[RECOMMEND] Too few results, finding closest matches...")
                center_v = (min_v + max_v) / 2
                center_e = (min_e + max_e) / 2

                all_cached = db.query(UserTrackCache).filter(
                    UserTrackCache.user_id == user.user_id
                ).all()

                # Sort by distance to the center of the target valence/energy range
                all_cached.sort(key=lambda t: (
                    abs((t.valence or 0) - center_v) + abs((t.energy or 0) - center_e)
                ))

                # Take the closest ones that aren't already in filtered
                filtered_ids = {f.track_id for f in filtered}
                for t in all_cached:
                    if t.track_id not in filtered_ids:
                        filtered.append(t)
                        filtered_ids.add(t.track_id)
                    if len(filtered) >= 10:
                        break

                print(f"[RECOMMEND] After relaxing filter: {len(filtered)} tracks")

            # Pick 5 random from filtered (weighted by popularity and temperature)
            if filtered:
                # We consider more candidates for randomness
                filtered.sort(key=lambda t: -(t.popularity or 0))
                # Instead of top 15, let's take a larger pool (e.g. up to 100) if temperature is high
                pool_size = min(100, len(filtered)) if request.temperature > 0.5 else min(20, len(filtered))
                top_candidates = filtered[:pool_size]
                
                weights = [calculate_weight(t.popularity, request.temperature) for t in top_candidates]
                chosen = weighted_sample(top_candidates, weights, 5)

                print(f"\n[RECOMMEND] Final selected tracks from user cache (temp={request.temperature}):")
                for t in chosen:
                    print(f"  - {t.track_artist} - {t.track_title} (valence={t.valence:.2f}, energy={t.energy:.2f}, pop={t.popularity})")
                    tracks.append(Track(
                        title=t.track_title,
                        artist=t.track_artist,
                        url=f"https://open.spotify.com/track/{t.track_id}"
                    ))

    # Step 3: If no user tracks found (or no artists), fall back to global DuckDB dataset
    if not tracks:
        print(f"\n[RECOMMEND] Falling back to global 12GB DuckDB dataset")
        db_path = "spotify_features.db"
        try:
            con = duckdb.connect(db_path, read_only=True)
            
            # Detect which columns exist
            cols_df = con.execute("DESCRIBE tracks").fetchall()
            col_names = [c[0] for c in cols_df]
            has_popularity = "popularity" in col_names
            
            if has_popularity:
                select_cols = "id, name, popularity, valence, energy"
                # If temperature > 1.0, we actually want to allow low popularity, so we remove the > 30 filter
                if request.temperature > 1.0:
                    pop_filter_high = ""
                    pop_filter_mid = ""
                    order_by = "ORDER BY RANDOM()"
                elif request.temperature > 0.5:
                    pop_filter_high = "AND popularity > 30"
                    pop_filter_mid = "AND popularity > 10"
                    order_by = "ORDER BY RANDOM()"
                else:
                    pop_filter_high = "AND popularity > 30"
                    pop_filter_mid = "AND popularity > 10"
                    order_by = "ORDER BY popularity DESC"
                pop_filter_none = ""
            else:
                select_cols = "id, name, valence, energy"
                pop_filter_high = ""
                pop_filter_mid = ""
                pop_filter_none = ""
                order_by = "ORDER BY RANDOM()" if request.temperature > 0.5 else ""

            # Fetch a larger pool for better sampling
            limit_count = 200 if request.temperature > 0.5 else 50

            # First try exact filter with high popularity
            query = f"""
                SELECT {select_cols}
                FROM tracks
                WHERE valence BETWEEN {min_v} AND {max_v}
                  AND energy BETWEEN {min_e} AND {max_e}
                  {pop_filter_high}
                {order_by}
                LIMIT {limit_count}
            """
            print(f"[RECOMMEND] Running DuckDB query (has_popularity={has_popularity})...")
            result = con.execute(query).fetchall()
            print(f"[RECOMMEND] DuckDB returned {len(result)} tracks")

            if len(result) < 5 and has_popularity:
                query2 = f"""
                    SELECT {select_cols}
                    FROM tracks
                    WHERE valence BETWEEN {min_v} AND {max_v}
                      AND energy BETWEEN {min_e} AND {max_e}
                      {pop_filter_mid}
                    {order_by}
                    LIMIT {limit_count}
                """
                print(f"[RECOMMEND] Too few results, retrying with popularity > 10...")
                result = con.execute(query2).fetchall()
                print(f"[RECOMMEND] DuckDB returned {len(result)} tracks")

            if len(result) < 5:
                query3 = f"""
                    SELECT {select_cols}
                    FROM tracks
                    WHERE valence BETWEEN {min_v} AND {max_v}
                      AND energy BETWEEN {min_e} AND {max_e}
                    {order_by}
                    LIMIT {limit_count}
                """
                print(f"[RECOMMEND] Still too few, trying with any popularity...")
                result = con.execute(query3).fetchall()
                print(f"[RECOMMEND] DuckDB returned {len(result)} tracks")

            # Pick 5 based on temperature
            if result:
                if has_popularity:
                    weights = [calculate_weight(row[2], request.temperature) for row in result]
                    chosen = weighted_sample(result, weights, min(5, len(result)))
                else:
                    chosen = random.sample(result, min(5, len(result)))

                print(f"\n[RECOMMEND] Final selected tracks from global dataset (temp={request.temperature}):")
                for row in chosen:
                    if has_popularity:
                        print(f"  - {row[1]} (valence={row[3]:.2f}, energy={row[4]:.2f}, pop={row[2]})")
                    else:
                        print(f"  - {row[1]} (valence={row[2]:.2f}, energy={row[3]:.2f})")
                    tracks.append(Track(
                        title=row[1],
                        artist="Spotify Track",
                        url=f"https://open.spotify.com/track/{row[0]}"
                    ))
            else:
                print("[RECOMMEND] WARNING: No tracks found even in global dataset!")

            con.close()

        except Exception as e:
            print(f"[RECOMMEND] ERROR querying DuckDB: {e}")

    print(f"\n[RECOMMEND] Returning {len(tracks)} tracks")
    print(f"{'='*60}\n")

    return RecommendationResponse(
        emotion=emotion_name,
        confidence=confidence,
        intent=request.intent,
        tracks=tracks
    )


# ============================================================
# Analyze endpoint (standalone sentiment analysis)
# ============================================================
@app.post("/analyze", response_model=SentimentResponse)
async def analyze_sentiment(request: TextRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        inputs = tokenizer(request.text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        if not USE_QUANTIZED_MODEL:
            inputs = inputs.to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits
        probabilities = F.softmax(logits, dim=-1)[0]
        predicted_class_id = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class_id].item()

        raw_label = model.config.id2label[predicted_class_id]
        label = CUSTOM_LABELS.get(raw_label, raw_label)
        all_scores = {
            CUSTOM_LABELS.get(model.config.id2label[i], model.config.id2label[i]): float(prob)
            for i, prob in enumerate(probabilities)
        }
        return SentimentResponse(label=label, confidence=confidence, all_scores=all_scores)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def read_root():
    mode = "Quantized ONNX" if USE_QUANTIZED_MODEL else "Standard PyTorch"
    return {"status": "Model API is running", "mode": mode, "model_path": MODEL_PATH}
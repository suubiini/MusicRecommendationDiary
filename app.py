from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from database import get_db, User, ListeningHistory, SessionLocal, Base, engine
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
from datasets import load_dataset
import pandas as pd
from fastapi.responses import RedirectResponse
import base64
import urllib.parse
import duckdb
import jwt
import bcrypt
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
import datetime
from ytmusicapi.auth.oauth import OAuthCredentials
from ytmusicapi import YTMusic

class YouTubeDeviceTokenRequest(BaseModel):
    device_code: str

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="api/login")

TOP_TAGS_CACHE = []

USE_QUANTIZED_MODEL = False

load_dotenv()

LASTFM_API_KEY = os.getenv("LASTFM_API_KEY")
if not LASTFM_API_KEY:
    raise ValueError("Missing LASTFM_API_KEY! Please check your .env file.")

SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")

YOUTUBE_CLIENT_ID = os.getenv("YOUTUBE_CLIENT_ID_TV", os.getenv("YOUTUBE_CLIENT_ID"))
YOUTUBE_CLIENT_SECRET = os.getenv("YOUTUBE_CLIENT_SECRET_TV", os.getenv("YOUTUBE_CLIENT_SECRET"))

SECRET_KEY = os.getenv("SECRET_KEY", "fallback_secret_key_123")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7 # 1 week

TOKENIZER_PATH = "./tokenizer"

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

if USE_QUANTIZED_MODEL:
    from optimum.onnxruntime import ORTModelForSequenceClassification
    MODEL_PATH = "models/onnx_model_int8"
    print("Using Quantized Model")
else:
    from transformers import AutoModelForSequenceClassification
    MODEL_PATH = "./models/fp32"
    print("Using UnQuantized Model")

# 1. Define Data Structures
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
    intent: str # "match" or "shift"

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
    "LABEL_0": { # Anger
        "match": {"min_energy": 0.7, "max_energy": 1.0, "min_valence": 0.0, "max_valence": 0.4},
        "shift": {"min_energy": 0.0, "max_energy": 0.4, "min_valence": 0.6, "max_valence": 1.0}
    },
    "LABEL_1": { # Sadness
        "match": {"min_energy": 0.0, "max_energy": 0.4, "min_valence": 0.0, "max_valence": 0.4},
        "shift": {"min_energy": 0.6, "max_energy": 1.0, "min_valence": 0.7, "max_valence": 1.0}
    },
    "LABEL_2": { # Anxiety
        "match": {"min_energy": 0.5, "max_energy": 0.8, "min_valence": 0.0, "max_valence": 0.4},
        "shift": {"min_energy": 0.0, "max_energy": 0.4, "min_valence": 0.6, "max_valence": 1.0}
    },
    "LABEL_3": { # Hurt
        "match": {"min_energy": 0.0, "max_energy": 0.5, "min_valence": 0.0, "max_valence": 0.4},
        "shift": {"min_energy": 0.4, "max_energy": 0.7, "min_valence": 0.6, "max_valence": 1.0}
    },
    "LABEL_4": { # Embarrassment
        "match": {"min_energy": 0.6, "max_energy": 1.0, "min_valence": 0.0, "max_valence": 0.5},
        "shift": {"min_energy": 0.0, "max_energy": 0.5, "min_valence": 0.6, "max_valence": 1.0}
    },
    "LABEL_5": { # Joy
        "match": {"min_energy": 0.6, "max_energy": 1.0, "min_valence": 0.7, "max_valence": 1.0},
        "shift": {"min_energy": 0.0, "max_energy": 0.5, "min_valence": 0.5, "max_valence": 0.7}
    }
}

# 2. Initialize FastAPI app
app = FastAPI(title="ELECTRA Sentiment Analysis API")

# Add CORS so the HTML page can communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, change to your website's URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def serve_index():
    return FileResponse("index.html")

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
        "spotify_linked": bool(current_user.spotify_access_token),
        "youtube_linked": bool(current_user.youtube_oauth_json),
        "favorite_artists": json.loads(current_user.favorite_artists_json) if current_user.favorite_artists_json else [],
        "favorite_genres": json.loads(current_user.favorite_genres_json) if current_user.favorite_genres_json else []
    }

@app.get("/auth/login")
async def spotify_login(request: Request, user_id: str):
    scope = "user-top-read"
    auth_url = "https://accounts.spotify.com/authorize"
    redirect_uri = str(request.url_for('spotify_callback'))
    if "localhost" not in redirect_uri and "127.0.0.1" not in redirect_uri and redirect_uri.startswith("http://"):
        redirect_uri = redirect_uri.replace("http://", "https://", 1)
        
    params = {
        "client_id": SPOTIFY_CLIENT_ID,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": scope,
        "state": user_id
    }
    url = f"{auth_url}?{urllib.parse.urlencode(params)}"
    return RedirectResponse(url)

@app.get("/auth/callback")
async def spotify_callback(request: Request, code: str, state: str, db: Session = Depends(get_db)):
    user_id = state
    token_url = "https://accounts.spotify.com/api/token"
    auth_str = f"{SPOTIFY_CLIENT_ID}:{SPOTIFY_CLIENT_SECRET}"
    b64_auth = base64.b64encode(auth_str.encode()).decode()
    
    headers = {
        "Authorization": f"Basic {b64_auth}",
        "Content-Type": "application/x-www-form-urlencoded"
    }
    redirect_uri = str(request.url_for('spotify_callback'))
    if "localhost" not in redirect_uri and "127.0.0.1" not in redirect_uri and redirect_uri.startswith("http://"):
        redirect_uri = redirect_uri.replace("http://", "https://", 1)
        
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri
    }
    
    async with httpx.AsyncClient() as client:
        response = await client.post(token_url, data=data, headers=headers)
        if response.status_code == 200:
            token_info = response.json()
            access_token = token_info.get("access_token")
            refresh_token = token_info.get("refresh_token")
            
            # Save to user DB
            user = db.query(User).filter(User.user_id == user_id).first()
            if not user:
                user = User(user_id=user_id)
                db.add(user)
            
            user.spotify_access_token = access_token
            user.spotify_refresh_token = refresh_token
            
            # Fetch top artists while we have the token
            top_artists_url = "https://api.spotify.com/v1/me/top/artists?limit=10"
            artist_res = await client.get(top_artists_url, headers={"Authorization": f"Bearer {access_token}"})
            if artist_res.status_code == 200:
                artist_data = artist_res.json()
                top_artist_names = [a["name"] for a in artist_data.get("items", [])]
                top_genres = []
                for a in artist_data.get("items", []):
                    top_genres.extend(a.get("genres", []))
                
                # Make genres unique
                top_genres = list(set(top_genres))
                
                print(f"[AUTH] Spotify Linked for {user_id}!")
                print(f"[AUTH] Extracted Artists: {top_artist_names}")
                print(f"[AUTH] Extracted Genres: {top_genres}")
                
                user.favorite_artists_json = json.dumps(top_artist_names)
                user.favorite_genres_json = json.dumps(top_genres)
                
            db.commit()
            return RedirectResponse(url="/?spotify_linked=true")
        else:
            raise HTTPException(status_code=400, detail="Spotify OAuth failed")


@app.get("/api/auth/youtube/device_code")
def youtube_get_device_code(current_user: User = Depends(get_current_user)):
    try:
        oauth = OAuthCredentials(YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET)
        code_dict = oauth.get_code()
        return code_dict
    except Exception as e:
        print(f"Error getting device code: {e}")
        raise HTTPException(status_code=400, detail="Google Cloud Console에서 만든 OAuth 클라이언트 유형이 '데스크톱 앱' 또는 'TV 및 제한된 입력 기기'가 아닙니다.")

@app.post("/api/auth/youtube/device_token")
def youtube_get_device_token(req: YouTubeDeviceTokenRequest, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    oauth = OAuthCredentials(YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET)
    try:
        # Polling ytmusicapi for the token
        token_dict = oauth.token_from_code(req.device_code)
        
        # If the user hasn't approved yet, Google returns an error like "authorization_pending"
        if "error" in token_dict:
            raise ValueError(f"Token pending: {token_dict['error']}")
        
        # Filter out unknown keys (like 'refresh_token_expires_in') to prevent ytmusicapi crashes
        allowed_keys = {"access_token", "refresh_token", "expires_in", "expires_at", "token_type", "scope"}
        filtered_token = {k: v for k, v in token_dict.items() if k in allowed_keys}
        
        # MUST inject client_id so ytmusicapi knows this is AuthType.OAUTH_CUSTOM_CLIENT!
        filtered_token["client_id"] = YOUTUBE_CLIENT_ID
        
        # Save it into the new column as JSON
        current_user.youtube_oauth_json = json.dumps(filtered_token)
        
        # Immediately fetch their actual listening history!
        yt = YTMusic(auth=json.dumps(filtered_token), oauth_credentials=oauth)
        history = yt.get_history()
        
        # Extract artists from their listening history
        artists = []
        for item in history:
            for artist in item.get("artists", []):
                if artist.get("name") and artist["name"] not in artists:
                    artists.append(artist["name"])
        
        print(f"[AUTH] YouTube Music Linked for {current_user.user_id}!")
        print(f"[AUTH] Extracted Listen History Artists: {artists}")
        
        existing_artists = json.loads(current_user.favorite_artists_json) if current_user.favorite_artists_json else []
        combined_artists = list(set(existing_artists + artists))
        current_user.favorite_artists_json = json.dumps(combined_artists)
        
        db.commit()
        return {"success": True}
    except Exception as e:
        print(f"Token pending or error: {e}")
        raise HTTPException(status_code=400, detail="Token pending or invalid")


# Check if GPU is available, otherwise use CPU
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
        model.eval()  # Set model to evaluation mode
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    raise RuntimeError(f"Could not load model.") from e


async def fetch_lastfm_tracks(tag: str, limit: int = 50):
    print(f"🔍 [DEBUG] Searching Last.fm top tracks for tag: '{tag}' (limit={limit})")
    url = "https://ws.audioscrobbler.com/2.0/"
    params = {
        "method": "tag.gettoptracks",
        "tag": tag,
        "api_key": LASTFM_API_KEY,
        "format": "json",
        "limit": limit
    }
    async with httpx.AsyncClient() as client:
        try:
            res = await client.get(url, params=params)
            if res.status_code == 200:
                data = res.json()
                return data.get("tracks", {}).get("track", [])
        except Exception as e:
            print(f"Error fetching Last.fm tracks: {e}")
    return []

async def fetch_lastfm_artist_tracks(artist: str, limit: int = 50):
    print(f"🔍 [DEBUG] Searching Last.fm top tracks for artist: '{artist}' (limit={limit})")
    url = "https://ws.audioscrobbler.com/2.0/"
    params = {
        "method": "artist.gettoptracks",
        "artist": artist,
        "api_key": LASTFM_API_KEY,
        "format": "json",
        "limit": limit
    }
    async with httpx.AsyncClient() as client:
        try:
            res = await client.get(url, params=params)
            if res.status_code == 200:
                data = res.json()
                return data.get("toptracks", {}).get("track", [])
        except Exception as e:
            print(f"Error fetching Last.fm artist tracks: {e}")
    return []

async def fetch_lastfm_similar_tracks(artist: str, track: str, limit: int = 50):
    print(f"🔍 [DEBUG] Searching Last.fm for tracks similar to: '{artist} - {track}' (limit={limit})")
    url = "https://ws.audioscrobbler.com/2.0/"
    params = {
        "method": "track.getsimilar",
        "artist": artist,
        "track": track,
        "api_key": LASTFM_API_KEY,
        "format": "json",
        "limit": limit
    }
    async with httpx.AsyncClient() as client:
        try:
            res = await client.get(url, params=params)
            if res.status_code == 200:
                data = res.json()
                return data.get("similartracks", {}).get("track", [])
        except Exception as e:
            print(f"Error fetching Last.fm similar tracks: {e}")
    return []

@app.on_event("startup")
async def startup_event():
    global TOP_TAGS_CACHE
        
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
        
    url = "https://ws.audioscrobbler.com/2.0/"
    params = {
        "method": "artist.search",
        "artist": q,
        "api_key": LASTFM_API_KEY,
        "format": "json",
        "limit": 10
    }
    async with httpx.AsyncClient() as client:
        try:
            res = await client.get(url, params=params)
            if res.status_code == 200:
                data = res.json()
                matches = [a["name"] for a in data.get("results", {}).get("artistmatches", {}).get("artist", [])]
                return {"artists": matches}
        except Exception as e:
            print(f"Error searching Last.fm artists: {e}")
    return {"artists": []}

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
        track_url=request.track_url, duration=request.duration, emotion_state=request.emotion_state, action=request.action
    )
    db.add(new_history)
    db.commit()
    return {"message": "History saved successfully"}

@app.post("/recommend", response_model=RecommendationResponse)
async def recommend_music(request: DiaryRequest, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Diary entry cannot be empty.")

    user = current_user
    default_tags = json.loads(user.default_tags_json) if user and user.default_tags_json else []
    # 2. Sentiment Analysis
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

    intent_tags = emotion_data["match"] if request.intent == "match" else emotion_data["shift"]
    random.shuffle(intent_tags)

    tracks = []
    
    emotion_bounds = EMOTION_SPOTIFY_MAP.get(raw_label, EMOTION_SPOTIFY_MAP["LABEL_0"])
    bounds = emotion_bounds["match"] if request.intent == "match" else emotion_bounds["shift"]
    
    min_e = bounds["min_energy"]
    max_e = bounds["max_energy"]
    min_v = bounds["min_valence"]
    max_v = bounds["max_valence"]
    min_d = bounds.get("min_danceability", 0.0)
    max_d = bounds.get("max_danceability", 1.0)
    min_l = bounds.get("min_liveness", 0.0)
    max_l = bounds.get("max_liveness", 1.0)

    track_ids = []
    
    # Hybrid Step A: Generate Candidate List using Spotify API
    async with httpx.AsyncClient() as client:
        spotify_token = None
        if user and user.spotify_access_token:
            spotify_token = user.spotify_access_token
        else:
            # Fallback to Client Credentials flow if they only have YouTube linked
            auth_str = f"{SPOTIFY_CLIENT_ID}:{SPOTIFY_CLIENT_SECRET}"
            b64_auth = base64.b64encode(auth_str.encode()).decode()
            token_res = await client.post("https://accounts.spotify.com/api/token", 
                                          data={"grant_type": "client_credentials"},
                                          headers={"Authorization": f"Basic {b64_auth}", "Content-Type": "application/x-www-form-urlencoded"})
            if token_res.status_code == 200:
                spotify_token = token_res.json().get("access_token")

        if spotify_token:
            fav_artists = json.loads(user.favorite_artists_json) if user and user.favorite_artists_json else []
            headers = {"Authorization": f"Bearer {spotify_token}"}
            
            # Gather up to 150 track IDs by searching Spotify for the user's top artists
            artists_to_search = fav_artists[:5]
            print(f"[RECOMMEND] Generating candidate list using artists: {artists_to_search}")
            
            for artist in artists_to_search:
                try:
                    res = await client.get(
                        "https://api.spotify.com/v1/search", 
                        params={"q": f'artist:"{artist}"', "type": "track", "limit": 25},
                        headers=headers
                    )
                    if res.status_code == 200:
                        items = res.json().get("tracks", {}).get("items", [])
                        found_ids = [t["id"] for t in items]
                        track_ids.extend(found_ids)
                        print(f"  - Found {len(found_ids)} candidate tracks for '{artist}'")
                except Exception as e:
                    print(f"Error fetching from Spotify: {e}")
                    
    # Hybrid Step B: Query local DuckDB 100M Dataset
    db_path = "spotify_features.db"
    try:
        con = duckdb.connect(db_path, read_only=True)
        query = f"""
            SELECT id, name
            FROM tracks
            WHERE valence BETWEEN {min_v} AND {max_v}
              AND energy BETWEEN {min_e} AND {max_e}
              AND danceability BETWEEN {min_d} AND {max_d}
              AND liveness BETWEEN {min_l} AND {max_l}
        """
        
        if track_ids:
            id_list_str = ",".join([f"'{tid}'" for tid in track_ids])
            query += f" AND id IN ({id_list_str})"
            
        query += " LIMIT 5"
        
        print(f"[DEBUG] Running DuckDB Query with track filter: {bool(track_ids)}")
        res_df = con.execute(query).df()
        
        # If no tracks match the exact IDs and constraints, fallback to any matching tracks
        if res_df.empty and track_ids:
            print("[DEBUG] No exact matches found for user's tracks, falling back to global dataset...")
            fallback_query = f"""
                SELECT id, name
                FROM tracks
                WHERE valence BETWEEN {min_v} AND {max_v}
                  AND energy BETWEEN {min_e} AND {max_e}
                  AND danceability BETWEEN {min_d} AND {max_d}
                  AND liveness BETWEEN {min_l} AND {max_l}
                LIMIT 5
            """
            res_df = con.execute(fallback_query).df()

        for _, row in res_df.iterrows():
            tracks.append(Track(
                title=row['name'],
                artist="Spotify Track", 
                url=f"https://open.spotify.com/track/{row['id']}"
            ))
    except Exception as e:
        print(f"Error querying DuckDB: {e}")

    return RecommendationResponse(
        emotion=emotion_name,
        confidence=confidence,
        intent=request.intent,
        tracks=tracks
    )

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


@app.get("/")
def serve_webpage():
    return FileResponse("index.html")

@app.get("/health")
def read_root():
    mode = "Quantized ONNX" if USE_QUANTIZED_MODEL else "Standard PyTorch"
    return {"status": "Model API is running", "mode": mode, "model_path": MODEL_PATH}
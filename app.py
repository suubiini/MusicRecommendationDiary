from fastapi import FastAPI, HTTPException, Depends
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

TOP_TAGS_CACHE = []

USE_QUANTIZED_MODEL = False

load_dotenv()

LASTFM_API_KEY = os.getenv("LASTFM_API_KEY")
if not LASTFM_API_KEY:
    raise ValueError("Missing LASTFM_API_KEY! Please check your .env file.")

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
async def recommend_music(request: DiaryRequest, db: Session = Depends(get_db)):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Diary entry cannot be empty.")

    # 1. Look up user's default tags
    user = db.query(User).filter(User.user_id == request.user_id).first()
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
    
    # Shuffle tags to ensure variety
    random.shuffle(intent_tags)

    tracks = []
    
    fav_artists = json.loads(user.favorite_artists_json) if user and user.favorite_artists_json else []
    fav_genres = json.loads(user.favorite_genres_json) if user and user.favorite_genres_json else []

    # 1. Randomly inject 1-2 favorite tracks into normal suggestions
    if fav_artists or fav_genres:
        fav_pool = []
        if fav_artists:
            artist = random.choice(fav_artists)
            fav_pool.extend(await fetch_lastfm_artist_tracks(artist, limit=50))
        if fav_genres:
            genre = random.choice(fav_genres)
            fav_pool.extend(await fetch_lastfm_tracks(genre, limit=50))
            
        if fav_pool:
            random.shuffle(fav_pool)
            num_to_inject = random.randint(1, 2)
            for t in fav_pool[:num_to_inject]:
                if t.get("url"):
                    artist_name = t["artist"]["name"] if isinstance(t.get("artist"), dict) else t.get("artist", "Unknown")
                    tracks.append(Track(
                        title=t["name"], 
                        artist=artist_name, 
                        url=t["url"]
                    ))

    # 3. INTERSECTION LOGIC with Last.fm
    base_tracks = []
    if default_tags:
        user_base_tag = random.choice(default_tags)
        base_tracks = await fetch_lastfm_tracks(user_base_tag, limit=100)
        base_urls = {t["url"] for t in base_tracks if "url" in t}
        
        # Loop through ALL intent tags until we reach 5 tracks
        for emotion_tag in intent_tags:
            if len(tracks) >= 5:
                break
                
            print(f"\n🔍 [DEBUG] Attempting to find intersection for tag '{user_base_tag}' AND emotion '{emotion_tag}'")
            emotion_tracks = await fetch_lastfm_tracks(emotion_tag, limit=100)
            
            intersection = [t for t in emotion_tracks if t.get("url") in base_urls]
            if intersection:
                random.shuffle(intersection)
                for t in intersection:
                    existing_urls = [existing.url for existing in tracks]
                    if t["url"] not in existing_urls:
                        artist_name = t["artist"]["name"] if isinstance(t.get("artist"), dict) else t.get("artist", "Unknown")
                        tracks.append(Track(
                            title=t["name"], 
                            artist=artist_name, 
                            url=t["url"]
                        ))
                    if len(tracks) >= 5:
                        break

    # 4. SIMILAR TRACKS LOGIC
    # If we found at least 1 track from intersections (or fav injection), use it as a seed to find similar tracks!
    if 0 < len(tracks) < 5:
        print(f"🔍 [DEBUG] Found {len(tracks)} tracks. Using them as seeds to find similar tracks.")
        similar_pool = []
        for seed_track in tracks:
            similar_pool.extend(await fetch_lastfm_similar_tracks(seed_track.artist, seed_track.title, limit=20))
            
        if similar_pool:
            random.shuffle(similar_pool)
            for t in similar_pool:
                existing_urls = [existing.url for existing in tracks]
                if t.get("url") and t["url"] not in existing_urls:
                    artist_name = t["artist"]["name"] if isinstance(t.get("artist"), dict) else t.get("artist", "Unknown")
                    tracks.append(Track(
                        title=t["name"], 
                        artist=artist_name, 
                        url=t["url"]
                    ))
                if len(tracks) >= 5:
                    break

    # 5. FALLBACK LOGIC: If we tried all tags and similar tracks and still don't have 5 tracks
    if len(tracks) < 5:
        print(f"⚠️ [DEBUG] Still only have {len(tracks)} tracks. Falling back to fav artists/genres/default tags.")
        fallback_pool = []
        
        if fav_artists:
            artist = random.choice(fav_artists)
            fallback_pool.extend(await fetch_lastfm_artist_tracks(artist, limit=50))
        if fav_genres:
            genre = random.choice(fav_genres)
            fallback_pool.extend(await fetch_lastfm_tracks(genre, limit=50))
            
        # Prioritize default tag over feeling
        if base_tracks:
            fallback_pool.extend(base_tracks)
        else:
            # If user has no default tags at all, fallback to a random feeling
            fallback_pool.extend(await fetch_lastfm_tracks(random.choice(intent_tags), limit=50))
            
        if fallback_pool:
            random.shuffle(fallback_pool)
            for t in fallback_pool:
                existing_urls = [existing.url for existing in tracks]
                if t.get("url") and t["url"] not in existing_urls:
                    artist_name = t["artist"]["name"] if isinstance(t.get("artist"), dict) else t.get("artist", "Unknown")
                    tracks.append(Track(
                        title=t["name"], 
                        artist=artist_name, 
                        url=t["url"]
                    ))
                if len(tracks) >= 5:
                    break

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
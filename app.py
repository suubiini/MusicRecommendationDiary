from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from database import get_db, User, ListeningHistory
import json
from pydantic import BaseModel
import httpx
import random
import os
import asyncio
from dotenv import load_dotenv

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
        "match": ["angry", "hard rock", "metal", "punk", "rock", "hip hop", "rap", "screamo"],
        "shift": ["chillout", "ambient", "piano", "healing", "calm", "acoustic", "lo-fi"]
    },
    "LABEL_1": {
        "name": "슬픔 (Sadness)",
        "match": ["sad", "melancholy", "sadcore", "cry", "ballad", "emotional", "soul", "indie"],
        "shift": ["happy", "sunshine", "upbeat", "indie pop", "dance", "pop", "fun", "energy"]
    },
    "LABEL_2": {
        "name": "불안 (Anxiety)",
        "match": ["dark ambient", "sad", "anxious", "dark", "creepy", "atmospheric"],
        "shift": ["comfort", "warm", "lo-fi", "acoustic", "healing", "piano", "chill"]
    },
    "LABEL_3": {
        "name": "상처 (Hurt)",
        "match": ["heartbreak", "emotional", "sad", "breakup", "ballad"],
        "shift": ["hopeful", "uplifting", "healing", "feel good", "acoustic"]
    },
    "LABEL_4": {
        "name": "당황 (Embarrassment)",
        "match": ["indie", "alternative", "chaotic", "noise", "experimental"],
        "shift": ["ambient", "focus", "lo-fi", "relax", "chillout", "calm"]
    },
    "LABEL_5": {
        "name": "기쁨 (Joy)",
        "match": ["happy", "upbeat", "feel good", "pop", "dance", "fun", "summer"],
        "shift": ["chill", "acoustic", "calm", "lo-fi", "relaxing"]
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


# Helper 1: Fetch tracks from Last.fm
async def fetch_lastfm_tracks(tag: str, limit: int = 5):
    url = "https://ws.audioscrobbler.com/2.0/"
    params = {
        "method": "tag.gettoptracks",
        "tag": tag,
        "api_key": LASTFM_API_KEY,
        "format": "json",
        "limit": limit
    }
    headers = {"User-Agent": "DiaryMusicRecommender/1.0"}
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            response = await client.get(url, params=params, headers=headers)
            response.raise_for_status()
            data = response.json()
            tracks = []
            if "tracks" in data and "track" in data["tracks"]:
                for t in data["tracks"]["track"]:
                    tracks.append(Track(title=t["name"], artist=t["artist"]["name"], url=t["url"]))
            return tracks
        except Exception as e:
            print(f"Last.fm API Error: {e}")
            return []

# Helper 2: Fetch individual tags for a specific track
async def get_track_tags(client, track_name, artist_name):
    url = "https://ws.audioscrobbler.com/2.0/"
    params = {
        "method": "track.gettoptags",
        "track": track_name,
        "artist": artist_name,
        "api_key": LASTFM_API_KEY,
        "format": "json",
        "autocorrect": 1
    }
    headers = {"User-Agent": "DiaryMusicRecommender/1.0"}
    try:
        response = await client.get(url, params=params, headers=headers)
        data = response.json()
        tags = []
        if "toptags" in data and "tag" in data["toptags"]:
            tag_data = data["toptags"]["tag"]
            if isinstance(tag_data, list):
                tags = [t["name"].lower() for t in tag_data]
            elif isinstance(tag_data, dict):
                tags = [tag_data["name"].lower()]
        return tags
    except Exception:
        return []

@app.get("/api/tags/autocomplete")
async def autocomplete_tags(q: str = ""):
    if not q:
        return {"tags": []}

    url = "https://ws.audioscrobbler.com/2.0/"
    params = {
        "method": "tag.search",
        "tag": q,
        "api_key": LASTFM_API_KEY,
        "format": "json",
        "limit": 10
    }
    headers = {"User-Agent": "DiaryMusicRecommender/1.0"}
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            response = await client.get(url, params=params, headers=headers)
            data = response.json()
            tags = []
            if "results" in data and "tagmatches" in data["results"]:
                tag_list = data["results"]["tagmatches"]["tag"]
                # Last.fm returns a dict if there's only 1 match, or a list if there are multiple
                if isinstance(tag_list, list):
                    tags = [t["name"].lower() for t in tag_list]
                elif isinstance(tag_list, dict):
                    tags = [tag_list["name"].lower()]
            return {"tags": tags}
        except Exception as e:
            print(f"Error fetching tags: {e}")
            return {"tags": []}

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
    chosen_tag = random.choice(intent_tags)

    tracks = []

    # 3. INTERSECTION LOGIC: If user has a default tag (e.g., "k-pop")
    if default_tags:
        user_base_tag = random.choice(default_tags)
        print(f"\n🔍 [DEBUG] Trying to find '{user_base_tag}' tracks that match emotions: {intent_tags}")

        # Fetch 50 popular tracks of the user's default tag
        base_tracks = await fetch_lastfm_tracks(user_base_tag, limit=50)

        if base_tracks:
            # Randomly check 20 of them simultaneously to find emotional overlaps
            candidates = random.sample(base_tracks, min(20, len(base_tracks)))

            async with httpx.AsyncClient(timeout=15.0) as client:
                # return_exceptions=True prevents one failed HTTP call from crashing the whole server
                tasks = [get_track_tags(client, t.title, t.artist) for t in candidates]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for track, track_tags in zip(candidates, results):
                    if isinstance(track_tags, list):
                        overlap = set(track_tags).intersection(set(intent_tags))
                        if overlap:
                            print(f"✅ [DEBUG] Match found! '{track.title}' has overlapping tags: {overlap}")
                            tracks.append(track)
                            if len(tracks) >= 5:
                                break
    # 4. FALLBACK LOGIC: If intersection didn't find enough songs, fill the rest with standard emotion tags
    if len(tracks) < 5:
        print(f"⚠️ [DEBUG] Could only find {len(tracks)} default tag matches. Falling back to global tag: {chosen_tag}")
        fallback_tracks = await fetch_lastfm_tracks(chosen_tag, limit=10)
        for t in fallback_tracks:
            if t.url not in [existing.url for existing in tracks]:
                tracks.append(t)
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
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import httpx
import random
import os
from dotenv import load_dotenv

load_dotenv()

MODEL_PATH = "./model"
LASTFM_API_KEY = os.getenv("LASTFM_API_KEY")

if not LASTFM_API_KEY:
    raise ValueError("Missing LASTFM_API_KEY! Please check your .env file.")

# 1. Define Data Structures
class DiaryRequest(BaseModel):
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

# 2. Emotion to Last.fm Tag Dictionary
# Based on AI Hub 6-class Korean Emotion Corpus mapping
EMOTION_TAG_MAP = {
    "LABEL_0": { # 분노 (Anger)
        "name": "분노 (Anger)",
        "match": ["angry", "hard rock", "metal", "punk"],
        "shift": ["chillout", "ambient", "piano", "healing"] # Calm down
    },
    "LABEL_1": { # 슬픔 (Sadness)
        "name": "슬픔 (Sadness)",
        "match": ["sad", "melancholy", "sadcore", "cry"],
        "shift": ["happy", "sunshine", "upbeat", "indie pop"] # Uplift
    },
    "LABEL_2": { # 불안 (Anxiety)
        "name": "불안 (Anxiety)",
        "match": ["dark ambient", "sad", "anxious"],
        "shift": ["comfort", "warm", "lo-fi", "acoustic"] # Comfort
    },
    "LABEL_3": { # 상처 (Hurt)
        "name": "상처 (Hurt)",
        "match": ["heartbreak", "emotional", "sad"],
        "shift": ["hopeful", "uplifting", "healing"] # Heal
    },
    "LABEL_4": { # 당황 (Embarrassment/Flustered)
        "name": "당황 (Embarrassment)",
        "match": ["indie", "alternative", "chaotic"],
        "shift": ["ambient", "focus", "lo-fi", "relax"] # Focus/Grounding
    },
    "LABEL_5": { # 기쁨 (Joy)
        "name": "기쁨 (Joy)",
        "match": ["happy", "upbeat", "feel good", "pop"],
        "shift": ["chill", "acoustic", "calm", "lo-fi"] # Calm down
    }
}

class TextRequest(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    label: str
    confidence: float
    all_scores: dict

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
    print(f"Loading model from {MODEL_PATH} onto {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval() # Set model to evaluation mode
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")


# Helper Function: Fetch tracks from Last.fm
async def fetch_lastfm_tracks(tag: str, limit: int = 5):
    url = "https://ws.audioscrobbler.com/2.0/"

    params = {
        "method": "tag.gettoptracks",
        "tag": tag,
        "api_key": LASTFM_API_KEY,
        "format": "json",
        "limit": limit
    }
    headers = {
        "User-Agent": "DiaryMusicRecommender/1.0"
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            response = await client.get(url, params=params, headers=headers)
            response.raise_for_status()
            data = response.json()
            tracks = []
            if "tracks" in data and "track" in data["tracks"]:
                for t in data["tracks"]["track"]:
                    tracks.append(Track(
                        title=t["name"],
                        artist=t["artist"]["name"],
                        url=t["url"]
                    ))
            return tracks
        except httpx.HTTPStatusError as e:
            print(f"Last.fm API returned an error: {e.response.status_code}")
            return []  # Return empty list if API fails
        except httpx.RequestError as e:
            print(f"Network error connecting to Last.fm: {e}")
            return []  # Return empty list if connection drops

CUSTOM_LABELS = {
    "LABEL_0": "Anger",
    "LABEL_1": "Sadness",
    "LABEL_2": "LABEL_2",
    "LABEL_3": "LABEL_3",
    "LABEL_4": "Embarrassment",
    "LABEL_5": "Joy"
}


# 4. Main Endpoint
@app.post("/recommend", response_model=RecommendationResponse)
async def recommend_music(request: DiaryRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Diary entry cannot be empty.")

    # --- STEP 1: Sentiment Analysis ---
    inputs = tokenizer(request.text, return_tensors="pt", truncation=True, max_length=512, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = F.softmax(outputs.logits, dim=-1)[0]
    predicted_class_id = torch.argmax(probabilities).item()
    confidence = probabilities[predicted_class_id].item()
    raw_label = model.config.id2label[predicted_class_id]

    # --- STEP 2: Intent Mapping ---
    emotion_data = EMOTION_TAG_MAP.get(raw_label, EMOTION_TAG_MAP["LABEL_0"])
    emotion_name = emotion_data["name"]

    # Pick a random tag from the mapped list based on user intent
    intent_tags = emotion_data["match"] if request.intent == "match" else emotion_data["shift"]
    chosen_tag = random.choice(intent_tags)

    # --- STEP 3: Fetch Music ---
    tracks = await fetch_lastfm_tracks(chosen_tag)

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
        # 1. Tokenize the input text
        # Truncation=True ensures it doesn't exceed your model's 512 max length
        inputs = tokenizer(
            request.text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512,
            padding=True
        ).to(device)

        # 2. Pass the tokens through the ELECTRA model
        with torch.no_grad():
            outputs = model(**inputs)

        # 3. Convert raw model outputs (logits) to probabilities using Softmax
        logits = outputs.logits
        probabilities = F.softmax(logits, dim=-1)[0] # Get probabilities for the first (and only) item in batch

        # 4. Find the highest probability score and its corresponding label ID
        predicted_class_id = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class_id].item()

        # 5. Map the ID back to the label string (e.g., "LABEL_3")
        raw_label = model.config.id2label[predicted_class_id]
        label = CUSTOM_LABELS.get(raw_label, raw_label)

        # Optional: Format all 6 class scores into a dictionary for full transparency
        all_scores = {
            CUSTOM_LABELS.get(model.config.id2label[i], model.config.id2label[i]): float(prob)
            for i, prob in enumerate(probabilities)
        }

        # 6. Return the response
        return SentimentResponse(
            label=label,
            confidence=confidence,
            all_scores=all_scores
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health check endpoint
@app.get("/")
def read_root():
    return {"status": "Model API is running"}
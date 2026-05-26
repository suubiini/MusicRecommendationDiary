# 🎵 AI Diary Music Recommender

Welcome to the backend repository for the AI Diary Music Recommender! This application uses a fine-tuned Korean NLP model (KcELECTRA) to analyze the emotional state of a user's diary entry and curates a customized playlist using the Last.fm API. 

---

## 🧠 How the Recommendation Logic Works

Our music recommendation is not just a simple "happy text = happy song" matching engine. It uses a **Two-Step Cognitive Model** combined with **User Intent**.

### Step 1: Emotion Classification (AI Model)
When a user submits a diary entry, the text is passed through our INT8-quantized KcELECTRA model. The model calculates probabilities and categorizes the text into one of **6 core emotions** (based on the AI Hub Korean Emotion Corpus):
* `기쁨` (Joy)
* `당황` (Embarrassment / Flustered)
* `분노` (Anger)
* `불안` (Anxiety)
* `상처` (Hurt)
* `슬픔` (Sadness)

### Step 2: The "Intent" Layer (The Steering Wheel)
Instead of forcing a mood on the user, we ask them for their **Intent**:
1. **Match (`"match"`)**: The user wants to dive deep and sit with their current feeling.
2. **Shift (`"shift"`)**: The user wants to change their energy and transition to a better/different state.

### Step 3: Last.fm Tag Translation
Based on the Emotion + Intent, the backend selects a specific genre tag to query the Last.fm API. 
* *Example:* If the AI detects **Sadness**, and the user selects **Match**, we fetch Last.fm tracks tagged with `melancholy` or `sadcore`.
* *Example:* If the AI detects **Sadness**, and the user selects **Shift**, we fetch tracks tagged with `sunshine`, `upbeat`, or `indie pop` to lift their mood.

---

## 🔌 API Guide (For Front-End Developers)

**Base URL:** `http://<SERVER_IP>:8000` *(or simply relative paths like `/recommend` if the front-end is hosted on the same server).*

### 1. Get Music Recommendations
**Endpoint:** `POST /recommend`
**Description:** Analyzes diary text, applies user intent, and returns a list of songs.

**Request Body (JSON):**
```json
{
  "text": "오늘 하루 정말 너무 힘들었어. 상사한테 혼나고 비까지 맞아서 우울해.",
  "intent": "shift" 
}
```
*Note: `intent` must be exactly the string `"match"` or `"shift"`.*

**Response (JSON):**
```json
{
  "emotion": "슬픔 (Sadness)",
  "confidence": 0.9452,
  "intent": "shift",
  "tracks": [
    {
      "title": "Walking On Sunshine",
      "artist": "Katrina & The Waves",
      "url": "https://www.last.fm/music/Katrina+&+The+Waves/_/Walking+On+Sunshine"
    },
    {
      "title": "Good Days",
      "artist": "SZA",
      "url": "https://www.last.fm/music/SZA/_/Good+Days"
    }
  ]
}
```
*💡 **Front-end Tip:** This endpoint runs AI inference and makes an external Last.fm API call. It may take 1-3 seconds to respond. Please implement a **loading spinner** on the UI while waiting!*

### 2. Just Analyze Emotion (No Music)
**Endpoint:** `POST /analyze`
**Description:** Use this if you only need the sentiment scores without fetching Last.fm data (e.g., for a statistics dashboard or mood calendar).

**Request Body (JSON):**
```json
{
  "text": "오늘 진짜 최고로 행복한 날이야!"
}
```

**Response (JSON):**
```json
{
  "label": "Joy",
  "confidence": 0.9812,
  "all_scores": {
    "Anger": 0.0012,
    "Sadness": 0.0050,
    "Anxiety": 0.0021,
    "Hurt": 0.0010,
    "Embarrassment": 0.0095,
    "Joy": 0.9812
  }
}
```

### 3. Server Health Check
**Endpoint:** `GET /health`
**Description:** Returns the current status and which model type (Quantized vs PyTorch) the server is currently running.

---

## 🛠️ Project Structure & Local Setup (For Backend/ML Team)

### Folder Structure
```text
project_root/
│
├── .env                    # MUST CREATE THIS: Holds LASTFM_API_KEY
├── app.py                  # Main FastAPI backend
├── index.html              # Vanilla JS/HTML Prototype (served at "/")
│
├── tokenizer/              # Unquantized Tokenizer files
│   ├── tokenizer_config.json
│   └── tokenizer.json (or vocab.txt)
│
└── models/
    ├── fp32/               # Standard heavy PyTorch model
    └── int8/               # Optimum ONNX Quantized model (Cloud Production)
```

### How to run locally
1. Clone the repository.
2. Create a `.env` file in the root directory and add your Last.fm API key:
   ```env
   LASTFM_API_KEY=your_key_here
   ```
3. Install dependencies:
   ```bash
   pip install fastapi uvicorn pydantic transformers optimum[onnxruntime] torch httpx python-dotenv
   ```
4. Start the server:
   ```bash
   uvicorn app:app --reload
   ```
5. Open `http://127.0.0.1:8000` in your browser to view the test prototype UI, or `http://127.0.0.1:8000/docs` to view the interactive API Swagger documentation.

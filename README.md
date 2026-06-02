# 🎵 AI Diary Music Recommender

Welcome to the **AI Diary Music Recommender**! This application is a highly advanced, self-hosted music recommendation engine. It combines state-of-the-art NLP emotion analysis with a massive local DuckDB audio feature dataset and asynchronous global caching to give users personalized music recommendations based on their diary entries and favorite artists.

---

## 🧠 How the Recommendation Algorithm Works (In Detail)

The engine goes far beyond simple genre matching. It uses a sophisticated **Hybrid Pipeline** combining user preferences, NLP emotion classification, Spotify Audio Features, and temperature-based probability distributions.

### Phase 1: The Global Background Cache (Bootstrapping)
To provide instant recommendations without hitting API rate limits, the system pre-caches tracks in the background using a highly optimized pipeline:
1. **Source Discovery**: Users provide their music taste by linking their Spotify/YouTube accounts, uploading a Google Takeout history file, or simply typing in their favorite genres/artists.
2. **Auto-Expansion**: If a user inputs a genre (e.g., "Kpop"), the server automatically queries Last.fm to resolve it into the top 20 most popular artists for that genre.
3. **Spotify Scraping**: A background worker uses unofficial Spotify endpoints (`spotapi`) to fetch up to 300 tracks for every newly discovered artist. 
4. **Deep Cuts (Last.fm)**: A sample of these tracks is sent to Last.fm to find "Similar Tracks", injecting variety and deep cuts into the pool.
5. **Local Audio Feature Enrichment**: The thousands of collected track IDs are batched and queried against a massive **local 12GB DuckDB database** (`spotify_features.db`) to extract precise mathematical audio features: `Valence` (Positivity), `Energy`, and `Popularity`.
6. **Global Deduplication**: The enriched tracks are saved into a unified `GlobalTrackCache` SQLite database, ensuring that if multiple users love the same popular artist, the server only ever queries and stores the heavy audio feature data once.

### Phase 2: NLP Emotion Analysis
When a user submits a diary entry, the text is processed by a local INT8-quantized **KcELECTRA** NLP model. 
- The AI calculates probabilities and categorizes the text into one of **6 core emotions**: `Joy`, `Embarrassment`, `Anger`, `Anxiety`, `Hurt`, or `Sadness`.

### Phase 3: The "Intent" Layer & Target Mapping
Instead of assuming the user wants to listen to sad songs when they are sad, the engine asks for their **Intent**:
1. **Match**: The user wants to dive deep and sit with their current feeling.
2. **Shift**: The user wants to change their energy and transition to a better/different state.

The system then maps the resulting Emotion + Intent to a precise mathematical target range of **Valence (0.0 to 1.0)** and **Energy (0.0 to 1.0)**.
* *Example:* If the AI detects **Sadness**, and the user selects **Shift**, the system searches for tracks with `Valence > 0.6` and `Energy > 0.5` to lift their mood.

### Phase 4: Fast Python-side Filtering & Temperature
1. The server pulls all tracks by the user's specific favorite artists from the `GlobalTrackCache`.
2. It rapidly filters out any tracks that do not mathematically fit the target Valence/Energy ranges.
3. Finally, it applies the user's **Temperature** setting using a custom probability weight function based on the track's `Popularity`. 
   - **Low Temperature:** Heavily biases the random selection toward mainstream, popular hits.
   - **High Temperature (e.g. 2.0):** Completely flattens the popularity curve (`ORDER BY RANDOM()`), giving undiscovered indie tracks the exact same probability of being recommended as global mega-hits.

---

## 🔌 API Guide (For Front-End Developers)

**Base URL:** `http://<SERVER_IP>:8000`

### 1. Get Music Recommendations
**Endpoint:** `POST /recommend`
**Description:** Analyzes diary text, applies user intent, queries the global cache, and returns tracks.

**Request Body (JSON):**
```json
{
  "user_id": "user123",
  "text": "오늘 하루 정말 너무 힘들었어. 상사한테 혼나고 비까지 맞아서 우울해.",
  "intent": "shift",
  "temperature": 1.0
}
```

### 2. User Onboarding & Auto-Expansion
**Endpoint:** `POST /api/users/onboard`
**Description:** Saves a user's favorite artists/genres and automatically kicks off the background cache builder. If genres are provided, it auto-expands them into top artists.

### 3. Google Takeout Upload
**Endpoint:** `POST /api/users/upload-takeout`
**Description:** Parses a Google Takeout JSON history file, extracts unique artists, and silently builds the track cache in the background.

### 4. Database Exploration Script
A helper script is included to let developers monitor the health of the background caching engine.
Run `python explore_db.py` to see total users, total unique tracks globally cached, and top 5 energy/popularity tracks. Use `--interactive` to drop into a SQLAlchemy shell.

---

## 🛠️ Project Structure & Setup

### Requirements
- Python 3.10+
- The 12GB `spotify_features.db` DuckDB file placed in the root directory.
- A `.env` file with `LASTFM_API_KEY`.

### Running Locally
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://127.0.0.1:8000` to view the UI.

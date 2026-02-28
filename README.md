# 🎮 Game Win Predictor — ML Model + REST API

A Machine Learning project that predicts whether a player will **WIN or LOSE** a match based on their in-game performance statistics. Built with scikit-learn, served via Flask, and containerized with Docker.

---

## 📊 Project Overview

| Item | Detail |
|------|--------|
| **Problem Type** | Binary Classification (Win / Lose) |
| **ML Algorithm** | Random Forest Classifier |
| **Model Accuracy** | **85%** |
| **Dataset** | 5,000 synthetic FPS/Battle Royale match records |
| **Framework** | Flask REST API |
| **Container** | Docker |

---

## 🧠 Features Used for Prediction

| Feature | Description |
|---------|-------------|
| `kills` | Number of eliminations |
| `deaths` | Number of times eliminated |
| `assists` | Assisted kills |
| `headshot_pct` | Headshot percentage (0.0 – 1.0) |
| `damage_dealt` | Total damage dealt |
| `damage_taken` | Total damage received |
| `match_time` | Duration of match (minutes) |
| `accuracy` | Shot accuracy (0.0 – 1.0) |
| `healing_done` | Total HP healed |

---

## 🚀 Quick Start

### Option 1: Run Locally

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/game-win-predictor.git
cd game-win-predictor

# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model.py

# Start the API
python app.py
```

### Option 2: Run with Docker

```bash
# Pull from Docker Hub
docker pull YOUR_DOCKERHUB_USERNAME/game-win-predictor:latest

# Run the container
docker run -p 5000:5000 YOUR_DOCKERHUB_USERNAME/game-win-predictor:latest
```

### Option 3: Docker Compose

```bash
docker-compose up --build
```

---

## 🔌 API Endpoints

### `GET /` — Welcome & Usage Info
```bash
curl http://localhost:5000/
```

### `GET /health` — Health Check
```bash
curl http://localhost:5000/health
# Response: {"model_loaded": true, "status": "healthy"}
```

### `POST /predict` — Predict Win/Loss

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "kills": 12,
    "deaths": 2,
    "assists": 6,
    "headshot_pct": 0.55,
    "damage_dealt": 2400.0,
    "damage_taken": 450.0,
    "match_time": 22.5,
    "accuracy": 0.58,
    "healing_done": 200.0
  }'
```

**Response:**
```json
{
  "prediction": "WIN 🏆",
  "win_prob_%": 94.0,
  "lose_prob_%": 6.0,
  "kda_ratio": 9.0,
  "input_stats": { ... }
}
```

---

## 🐳 Docker Setup

### Build the Image
```bash
docker build -t game-win-predictor .
```

### Run the Container
```bash
docker run -d -p 5000:5000 --name game_predictor game-win-predictor
```

### Push to Docker Hub
```bash
docker tag game-win-predictor YOUR_DOCKERHUB_USERNAME/game-win-predictor:latest
docker push YOUR_DOCKERHUB_USERNAME/game-win-predictor:latest
```

---

## 📁 Project Structure

```
game-win-predictor/
├── app.py              # Flask REST API
├── train_model.py      # Model training script
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker image definition
├── docker-compose.yml  # Docker Compose config
├── .gitignore
├── README.md
├── data/
│   └── gaming_data.csv # Generated dataset (5000 rows)
└── model/
    ├── game_predictor.pkl  # Trained Random Forest model
    └── scaler.pkl          # StandardScaler
```

---

## 📈 Model Performance

```
Accuracy: 85%

              precision  recall  f1-score
        Lose     0.86    0.83     0.85
         Win     0.84    0.87     0.85

Top Features by Importance:
  kills           39.3%
  damage_dealt    17.6%
  headshot_pct    11.8%
  deaths           8.3%
  damage_taken     7.7%
```

---

## 🛠️ Tech Stack

- **Python 3.11**
- **scikit-learn** — ML model
- **pandas / numpy** — Data processing
- **Flask** — REST API
- **joblib** — Model serialization
- **Docker** — Containerization

---

## 👤 Author

**Sid** — M.Tech AI/ML Student  
GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)  
Docker Hub: [YOUR_DOCKERHUB_USERNAME](https://hub.docker.com/u/YOUR_DOCKERHUB_USERNAME)

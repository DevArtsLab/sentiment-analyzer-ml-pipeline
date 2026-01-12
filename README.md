# ML Pipeline Demo

A portfolio project demonstrating **ML pipelines**, **model deployment**, and **CDN integration** (CloudFront & Akamai).

## Features

- ✅ **ML Pipeline**: Data preprocessing, model training, evaluation, serialization
- ✅ **Model Deployment**: FastAPI REST API for real-time inference
- ✅ **CDN Configuration**: Production-ready configs for Akamai and CloudFront
- ✅ **Monitoring**: Health checks, metrics logging, request tracing

## Quick Start

### 1. Setup Environment

```bash
cd ml-pipeline-demo
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the Model

```bash
cd src
python pipeline.py
```

### 3. Launch the Streamlit UI (Recommended)

```bash
cd src
streamlit run app.py
```

Opens at `http://localhost:8501` with:
- 🎯 Beautiful gradient UI
- 📊 Real-time sentiment analysis
- 📈 Analysis history tracking
- 🎲 Quick example buttons

Output:
```
ML Pipeline Demo: Sentiment Classification
==========================================
Loaded 200 samples
Training Metrics:
  Accuracy:  0.9750
  Precision: 0.9756
  Recall:    0.9750
  F1 Score:  0.9750
Model saved to: models/v1
```

### 3. Start the API Server

```bash
python server.py
```

Server runs at `http://localhost:8000`

### 4. Test Predictions

```bash
# Health check
curl http://localhost:8000/api/v1/health

# Make prediction
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["This product is amazing!", "Terrible experience."]}'
```

## Project Structure

```
ml-pipeline-demo/
├── src/
│   ├── app.py           # Streamlit UI (recommended)
│   ├── pipeline.py      # ML pipeline (preprocessing, training, evaluation)
│   └── server.py        # FastAPI model deployment server
├── config/
│   ├── akamai.json      # Akamai Property Manager config
│   ├── cloudfront.json  # AWS CloudFront distribution config
│   └── cdn-setup.md     # CDN setup guide
├── models/              # Trained model artifacts
├── static/              # Static assets (served via CDN)
└── requirements.txt
```

## ML Pipeline Components

### 1. Data Preprocessing
```python
# TF-IDF vectorization with n-grams
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)
```

### 2. Model Training
```python
# Logistic Regression with balanced classes
model = LogisticRegression(
    C=1.0,
    max_iter=1000,
    class_weight='balanced'
)
```

### 3. Evaluation Metrics
- Accuracy, Precision, Recall, F1 Score
- Classification report with per-class metrics

### 4. Model Serialization
- `model.joblib`: Trained classifier
- `vectorizer.joblib`: Fitted TF-IDF vectorizer
- `metadata.json`: Training metrics and hyperparameters

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/api/v1/health` | GET | Health check with model metrics |
| `/api/v1/predict` | POST | Single/batch predictions |
| `/docs` | GET | Interactive API documentation |

## CDN Integration

See [config/cdn-setup.md](config/cdn-setup.md) for detailed setup instructions.

### Cache Strategy
- **Static assets**: 1 year TTL, immutable
- **API endpoints**: No caching, pass-through
- **Model files**: 7 day TTL, version-keyed

### Supported CDNs
- **Akamai**: Enterprise-grade, 4000+ edge locations
- **AWS CloudFront**: AWS-native, pay-as-you-go

## Skills Demonstrated

| Skill | Implementation |
|-------|----------------|
| ML Pipelines | `pipeline.py` - preprocessing, training, evaluation |
| Model Deployment | `server.py` - FastAPI with health checks |
| Model Monitoring | Metrics logging, version tracking |
| CDN (Akamai) | `config/akamai.json` - Property Manager rules |
| CDN (CloudFront) | `config/cloudfront.json` - Distribution config |

## License

MIT

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.finbert_model import FinBERTSentiment, MODEL_NAME

# Tracks requests by the caller's IP address.
limiter = Limiter(key_func=get_remote_address)

# Holds the loaded FinBERT model while the server is running.
finbert: FinBERTSentiment | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the server starts up and once when it shuts down."""
    global finbert
    print(f"Loading model: {MODEL_NAME}...")
    finbert = FinBERTSentiment()
    print("Model loaded successfully.")
    yield
    finbert = None


app = FastAPI(
    title="Financial News Sentiment API",
    description="v2 API powered by ProsusAI/finbert for financial headline sentiment analysis.",
    version="2.0.0",
    lifespan=lifespan,
)

# Attach the rate limiter to the FastAPI app.
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Financial news headline or sentence to analyze.")


@app.get("/health")
def health_check():
    """Tells you (and uptime monitors) if the API is running and the model is ready."""
    return {
        "status": "ok",
        "model_loaded": finbert is not None,
        "model": MODEL_NAME,
    }


@app.post("/predict")
@limiter.limit("20/minute")
def predict_sentiment(request: Request, payload: SentimentRequest):
    """Takes a financial headline and returns sentiment, confidence, and scores."""
    if finbert is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    return finbert.predict(payload.text)
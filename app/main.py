from contextlib import asynccontextmanager
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/sentiment_baseline.joblib")


class HeadlineRequest(BaseModel):
    headline: str = Field(..., min_length=1, description="Financial news headline")


class PredictionResponse(BaseModel):
    headline: str
    sentiment: str
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}")
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(
    title="Financial News Sentiment API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, object]:
    model = getattr(app.state, "model", None)
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: HeadlineRequest) -> PredictionResponse:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    text = payload.headline.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Headline cannot be blank")

    pred = str(model.predict([text])[0])
    probs = model.predict_proba([text])[0]
    classes = [str(c) for c in model.classes_]
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}

    return PredictionResponse(
        headline=text,
        sentiment=pred,
        probabilities=prob_map,
    )
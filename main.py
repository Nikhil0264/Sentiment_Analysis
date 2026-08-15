from contextlib import asynccontextmanager
from pathlib import Path
import pickle
import re
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "Artifacts"
STATIC_DIR = BASE_DIR / "static"

MODEL_PATH = ARTIFACTS_DIR / "BIGRU_model.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.pkl"

# These values must match the preprocessing and label order used during training.
MAX_SEQUENCE_LENGTH = 50
EMOTION_LABELS = ("sadness", "joy", "love", "anger", "fear", "surprise")

# Assets are populated once when the API starts and released when it stops.
loaded_assets: dict[str, Any] = {}


def preprocess_text(text: str) -> str:
    """Normalize text in the same form expected by the trained tokenizer."""
    normalized_text = text.lower()
    normalized_text = re.sub(r"'", "", normalized_text)
    normalized_text = re.sub(r"[^a-z0-9\s]", " ", normalized_text)
    return re.sub(r"\s+", " ", normalized_text).strip()


class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="The sentence to analyze")


class PredictionResponse(BaseModel):
    text: str
    predicted_emotion: str
    confidence: float
    all_probabilities: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


def validate_required_artifacts() -> None:
    """Fail fast with a useful error when a deployment is missing model files."""
    missing_files = [path for path in (MODEL_PATH, TOKENIZER_PATH) if not path.is_file()]
    if missing_files:
        missing_paths = ", ".join(str(path) for path in missing_files)
        raise RuntimeError(f"Required model artifact(s) not found: {missing_paths}")


def load_model_assets() -> None:
    """Load the model and its tokenizer once for all incoming requests."""
    validate_required_artifacts()
    loaded_assets["model"] = load_model(MODEL_PATH)

    with TOKENIZER_PATH.open("rb") as tokenizer_file:
        loaded_assets["tokenizer"] = pickle.load(tokenizer_file)


def get_model_assets() -> tuple[Any, Any]:
    """Return initialized assets or provide a service-level error during startup."""
    model = loaded_assets.get("model")
    tokenizer = loaded_assets.get("tokenizer")
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model or tokenizer is not loaded")
    return model, tokenizer


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model_assets()
    try:
        yield
    finally:
        loaded_assets.clear()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "static.html")


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(status="server is running", model_loaded=bool(loaded_assets))


@app.post("/predict", response_model=PredictionResponse)
def predict_emotion(input_data: TextInput) -> PredictionResponse:
    model, tokenizer = get_model_assets()

    normalized_text = preprocess_text(input_data.text)
    tokenized_text = tokenizer.texts_to_sequences([normalized_text])
    padded_text = pad_sequences(
        tokenized_text,
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="post",
        truncating="post",
    )
    probabilities = model.predict(padded_text, verbose=0)[0]

    if len(probabilities) != len(EMOTION_LABELS):
        raise RuntimeError("Model output does not match the configured emotion labels")

    top_emotion_index = int(probabilities.argmax())
    all_probabilities = {
        label: float(probability)
        for label, probability in zip(EMOTION_LABELS, probabilities)
    }

    return PredictionResponse(
        text=input_data.text,
        predicted_emotion=EMOTION_LABELS[top_emotion_index],
        confidence=float(probabilities[top_emotion_index]),
        all_probabilities=all_probabilities,
    )

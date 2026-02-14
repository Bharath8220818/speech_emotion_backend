from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import io
import base64
from .predict import predict_emotion
from .spectrogram import generate_spectrogram_base64

app = FastAPI(title="Speech Emotion Recognition API")

# Add CORS for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"status": "backend is running"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Main endpoint following the user's requested format.
    Returns emotion prediction and spectrogram image.
    """
    return await predict_emotion(file)

@app.post("/spectrogram/")
async def spectrogram(file: UploadFile = File(...)):
    """
    Generate and return spectrogram visualization as base64 image.
    """
    try:
        audio_data = await file.read()
        spectrogram_base64 = generate_spectrogram_base64(audio_data)
        return {
            "spectrogram": spectrogram_base64,
            "format": "data:image/png;base64"
        }
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": f"Failed to generate spectrogram: {str(e)}"}
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

from pydantic import BaseModel
from typing import List, Dict

class PredictionResponse(BaseModel):
    emotion: str
    confidence: float
    probabilities: Dict[str, float]

class ErrorResponse(BaseModel):
    detail: str

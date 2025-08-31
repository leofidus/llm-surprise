from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass

class AnalysisRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Text to analyze")
    options: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Analysis options")

class TokenAlternative(BaseModel):
    token: str
    token_id: int
    probability: float

class TokenResult(BaseModel):
    token: str
    token_id: int
    logprob: float
    probability: float
    surprise: float
    position: int
    alternatives: List[TokenAlternative] = Field(default_factory=list)

class PerformanceMetrics(BaseModel):
    analysis_time_ms: float
    cache_hit: bool
    forward_passes_saved: int
    tokens_per_second: float
    gpu_acceleration: bool

class AnalysisResponse(BaseModel):
    tokens: List[TokenResult]
    performance: PerformanceMetrics
    text_length: int
    model_name: str

class ModelInfo(BaseModel):
    name: str
    parameters: int
    device: str
    memory_usage_gb: Optional[float]
    loaded: bool

class HealthResponse(BaseModel):
    status: str
    model: ModelInfo
    cache_stats: Dict[str, Any]

class ErrorResponse(BaseModel):
    error: str
    details: Optional[str] = None
    error_type: str = "analysis_error"

# Model management models
class AvailableModel(BaseModel):
    name: str
    size: str
    memory_gb: float
    description: str
    is_current: bool
    is_loaded: bool

class ModelsResponse(BaseModel):
    models: Dict[str, AvailableModel]
    current_model: str

class SwitchModelRequest(BaseModel):
    model_name: str = Field(..., description="Name of the model to switch to")
    use_gpu: bool = Field(default=True, description="Whether to use GPU acceleration")

class SwitchModelResponse(BaseModel):
    success: bool
    message: str
    new_model: Optional[ModelInfo] = None
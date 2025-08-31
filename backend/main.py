from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
import json
import asyncio
from typing import List

from models import (
    AnalysisRequest, AnalysisResponse, HealthResponse, ErrorResponse,
    ModelInfo, ModelsResponse, AvailableModel, SwitchModelRequest, SwitchModelResponse
)
from analyzer_service import analyzer_service

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Startup and shutdown event handler
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting LLM Surprise UI Backend...")
    logger.info("Server is ready. Model will be loaded on first request.")
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")

app = FastAPI(
    title="LLM Surprise UI API",
    description="High-performance token surprise analysis API",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information."""
    return {
        "message": "LLM Surprise UI API",
        "version": "1.0.0",
        "endpoints": {
            "analyze": "/analyze",
            "health": "/health"
        }
    }

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_text(request: AnalysisRequest):
    """Analyze text for token surprise scores."""
    try:
        logger.info(f"Analyzing text: '{request.text[:50]}{'...' if len(request.text) > 50 else ''}'")
        
        # Load model if not already loaded
        if not analyzer_service.model_loaded:
            logger.info("Model not loaded, loading default model...")
            success = analyzer_service.load_model(model_name=None, use_gpu=True)
            
            if not success:
                logger.warning("GPU model loading failed, trying CPU...")
                success = analyzer_service.load_model(model_name=None, use_gpu=False)
            
            if not success:
                raise HTTPException(
                    status_code=503,
                    detail="Failed to load model. Please check server logs."
                )
        
        # Perform analysis
        result = analyzer_service.analyze_text(
            request.text,
            show_progress=False  # Don't show progress in API mode
        )
        
        logger.info(f"Analysis completed: {len(result.tokens)} tokens, {result.performance.analysis_time_ms:.1f}ms")
        return result
        
    except RuntimeError as e:
        logger.error(f"Runtime error during analysis: {e}")
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error during analysis: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Get server health and model status."""
    try:
        model_info = analyzer_service.get_model_info()
        cache_stats = analyzer_service.get_cache_stats()
        
        status = "healthy" if analyzer_service.model_loaded else "unhealthy"
        
        return HealthResponse(
            status=status,
            model=model_info,
            cache_stats=cache_stats
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")

@app.delete("/cache")
async def clear_cache():
    """Clear the analysis cache."""
    try:
        analyzer_service.clear_cache()
        return {"message": "Cache cleared successfully"}
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear cache")

@app.get("/models", response_model=ModelsResponse)
async def get_available_models():
    """Get list of available models."""
    try:
        available_models = analyzer_service.get_available_models()
        models_dict = {}
        
        for model_name, config in available_models.items():
            models_dict[model_name] = AvailableModel(
                name=model_name,
                size=config["size"],
                memory_gb=config["memory_gb"],
                description=config["description"],
                is_current=config["is_current"],
                is_loaded=config["is_loaded"]
            )
        
        return ModelsResponse(
            models=models_dict,
            current_model=analyzer_service.get_current_model_name()
        )
    except Exception as e:
        logger.error(f"Failed to get available models: {e}")
        raise HTTPException(status_code=500, detail="Failed to get available models")

@app.post("/models/switch", response_model=SwitchModelResponse)
async def switch_model(request: SwitchModelRequest):
    """Switch to a different model."""
    try:
        logger.info(f"Switching to model: {request.model_name}")
        
        success = analyzer_service.switch_model(request.model_name, request.use_gpu)
        
        if success:
            new_model_info = analyzer_service.get_model_info()
            return SwitchModelResponse(
                success=True,
                message=f"Successfully switched to {request.model_name}",
                new_model=new_model_info
            )
        else:
            return SwitchModelResponse(
                success=False,
                message=f"Failed to switch to {request.model_name}. Check server logs for details.",
                new_model=None
            )
    except Exception as e:
        logger.error(f"Error switching model: {e}")
        raise HTTPException(status_code=500, detail=f"Error switching model: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )
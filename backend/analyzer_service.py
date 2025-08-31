import sys
import os
import time
import logging
from typing import List, Optional, Dict, Any
from dataclasses import asdict

# Add proof_of_concept to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'proof_of_concept'))

try:
    from token_surprise_analyzer import OptimizedTransformersAnalyzer, TokenAnalysis
except ImportError as e:
    logging.error(f"Failed to import analyzer: {e}")
    raise

from models import TokenResult, TokenAlternative, PerformanceMetrics, AnalysisResponse, ModelInfo

class AnalyzerService:
    def __init__(self):
        # Available models with their configurations
        self.available_models = {
            "Qwen/Qwen2.5-1.5B": {"size": "1.5B", "memory_gb": 3.0, "description": "Fast and efficient general-purpose model"},
            "Qwen/Qwen2.5-0.5B": {"size": "0.5B", "memory_gb": 1.5, "description": "Ultra-fast lightweight model"},
            "Qwen/Qwen2.5-3B": {"size": "3B", "memory_gb": 6.0, "description": "High-quality model with better accuracy"},
            "microsoft/DialoGPT-medium": {"size": "117M", "memory_gb": 0.5, "description": "Conversation-focused model"},
            "distilgpt2": {"size": "82M", "memory_gb": 0.3, "description": "Very fast distilled GPT-2"}
        }
        
        # Model management
        self.current_model_name = "Qwen/Qwen2.5-1.5B"  # Default model
        self.analyzer = None
        self.model_loaded = False
        self.model_info = ModelInfo(
            name=self.current_model_name,
            parameters=0,
            device="unknown",
            memory_usage_gb=None,
            loaded=False
        )
        
    def load_model(self, model_name: Optional[str] = None, use_gpu: bool = True) -> bool:
        """Load the specified model and update service state."""
        if model_name:
            self.current_model_name = model_name
        
        try:
            # Unload current model if exists
            if self.analyzer:
                del self.analyzer
                self.analyzer = None
                self.model_loaded = False
            
            # Initialize new analyzer
            self.analyzer = OptimizedTransformersAnalyzer(self.current_model_name)
            success = self.analyzer.load_model(use_gpu)
            
            if success:
                self.model_loaded = True
                # Update model info
                if self.analyzer.model:
                    param_count = sum(p.numel() for p in self.analyzer.model.parameters())
                    model_config = self.available_models.get(self.current_model_name, {})
                    
                    self.model_info = ModelInfo(
                        name=self.analyzer.model_name,
                        parameters=param_count,
                        device=str(self.analyzer.device),
                        memory_usage_gb=model_config.get("memory_gb") if use_gpu else None,
                        loaded=True
                    )
                    logging.info(f"Successfully loaded model: {self.current_model_name}")
            return success
        except Exception as e:
            logging.error(f"Failed to load model {self.current_model_name}: {e}")
            self.model_loaded = False
            return False
    
    def analyze_text(self, text: str, show_progress: bool = False) -> AnalysisResponse:
        """Analyze text and return structured response."""
        if not self.model_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        start_time = time.time()
        
        # Get analysis from core analyzer
        token_analyses = self.analyzer.analyze_text_single_pass(text, show_progress=show_progress)
        
        analysis_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Convert to API models
        tokens = []
        for analysis in token_analyses:
            alternatives = [
                TokenAlternative(
                    token=alt[0],
                    token_id=alt[1], 
                    probability=alt[2]
                )
                for alt in analysis.alternatives
            ]
            
            token_result = TokenResult(
                token=analysis.token,
                token_id=analysis.token_id,
                logprob=analysis.logprob,
                probability=analysis.probability,
                surprise=analysis.surprise,
                position=analysis.position,
                alternatives=alternatives
            )
            tokens.append(token_result)
        
        # Calculate performance metrics
        cache_hit = text in self.analyzer.sequence_cache and len(token_analyses) > 0
        forward_passes_saved = len(tokens) - 1 if len(tokens) > 1 else 0
        tokens_per_second = len(tokens) / (analysis_time / 1000) if analysis_time > 0 else 0
        
        performance = PerformanceMetrics(
            analysis_time_ms=analysis_time,
            cache_hit=cache_hit,
            forward_passes_saved=forward_passes_saved,
            tokens_per_second=tokens_per_second,
            gpu_acceleration=str(self.analyzer.device) != "cpu"
        )
        
        return AnalysisResponse(
            tokens=tokens,
            performance=performance,
            text_length=len(text),
            model_name=self.analyzer.model_name
        )
    
    def get_model_info(self) -> ModelInfo:
        """Get current model information."""
        return self.model_info
    
    def get_cache_stats(self) -> dict:
        """Get cache statistics."""
        if not self.analyzer:
            return {
                "sequence_cache_size": 0,
                "total_analyses": 0,
                "cache_hits": 0,
                "total_tokens_analyzed": 0,
                "forward_passes_saved": 0
            }
        
        return {
            "sequence_cache_size": len(self.analyzer.sequence_cache),
            "total_analyses": self.analyzer.stats["single_pass_analyses"],
            "cache_hits": self.analyzer.stats["cache_hits"],
            "total_tokens_analyzed": self.analyzer.stats["total_tokens_analyzed"],
            "forward_passes_saved": self.analyzer.stats["forward_passes_saved"]
        }
    
    def clear_cache(self):
        """Clear analyzer cache."""
        if self.analyzer:
            self.analyzer.clear_cache()
    
    def get_available_models(self) -> Dict[str, Any]:
        """Get list of available models with their configurations."""
        return {
            model_name: {
                **config,
                "is_current": model_name == self.current_model_name,
                "is_loaded": model_name == self.current_model_name and self.model_loaded
            }
            for model_name, config in self.available_models.items()
        }
    
    def switch_model(self, model_name: str, use_gpu: bool = True) -> bool:
        """Switch to a different model."""
        if model_name not in self.available_models:
            logging.error(f"Model {model_name} not in available models")
            return False
        
        if model_name == self.current_model_name and self.model_loaded:
            logging.info(f"Model {model_name} is already loaded")
            return True
        
        logging.info(f"Switching from {self.current_model_name} to {model_name}")
        return self.load_model(model_name, use_gpu)
    
    def get_current_model_name(self) -> str:
        """Get the currently selected model name."""
        return self.current_model_name

# Global analyzer instance
analyzer_service = AnalyzerService()
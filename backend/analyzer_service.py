import sys
import os
import time
import logging
from typing import List, Optional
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
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B"):
        self.analyzer = OptimizedTransformersAnalyzer(model_name)
        self.model_loaded = False
        self.model_info = ModelInfo(
            name=model_name,
            parameters=0,
            device="unknown",
            memory_usage_gb=None,
            loaded=False
        )
        
    def load_model(self, use_gpu: bool = True) -> bool:
        """Load the model and update service state."""
        try:
            success = self.analyzer.load_model(use_gpu)
            if success:
                self.model_loaded = True
                # Update model info
                if self.analyzer.model:
                    param_count = sum(p.numel() for p in self.analyzer.model.parameters())
                    self.model_info = ModelInfo(
                        name=self.analyzer.model_name,
                        parameters=param_count,
                        device=str(self.analyzer.device),
                        memory_usage_gb=3.0 if use_gpu else None,  # Approximate for Qwen2.5-1.5B
                        loaded=True
                    )
            return success
        except Exception as e:
            logging.error(f"Failed to load model: {e}")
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
        return {
            "sequence_cache_size": len(self.analyzer.sequence_cache),
            "total_analyses": self.analyzer.stats["single_pass_analyses"],
            "cache_hits": self.analyzer.stats["cache_hits"],
            "total_tokens_analyzed": self.analyzer.stats["total_tokens_analyzed"],
            "forward_passes_saved": self.analyzer.stats["forward_passes_saved"]
        }
    
    def clear_cache(self):
        """Clear analyzer cache."""
        self.analyzer.clear_cache()

# Global analyzer instance
analyzer_service = AnalyzerService()
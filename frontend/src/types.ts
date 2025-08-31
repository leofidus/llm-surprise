export interface TokenAlternative {
  token: string;
  token_id: number;
  probability: number;
}

export interface TokenResult {
  token: string;
  token_id: number;
  logprob: number;
  probability: number;
  surprise: number;
  position: number;
  alternatives: TokenAlternative[];
}

export interface PerformanceMetrics {
  analysis_time_ms: number;
  cache_hit: boolean;
  forward_passes_saved: number;
  tokens_per_second: number;
  gpu_acceleration: boolean;
}

export interface AnalysisResponse {
  tokens: TokenResult[];
  performance: PerformanceMetrics;
  text_length: number;
  model_name: string;
}

export interface ModelInfo {
  name: string;
  parameters: number;
  device: string;
  memory_usage_gb?: number;
  loaded: boolean;
}

export interface HealthResponse {
  status: string;
  model: ModelInfo;
  cache_stats: {
    sequence_cache_size: number;
    total_analyses: number;
    cache_hits: number;
    total_tokens_analyzed: number;
    forward_passes_saved: number;
  };
}

export interface AnalysisRequest {
  text: string;
  options?: Record<string, any>;
}

// Model management types
export interface AvailableModel {
  name: string;
  size: string;
  memory_gb: number;
  description: string;
  is_current: boolean;
  is_loaded: boolean;
}

export interface ModelsResponse {
  models: Record<string, AvailableModel>;
  current_model: string;
}

export interface SwitchModelRequest {
  model_name: string;
  use_gpu?: boolean;
}

export interface SwitchModelResponse {
  success: boolean;
  message: string;
  new_model?: ModelInfo;
}
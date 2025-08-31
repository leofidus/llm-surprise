import { 
  AnalysisRequest, 
  AnalysisResponse, 
  HealthResponse, 
  ModelsResponse, 
  SwitchModelRequest, 
  SwitchModelResponse 
} from '../types';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://127.0.0.1:8000';

export class APIError extends Error {
  constructor(public status: number, message: string, public details?: string) {
    super(message);
    this.name = 'APIError';
  }
}

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let errorMessage = `HTTP ${response.status}`;
    let errorDetails: string | undefined;
    
    try {
      const errorData = await response.json();
      errorMessage = errorData.error || errorMessage;
      errorDetails = errorData.details;
    } catch {
      // If we can't parse the error response, use the status text
      errorMessage = response.statusText || errorMessage;
    }
    
    throw new APIError(response.status, errorMessage, errorDetails);
  }
  
  return response.json();
}

export const api = {
  /**
   * Analyze text for token surprises
   */
  async analyzeText(request: AnalysisRequest): Promise<AnalysisResponse> {
    const response = await fetch(`${API_BASE_URL}/analyze`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(request),
    });
    
    return handleResponse<AnalysisResponse>(response);
  },

  /**
   * Get server health status
   */
  async getHealth(): Promise<HealthResponse> {
    const response = await fetch(`${API_BASE_URL}/health`);
    return handleResponse<HealthResponse>(response);
  },

  /**
   * Clear the analysis cache
   */
  async clearCache(): Promise<{ message: string }> {
    const response = await fetch(`${API_BASE_URL}/cache`, {
      method: 'DELETE',
    });
    
    return handleResponse<{ message: string }>(response);
  },

  /**
   * Check if the server is reachable
   */
  async ping(): Promise<boolean> {
    try {
      const response = await fetch(`${API_BASE_URL}/`, {
        method: 'GET',
        cache: 'no-cache',
      });
      return response.ok;
    } catch {
      return false;
    }
  },

  /**
   * Get available models
   */
  async getModels(): Promise<ModelsResponse> {
    const response = await fetch(`${API_BASE_URL}/models`);
    return handleResponse<ModelsResponse>(response);
  },

  /**
   * Switch to a different model
   */
  async switchModel(request: SwitchModelRequest): Promise<SwitchModelResponse> {
    const response = await fetch(`${API_BASE_URL}/models/switch`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(request),
    });
    
    return handleResponse<SwitchModelResponse>(response);
  },
};
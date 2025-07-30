import { useState, useCallback, useRef } from 'react';
import { AnalysisResponse, AnalysisRequest, TokenResult } from '../types';
import { api, APIError } from '../services/api';

interface UseAnalysisReturn {
    lastAnalysis: AnalysisResponse | null;
    isAnalyzing: boolean;
    error: string | null;
    analyzeText: (text: string) => Promise<void>;
    clearError: () => void;
}

// Simple tokenizer approximation to extract the first token
// This doesn't need to be perfect, just good enough for display
const extractFirstToken = (text: string): string => {
    const trimmed = text.trim();
    if (!trimmed) return '';

    // Find the first word/token boundary
    const match = trimmed.match(/^\S+/);
    return match ? match[0] : trimmed.charAt(0);
};

export const useAnalysis = (): UseAnalysisReturn => {
    const [lastAnalysis, setLastAnalysis] = useState<AnalysisResponse | null>(null);
    const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const abortControllerRef = useRef<AbortController | null>(null);

    const analyzeText = useCallback(async (text: string) => {
        if (!text.trim()) {
            setError('Cannot analyze empty text');
            return;
        }

        if (isAnalyzing) {
            // Cancel previous request if still running
            if (abortControllerRef.current) {
                abortControllerRef.current.abort();
            }
        }

        // Create new abort controller for this request
        const abortController = new AbortController();
        abortControllerRef.current = abortController;

        setIsAnalyzing(true);
        setError(null);

        try {
            const request: AnalysisRequest = {
                text: text.trim()
            };

            const result = await api.analyzeText(request);

            // Only update state if this request wasn't aborted
            if (!abortController.signal.aborted) {
                // Add the first token to the results since the backend starts from the second token
                const firstToken = extractFirstToken(text.trim());

                if (firstToken && result.tokens.length > 0) {
                    const firstTokenResult: TokenResult = {
                        token: firstToken,
                        token_id: -1, // Placeholder since we don't have the actual token ID
                        logprob: 0,   // No log probability for the first token
                        probability: 1, // No probability for the first token
                        surprise: 0,  // No surprise for the first token  
                        position: -1, // Special position to indicate this is the first token
                        alternatives: [] // No alternatives for the first token
                    };

                    // Adjust positions of existing tokens to account for the prepended first token
                    const adjustedTokens = result.tokens.map(token => ({
                        ...token,
                        position: token.position + 1
                    }));

                    const enhancedResult: AnalysisResponse = {
                        ...result,
                        tokens: [firstTokenResult, ...adjustedTokens]
                    };

                    setLastAnalysis(enhancedResult);
                } else {
                    setLastAnalysis(result);
                }

                setError(null);
            }
        } catch (err) {
            // Only update error state if this request wasn't aborted
            if (!abortController.signal.aborted) {
                console.error('Analysis failed:', err);
                if (err instanceof APIError) {
                    setError(`Analysis failed: ${err.message}`);
                } else {
                    setError('Analysis failed. Please check if the backend server is running.');
                }
            }
        } finally {
            // Only update loading state if this request wasn't aborted
            if (!abortController.signal.aborted) {
                setIsAnalyzing(false);
            }

            // Clear the reference if this was the current request
            if (abortControllerRef.current === abortController) {
                abortControllerRef.current = null;
            }
        }
    }, [isAnalyzing]);

    const clearError = useCallback(() => {
        setError(null);
    }, []);

    return {
        lastAnalysis,
        isAnalyzing,
        error,
        analyzeText,
        clearError,
    };
}; 
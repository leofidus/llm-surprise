import React, { useState, useCallback, useRef, useEffect } from 'react';
import './TextInput.css';

interface TextInputProps {
  onAnalyze: (text: string) => void;
  isAnalyzing: boolean;
  isServerReady: boolean;
  placeholder?: string;
  enableRealtime?: boolean;
  realtimeDelay?: number;
}

const TextInput: React.FC<TextInputProps> = ({
  onAnalyze,
  isAnalyzing,
  isServerReady,
  placeholder = "Enter text to analyze for token surprises...",
  enableRealtime = true,
  realtimeDelay = 500,
}) => {
  const [text, setText] = useState('');
  const [lastAnalyzedText, setLastAnalyzedText] = useState('');
  const timeoutRef = useRef<NodeJS.Timeout | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Debounced real-time analysis
  const debouncedAnalyze = useCallback((inputText: string) => {
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
    }

    if (!inputText.trim() || inputText === lastAnalyzedText) {
      return;
    }

    timeoutRef.current = setTimeout(() => {
      if (isServerReady && !isAnalyzing && inputText.trim()) {
        onAnalyze(inputText);
        setLastAnalyzedText(inputText);
      }
    }, realtimeDelay);
  }, [onAnalyze, isServerReady, isAnalyzing, lastAnalyzedText, realtimeDelay]);

  // Handle text change
  const handleTextChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const newText = e.target.value;
    setText(newText);

    if (enableRealtime) {
      debouncedAnalyze(newText);
    }
  };

  // Handle manual analyze button
  const handleAnalyzeClick = () => {
    if (text.trim() && isServerReady && !isAnalyzing) {
      onAnalyze(text);
      setLastAnalyzedText(text);
    }
  };

  // Handle Enter key (Ctrl+Enter to analyze, Enter for new line)
  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && e.ctrlKey) {
      e.preventDefault();
      handleAnalyzeClick();
    }
  };

  // Load sample text
  const loadSampleText = (sampleText: string) => {
    setText(sampleText);
    if (enableRealtime) {
      debouncedAnalyze(sampleText);
    }
  };

  // Auto-resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${textareaRef.current.scrollHeight}px`;
    }
  }, [text]);

  // Cleanup timeout on unmount
  useEffect(() => {
    return () => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
      }
    };
  }, []);

  const canAnalyze = text.trim() && isServerReady && !isAnalyzing;
  const hasTextChanged = text !== lastAnalyzedText;

  return (
    <div className="text-input">
      <div className="input-header">
        <label htmlFor="text-input" className="input-label">
          Text Analysis Input
        </label>
        <div className="input-status">
          {isServerReady ? (
            <span className="status-indicator status-healthy">
              🟢 Server Ready
            </span>
          ) : (
            <span className="status-indicator status-unhealthy">
              🔴 Server Not Ready
            </span>
          )}
        </div>
      </div>

      <div className="input-container">
        <textarea
          ref={textareaRef}
          id="text-input"
          className="form-input form-textarea"
          value={text}
          onChange={handleTextChange}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          disabled={!isServerReady}
          rows={4}
        />

        {text && (
          <div className="input-info">
            <span className="char-count">
              {text.length} characters
            </span>
            {hasTextChanged && enableRealtime && (
              <span className="realtime-status">
                {isAnalyzing ? 'Analyzing...' : 'Will analyze automatically'}
              </span>
            )}
          </div>
        )}
      </div>

      <div className="input-actions">
        <div className="sample-texts">
          <span className="samples-label">Quick samples:</span>
          <button
            type="button"
            className="sample-btn"
            onClick={() => loadSampleText("The quick brown fox jumps over the lazy dog")}
          >
            Classic
          </button>
          <button
            type="button"
            className="sample-btn"
            onClick={() => loadSampleText("Machine learning models can analyze text patterns")}
          >
            Technical
          </button>
          <button
            type="button"
            className="sample-btn"
            onClick={() => loadSampleText("The capital of France is Paris, a beautiful city")}
          >
            Facts
          </button>
        </div>

        <div className="analyze-section">
          {!enableRealtime && (
            <button
              type="button"
              className={`btn btn-primary ${!canAnalyze ? 'disabled' : ''}`}
              onClick={handleAnalyzeClick}
              disabled={!canAnalyze}
            >
              {isAnalyzing ? (
                <>
                  <div className="spinner"></div>
                  Analyzing...
                </>
              ) : (
                'Analyze Text'
              )}
            </button>
          )}

          <div className="keyboard-hint">
            {enableRealtime ? (
              <span>Real-time analysis enabled</span>
            ) : (
              <span>Ctrl+Enter to analyze</span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default TextInput;
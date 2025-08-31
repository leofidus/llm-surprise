import React, { useState, useEffect } from 'react';
import TokenVisualization from './components/TokenVisualization';
import PerformanceMetrics from './components/PerformanceMetrics';
import TextInput from './components/TextInput';
import ModelSelector from './components/ModelSelector';
import { useAnalysis } from './hooks/useAnalysis';
import { api, APIError } from './services/api';
import { HealthResponse, SwitchModelResponse } from './types';
import './App.css';

function App() {
  const [healthStatus, setHealthStatus] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [showMetrics, setShowMetrics] = useState(true);
  const [modelSwitchMessage, setModelSwitchMessage] = useState<string | null>(null);

  const {
    lastAnalysis,
    isAnalyzing,
    error: analysisError,
    analyzeText,
    clearError,
  } = useAnalysis();

  // Check server health on mount and periodically
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const health = await api.getHealth();
        setHealthStatus(health);
        setHealthError(null);
      } catch (error) {
        console.error('Health check failed:', error);
        if (error instanceof APIError) {
          setHealthError(`Server error: ${error.message}`);
        } else {
          setHealthError('Unable to connect to server');
        }
        setHealthStatus(null);
      }
    };

    checkHealth();

    // Check health every 30 seconds
    const interval = setInterval(checkHealth, 30000);
    return () => clearInterval(interval);
  }, []);

  const handleClearCache = async () => {
    try {
      await api.clearCache();
      // Refresh health status to update cache stats
      const health = await api.getHealth();
      setHealthStatus(health);
    } catch (error) {
      console.error('Failed to clear cache:', error);
    }
  };

  const handleModelSwitch = async (modelName: string, response: SwitchModelResponse) => {
    if (response.success) {
      setModelSwitchMessage(`Successfully switched to ${modelName.split('/').pop()}`);
      // Refresh health status to get updated model info
      try {
        const health = await api.getHealth();
        setHealthStatus(health);
      } catch (error) {
        console.error('Failed to refresh health after model switch:', error);
      }
      
      // Clear message after 3 seconds
      setTimeout(() => setModelSwitchMessage(null), 3000);
    } else {
      setModelSwitchMessage(`Failed to switch to ${modelName}: ${response.message}`);
      setTimeout(() => setModelSwitchMessage(null), 5000);
    }
  };

  const getServerStatus = () => {
    if (healthError) {
      return (
        <div className="server-status error">
          <span className="status-indicator status-unhealthy">
            🔴 Server Offline
          </span>
          <span className="status-message">{healthError}</span>
        </div>
      );
    }

    if (!healthStatus) {
      return (
        <div className="server-status loading">
          <span className="status-indicator status-loading">
            <div className="spinner"></div>
            Checking Server...
          </span>
        </div>
      );
    }

    const modelStatus = healthStatus.model.loaded ? 'Model Ready' : 'Server Ready';
    const statusClass = healthStatus.model.loaded ? 'status-healthy' : 'status-ready';

    return (
      <div className="server-status healthy">
        <span className={`status-indicator ${statusClass}`}>
          {healthStatus.model.loaded ? '🟢' : '🟡'} {modelStatus}
        </span>
        <span className="model-info">
          {healthStatus.model.loaded 
            ? `${healthStatus.model.name} on ${healthStatus.model.device}`
            : 'Model will load on first analysis'
          }
        </span>
      </div>
    );
  };

  const hasAnalysis = lastAnalysis && lastAnalysis.tokens.length > 0;
  // Server is ready if we have health status (regardless of model loaded state)
  const serverReady = Boolean(healthStatus && healthStatus.status !== 'error');

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-content">
          <div className="title-section">
            <h1>LLM Surprise UI</h1>
            <p className="subtitle">
              Real-time token prediction surprise analysis with {' '}
              <span className="highlight">~30× speedup</span> optimization
            </p>
          </div>

          <div className="status-section">
            {getServerStatus()}
            <ModelSelector 
              onModelSwitch={handleModelSwitch}
              isDisabled={!serverReady || isAnalyzing}
            />
          </div>
        </div>

        {analysisError && (
          <div className="error-banner">
            <span className="error-icon">⚠️</span>
            <span className="error-message">{analysisError}</span>
            <button
              className="btn btn-secondary btn-sm"
              onClick={clearError}
              style={{ marginLeft: '1rem' }}
            >
              Dismiss
            </button>
          </div>
        )}

        {modelSwitchMessage && (
          <div className={`message-banner ${modelSwitchMessage.includes('Failed') ? 'error' : 'success'}`}>
            <span className="message-icon">
              {modelSwitchMessage.includes('Failed') ? '⚠️' : '✅'}
            </span>
            <span className="message-text">{modelSwitchMessage}</span>
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => setModelSwitchMessage(null)}
              style={{ marginLeft: '1rem' }}
            >
              Dismiss
            </button>
          </div>
        )}
      </header>

      <main className="app-main">
        <div className="container">
          <TextInput
            onAnalyze={analyzeText}
            isAnalyzing={isAnalyzing}
            isServerReady={serverReady}
            enableRealtime={true}
            realtimeDelay={300}
          />

          {hasAnalysis && (
            <>
              <TokenVisualization
                tokens={lastAnalysis.tokens}
                isLoading={isAnalyzing}
              />

              <PerformanceMetrics
                metrics={lastAnalysis.performance}
                isVisible={showMetrics}
              />
            </>
          )}

          {!hasAnalysis && !isAnalyzing && (
            <div className="welcome-section">
              <div className="welcome-card">
                <h2>How It Works</h2>
                <div className="features-grid">
                  <div className="feature">
                    <div className="feature-icon">⚡</div>
                    <h3>Single Forward Pass</h3>
                    <p>Revolutionary optimization processes entire text at once instead of token-by-token</p>
                  </div>
                  <div className="feature">
                    <div className="feature-icon">🎯</div>
                    <h3>Real-time Analysis</h3>
                    <p>Sub-100ms response times enable interactive text analysis as you type</p>
                  </div>
                  <div className="feature">
                    <div className="feature-icon">🌈</div>
                    <h3>Visual Feedback</h3>
                    <p>Color-coded tokens from green (predictable) to red (surprising)</p>
                  </div>
                  <div className="feature">
                    <div className="feature-icon">🚀</div>
                    <h3>GPU Accelerated</h3>
                    <p>Qwen2.5-1.5B model with CUDA acceleration for maximum performance</p>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </main>

      <footer className="app-footer">
        <div className="footer-content">
          <div className="footer-info">
            <span>Powered by Qwen2.5-1.5B</span>
            {healthStatus && (
              <>
                <span>•</span>
                <span>{healthStatus.cache_stats.total_analyses} analyses performed</span>
                <span>•</span>
                <span>{healthStatus.cache_stats.forward_passes_saved} forward passes saved</span>
              </>
            )}
          </div>

          <div className="footer-actions">
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => setShowMetrics(!showMetrics)}
            >
              {showMetrics ? 'Hide' : 'Show'} Metrics
            </button>

            {healthStatus && (
              <button
                className="btn btn-secondary btn-sm"
                onClick={handleClearCache}
              >
                Clear Cache ({healthStatus.cache_stats.sequence_cache_size})
              </button>
            )}
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
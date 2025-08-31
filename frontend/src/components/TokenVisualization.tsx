import React, { useState } from 'react';
import { TokenResult } from '../types';
import './TokenVisualization.css';

interface TokenVisualizationProps {
  tokens: TokenResult[];
  isLoading?: boolean;
}

const TokenVisualization: React.FC<TokenVisualizationProps> = ({
  tokens,
  isLoading = false
}) => {
  const [selectedToken, setSelectedToken] = useState<TokenResult | null>(null);

  if (isLoading) {
    return (
      <div className="token-visualization loading">
        <div className="loading-message">
          <div className="spinner"></div>
          Analyzing tokens...
        </div>
      </div>
    );
  }

  if (!tokens || tokens.length === 0) {
    return (
      <div className="token-visualization empty">
        <p>Enter text above to see token surprise analysis</p>
      </div>
    );
  }

  // Calculate color intensity based on surprise score
  const getTokenStyle = (token: TokenResult) => {
    // Special handling for the first token (position -1)
    if (token.position === -1) {
      return {
        backgroundColor: '#f8f9fa',
        color: '#6c757d',
        borderColor: selectedToken?.position === token.position ? '#3b82f6' : '#dee2e6',
        border: '1px solid'
      };
    }

    // Normalize surprise to 0-1 scale (typical range is 0-10)
    const normalizedSurprise = Math.min(token.surprise / 16, 1);

    // Color gradient from green (predictable) to red (surprising)
    let backgroundColor: string;
    let color = '#000';

    if (normalizedSurprise < 0.3) {
      // Green for predictable tokens
      const intensity = Math.floor(normalizedSurprise * 255 / 0.3);
      backgroundColor = `rgb(${255 - intensity}, 255, ${255 - intensity})`;
    } else if (normalizedSurprise < 0.7) {
      // Yellow for moderately surprising
      const intensity = Math.floor((normalizedSurprise - 0.3) * 255 / 0.4);
      backgroundColor = `rgb(255, 255, ${255 - intensity})`;
    } else {
      // Red for very surprising
      const intensity = Math.floor((normalizedSurprise - 0.7) * 255 / 0.3);
      backgroundColor = `rgb(255, ${255 - intensity}, ${255 - intensity})`;
      if (intensity > 128) {
        color = '#fff'; // White text on dark red background
      }
    }

    return {
      backgroundColor,
      color,
      borderColor: selectedToken?.position === token.position ? '#3b82f6' : 'transparent',
    };
  };

  const formatNumber = (num: number, decimals: number = 3) => {
    return num.toFixed(decimals);
  };

  const formatPercentage = (num: number) => {
    return (num * 100).toFixed(2) + '%';
  };

  const getTokenTooltip = (token: TokenResult) => {
    if (token.position === -1) {
      return 'First token - no surprise analysis available';
    }
    return `Surprise: ${formatNumber(token.surprise)} | Probability: ${formatPercentage(token.probability)}`;
  };

  return (
    <div className="token-visualization">
      <div className="tokens-container">
        {tokens.map((token) => (
          <span
            key={`${token.position}-${token.token}`}
            className={`token ${selectedToken?.position === token.position ? 'selected' : ''} ${token.position === -1 ? 'first-token' : ''}`}
            style={getTokenStyle(token)}
            onClick={() => setSelectedToken(
              selectedToken?.position === token.position ? null : token
            )}
            title={getTokenTooltip(token)}
          >
            {token.token}
          </span>
        ))}
      </div>

      {selectedToken && (
        <div className="token-details">
          <div className="token-details-header">
            <h3>Token Details</h3>
            <button
              className="close-btn"
              onClick={() => setSelectedToken(null)}
              aria-label="Close"
            >
              ×
            </button>
          </div>

          <div className="token-details-content">
            <div className="detail-row">
              <span className="label">Token:</span>
              <code className="value">"{selectedToken.token}"</code>
            </div>

            <div className="detail-row">
              <span className="label">Position:</span>
              <span className="value">
                {selectedToken.position === -1 ? 'First (no analysis)' : selectedToken.position}
              </span>
            </div>

            {selectedToken.position !== -1 ? (
              <>
                <div className="detail-row">
                  <span className="label">Surprise Score:</span>
                  <span className="value surprise-score">
                    {formatNumber(selectedToken.surprise)}
                    <span className="surprise-level">
                      {selectedToken.surprise < 1 ? ' (Predictable)' :
                        selectedToken.surprise < 3 ? ' (Normal)' :
                          selectedToken.surprise < 5 ? ' (Surprising)' : ' (Very Surprising)'}
                    </span>
                  </span>
                </div>

                <div className="detail-row">
                  <span className="label">Probability:</span>
                  <span className="value">{formatPercentage(selectedToken.probability)}</span>
                </div>

                <div className="detail-row">
                  <span className="label">Log Probability:</span>
                  <span className="value">{formatNumber(selectedToken.logprob)}</span>
                </div>

                {selectedToken.alternatives && selectedToken.alternatives.length > 0 && (
                  <div className="alternatives-section">
                    <div className="label">Model Expected Instead:</div>
                    <div className="alternatives">
                      {selectedToken.alternatives.slice(0, 3).map((alt, idx) => (
                        <div key={`alt-${idx}`} className="alternative">
                          <code>"{alt.token}"</code>
                          <span className="alt-probability">
                            {formatPercentage(alt.probability)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="first-token-explanation">
                <p>This is the first token in the sequence. Since there's no previous context to predict from, no surprise analysis is available.</p>
              </div>
            )}
          </div>
        </div>
      )}

      <div className="visualization-legend">
        <div className="legend-item">
          <div className="legend-color predictable"></div>
          <span>Predictable</span>
        </div>
        <div className="legend-item">
          <div className="legend-color moderate"></div>
          <span>Moderate</span>
        </div>
        <div className="legend-item">
          <div className="legend-color surprising"></div>
          <span>Surprising</span>
        </div>
        <div className="legend-item">
          <div className="legend-color very-surprising"></div>
          <span>Very Surprising</span>
        </div>
      </div>
    </div>
  );
};

export default TokenVisualization;
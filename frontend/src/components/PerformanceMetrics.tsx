import React from 'react';
import { PerformanceMetrics as MetricsType } from '../types';
import './PerformanceMetrics.css';

interface PerformanceMetricsProps {
  metrics: MetricsType | null;
  isVisible?: boolean;
}

const PerformanceMetrics: React.FC<PerformanceMetricsProps> = ({ 
  metrics, 
  isVisible = true 
}) => {
  if (!isVisible || !metrics) {
    return null;
  }

  const formatDuration = (ms: number) => {
    if (ms < 1000) {
      return `${ms.toFixed(0)}ms`;
    }
    return `${(ms / 1000).toFixed(2)}s`;
  };

  const formatTokensPerSecond = (rate: number) => {
    return `${rate.toFixed(1)} tokens/sec`;
  };

  const getSpeedupText = (saved: number) => {
    if (saved === 0) return 'No speedup (single token)';
    return `~${saved + 1}× speedup (saved ${saved} forward passes)`;
  };

  return (
    <div className="performance-metrics">
      <div className="metrics-header">
        <h3>Performance Metrics</h3>
        <div className="gpu-indicator">
          {metrics.gpu_acceleration ? (
            <span className="status-indicator status-healthy">
              🚀 GPU Accelerated
            </span>
          ) : (
            <span className="status-indicator status-secondary">
              💾 CPU Mode
            </span>
          )}
        </div>
      </div>

      <div className="metrics-grid">
        <div className="metric-card">
          <div className="metric-label">Analysis Time</div>
          <div className="metric-value primary">
            {formatDuration(metrics.analysis_time_ms)}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-label">Processing Speed</div>
          <div className="metric-value">
            {formatTokensPerSecond(metrics.tokens_per_second)}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-label">Cache Status</div>
          <div className="metric-value">
            {metrics.cache_hit ? (
              <span className="cache-hit">✅ Hit</span>
            ) : (
              <span className="cache-miss">📝 Miss</span>
            )}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-label">Optimization</div>
          <div className="metric-value speedup">
            {getSpeedupText(metrics.forward_passes_saved)}
          </div>
        </div>
      </div>

      <div className="performance-insights">
        {metrics.cache_hit && (
          <div className="insight success">
            <span className="insight-icon">⚡</span>
            Result retrieved from cache - instant analysis!
          </div>
        )}
        
        {metrics.analysis_time_ms < 100 && (
          <div className="insight success">
            <span className="insight-icon">🎯</span>
            Sub-100ms analysis enables real-time interaction
          </div>
        )}
        
        {!metrics.gpu_acceleration && (
          <div className="insight warning">
            <span className="insight-icon">💡</span>
            Enable GPU acceleration for ~10× speed improvement
          </div>
        )}
        
        {metrics.forward_passes_saved > 10 && (
          <div className="insight success">
            <span className="insight-icon">🚀</span>
            Single-pass optimization saved {metrics.forward_passes_saved} computations!
          </div>
        )}
      </div>
    </div>
  );
};

export default PerformanceMetrics;
import React, { useState, useEffect } from 'react';
import { AvailableModel, ModelsResponse, SwitchModelResponse } from '../types';
import { api, APIError } from '../services/api';
import './ModelSelector.css';

interface ModelSelectorProps {
  onModelSwitch?: (modelName: string, response: SwitchModelResponse) => void;
  isDisabled?: boolean;
}

const ModelSelector: React.FC<ModelSelectorProps> = ({ 
  onModelSwitch, 
  isDisabled = false 
}) => {
  const [models, setModels] = useState<Record<string, AvailableModel>>({});
  const [currentModel, setCurrentModel] = useState<string>('');
  const [isLoading, setIsLoading] = useState(false);
  const [isSwitching, setIsSwitching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isExpanded, setIsExpanded] = useState(false);

  useEffect(() => {
    loadModels();
  }, []);

  const loadModels = async () => {
    setIsLoading(true);
    setError(null);
    
    try {
      const response = await api.getModels();
      setModels(response.models);
      setCurrentModel(response.current_model);
    } catch (error) {
      console.error('Failed to load models:', error);
      if (error instanceof APIError) {
        setError(`Failed to load models: ${error.message}`);
      } else {
        setError('Failed to load models');
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleModelSwitch = async (modelName: string) => {
    if (modelName === currentModel || isSwitching || isDisabled) {
      return;
    }

    setIsSwitching(true);
    setError(null);

    try {
      const response = await api.switchModel({ 
        model_name: modelName, 
        use_gpu: true 
      });

      if (response.success) {
        setCurrentModel(modelName);
        // Reload models to update the loaded status
        await loadModels();
        onModelSwitch?.(modelName, response);
      } else {
        setError(response.message);
      }
    } catch (error) {
      console.error('Failed to switch model:', error);
      if (error instanceof APIError) {
        setError(`Switch failed: ${error.message}`);
      } else {
        setError('Failed to switch model');
      }
    } finally {
      setIsSwitching(false);
      setIsExpanded(false);
    }
  };

  const formatModelSize = (model: AvailableModel) => {
    return `${model.size} (${model.memory_gb}GB)`;
  };

  const getModelStatusIcon = (model: AvailableModel) => {
    if (model.is_loaded && model.is_current) {
      return '🟢'; // Loaded and current
    } else if (model.is_current) {
      return '🟡'; // Current but not loaded
    } else {
      return '⚪'; // Available but not current
    }
  };

  if (isLoading) {
    return (
      <div className="model-selector loading">
        <div className="model-selector-button disabled">
          <div className="spinner-small"></div>
          <span>Loading models...</span>
        </div>
      </div>
    );
  }

  if (error && Object.keys(models).length === 0) {
    return (
      <div className="model-selector error">
        <div className="model-selector-button disabled">
          <span className="error-icon">⚠️</span>
          <span>Models unavailable</span>
        </div>
      </div>
    );
  }

  const currentModelInfo = models[currentModel];
  const modelsList = Object.entries(models);

  return (
    <div className={`model-selector ${isExpanded ? 'expanded' : ''}`}>
      <button
        className={`model-selector-button ${isDisabled ? 'disabled' : ''}`}
        onClick={() => !isDisabled && setIsExpanded(!isExpanded)}
        disabled={isDisabled || isSwitching}
      >
        {isSwitching ? (
          <>
            <div className="spinner-small"></div>
            <span>Switching...</span>
          </>
        ) : (
          <>
            <span className="model-icon">
              {currentModelInfo ? getModelStatusIcon(currentModelInfo) : '⚪'}
            </span>
            <span className="model-name">
              {currentModelInfo ? currentModelInfo.name.split('/').pop() : 'No Model'}
            </span>
            <span className="model-size">
              {currentModelInfo ? formatModelSize(currentModelInfo) : ''}
            </span>
            <span className="dropdown-arrow">▼</span>
          </>
        )}
      </button>

      {isExpanded && (
        <div className="model-dropdown">
          <div className="model-dropdown-header">
            <h3>Select Model</h3>
            <button
              className="close-button"
              onClick={() => setIsExpanded(false)}
            >
              ×
            </button>
          </div>
          
          {error && (
            <div className="model-error">
              <span className="error-icon">⚠️</span>
              <span>{error}</span>
            </div>
          )}
          
          <div className="model-list">
            {modelsList.map(([modelName, model]) => (
              <div
                key={modelName}
                className={`model-item ${model.is_current ? 'current' : ''} ${
                  isSwitching ? 'disabled' : ''
                }`}
                onClick={() => handleModelSwitch(modelName)}
              >
                <div className="model-item-header">
                  <span className="model-status-icon">
                    {getModelStatusIcon(model)}
                  </span>
                  <span className="model-display-name">
                    {model.name.split('/').pop()}
                  </span>
                  <span className="model-item-size">
                    {formatModelSize(model)}
                  </span>
                </div>
                <div className="model-description">
                  {model.description}
                </div>
                {model.is_current && (
                  <div className="current-indicator">Current</div>
                )}
              </div>
            ))}
          </div>
          
          <div className="model-dropdown-footer">
            <div className="model-legend">
              <span><span className="status-icon">🟢</span> Loaded</span>
              <span><span className="status-icon">🟡</span> Selected</span>
              <span><span className="status-icon">⚪</span> Available</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default ModelSelector;
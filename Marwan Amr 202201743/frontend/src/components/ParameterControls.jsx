import React from 'react'
import { getAlgorithmParameters } from '../config/algorithms'

export default function ParameterControls({ parameters, onParameterChange, selectedEnvironment, selectedAlgorithm }) {
  const { gamma, theta, alpha, epsilon, n, gridSize, visualizationSpeed, numEpisodes, stepDelay, frozenLakeMap, isSlippery, positionBins, velocityBins, maxSteps, goalVelocity, simpleMazeSize } = parameters

  // Get algorithm-specific parameters
  const algorithmParams = selectedAlgorithm ? getAlgorithmParameters(selectedAlgorithm) : []
  
  // Helper function to check if parameter should be shown
  const shouldShowParam = (paramName) => {
    if (!selectedAlgorithm) return false
    // visualization_speed is always shown
    if (paramName === 'visualization_speed') return true
    return algorithmParams.includes(paramName)
  }

  return (
    <div>
      {!selectedAlgorithm && (
        <div style={{ 
          padding: '1rem', 
          backgroundColor: '#fff3cd', 
          borderRadius: '4px', 
          marginBottom: '1rem',
          fontSize: '0.9rem',
          color: '#856404'
        }}>
          Please select an algorithm to configure parameters
        </div>
      )}

      {selectedAlgorithm && (
        <>
          {/* Algorithm Parameters Section */}
          <div style={{ marginBottom: '1.5rem' }}>
            <h3 style={{ fontSize: '0.9rem', marginBottom: '0.75rem', color: '#2c3e50', fontWeight: '600' }}>
              Algorithm Parameters
            </h3>

            {shouldShowParam('gamma') && (
              <div className="input-group">
                <label>
                  Discount Factor (γ): <span className="value-display">{gamma.toFixed(2)}</span>
                </label>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.01"
                  value={gamma}
                  onChange={(e) => onParameterChange('gamma', parseFloat(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Controls how much future rewards are valued (0 = immediate, 1 = long-term)
                </small>
              </div>
            )}

            {shouldShowParam('theta') && (
              <div className="input-group">
                <label>Convergence Threshold (θ)</label>
                <input
                  type="number"
                  min="1e-10"
                  max="1e-3"
                  step="1e-6"
                  value={theta}
                  onChange={(e) => onParameterChange('theta', parseFloat(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Smaller values = more precise but slower convergence
                </small>
              </div>
            )}

            {shouldShowParam('alpha') && (
              <div className="input-group">
                <label>
                  Learning Rate (α): <span className="value-display">{alpha?.toFixed(2) || 0.1}</span>
                </label>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.01"
                  value={alpha || 0.1}
                  onChange={(e) => onParameterChange('alpha', parseFloat(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Step size for value/Q-value updates
                </small>
              </div>
            )}

            {shouldShowParam('epsilon') && (
              <div className="input-group">
                <label>
                  Epsilon (ε): <span className="value-display">{epsilon?.toFixed(2) || 0.1}</span>
                </label>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.01"
                  value={epsilon || 0.1}
                  onChange={(e) => onParameterChange('epsilon', parseFloat(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Exploration rate for epsilon-greedy policy (0 = greedy, 1 = random)
                </small>
              </div>
            )}

            {shouldShowParam('n') && (
              <div className="input-group">
                <label>n-step Parameter</label>
                <input
                  type="number"
                  min="1"
                  max="20"
                  value={n || 3}
                  onChange={(e) => onParameterChange('n', parseInt(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Number of steps for n-step TD returns (1-20)
                </small>
              </div>
            )}

            {shouldShowParam('visualization_speed') && (
              <div className="input-group">
                <label>
                  Visualization Speed: <span className="value-display">{visualizationSpeed.toFixed(2)}s</span>
                </label>
                <input
                  type="range"
                  min="0"
                  max="2"
                  step="0.1"
                  value={visualizationSpeed}
                  onChange={(e) => onParameterChange('visualizationSpeed', parseFloat(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Delay between iterations (0 = instant, higher = slower for detailed observation)
                </small>
              </div>
            )}
          </div>
        </>
      )}

      {/* Environment Parameters Section */}
      {selectedEnvironment && (
        <div style={{ marginBottom: '1.5rem', paddingTop: '1rem', borderTop: '1px solid #ecf0f1' }}>
          <h3 style={{ fontSize: '0.9rem', marginBottom: '0.75rem', color: '#2c3e50', fontWeight: '600' }}>
            Environment Parameters
          </h3>


          {selectedEnvironment === 'gridworld' && (
            <div className="input-group">
              <label>Grid Size</label>
              <select
                className="select"
                value={gridSize}
                onChange={(e) => onParameterChange('gridSize', parseInt(e.target.value))}
              >
                <option value="5">5x5</option>
                <option value="6">6x6</option>
                <option value="7">7x7</option>
                <option value="8">8x8</option>
                <option value="10">10x10</option>
              </select>
            </div>
          )}

          {selectedEnvironment === 'frozenlake' && (
            <>
              <div className="input-group">
                <label>Map</label>
                <select
                  className="select"
                  value={frozenLakeMap || '4x4'}
                  onChange={(e) => onParameterChange('frozenLakeMap', e.target.value)}
                >
                  <option value="4x4">4x4 (Default)</option>
                  <option value="8x8">8x8</option>
                </select>
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Predefined map configuration from Gymnasium
                </small>
              </div>

              <div className="input-group">
                <label>
                  <input
                    type="checkbox"
                    checked={isSlippery !== undefined ? isSlippery : true}
                    onChange={(e) => onParameterChange('isSlippery', e.target.checked)}
                    style={{ marginRight: '0.5rem' }}
                  />
                  Slippery Ice
                </label>
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  If enabled, actions have stochastic outcomes (33% intended, 33% left, 33% right)
                </small>
              </div>
            </>
          )}

          {selectedEnvironment === 'mountaincar' && (
            <>
              <div className="input-group">
                <label>Position Bins</label>
                <input
                  type="number"
                  min="10"
                  max="100"
                  value={parameters.positionBins || 40}
                  onChange={(e) => onParameterChange('positionBins', parseInt(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Number of bins for discretizing position (10-100)
                </small>
              </div>

              <div className="input-group">
                <label>Velocity Bins</label>
                <input
                  type="number"
                  min="10"
                  max="100"
                  value={parameters.velocityBins || 40}
                  onChange={(e) => onParameterChange('velocityBins', parseInt(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Number of bins for discretizing velocity (10-100)
                </small>
              </div>

              <div className="input-group">
                <label>Max Steps</label>
                <input
                  type="number"
                  min="100"
                  max="500"
                  value={parameters.maxSteps || 200}
                  onChange={(e) => onParameterChange('maxSteps', parseInt(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Maximum steps per episode (100-500)
                </small>
              </div>

              <div className="input-group">
                <label>Goal Velocity</label>
                <input
                  type="number"
                  min="0"
                  max="0.1"
                  step="0.01"
                  value={parameters.goalVelocity || 0.0}
                  onChange={(e) => onParameterChange('goalVelocity', parseFloat(e.target.value))}
                />
                <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                  Velocity threshold for goal (default: 0.0)
                </small>
              </div>
            </>
          )}

          {selectedEnvironment === 'simplemaze' && (
            <div className="input-group">
              <label>Maze Size</label>
              <select
                className="select"
                value={simpleMazeSize || 5}
                onChange={(e) => onParameterChange('simpleMazeSize', parseInt(e.target.value))}
              >
                <option value="5">5x5</option>
                <option value="6">6x6</option>
                <option value="7">7x7</option>
                <option value="8">8x8</option>
                <option value="10">10x10</option>
              </select>
              <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
                Size of the maze grid
              </small>
            </div>
          )}

        </div>
      )}

      {/* Inference Settings Section */}
      <div style={{ marginTop: '1.5rem', paddingTop: '1rem', borderTop: '1px solid #ecf0f1' }}>
        <h3 style={{ fontSize: '0.9rem', marginBottom: '0.75rem', color: '#2c3e50', fontWeight: '600' }}>
          Inference Settings
        </h3>
        
        <div className="input-group">
          <label>Number of Episodes</label>
          <input
            type="number"
            min="1"
            max="10"
            value={numEpisodes || 1}
            onChange={(e) => onParameterChange('numEpisodes', parseInt(e.target.value))}
          />
          <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
            Number of episodes to run during inference (1-10)
          </small>
        </div>

        <div className="input-group">
          <label>
            Step Delay: <span className="value-display">{stepDelay?.toFixed(1) || 0.5}s</span>
          </label>
          <input
            type="range"
            min="0"
            max="5"
            step="0.1"
            value={stepDelay || 0.5}
            onChange={(e) => onParameterChange('stepDelay', parseFloat(e.target.value))}
          />
          <small style={{ color: '#7f8c8d', fontSize: '0.8rem' }}>
            Delay between steps during inference (0 = instant, higher = slower animation)
          </small>
        </div>
      </div>
    </div>
  )
}


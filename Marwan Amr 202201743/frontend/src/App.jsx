import React, { useState, useEffect, useCallback } from 'react'
import EnvironmentSelector from './components/EnvironmentSelector'
import AlgorithmSelector from './components/AlgorithmSelector'
import ParameterControls from './components/ParameterControls'
import GridVisualization from './components/GridVisualization'
import MountainCarVisualization from './components/MountainCarVisualization'
import ConvergenceGraph from './components/ConvergenceGraph'
import EnhancedLearningGraph from './components/EnhancedLearningGraph'
import ValueFunctionStats from './components/ValueFunctionStats'
import ControlPanel from './components/ControlPanel'
import { useWebSocket } from './hooks/useWebSocket'
import { getAlgorithmEndpoint, getAlgorithmConfig } from './config/algorithms'

const API_BASE = 'http://localhost:8000'

function App() {
  const [selectedEnvironment, setSelectedEnvironment] = useState('')
  const [selectedAlgorithm, setSelectedAlgorithm] = useState('')
  const [sessionId, setSessionId] = useState(null)
  const [gridState, setGridState] = useState(null)
  const [valueFunction, setValueFunction] = useState(null)
  const [policy, setPolicy] = useState(null)
  const [convergenceHistory, setConvergenceHistory] = useState([])
  const [isTraining, setIsTraining] = useState(false)
  const [isRunningInference, setIsRunningInference] = useState(false)
  const [statusMessage, setStatusMessage] = useState(null)
  const [inferenceState, setInferenceState] = useState(null)
  
  const [parameters, setParameters] = useState({
    gamma: 0.9,
    theta: 1e-6,
    alpha: 0.1,
    epsilon: 0.1,
    n: 3,
    gridSize: 5,
    visualizationSpeed: 0.0,
    numEpisodes: 1,
    stepDelay: 0.5,
    frozenLakeMap: '4x4',
    isSlippery: true,
    goalVelocity: 0.0,
    positionBins: 40,
    velocityBins: 40,
    maxSteps: 200,
    simpleMazeSize: 5
  })

  // WebSocket connection
  const wsUrl = sessionId ? `ws://localhost:8000/ws/${sessionId}` : null
  const { isConnected, lastMessage } = useWebSocket(wsUrl)

  // Handle WebSocket messages
  useEffect(() => {
    if (!lastMessage) return

    const { type, value_function, policy: newPolicy, iteration, delta, convergence_history } = lastMessage

    switch (type) {
      case 'value_update':
        if (value_function) {
          setValueFunction(value_function)
        }
        if (delta !== undefined) {
          setStatusMessage({
            type: 'info',
            text: `Policy Evaluation: Iteration ${iteration}, Delta: ${delta.toFixed(6)}`
          })
        }
        break

      case 'policy_update':
        if (newPolicy) {
          setPolicy(newPolicy)
        }
        if (value_function) {
          setValueFunction(value_function)
        }
        setStatusMessage({
          type: 'info',
          text: `Policy Improvement: Iteration ${iteration}`
        })
        break

      case 'convergence':
        if (convergence_history) {
          setConvergenceHistory(convergence_history)
        }
        break

      case 'episode_update':
        if (value_function) {
          setValueFunction(value_function)
        }
        // Update convergence history incrementally
        if (lastMessage.episode && lastMessage.max_value !== undefined) {
          setConvergenceHistory(prev => {
            const newEntry = {
              episode: lastMessage.episode,
              max_value: lastMessage.max_value
            }
            // Check if entry already exists (update) or add new
            const existingIndex = prev.findIndex(
              e => (e.episode || e.iteration) === lastMessage.episode
            )
            if (existingIndex >= 0) {
              const updated = [...prev]
              updated[existingIndex] = newEntry
              return updated
            } else {
              return [...prev, newEntry]
            }
          })
        }
        break

      case 'complete':
        setIsTraining(false)
        if (value_function) {
          setValueFunction(value_function)
        }
        if (newPolicy) {
          setPolicy(newPolicy)
        }
        if (lastMessage.convergence_history) {
          setConvergenceHistory(lastMessage.convergence_history)
        }
        setStatusMessage({
          type: 'success',
          text: `Training completed in ${lastMessage.iterations || iteration} iterations!`
        })
        break

      case 'error':
        setIsTraining(false)
        setIsRunningInference(false)
        setStatusMessage({
          type: 'error',
          text: `Error: ${lastMessage.message || 'Unknown error'}`
        })
        break

      // Inference messages
      case 'inference_episode_start':
        setIsRunningInference(true)
        if (lastMessage.state) {
          setInferenceState(lastMessage.state)
          setGridState(lastMessage.state)
        }
        setStatusMessage({
          type: 'info',
          text: `Inference: Starting episode ${lastMessage.episode} of ${lastMessage.total_episodes}`
        })
        break

      case 'inference_step':
        if (lastMessage.step && lastMessage.step.state_visualization) {
          setInferenceState(lastMessage.step.state_visualization)
          setGridState(lastMessage.step.state_visualization)
        }
        if (lastMessage.step) {
          setStatusMessage({
            type: 'info',
            text: `Inference Episode ${lastMessage.episode}: Step ${lastMessage.step.step}, Reward: ${lastMessage.step.total_reward.toFixed(2)}`
          })
        }
        break

      case 'inference_episode_complete':
        setStatusMessage({
          type: 'success',
          text: `Inference Episode ${lastMessage.episode} complete! Steps: ${lastMessage.step_count}, Total Reward: ${lastMessage.total_reward.toFixed(2)}`
        })
        break

      case 'inference_complete':
        setIsRunningInference(false)
        if (lastMessage.summary) {
          const summary = lastMessage.summary
          setStatusMessage({
            type: 'success',
            text: `Inference complete! Avg Reward: ${summary.avg_reward.toFixed(2)}, Avg Steps: ${summary.avg_steps.toFixed(1)}, Success Rate: ${(summary.success_rate * 100).toFixed(1)}%`
          })
        }
        break

      default:
        break
    }
  }, [lastMessage])

  // Create environment when selected
  useEffect(() => {
    if (selectedEnvironment === 'gridworld') {
      createGridWorld()
    } else if (selectedEnvironment === 'frozenlake') {
      createFrozenLake()
    } else if (selectedEnvironment === 'mountaincar') {
      createMountainCar()
    } else if (selectedEnvironment === 'simplemaze') {
      createSimpleMaze()
    }
  }, [selectedEnvironment, parameters.gridSize, parameters.simpleMazeSize])

  const createGridWorld = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/environments/gridworld/create`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          size: parameters.gridSize
        })
      })

      if (!response.ok) {
        throw new Error('Failed to create environment')
      }

      const data = await response.json()
      setSessionId(data.session_id)
      setGridState(data.state)
      setStatusMessage({
        type: 'success',
        text: 'GridWorld environment created successfully!'
      })
    } catch (error) {
      setStatusMessage({
        type: 'error',
        text: `Error creating environment: ${error.message}`
      })
    }
  }

  const createFrozenLake = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/environments/frozenlake/create`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          map_name: parameters.frozenLakeMap || '4x4',
          is_slippery: parameters.isSlippery !== undefined ? parameters.isSlippery : true
        })
      })

      if (!response.ok) {
        throw new Error('Failed to create environment')
      }

      const data = await response.json()
      setSessionId(data.session_id)
      setGridState(data.state)
      setStatusMessage({
        type: 'success',
        text: 'FrozenLake environment created successfully!'
      })
    } catch (error) {
      setStatusMessage({
        type: 'error',
        text: `Error creating environment: ${error.message}`
      })
    }
  }

  const createMountainCar = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/environments/mountaincar/create`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          goal_velocity: parameters.goalVelocity || 0.0,
          position_bins: parameters.positionBins || 40,
          velocity_bins: parameters.velocityBins || 40,
          max_steps: parameters.maxSteps || 200
        })
      })

      if (!response.ok) {
        throw new Error('Failed to create environment')
      }

      const data = await response.json()
      setSessionId(data.session_id)
      setGridState(data.state)
      setStatusMessage({
        type: 'success',
        text: 'MountainCar environment created successfully!'
      })
    } catch (error) {
      setStatusMessage({
        type: 'error',
        text: `Error creating environment: ${error.message}`
      })
    }
  }

  const createSimpleMaze = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/environments/simplemaze/create`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          size: parameters.simpleMazeSize || 5
        })
      })

      if (!response.ok) {
        throw new Error('Failed to create environment')
      }

      const data = await response.json()
      setSessionId(data.session_id)
      setGridState(data.state)
      setStatusMessage({
        type: 'success',
        text: 'Simple Maze environment created successfully!'
      })
    } catch (error) {
      setStatusMessage({
        type: 'error',
        text: `Error creating environment: ${error.message}`
      })
    }
  }


  const handleParameterChange = (key, value) => {
    setParameters(prev => ({
      ...prev,
      [key]: value
    }))
  }

  const handleStartTraining = async () => {
    if (!sessionId || !selectedAlgorithm) {
      setStatusMessage({
        type: 'error',
        text: 'Please select an environment and algorithm first'
      })
      return
    }

    const algorithmConfig = getAlgorithmConfig(selectedAlgorithm)
    if (!algorithmConfig) {
      setStatusMessage({
        type: 'error',
        text: 'Invalid algorithm selected'
      })
      return
    }

    setIsTraining(true)
    setStatusMessage({
      type: 'info',
      text: `Starting ${algorithmConfig.name} training...`
    })
    setConvergenceHistory([])
    setValueFunction(null)
    setPolicy(null)

    try {
      // Build request body with only the parameters this algorithm needs
      const requestBody = {}
      if (algorithmConfig.parameters.includes('gamma')) {
        requestBody.gamma = parameters.gamma
      }
      if (algorithmConfig.parameters.includes('theta')) {
        requestBody.theta = parameters.theta
      }
      if (algorithmConfig.parameters.includes('visualization_speed')) {
        requestBody.visualization_speed = parameters.visualizationSpeed
      }
      // Add other parameters as needed for other algorithms
      if (algorithmConfig.parameters.includes('alpha')) {
        requestBody.alpha = parameters.alpha || 0.1
      }
      if (algorithmConfig.parameters.includes('epsilon')) {
        requestBody.epsilon = parameters.epsilon || 0.1
      }
      if (algorithmConfig.parameters.includes('n')) {
        requestBody.n = parameters.n || 3
      }

      const endpoint = getAlgorithmEndpoint(selectedAlgorithm)
      const response = await fetch(
        `${API_BASE}${endpoint}?session_id=${encodeURIComponent(sessionId)}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify(requestBody)
        }
      )

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to start training' }))
        throw new Error(errorData.detail || 'Failed to start training')
      }

      const data = await response.json()
      setStatusMessage({
        type: 'info',
        text: data.message || `${algorithmConfig.name} started. Updates will appear in real-time.`
      })
    } catch (error) {
      setIsTraining(false)
      setStatusMessage({
        type: 'error',
        text: `Error starting training: ${error.message}`
      })
    }
  }

  const handlePause = () => {
    // TODO: Implement pause functionality
    setStatusMessage({
      type: 'info',
      text: 'Pause functionality coming soon'
    })
  }

  const handleReset = () => {
    setValueFunction(null)
    setPolicy(null)
    setConvergenceHistory([])
    setIsTraining(false)
    setIsRunningInference(false)
    setInferenceState(null)
    setStatusMessage(null)
    if (selectedEnvironment === 'gridworld') {
      createGridWorld()
    } else if (selectedEnvironment === 'frozenlake') {
      createFrozenLake()
    } else if (selectedEnvironment === 'mountaincar') {
      createMountainCar()
    } else if (selectedEnvironment === 'simplemaze') {
      createSimpleMaze()
    }
  }

  const handleRunInference = async () => {
    if (!sessionId) {
      setStatusMessage({
        type: 'error',
        text: 'Please create an environment first'
      })
      return
    }

    // Check if algorithm has been trained
    if (!policy && !valueFunction) {
      setStatusMessage({
        type: 'error',
        text: 'Please train an algorithm first before running inference'
      })
      return
    }

    setIsRunningInference(true)
    setStatusMessage({
      type: 'info',
      text: 'Starting inference...'
    })

    try {
      const response = await fetch(
        `${API_BASE}/api/sessions/${sessionId}/inference?num_episodes=${parameters.numEpisodes}&step_delay=${parameters.stepDelay}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          }
        }
      )

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to start inference' }))
        throw new Error(errorData.detail || 'Failed to start inference')
      }

      const data = await response.json()
      setStatusMessage({
        type: 'info',
        text: data.message || 'Inference started. Updates will appear in real-time.'
      })
    } catch (error) {
      setIsRunningInference(false)
      setStatusMessage({
        type: 'error',
        text: `Error starting inference: ${error.message}`
      })
    }
  }

  const canStart = sessionId && selectedAlgorithm && !isTraining && !isRunningInference
  const canRunInference = sessionId && (policy || valueFunction) && !isTraining && !isRunningInference

  return (
    <div className="app">
      <header className="header">
        <h1>RL Competition Platform</h1>
      </header>

      <div className="main-container">
        <aside className="sidebar">
          <div className="sidebar-section">
            <h2>Environment</h2>
            <EnvironmentSelector
              selectedEnvironment={selectedEnvironment}
              onSelect={setSelectedEnvironment}
            />
          </div>

          <div className="sidebar-section">
            <h2>Algorithm</h2>
            <AlgorithmSelector
              selectedAlgorithm={selectedAlgorithm}
              onSelect={setSelectedAlgorithm}
            />
          </div>

          <div className="sidebar-section">
            <h2>Parameters</h2>
            <ParameterControls
              parameters={parameters}
              onParameterChange={handleParameterChange}
              selectedEnvironment={selectedEnvironment}
              selectedAlgorithm={selectedAlgorithm}
            />
          </div>

          {statusMessage && (
            <div className={`status-message ${statusMessage.type}`}>
              {statusMessage.text}
            </div>
          )}

          <div style={{ marginTop: '1rem', fontSize: '0.8rem', color: '#7f8c8d' }}>
            WebSocket: {isConnected ? '🟢 Connected' : '🔴 Disconnected'}
          </div>
        </aside>

        <main className="content-area">
          <div className="visualization-container">
            <div className="visualization-panel">
              <h3>
                {selectedEnvironment === 'mountaincar' ? 'Mountain Car Visualization' :
                 selectedEnvironment === 'simplemaze' ? 'Simple Maze Visualization' :
                 'Grid Visualization'}
              </h3>
              {selectedEnvironment === 'mountaincar' ? (
                <MountainCarVisualization
                  gridState={gridState}
                  valueFunction={valueFunction}
                  policy={policy}
                />
              ) : (
                <GridVisualization
                  gridState={gridState}
                  valueFunction={valueFunction}
                  policy={policy}
                  size={selectedEnvironment === 'simplemaze' ? (parameters.simpleMazeSize || 5) : parameters.gridSize}
                />
              )}
            </div>

            <div className="visualization-panel">
              <h3>Learning Progress</h3>
              <EnhancedLearningGraph 
                convergenceHistory={convergenceHistory} 
                valueFunction={valueFunction}
              />
            </div>

            <div className="visualization-panel">
              <h3>Value Function Statistics</h3>
              <ValueFunctionStats valueFunction={valueFunction} />
            </div>
          </div>

          <ControlPanel
            isTraining={isTraining}
            onStart={handleStartTraining}
            onPause={handlePause}
            onReset={handleReset}
            onInference={handleRunInference}
            canStart={canStart}
            canRunInference={canRunInference}
            isRunningInference={isRunningInference}
          />
        </main>
      </div>
    </div>
  )
}

export default App


import React from 'react'

export default function ControlPanel({ 
  isTraining, 
  onStart, 
  onPause, 
  onReset,
  onInference,
  canStart,
  canRunInference,
  isRunningInference
}) {
  return (
    <div className="control-panel">
      <button
        className="button button-primary"
        onClick={onStart}
        disabled={!canStart || isTraining || isRunningInference}
      >
        {isTraining ? 'Training...' : 'Start Training'}
      </button>
      <button
        className="button button-primary"
        onClick={onInference}
        disabled={!canRunInference || isTraining || isRunningInference}
        style={{ marginLeft: '0.5rem' }}
      >
        {isRunningInference ? 'Running Inference...' : 'Run Inference'}
      </button>
      <button
        className="button button-secondary"
        onClick={onPause}
        disabled={!isTraining}
      >
        Pause
      </button>
      <button
        className="button button-secondary"
        onClick={onReset}
      >
        Reset
      </button>
    </div>
  )
}


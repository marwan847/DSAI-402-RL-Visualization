import React from 'react'
import { algorithms } from '../config/algorithms'

export default function AlgorithmSelector({ selectedAlgorithm, onSelect }) {
  const algorithmList = Object.entries(algorithms).map(([id, config]) => ({
    id,
    name: config.name
  }))

  return (
    <div className="input-group">
      <label>Algorithm</label>
      <select
        className="select"
        value={selectedAlgorithm}
        onChange={(e) => onSelect(e.target.value)}
      >
        <option value="">Select algorithm...</option>
        {algorithmList.map(alg => (
          <option key={alg.id} value={alg.id}>{alg.name}</option>
        ))}
      </select>
      {selectedAlgorithm && algorithms[selectedAlgorithm] && (
        <small style={{ color: '#7f8c8d', fontSize: '0.8rem', marginTop: '0.5rem', display: 'block' }}>
          {algorithms[selectedAlgorithm].description}
        </small>
      )}
    </div>
  )
}


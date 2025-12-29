import React, { useMemo } from 'react'

export default function GridVisualization({ 
  gridState, 
  valueFunction, 
  policy, 
  size 
}) {
  const gridData = useMemo(() => {
    if (!gridState || !size) return null

    const grid = []
    for (let i = 0; i < size; i++) {
      const row = []
      for (let j = 0; j < size; j++) {
        const cellType = gridState.grid?.[i]?.[j] || 'empty'
        const stateIndex = i * size + j
        const value = valueFunction?.[stateIndex] || 0
        const cellPolicy = policy?.[stateIndex] || null
        
        row.push({
          type: cellType,
          value: value,
          policy: cellPolicy,
          position: [i, j]
        })
      }
      grid.push(row)
    }
    return grid
  }, [gridState, valueFunction, policy, size])

  const getCellColor = (cell) => {
    if (cell.type === 'goal') return '#2ecc71'  // Green
    if (cell.type === 'obstacle') return '#e74c3c'  // Red
    if (cell.type === 'wall') return '#34495e'  // Dark gray for walls
    if (cell.type === 'hole') return '#e74c3c'  // Red (same as obstacles - terminal states)
    if (cell.type === 'agent') return '#3498db'  // Blue
    if (cell.type === 'frozen') {
      // Frozen cells: use value function coloring or light blue
      if (valueFunction && cell.value !== undefined) {
        const maxValue = Math.max(...valueFunction.filter(v => v !== undefined))
        const minValue = Math.min(...valueFunction.filter(v => v !== undefined))
        const range = maxValue - minValue
        
        if (range === 0) return '#d5e8f3'  // Light blue for frozen
        
        const normalized = (cell.value - minValue) / range
        // Interpolate from red (low) to green (high)
        const red = Math.floor(255 * (1 - normalized))
        const green = Math.floor(255 * normalized)
        return `rgb(${red}, ${green}, 100)`
      }
      return '#d5e8f3'  // Light blue for frozen cells
    }
    
    // Color based on value function for empty cells
    if (valueFunction && cell.value !== undefined) {
      const maxValue = Math.max(...valueFunction.filter(v => v !== undefined))
      const minValue = Math.min(...valueFunction.filter(v => v !== undefined))
      const range = maxValue - minValue
      
      if (range === 0) return '#ecf0f1'
      
      const normalized = (cell.value - minValue) / range
      // Interpolate from red (low) to green (high)
      const red = Math.floor(255 * (1 - normalized))
      const green = Math.floor(255 * normalized)
      return `rgb(${red}, ${green}, 100)`
    }
    
    return '#ecf0f1'  // Default gray
  }

  const getPolicyArrow = (cellPolicy, cellType) => {
    if (!cellPolicy) return null
    
    // Don't show arrows on agent, goal, obstacle, wall, or hole cells (terminal states)
    if (cellType === 'agent' || cellType === 'goal' || cellType === 'obstacle' || cellType === 'wall' || cellType === 'hole') {
      return null
    }
    
    // Find the action with highest probability
    const maxProb = Math.max(...cellPolicy)
    const bestActions = cellPolicy
      .map((prob, action) => ({ action, prob }))
      .filter(({ prob }) => Math.abs(prob - maxProb) < 0.01)
      .map(({ action }) => action)
    
    // If multiple best actions, show first one
    const action = bestActions[0]
    
    const arrows = {
      0: '↑', // up
      1: '↓', // down
      2: '←', // left
      3: '→'  // right
    }
    
    return arrows[action] || null
  }

  if (!gridData) {
    return (
      <div className="grid-container">
        <p style={{ color: '#7f8c8d' }}>No grid data available</p>
      </div>
    )
  }

  return (
    <div className="grid-container">
      <div 
        className="grid"
        style={{
          gridTemplateColumns: `repeat(${size}, 1fr)`
        }}
      >
        {gridData.map((row, i) =>
          row.map((cell, j) => (
            <div
              key={`${i}-${j}`}
              className={`cell ${cell.type}`}
              style={{
                backgroundColor: getCellColor(cell),
                color: cell.type === 'empty' ? '#2c3e50' : 'white'
              }}
            >
              {cell.type === 'agent' && 'Agent'}
              {cell.type === 'goal' && 'Goal'}
              {cell.type === 'obstacle' && '⬛'}
              {cell.type === 'wall' && '⬛'}
              {cell.type === 'hole' && 'Hole'}
              {cell.policy && (
                <span className="arrow">{getPolicyArrow(cell.policy, cell.type)}</span>
              )}
              {valueFunction && (cell.type === 'empty' || cell.type === 'frozen') && (
                <div style={{
                  fontSize: '0.6rem',
                  marginTop: '1.5rem',
                  fontWeight: 'normal'
                }}>
                  {cell.value.toFixed(2)}
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  )
}


import React, { useMemo } from 'react'

export default function MountainCarVisualization({ 
  gridState, 
  valueFunction, 
  policy 
}) {
  const mountainData = useMemo(() => {
    if (!gridState) return null

    const position = gridState.position || 0
    const velocity = gridState.velocity || 0
    const positionRange = gridState.position_range || [-1.2, 0.6]
    const goalPosition = gridState.goal_position || 0.5
    
    return {
      position,
      velocity,
      positionRange,
      goalPosition,
      stateIndex: gridState.state_index || 0
    }
  }, [gridState])

  // Mountain function: sin(3 * position) to create the valley and hills
  // This matches Gymnasium's Mountain Car environment
  const getMountainHeight = (pos) => {
    return Math.sin(3 * pos) * 0.15
  }
  
  // Get track Y position (car sits on track)
  const getTrackY = (pos) => {
    return 70 - getMountainHeight(pos) * 40 // Track at 70% from top, with height variation
  }

  // Normalize position to canvas coordinates
  const normalizePosition = (pos) => {
    if (!mountainData) return 0
    const [minPos, maxPos] = mountainData.positionRange
    return ((pos - minPos) / (maxPos - minPos)) * 100
  }

  if (!mountainData) {
    return (
      <div className="mountain-car-container">
        <p style={{ color: '#7f8c8d' }}>No Mountain Car data available</p>
      </div>
    )
  }

  const carX = normalizePosition(mountainData.position)
  const goalX = normalizePosition(mountainData.goalPosition)
  const carY = getTrackY(mountainData.position)
  const goalY = getTrackY(mountainData.goalPosition)

  // Generate track points for visualization
  const trackPoints = []
  const [minPos, maxPos] = mountainData.positionRange
  for (let i = 0; i <= 200; i++) {
    const pos = minPos + (i / 200) * (maxPos - minPos)
    const x = (i / 200) * 100
    const y = getTrackY(pos)
    trackPoints.push({ x, y })
  }
  
  // Calculate track slope at car position for car rotation
  const slope = (getTrackY(mountainData.position + 0.01) - getTrackY(mountainData.position)) / 0.01
  const carAngle = Math.atan(slope) * 180 / Math.PI

  return (
    <div className="mountain-car-container" style={{ 
      width: '100%', 
      height: '400px', 
      position: 'relative',
      backgroundColor: '#87CEEB',
      borderRadius: '8px',
      overflow: 'hidden',
      border: '2px solid #34495e'
    }}>
      {/* Sky gradient */}
      <div style={{
        position: 'absolute',
        top: 0,
        left: 0,
        right: 0,
        height: '60%',
        background: 'linear-gradient(to bottom, #87CEEB 0%, #E0F6FF 100%)'
      }} />
      
      {/* Ground */}
      <div style={{
        position: 'absolute',
        bottom: 0,
        left: 0,
        right: 0,
        height: '40%',
        backgroundColor: '#8B7355'
      }} />

      {/* SVG for track and car */}
      <svg 
        width="100%" 
        height="100%" 
        style={{ position: 'absolute', top: 0, left: 0 }}
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
      >
        {/* Mountain track */}
        <path
          d={`M ${trackPoints.map(p => `${p.x},${p.y}`).join(' L ')}`}
          fill="none"
          stroke="#654321"
          strokeWidth="0.5"
          strokeLinecap="round"
        />
        
        {/* Track fill (ground) */}
        <path
          d={`M 0,100 L ${trackPoints.map(p => `${p.x},${p.y}`).join(' L ')} L 100,100 Z`}
          fill="#8B7355"
          opacity="0.8"
        />

        {/* Goal flag */}
        <g transform={`translate(${goalX}, ${goalY - 3})`}>
          {/* Flag pole */}
          <line
            x1="0"
            y1="0"
            x2="0"
            y2="4"
            stroke="#2ecc71"
            strokeWidth="0.4"
          />
          {/* Flag */}
          <polygon
            points="0,0 2.5,1.5 0,3"
            fill="#e74c3c"
          />
        </g>

        {/* Car */}
        <g transform={`translate(${carX}, ${carY}) rotate(${carAngle})`}>
          {/* Car body */}
          <rect
            x="-1.2"
            y="-0.6"
            width="2.4"
            height="1.2"
            fill="#3498db"
            stroke="#2c3e50"
            strokeWidth="0.15"
            rx="0.3"
          />
          {/* Car windows */}
          <rect
            x="-0.8"
            y="-0.4"
            width="1.6"
            height="0.6"
            fill="#87CEEB"
            opacity="0.6"
            rx="0.2"
          />
          {/* Car wheels */}
          <circle cx="-0.7" cy="0.6" r="0.35" fill="#2c3e50" />
          <circle cx="0.7" cy="0.6" r="0.35" fill="#2c3e50" />
          {/* Wheel rims */}
          <circle cx="-0.7" cy="0.6" r="0.2" fill="#7f8c8d" />
          <circle cx="0.7" cy="0.6" r="0.2" fill="#7f8c8d" />
        </g>

        {/* Arrow markers for velocity */}
        <defs>
          <marker
            id="arrowhead-right"
            markerWidth="3"
            markerHeight="3"
            refX="2"
            refY="1.5"
            orient="auto"
          >
            <polygon points="0 0, 3 1.5, 0 3" fill="#2ecc71" />
          </marker>
          <marker
            id="arrowhead-left"
            markerWidth="3"
            markerHeight="3"
            refX="0"
            refY="1.5"
            orient="auto"
          >
            <polygon points="3 0, 0 1.5, 3 3" fill="#e74c3c" />
          </marker>
        </defs>

        {/* Velocity indicator (arrow showing direction and magnitude) */}
        {Math.abs(mountainData.velocity) > 0.001 && (
          <g transform={`translate(${carX}, ${carY - 2})`}>
            <line
              x1="0"
              y1="0"
              x2={mountainData.velocity * 100}
              y2="0"
              stroke={mountainData.velocity > 0 ? "#2ecc71" : "#e74c3c"}
              strokeWidth="0.3"
              markerEnd={mountainData.velocity > 0 ? "url(#arrowhead-right)" : "url(#arrowhead-left)"}
              opacity="0.8"
            />
          </g>
        )}
      </svg>

      {/* Info overlay */}
      <div style={{
        position: 'absolute',
        top: '10px',
        left: '10px',
        backgroundColor: 'rgba(255, 255, 255, 0.9)',
        padding: '8px 12px',
        borderRadius: '4px',
        fontSize: '0.85rem',
        fontFamily: 'monospace',
        boxShadow: '0 2px 4px rgba(0,0,0,0.2)'
      }}>
        <div><strong>Position:</strong> {mountainData.position.toFixed(3)}</div>
        <div><strong>Velocity:</strong> {mountainData.velocity.toFixed(4)}</div>
        <div><strong>Goal:</strong> {mountainData.goalPosition}</div>
        {mountainData.position >= mountainData.goalPosition && (
          <div style={{ color: '#2ecc71', fontWeight: 'bold' }}>✓ Goal Reached!</div>
        )}
      </div>

      {/* Value function display (if available) */}
      {valueFunction && gridState.state_index !== undefined && (
        <div style={{
          position: 'absolute',
          bottom: '10px',
          right: '10px',
          backgroundColor: 'rgba(255, 255, 255, 0.9)',
          padding: '8px 12px',
          borderRadius: '4px',
          fontSize: '0.85rem',
          fontFamily: 'monospace',
          boxShadow: '0 2px 4px rgba(0,0,0,0.2)'
        }}>
          <div><strong>State:</strong> {gridState.state_index}</div>
          <div><strong>Value:</strong> {valueFunction[gridState.state_index]?.toFixed(2) || 'N/A'}</div>
        </div>
      )}
    </div>
  )
}


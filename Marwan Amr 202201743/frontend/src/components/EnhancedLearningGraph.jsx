import React from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'

export default function EnhancedLearningGraph({ convergenceHistory, valueFunction }) {
  if (!convergenceHistory || convergenceHistory.length === 0) {
    return (
      <div style={{ 
        display: 'flex', 
        alignItems: 'center', 
        justifyContent: 'center', 
        height: '400px',
        color: '#7f8c8d'
      }}>
        <p>Learning data will appear here during training</p>
      </div>
    )
  }

  // Process convergence history data
  // Note: convergence_history contains max_value over time (and delta for model-based algorithms)
  const data = convergenceHistory.map((entry, index) => {
    return {
      iteration: entry.iteration || entry.episode || index,
      maxValue: entry.max_value || 0,
      delta: entry.delta || 0,
      totalSteps: entry.total_steps || null
    }
  })

  return (
    <ResponsiveContainer width="100%" height={400}>
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis 
          dataKey="iteration" 
          label={{ value: 'Iteration/Episode', position: 'insideBottom', offset: -5 }}
        />
        <YAxis 
          label={{ value: 'Value', angle: -90, position: 'insideLeft' }}
        />
        {data.some(d => d.delta !== undefined && d.delta > 0) && (
          <YAxis 
            yAxisId="delta"
            orientation="right"
            label={{ value: 'Delta', angle: 90, position: 'insideRight' }}
          />
        )}
        <Tooltip />
        <Legend />
        <Line 
          type="monotone" 
          dataKey="maxValue" 
          stroke="#3498db" 
          strokeWidth={2}
          name="Max Value"
          dot={{ r: 2 }}
        />
        {data.some(d => d.delta !== undefined && d.delta > 0) && (
          <Line 
            type="monotone" 
            dataKey="delta" 
            stroke="#f39c12" 
            strokeWidth={1.5}
            name="Delta (Convergence)"
            dot={{ r: 1 }}
            strokeDasharray="5 5"
            yAxisId="delta"
          />
        )}
      </LineChart>
    </ResponsiveContainer>
  )
}


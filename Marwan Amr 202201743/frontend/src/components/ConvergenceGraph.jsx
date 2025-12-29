import React from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'

export default function ConvergenceGraph({ convergenceHistory }) {
  if (!convergenceHistory || convergenceHistory.length === 0) {
    return (
      <div style={{ 
        display: 'flex', 
        alignItems: 'center', 
        justifyContent: 'center', 
        height: '400px',
        color: '#7f8c8d'
      }}>
        <p>Convergence data will appear here during training</p>
      </div>
    )
  }

  const data = convergenceHistory.map((entry, index) => ({
    iteration: entry.iteration || index,
    maxValue: entry.max_value || 0,
    policyStable: entry.policy_stable ? 1 : 0
  }))

  return (
    <ResponsiveContainer width="100%" height={400}>
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis 
          dataKey="iteration" 
          label={{ value: 'Iteration', position: 'insideBottom', offset: -5 }}
        />
        <YAxis 
          label={{ value: 'Max Value', angle: -90, position: 'insideLeft' }}
        />
        <Tooltip />
        <Legend />
        <Line 
          type="monotone" 
          dataKey="maxValue" 
          stroke="#3498db" 
          strokeWidth={2}
          name="Max Value"
          dot={{ r: 3 }}
        />
        <Line 
          type="monotone" 
          dataKey="policyStable" 
          stroke="#2ecc71" 
          strokeWidth={2}
          name="Policy Stable"
          dot={{ r: 3 }}
        />
      </LineChart>
    </ResponsiveContainer>
  )
}


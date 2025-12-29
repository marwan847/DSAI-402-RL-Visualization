import React, { useMemo } from 'react'

export default function ValueFunctionStats({ valueFunction }) {
  const stats = useMemo(() => {
    if (!valueFunction || !Array.isArray(valueFunction) || valueFunction.length === 0) {
      return null
    }

    const values = valueFunction.filter(v => v !== undefined && v !== null)
    if (values.length === 0) return null

    const min = Math.min(...values)
    const max = Math.max(...values)
    const mean = values.reduce((a, b) => a + b, 0) / values.length
    const variance = values.reduce((sq, v) => sq + Math.pow(v - mean, 2), 0) / values.length
    const std = Math.sqrt(variance)
    const positive = values.filter(v => v > 0).length
    const negative = values.filter(v => v < 0).length
    const zero = values.filter(v => Math.abs(v) < 1e-10).length

    return {
      min,
      max,
      mean,
      std,
      range: max - min,
      positive,
      negative,
      zero,
      total: values.length
    }
  }, [valueFunction])

  if (!stats) {
    return (
      <div style={{ 
        padding: '1rem',
        backgroundColor: '#f8f9fa',
        borderRadius: '8px',
        color: '#7f8c8d',
        border: '1px solid #dee2e6'
      }}>
        <h4 style={{ marginTop: 0, marginBottom: '0.5rem' }}>Value Function Statistics</h4>
        <p style={{ margin: 0 }}>No value function data available</p>
      </div>
    )
  }

  return (
    <div style={{ 
      padding: '1rem',
      backgroundColor: '#f8f9fa',
      borderRadius: '8px',
      border: '1px solid #dee2e6'
    }}>
      <h4 style={{ marginTop: 0, marginBottom: '1rem' }}>Value Function Statistics</h4>
      <div style={{ 
        display: 'grid', 
        gridTemplateColumns: 'repeat(2, 1fr)', 
        gap: '0.75rem',
        fontSize: '0.9rem'
      }}>
        <div>
          <strong>Min:</strong> <span style={{ color: '#e74c3c' }}>{stats.min.toFixed(4)}</span>
        </div>
        <div>
          <strong>Max:</strong> <span style={{ color: '#2ecc71' }}>{stats.max.toFixed(4)}</span>
        </div>
        <div>
          <strong>Mean:</strong> {stats.mean.toFixed(4)}
        </div>
        <div>
          <strong>Std Dev:</strong> {stats.std.toFixed(4)}
        </div>
        <div>
          <strong>Range:</strong> {stats.range.toFixed(4)}
        </div>
        <div>
          <strong>Total States:</strong> {stats.total}
        </div>
        <div>
          <strong>Positive:</strong> <span style={{ color: '#2ecc71' }}>{stats.positive}</span>
        </div>
        <div>
          <strong>Negative:</strong> <span style={{ color: '#e74c3c' }}>{stats.negative}</span>
        </div>
        {stats.zero > 0 && (
          <div>
            <strong>Zero:</strong> {stats.zero}
          </div>
        )}
      </div>
    </div>
  )
}



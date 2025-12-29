import React from 'react'

export default function EnvironmentSelector({ selectedEnvironment, onSelect }) {
  const environments = [
    { id: 'gridworld', name: 'GridWorld' },
    { id: 'mountaincar', name: 'MountainCar' },
    { id: 'frozenlake', name: 'FrozenLake' },
    { id: 'simplemaze', name: 'Simple Maze' }
  ]

  return (
    <div className="input-group">
      <label>Environment</label>
      <select
        className="select"
        value={selectedEnvironment}
        onChange={(e) => onSelect(e.target.value)}
      >
        <option value="">Select environment...</option>
        {environments.map(env => (
          <option key={env.id} value={env.id}>{env.name}</option>
        ))}
      </select>
    </div>
  )
}


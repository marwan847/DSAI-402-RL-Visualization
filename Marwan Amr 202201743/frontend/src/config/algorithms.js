// Algorithm configuration and metadata
export const algorithms = {
  'policy-evaluation': {
    name: 'Policy Evaluation',
    endpoint: '/api/algorithms/policy-evaluation/run',
    parameters: ['gamma', 'theta', 'visualization_speed'],
    description: 'Policy Evaluation evaluates a given policy to compute its value function. Uses a random policy if none is provided.'
  },
  'policy-iteration': {
    name: 'Policy Iteration',
    endpoint: '/api/algorithms/policy-iteration/run',
    parameters: ['gamma', 'theta', 'visualization_speed'],
    description: 'Policy Iteration alternates between policy evaluation and policy improvement until convergence.'
  },
  'value-iteration': {
    name: 'Value Iteration',
    endpoint: '/api/algorithms/value-iteration/run',
    parameters: ['gamma', 'theta', 'visualization_speed'],
    description: 'Value Iteration iteratively updates the value function until convergence.'
  },
  'monte-carlo': {
    name: 'Monte Carlo',
    endpoint: '/api/algorithms/monte-carlo/run',
    parameters: ['gamma', 'epsilon', 'alpha', 'visualization_speed'],
    description: 'Monte Carlo methods learn from complete episodes.'
  },
  'td': {
    name: 'Temporal Difference',
    endpoint: '/api/algorithms/td/run',
    parameters: ['gamma', 'alpha', 'visualization_speed'],
    description: 'TD learning updates estimates based on other learned estimates.'
  },
  'n-step-td': {
    name: 'n-step TD',
    endpoint: '/api/algorithms/n-step-td/run',
    parameters: ['gamma', 'alpha', 'n', 'visualization_speed'],
    description: 'n-step TD methods use n-step returns for updates.'
  },
  'sarsa': {
    name: 'SARSA',
    endpoint: '/api/algorithms/sarsa/run',
    parameters: ['gamma', 'alpha', 'epsilon', 'visualization_speed'],
    description: 'SARSA is an on-policy TD control algorithm.'
  },
  'q-learning': {
    name: 'Q-learning',
    endpoint: '/api/algorithms/q-learning/run',
    parameters: ['gamma', 'alpha', 'epsilon', 'visualization_speed'],
    description: 'Q-learning is an off-policy TD control algorithm.'
  }
}

export const getAlgorithmConfig = (algorithmId) => {
  return algorithms[algorithmId] || null
}

export const getAlgorithmEndpoint = (algorithmId) => {
  const config = getAlgorithmConfig(algorithmId)
  return config ? config.endpoint : null
}

export const getAlgorithmParameters = (algorithmId) => {
  const config = getAlgorithmConfig(algorithmId)
  return config ? config.parameters : []
}


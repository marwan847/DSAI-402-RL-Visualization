# RL Competition Frontend

React frontend for the Reinforcement Learning Competition Platform.

## Setup

1. Install dependencies:
```bash
npm install
```

2. Start the development server:
```bash
npm run dev
```

The app will be available at `http://localhost:5173`

## Features

- Environment selection (GridWorld, CartPole, MountainCar, FrozenLake)
- Algorithm selection (Policy Iteration, Value Iteration, etc.)
- Real-time parameter adjustment
- Live visualization of training process
- WebSocket integration for real-time updates

## Components

- `EnvironmentSelector` - Select RL environment
- `AlgorithmSelector` - Select RL algorithm
- `ParameterControls` - Adjust algorithm parameters
- `GridVisualization` - Visualize grid world with value function and policy
- `ConvergenceGraph` - Show convergence metrics over time
- `ControlPanel` - Start, pause, reset controls


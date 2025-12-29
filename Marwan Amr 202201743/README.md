## RL Competition Platform

Interactive platform for experimenting with classic **reinforcement learning algorithms** across multiple **environments**, with **live parameter control** and **rich visualizations** of learning dynamics.

---

## Implemented Algorithms

### Model-based algorithms

- **Policy Evaluation**
  - Computes the value function \(V^\pi\) for a fixed policy.
  - Supports configurable **discount factor** and **convergence threshold**.
  - Streams value updates for visualization over WebSocket.

- **Policy Iteration**
  - Alternates between **policy evaluation** and **policy improvement** until the policy is stable.
  - Tracks **max value** and **policy stability** over iterations for convergence plots.

- **Value Iteration**
  - Iteratively updates the value function using the Bellman optimality equation.
  - Converges directly to an optimal value function and corresponding greedy policy.

### Model-free algorithms

- **Monte Carlo**
  - Episodic, sample-based method using **returns** from complete episodes.
  - Learns state or state–action values from trajectories without a model of the environment.

- **Temporal Difference (TD(0))**
  - Incrementally updates value estimates using **bootstrapping** from the next state.
  - Bridges Monte Carlo and dynamic programming approaches.

- **n-step TD**
  - Generalizes TD(0) and Monte Carlo with an adjustable **n-step return**.
  - Tradeoff between bias and variance controlled by `n`.

- **SARSA**
  - **On-policy** TD control algorithm.
  - Updates \(Q(s,a)\) using the actually taken action in the next state.

- **Q-learning**
  - **Off-policy** TD control algorithm.
  - Updates towards the **max** over next-state actions, independent of behavior policy.

All algorithms are exposed via REST endpoints (e.g. `/api/algorithms/policy-iteration/run`, `/api/algorithms/q-learning/run`) and stream intermediate results over WebSocket for real-time visualization.

---

## Implemented Environments

Backend environments live under `backend/app/environments` and are selectable in the UI.

- **GridWorld (`gridworld`)**
  - Discrete 2D grid with **walls**, **obstacles**, **goal**, and **agent**.
  - Configurable **grid size** from the frontend.
  - Ideal for visualizing value heatmaps and arrow policies.

- **FrozenLake (`frozen_lake`)**
  - Grid-based environment inspired by Gymnasium’s FrozenLake.
  - Supports:
    - **Map selection** (`4x4`, `8x8`).
    - **Slippery vs non-slippery** dynamics (stochastic vs deterministic transitions).

- **MountainCar (`mountain_car`)**
  - Classic continuous control benchmark; car must drive up a hill using momentum.
  - Discretized for tabular methods using:
    - **Position bins**
    - **Velocity bins**
    - **Max steps per episode**
    - **Goal velocity threshold**

- **Simple Maze (`simple_maze`)**
  - Grid-based maze with configurable **maze size**.
  - Suitable for path-finding and exploration vs exploitation studies.

---

## Parameter Adjustment Capabilities

All key algorithm and environment parameters are exposed in the React `ParameterControls` panel for **interactive tuning**.

### Algorithm parameters

For each selected algorithm, the UI shows only the relevant parameters (driven by `frontend/src/config/algorithms.js`):

- **Discount factor (`gamma`)**
  - Range: 0.00–1.00 (slider).
  - Controls how strongly future rewards are weighted vs immediate rewards.

- **Convergence threshold (`theta`)**
  - Numeric input typically between \(10^{-10}\) and \(10^{-3}\).
  - Smaller values = more precise value estimates but more iterations.

- **Learning rate (`alpha`)**
  - Range: 0.00–1.00 (slider).
  - Step size for TD/Monte Carlo/Q-learning updates.

- **Epsilon (`epsilon`)**
  - Range: 0.00–1.00 (slider).
  - Exploration rate for **epsilon-greedy** policies (0 = greedy, 1 = fully random).

- **n-step parameter (`n`)**
  - Integer 1–20.
  - Number of steps used to compute the n-step return in n-step TD.

- **Visualization speed (`visualization_speed`)**
  - Range: 0.0–2.0 seconds (slider).
  - Global delay between iterations/updates to slow down or speed up the animation.

### Environment parameters

Depending on the selected environment, additional controls are available:

- **GridWorld**
  - **Grid size**: choice of 5×5, 6×6, 7×7, 8×8, 10×10.

- **FrozenLake**
  - **Map type**: `4x4` (default) or `8x8`.
  - **Slippery ice**: boolean toggle controlling stochastic transitions.

- **MountainCar**
  - **Position bins**: discretization of the position dimension (10–100).
  - **Velocity bins**: discretization of the velocity dimension (10–100).
  - **Max steps**: max steps per episode (100–500).
  - **Goal velocity**: velocity threshold at the goal (e.g. 0.0–0.1).

- **Simple Maze**
  - **Maze size**: 5×5, 6×6, 7×7, 8×8, or 10×10.

### Inference / rollout settings

In addition to training parameters, the panel exposes:

- **Number of episodes (`numEpisodes`)**
  - How many evaluation episodes to run when executing inference.

- **Step delay (`stepDelay`)**
  - Range: 0.0–5.0 seconds.
  - Controls how fast the agent moves during inference animations.

---

## Visualization Techniques

The frontend uses React components plus Recharts and custom SVG to visualize learning:

- **Grid-based value and policy visualization (`GridVisualization`)**
  - Renders the environment as a grid with cells labeled as **agent**, **goal**, **obstacle**, **wall**, **hole**, or **frozen/empty**.
  - **Color-coding**:
    - Goals: green.
    - Obstacles/holes: red.
    - Walls: dark gray.
    - Agent: blue.
    - Empty/frozen cells: colored by **value function** using a red–green gradient.
  - **Policy arrows**:
    - For each non-terminal cell, an arrow (↑, ↓, ←, →) indicates the greedy action based on the learned policy.
  - **Numeric values**:
    - Each non-terminal cell may display `V(s)` to two decimal places for precise inspection.

- **Mountain Car visualization (`MountainCarVisualization`)**
  - Custom SVG rendering of the **sinusoidal track** \(y = \sin(3x)\) mimicking the Gymnasium environment.
  - Shows:
    - The **car** on the hill with orientation aligned to track slope.
    - A **goal flag** at the target position.
    - A **velocity arrow** (color-coded by direction and magnitude).
    - Overlay with **position**, **velocity**, goal position, and optionally the current state value.

- **Convergence and learning curves**
  - `ConvergenceGraph`:
    - Line chart (via Recharts) of **max value** over iterations.
    - Binary line indicating when the **policy is stable**.
  - `EnhancedLearningGraph`:
    - Handles both model-based and model-free histories.
    - Plots **max value**, **delta (Bellman error / convergence gap)**, and optionally **total steps per episode**.
    - Shared x-axis annotated as *Iteration/Episode*.

- **Value function statistics (`ValueFunctionStats`)**
  - Summary card computing:
    - **Min, max, mean, standard deviation, range** of value estimates.
    - Counts of **positive**, **negative**, and **zero** values.
  - Helps quickly assess value distribution and convergence characteristics.

- **Control & interaction (`ControlPanel`)**
  - Buttons for **Start Training**, **Run Inference**, **Pause**, and **Reset**.
  - Disabled/enabled states reflect backend session state to avoid invalid actions.
  - Combined with WebSocket updates so the UI stays in sync with the training loop.

---

## Running the Project

- **Backend**
  - See `backend/README.md` for environment setup and server instructions (`uvicorn app.main:app --reload ...`).

- **Frontend**
  - See `frontend/README.md` for installing dependencies and running the Vite dev server.

With both backend and frontend running, you can:

1. Select an **environment** and **algorithm**.
2. Adjust **algorithm**, **environment**, and **inference** parameters.
3. Start training to watch value functions, policies, and convergence metrics evolve **in real time**.



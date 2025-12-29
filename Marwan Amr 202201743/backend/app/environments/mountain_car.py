import numpy as np
import gymnasium as gym
from typing import Tuple, Dict, Any, List, Optional
from .base import BaseEnvironment


class MountainCar(BaseEnvironment):
    """Mountain Car environment using Gymnasium, with discretized state space."""
    
    def __init__(self, goal_velocity: float = 0.0, position_bins: int = 40, 
                 velocity_bins: int = 40, max_steps: int = 200):
        """
        Initialize Mountain Car environment.
        
        Args:
            goal_velocity: Velocity threshold for goal (default 0.0)
            position_bins: Number of bins to discretize position (default 40)
            velocity_bins: Number of bins to discretize velocity (default 40)
            max_steps: Maximum steps per episode (default 200)
        """
        # Create Gymnasium environment
        self.gym_env = gym.make("MountainCar-v0", goal_velocity=goal_velocity)
        self.max_steps = max_steps
        self.step_count = 0
        
        # Discretization parameters
        self.position_bins = position_bins
        self.velocity_bins = velocity_bins
        
        # State space bounds
        self.position_min = -1.2
        self.position_max = 0.6
        self.velocity_min = -0.07
        self.velocity_max = 0.07
        
        # Create bins for discretization
        self.position_bin_size = (self.position_max - self.position_min) / position_bins
        self.velocity_bin_size = (self.velocity_max - self.velocity_min) / velocity_bins
        
        # Discrete state space size
        self.num_states = position_bins * velocity_bins
        self.num_actions = 3  # 0: left, 1: no-op, 2: right
        
        # Current state (continuous)
        self.current_position = None
        self.current_velocity = None
        self.state_index = 0
        
        # Reset to initialize
        self.reset()
    
    def _discretize_state(self, position: float, velocity: float) -> int:
        """
        Discretize continuous state (position, velocity) into a single state index.
        
        Args:
            position: Continuous position value
            velocity: Continuous velocity value
            
        Returns:
            Discrete state index
        """
        # Clip values to bounds
        position = np.clip(position, self.position_min, self.position_max)
        velocity = np.clip(velocity, self.velocity_min, self.velocity_max)
        
        # Convert to bin indices
        pos_bin = int((position - self.position_min) / self.position_bin_size)
        vel_bin = int((velocity - self.velocity_min) / self.velocity_bin_size)
        
        # Clamp to valid bin range
        pos_bin = int(np.clip(pos_bin, 0, self.position_bins - 1))
        vel_bin = int(np.clip(vel_bin, 0, self.velocity_bins - 1))
        
        # Convert 2D bin indices to 1D state index
        state_index = int(pos_bin * self.velocity_bins + vel_bin)
        
        return state_index
    
    def _index_to_continuous(self, state_index: int) -> Tuple[float, float]:
        """
        Convert discrete state index back to continuous (position, velocity).
        
        Args:
            state_index: Discrete state index
            
        Returns:
            Tuple of (position, velocity) at center of bin
        """
        pos_bin = state_index // self.velocity_bins
        vel_bin = state_index % self.velocity_bins
        
        # Get center of bins
        position = self.position_min + (pos_bin + 0.5) * self.position_bin_size
        velocity = self.velocity_min + (vel_bin + 0.5) * self.velocity_bin_size
        
        return position, velocity
    
    def reset(self, seed: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
        """Reset the environment to initial state."""
        if seed is not None:
            obs, info = self.gym_env.reset(seed=seed)
        else:
            obs, info = self.gym_env.reset()
        
        self.current_position = float(obs[0])
        self.current_velocity = float(obs[1])
        self.state_index = self._discretize_state(self.current_position, self.current_velocity)
        self.step_count = 0
        
        # Convert numpy array to list for JSON serialization
        if isinstance(obs, np.ndarray):
            continuous_state = [float(x) for x in obs]
        else:
            continuous_state = [float(x) for x in obs]
        
        return int(self.state_index), {
            'position': float(self.current_position),
            'velocity': float(self.current_velocity),
            'continuous_state': continuous_state
        }
    
    def step(self, action: int) -> Tuple[int, float, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        # Take step in Gymnasium environment
        obs, reward, terminated, truncated, info = self.gym_env.step(action)
        
        # Update state
        self.current_position = float(obs[0])
        self.current_velocity = float(obs[1])
        self.state_index = self._discretize_state(self.current_position, self.current_velocity)
        self.step_count += 1
        
        # Check if episode is done (terminated or truncated)
        done = bool(terminated or truncated or (self.step_count >= self.max_steps))
        
        # Convert numpy array to list for JSON serialization
        if isinstance(obs, np.ndarray):
            continuous_state = [float(x) for x in obs]
        else:
            continuous_state = [float(x) for x in obs]
        
        info_dict = {
            'position': float(self.current_position),
            'velocity': float(self.current_velocity),
            'continuous_state': continuous_state,
            'terminated': bool(terminated),
            'truncated': bool(truncated),
            'step_count': int(self.step_count)
        }
        
        return int(self.state_index), float(reward), done, info_dict
    
    def render(self) -> Dict[str, Any]:
        """Render the current state of the environment."""
        return {
            'position': float(self.current_position),
            'velocity': float(self.current_velocity),
            'state_index': int(self.state_index),
            'step_count': int(self.step_count),
            'position_bins': int(self.position_bins),
            'velocity_bins': int(self.velocity_bins),
            'position_range': [float(self.position_min), float(self.position_max)],
            'velocity_range': [float(self.velocity_min), float(self.velocity_max)],
            'goal_position': 0.5,  # Goal is at position >= 0.5
            'continuous_state': [float(self.current_position), float(self.current_velocity)]
        }
    
    def get_state(self) -> int:
        """Get current state index."""
        return int(self.state_index)
    
    def get_state_space_size(self) -> int:
        """Get state space size."""
        return int(self.num_states)
    
    def get_action_space_size(self) -> int:
        """Get action space size."""
        return int(self.num_actions)
    
    def get_transition_probabilities(self, state: int, action: int) -> List[Tuple[int, float, float]]:
        """
        Get transition probabilities for state-action pair.
        
        Note: Mountain Car has deterministic transitions, but we return a single transition
        with probability 1.0. The actual next state depends on the continuous dynamics.
        
        Args:
            state: Current state index
            action: Action to take
            
        Returns:
            List of (next_state, probability, reward) tuples
        """
        # Get continuous state from discrete index
        position, velocity = self._index_to_continuous(state)
        
        # Mountain Car dynamics (simplified approximation)
        # In reality, we'd need to simulate the continuous dynamics
        # For now, we return a placeholder that indicates deterministic transition
        # The actual transition will be computed during step()
        
        # This is a simplified approximation - in practice, the continuous dynamics
        # make exact transition probabilities difficult to compute
        # We return the current state with probability 1 as a placeholder
        # The actual algorithm will use the step() function for real transitions
        
        reward = -1.0  # Standard reward per step
        
        return [(state, 1.0, reward)]  # Placeholder - actual transitions happen in step()


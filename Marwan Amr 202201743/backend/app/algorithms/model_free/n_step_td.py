import numpy as np
import time
from typing import Dict, Any, Callable, Optional, List, Tuple
from ..base import BaseAlgorithm
from ...environments.base import BaseEnvironment


class NStepTD(BaseAlgorithm):
    """n-step Temporal Difference (TD) learning algorithm - n-step Q-learning."""
    
    def __init__(self, gamma: float = 0.9, alpha: float = 0.1, n: int = 3,
                 visualization_speed: float = 0.0):
        """
        Initialize n-step TD algorithm.
        
        Args:
            gamma: Discount factor
            alpha: Learning rate
            n: Number of steps for n-step return
            visualization_speed: Delay in seconds between steps (0 = no delay, higher = slower)
        """
        self.gamma = gamma
        self.alpha = alpha
        self.n = n
        self.visualization_speed = visualization_speed
        self.value_function = None
        self.q_values = None  # Q(s,a) table for model-free TD control
        self.policy = None
        self.convergence_history = []
        self.update_callback: Optional[Callable] = None
    
    def set_update_callback(self, callback: Callable):
        """Set callback function for real-time updates."""
        self.update_callback = callback
    
    def _epsilon_greedy_action(self, state: int, num_actions: int, epsilon: float = 0.1) -> int:
        """Select action using epsilon-greedy policy based on Q-values (model-free)."""
        if np.random.random() < epsilon:
            # Explore: random action
            return np.random.randint(num_actions)
        else:
            # Exploit: best action according to Q-values
            q_values_for_state = self.q_values[state, :]
            best_actions = np.where(q_values_for_state == np.max(q_values_for_state))[0]
            return np.random.choice(best_actions)
    
    def _compute_n_step_return(self, rewards: List[float], next_state: int, done: bool) -> float:
        """
        Compute n-step return: R_{t+1} + γR_{t+2} + ... + γ^{n-1}R_{t+n} + γ^n max_a Q(S_{t+n}, a)
        
        Args:
            rewards: List of rewards from the n steps
            next_state: The state after n steps
            done: Whether the episode ended
            
        Returns:
            n-step return value
        """
        n_step_return = 0.0
        
        # Sum discounted rewards
        for i, reward in enumerate(rewards):
            n_step_return += (self.gamma ** i) * reward
        
        # Add bootstrapped value if not terminal
        if not done:
            n_step_return += (self.gamma ** self.n) * np.max(self.q_values[next_state, :])
        
        return n_step_return
    
    def train(self, environment: BaseEnvironment, max_episodes: int = 1000,
              epsilon: float = 0.1, **kwargs) -> Dict[str, Any]:
        """
        Train using n-step TD learning (n-step Q-learning).
        
        Args:
            environment: The environment to train on
            max_episodes: Maximum number of episodes to run
            epsilon: Epsilon for epsilon-greedy policy
            **kwargs: Additional parameters (gamma, alpha, n, visualization_speed can override defaults)
            
        Returns:
            Dictionary with training results
        """
        # Store environment for epsilon_greedy_action
        self.environment = environment
        
        # Override parameters if provided
        self.gamma = kwargs.get('gamma', self.gamma)
        self.alpha = kwargs.get('alpha', self.alpha)
        self.n = kwargs.get('n', self.n)
        self.visualization_speed = kwargs.get('visualization_speed', self.visualization_speed)
        max_episodes = kwargs.get('max_episodes', max_episodes)
        epsilon = kwargs.get('epsilon', epsilon)
        
        num_states = environment.get_state_space_size()
        num_actions = environment.get_action_space_size()
        
        # Initialize Q-values, value function, and policy
        self.q_values = np.zeros((num_states, num_actions))
        self.value_function = np.zeros(num_states)
        self.policy = np.ones((num_states, num_actions)) / num_actions
        self.convergence_history = []
        
        episode = 0
        total_steps = 0
        
        while episode < max_episodes:
            state, _ = environment.reset()
            done = False
            episode_steps = 0
            
            # Buffer to store (state, action, reward) tuples for n-step updates
            buffer: List[Tuple[int, int, float]] = []
            
            while not done:
                # Select action using epsilon-greedy policy
                action = self._epsilon_greedy_action(state, num_actions, epsilon)
                
                # Take step
                next_state, reward, done, _ = environment.step(action)
                
                # Add to buffer
                buffer.append((state, action, reward))
                
                # If buffer has n+1 elements, we can update the state-action from n steps ago
                if len(buffer) > self.n:
                    # Get state-action pair from n steps ago
                    old_state, old_action, _ = buffer[0]
                    
                    # Get rewards from the n steps: buffer[0] to buffer[n-1] contain r_{t+1} to r_{t+n}
                    n_step_rewards = [r for _, _, r in buffer[:self.n]]
                    
                    # Compute n-step return using next_state (which is s_{t+n+1} after n steps)
                    n_step_return = self._compute_n_step_return(n_step_rewards, next_state, done)
                    
                    # Update Q-value: Q(s,a) ← Q(s,a) + α[G_t^(n) - Q(s,a)]
                    td_error = n_step_return - self.q_values[old_state, old_action]
                    self.q_values[old_state, old_action] += self.alpha * td_error
                    
                    # Update value function from Q-values (V(s) = max_a Q(s,a))
                    self.value_function[old_state] = np.max(self.q_values[old_state, :])
                    
                    # Remove oldest entry from buffer
                    buffer.pop(0)
                
                state = next_state
                episode_steps += 1
                total_steps += 1
                
                # Callback for real-time updates (every N steps)
                if total_steps % 10 == 0 and self.update_callback:
                    self.update_callback({
                        'type': 'step_update',
                        'episode': episode,
                        'step': total_steps,
                        'value_function': self.value_function.tolist(),
                        'n': self.n
                    })
                    # Add delay for visualization speed control
                    if self.visualization_speed > 0:
                        time.sleep(self.visualization_speed)
            
            # Process remaining buffer entries at end of episode
            # For each remaining entry, we can do a truncated n-step update
            while len(buffer) > 0:
                old_state, old_action, _ = buffer[0]
                
                # Get rewards from remaining steps (including buffer[0]'s reward)
                remaining_rewards = [r for _, _, r in buffer]
                
                # Compute truncated n-step return (episode ended, so no bootstrapping)
                truncated_return = sum((self.gamma ** i) * r for i, r in enumerate(remaining_rewards))
                
                # Update Q-value
                td_error = truncated_return - self.q_values[old_state, old_action]
                self.q_values[old_state, old_action] += self.alpha * td_error
                
                # Update value function
                self.value_function[old_state] = np.max(self.q_values[old_state, :])
                
                buffer.pop(0)
            
            episode += 1
            
            # Track convergence (every 10 episodes)
            if episode % 10 == 0:
                max_value = float(np.max(self.value_function))
                self.convergence_history.append({
                    'episode': episode,
                    'max_value': max_value,
                    'total_steps': total_steps
                })
                
                # Callback for episode updates
                if self.update_callback:
                    self.update_callback({
                        'type': 'episode_update',
                        'episode': episode,
                        'value_function': self.value_function.tolist(),
                        'max_value': max_value
                    })
                    # Add delay for visualization speed control
                    if self.visualization_speed > 0:
                        time.sleep(self.visualization_speed)
        
        # Update policy based on value function (greedy)
        self.policy = self._update_policy(environment, epsilon)
        
        # Final callback
        if self.update_callback:
            self.update_callback({
                'type': 'complete',
                'episodes': episode,
                'total_steps': total_steps,
                'value_function': self.value_function.tolist(),
                'policy': self.policy.tolist(),
                'convergence_history': self.convergence_history
            })
        
        return {
            'value_function': self.value_function.tolist(),
            'policy': self.policy.tolist(),
            'episodes': episode,
            'total_steps': total_steps,
            'convergence_history': self.convergence_history
        }
    
    def _update_policy(self, environment: BaseEnvironment, epsilon: float) -> np.ndarray:
        """
        Update policy to be epsilon-greedy with respect to Q-values (model-free).
        
        Args:
            environment: The environment
            epsilon: Epsilon for epsilon-greedy policy
            
        Returns:
            Policy matrix (states x actions)
        """
        num_states = environment.get_state_space_size()
        num_actions = environment.get_action_space_size()
        policy = np.zeros((num_states, num_actions))
        
        for s in range(num_states):
            # Use Q-values directly (learned from experience, no model needed)
            q_values_for_state = self.q_values[s, :]
            
            # Epsilon-greedy policy
            best_actions = np.where(q_values_for_state == np.max(q_values_for_state))[0]
            best_action = np.random.choice(best_actions)
            
            # Set policy: (1-ε) probability on best action, ε/num_actions on others
            policy[s, :] = epsilon / num_actions
            policy[s, best_action] += (1 - epsilon)
        
        return policy
    
    def get_policy(self) -> np.ndarray:
        """Get current policy."""
        return self.policy
    
    def get_value_function(self) -> np.ndarray:
        """Get current value function."""
        return self.value_function


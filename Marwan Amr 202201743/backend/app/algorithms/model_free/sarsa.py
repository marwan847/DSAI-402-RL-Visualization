import numpy as np
import time
from typing import Dict, Any, Callable, Optional
from ..base import BaseAlgorithm
from ...environments.base import BaseEnvironment


class SARSA(BaseAlgorithm):
    """SARSA (State-Action-Reward-State-Action) - On-policy TD control algorithm."""
    
    def __init__(self, gamma: float = 0.9, alpha: float = 0.1, epsilon: float = 0.1,
                 visualization_speed: float = 0.0):
        """
        Initialize SARSA algorithm.
        
        Args:
            gamma: Discount factor
            alpha: Learning rate
            epsilon: Epsilon for epsilon-greedy policy
            visualization_speed: Delay in seconds between steps (0 = no delay, higher = slower)
        """
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.visualization_speed = visualization_speed
        self.value_function = None
        self.q_values = None  # Q(s,a) table
        self.policy = None
        self.convergence_history = []
        self.update_callback: Optional[Callable] = None
    
    def set_update_callback(self, callback: Callable):
        """Set callback function for real-time updates."""
        self.update_callback = callback
    
    def _epsilon_greedy_action(self, state: int, num_actions: int) -> int:
        """Select action using epsilon-greedy policy based on Q-values."""
        if np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(num_actions)
        else:
            # Exploit: best action according to Q-values
            q_values_for_state = self.q_values[state, :]
            best_actions = np.where(q_values_for_state == np.max(q_values_for_state))[0]
            return np.random.choice(best_actions)
    
    def train(self, environment: BaseEnvironment, max_episodes: int = 1000, **kwargs) -> Dict[str, Any]:
        """
        Train using SARSA (on-policy TD control).
        
        SARSA update: Q(s,a) ← Q(s,a) + α[R + γQ(s',a') - Q(s,a)]
        where a' is chosen from the current epsilon-greedy policy (on-policy).
        
        Args:
            environment: The environment to train on
            max_episodes: Maximum number of episodes to run
            **kwargs: Additional parameters (gamma, alpha, epsilon, visualization_speed can override defaults)
            
        Returns:
            Dictionary with training results
        """
        # Store environment for epsilon_greedy_action
        self.environment = environment
        
        # Override parameters if provided
        self.gamma = kwargs.get('gamma', self.gamma)
        self.alpha = kwargs.get('alpha', self.alpha)
        self.epsilon = kwargs.get('epsilon', self.epsilon)
        self.visualization_speed = kwargs.get('visualization_speed', self.visualization_speed)
        max_episodes = kwargs.get('max_episodes', max_episodes)
        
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
            
            # SARSA: Select initial action using epsilon-greedy policy
            action = self._epsilon_greedy_action(state, num_actions)
            
            while not done:
                # Take step with current action
                next_state, reward, done, _ = environment.step(action)
                
                # SARSA: Select next action a' from current policy (on-policy)
                if done:
                    # Terminal state: Q(s',a') = 0
                    next_action = None
                    td_target = reward
                else:
                    # Select next action using epsilon-greedy policy
                    next_action = self._epsilon_greedy_action(next_state, num_actions)
                    # SARSA update: Q(s,a) ← Q(s,a) + α[R + γQ(s',a') - Q(s,a)]
                    td_target = reward + self.gamma * self.q_values[next_state, next_action]
                
                # Update Q-value
                td_error = td_target - self.q_values[state, action]
                self.q_values[state, action] += self.alpha * td_error
                
                # Update value function from Q-values (V(s) = max_a Q(s,a))
                self.value_function[state] = np.max(self.q_values[state, :])
                
                # Move to next state and action
                state = next_state
                action = next_action
                episode_steps += 1
                total_steps += 1
                
                # Callback for real-time updates (every N steps)
                if total_steps % 10 == 0 and self.update_callback:
                    self.update_callback({
                        'type': 'step_update',
                        'episode': episode,
                        'step': total_steps,
                        'value_function': self.value_function.tolist(),
                        'td_error': float(td_error)
                    })
                    # Add delay for visualization speed control
                    if self.visualization_speed > 0:
                        time.sleep(self.visualization_speed)
            
            # Update policy to be epsilon-greedy with respect to updated Q-values
            self.policy = self._update_policy(environment)
            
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
        
        # Final policy update
        self.policy = self._update_policy(environment)
        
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
    
    def _update_policy(self, environment: BaseEnvironment) -> np.ndarray:
        """
        Update policy to be epsilon-greedy with respect to Q-values.
        
        Args:
            environment: The environment
            
        Returns:
            Policy matrix (states x actions)
        """
        num_states = environment.get_state_space_size()
        num_actions = environment.get_action_space_size()
        policy = np.zeros((num_states, num_actions))
        
        for s in range(num_states):
            # Use Q-values directly
            q_values_for_state = self.q_values[s, :]
            
            # Epsilon-greedy policy
            best_actions = np.where(q_values_for_state == np.max(q_values_for_state))[0]
            best_action = np.random.choice(best_actions)
            
            # Set policy: (1-ε) probability on best action, ε/num_actions on others
            policy[s, :] = self.epsilon / num_actions
            policy[s, best_action] += (1 - self.epsilon)
        
        return policy
    
    def get_policy(self) -> np.ndarray:
        """Get current policy."""
        return self.policy
    
    def get_value_function(self) -> np.ndarray:
        """Get current value function."""
        return self.value_function



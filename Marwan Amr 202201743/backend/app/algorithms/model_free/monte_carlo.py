import numpy as np
import time
from typing import Dict, Any, Callable, Optional, List, Tuple
from ..base import BaseAlgorithm
from ...environments.base import BaseEnvironment


class MonteCarlo(BaseAlgorithm):

    
    def __init__(self, gamma: float = 0.9, epsilon: float = 0.1, 
                 alpha: float = 0.1, visualization_speed: float = 0.0):

        self.gamma = gamma
        self.epsilon = epsilon
        self.alpha = alpha
        self.visualization_speed = visualization_speed
        self.value_function = None
        self.q_values = None  # Q(s,a) table for Monte Carlo control
        self.policy = None
        self.convergence_history = []
        self.update_callback: Optional[Callable] = None
    
    def set_update_callback(self, callback: Callable):

        self.update_callback = callback
    
    def _epsilon_greedy_action(self, state: int, num_actions: int) -> int:

        if np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(num_actions)
        else:
            # Exploit: best action according to Q-values
            q_values_for_state = self.q_values[state, :]
            best_actions = np.where(q_values_for_state == np.max(q_values_for_state))[0]
            return np.random.choice(best_actions)
    
    def _generate_episode(self, environment: BaseEnvironment) -> List[Tuple[int, int, float]]:

        episode = []
        state, _ = environment.reset()
        done = False
        
        while not done:
            action = self._epsilon_greedy_action(state, environment.get_action_space_size())
            next_state, reward, done, _ = environment.step(action)
            episode.append((state, action, reward))
            state = next_state
        
        return episode
    
    def _compute_returns(self, episode: List[Tuple[int, int, float]]) -> List[float]:

        returns = []
        G = 0
        
        # Compute returns backwards
        for t in reversed(range(len(episode))):
            _, _, reward = episode[t]
            G = reward + self.gamma * G
            returns.insert(0, G)
        
        return returns
    
    def train(self, environment: BaseEnvironment, max_episodes: int = 1000, **kwargs) -> Dict[str, Any]:

        # Store environment for epsilon_greedy_action
        self.environment = environment
        
        # Override parameters if provided
        self.gamma = kwargs.get('gamma', self.gamma)
        self.epsilon = kwargs.get('epsilon', self.epsilon)
        self.alpha = kwargs.get('alpha', self.alpha)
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
        
        while episode < max_episodes:
            # Generate episode
            episode_data = self._generate_episode(environment)
            
            # Compute returns
            returns = self._compute_returns(episode_data)
            
            # First-visit MC: only update first occurrence of each (state, action) pair
            visited_state_actions = set()
            for t, (state, action, reward) in enumerate(episode_data):
                state_action = (state, action)
                if state_action not in visited_state_actions:
                    visited_state_actions.add(state_action)
                    # Update Q-value: Q(s,a) ← Q(s,a) + α[G_t - Q(s,a)]
                    self.q_values[state, action] += self.alpha * (returns[t] - self.q_values[state, action])
            
            # Update value function from Q-values (V(s) = max_a Q(s,a))
            for s in range(num_states):
                self.value_function[s] = np.max(self.q_values[s, :])
            
            # Update policy to be epsilon-greedy with respect to updated Q-values
            # This ensures the policy reflects the current Q-value estimates
            self.policy = self._update_policy(environment)
            
            episode += 1
            
            # Track convergence (every 10 episodes)
            if episode % 10 == 0:
                max_value = float(np.max(self.value_function))
                self.convergence_history.append({
                    'episode': episode,
                    'max_value': max_value
                })
                
                # Callback for real-time updates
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
        
        # Final policy update (already updated during loop, but ensure it's current)
        self.policy = self._update_policy(environment)
        
        # Final callback
        if self.update_callback:
            self.update_callback({
                'type': 'complete',
                'episodes': episode,
                'value_function': self.value_function.tolist(),
                'policy': self.policy.tolist(),
                'convergence_history': self.convergence_history
            })
        
        return {
            'value_function': self.value_function.tolist(),
            'policy': self.policy.tolist(),
            'episodes': episode,
            'convergence_history': self.convergence_history
        }
    
    def _update_policy(self, environment: BaseEnvironment) -> np.ndarray:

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





import numpy as np
import time
from typing import Dict, Any, Callable, Optional
from ..base import BaseAlgorithm
from ...environments.base import BaseEnvironment


class ValueIteration(BaseAlgorithm):

    def __init__(self, gamma: float = 0.9, theta: float = 1e-6, visualization_speed: float = 0.0):

        self.gamma = gamma
        self.theta = theta
        self.visualization_speed = visualization_speed
        self.value_function = None
        self.policy = None
        self.convergence_history = []
        self.update_callback: Optional[Callable] = None
    
    def set_update_callback(self, callback: Callable):

        self.update_callback = callback
    
    def train(self, environment: BaseEnvironment, **kwargs) -> Dict[str, Any]:

        # Override parameters if provided
        self.gamma = kwargs.get('gamma', self.gamma)
        self.theta = kwargs.get('theta', self.theta)
        self.visualization_speed = kwargs.get('visualization_speed', self.visualization_speed)
        
        num_states = environment.get_state_space_size()
        num_actions = environment.get_action_space_size()
        
        # Initialize value function
        self.value_function = np.zeros(num_states)
        self.convergence_history = []
        
        iteration = 0
        
        while True:
            delta = 0
            V_new = np.zeros(num_states)
            
            for s in range(num_states):
                v = self.value_function[s]
                
                # Compute value for each action and take maximum
                action_values = np.zeros(num_actions)
                for a in range(num_actions):
                    transitions = environment.get_transition_probabilities(s, a)
                    for next_state, prob, reward in transitions:
                        # Bellman optimality equation
                        action_values[a] += prob * (reward + self.gamma * self.value_function[next_state])
                
                # Value iteration: V(s) = max_a Σ_{s',r} p(s',r|s,a)[r + γV(s')]
                V_new[s] = np.max(action_values)
                delta = max(delta, abs(v - V_new[s]))
            
            self.value_function = V_new.copy()
            iteration += 1
            
            # Track convergence
            max_value = float(np.max(self.value_function))
            self.convergence_history.append({
                'iteration': iteration,
                'max_value': max_value,
                'delta': float(delta)
            })
            
            # Callback for real-time updates
            if self.update_callback:
                self.update_callback({
                    'type': 'value_update',
                    'iteration': iteration,
                    'value_function': self.value_function.tolist(),
                    'delta': delta
                })
                # Add delay for visualization speed control
                if self.visualization_speed > 0:
                    time.sleep(self.visualization_speed)
            
            # Check convergence
            if delta < self.theta:
                break
        
        # Extract policy greedily from value function
        self.policy = self._extract_policy(environment)
        
        # Final callback
        if self.update_callback:
            self.update_callback({
                'type': 'complete',
                'iterations': iteration,
                'value_function': self.value_function.tolist(),
                'policy': self.policy.tolist(),
                'convergence_history': self.convergence_history
            })
        
        return {
            'value_function': self.value_function.tolist(),
            'policy': self.policy.tolist(),
            'iterations': iteration,
            'convergence_history': self.convergence_history
        }
    
    def _extract_policy(self, environment: BaseEnvironment) -> np.ndarray:

        num_states = environment.get_state_space_size()
        num_actions = environment.get_action_space_size()
        policy = np.zeros((num_states, num_actions))
        
        for s in range(num_states):
            # Compute action values
            action_values = np.zeros(num_actions)
            for a in range(num_actions):
                transitions = environment.get_transition_probabilities(s, a)
                for next_state, prob, reward in transitions:
                    action_values[a] += prob * (reward + self.gamma * self.value_function[next_state])
            
            # Greedy policy: choose best action(s)
            best_actions = np.where(action_values == np.max(action_values))[0]
            # Uniform distribution over best actions
            policy[s, best_actions] = 1.0 / len(best_actions)
        
        return policy
    
    def get_policy(self) -> np.ndarray:

        return self.policy
    
    def get_value_function(self) -> np.ndarray:

        return self.value_function





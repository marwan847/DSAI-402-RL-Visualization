import numpy as np
import time
from typing import Dict, Any, Callable, Optional
from ..base import BaseAlgorithm
from ...environments.base import BaseEnvironment


class PolicyEvaluation(BaseAlgorithm):
    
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
    
    def policy_evaluation(self, environment: BaseEnvironment, policy: np.ndarray, initial_V: Optional[np.ndarray] = None) -> np.ndarray:

        num_states = environment.get_state_space_size()
        # Use previous value function as initial value if provided (warm start for policy iteration)
        V = initial_V.copy() if initial_V is not None else np.zeros(num_states)
        
        iteration = 0
        while True:
            delta = 0
            V_new = np.zeros(num_states)
            
            for s in range(num_states):
                v = V[s]
                v_new = 0
                
                # Sum over all actions
                for a in range(environment.get_action_space_size()):
                    action_prob = policy[s, a]
                    if action_prob == 0:
                        continue
                    
                    # Sum over all possible next states
                    transitions = environment.get_transition_probabilities(s, a)
                    for next_state, prob, reward in transitions:
                        # V^π(s) = Σ_a π(a|s) Σ_{s',r} p(s',r|s,a) [r + γV^π(s')] Bellman equation
                        v_new += action_prob * prob * (reward + self.gamma * V[next_state])
                
                V_new[s] = v_new
                delta = max(delta, abs(v - v_new))
            
            V = V_new.copy()
            iteration += 1
            
            # Track convergence
            max_value = float(np.max(V))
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
                    'value_function': V.tolist(),
                    'delta': delta
                })
                # Add delay for visualization speed control
                if self.visualization_speed > 0:
                    time.sleep(self.visualization_speed)
            
            # Check convergence
            if delta < self.theta:
                break
        
        return V
    
    def train(self, environment: BaseEnvironment, **kwargs) -> Dict[str, Any]:

        # Override parameters if provided
        self.gamma = kwargs.get('gamma', self.gamma)
        self.theta = kwargs.get('theta', self.theta)
        self.visualization_speed = kwargs.get('visualization_speed', self.visualization_speed)
        
        num_states = environment.get_state_space_size()
        num_actions = environment.get_action_space_size()
        
        # Get policy from kwargs or initialize random policy
        if 'policy' in kwargs and kwargs['policy'] is not None:
            self.policy = np.array(kwargs['policy'])
        else:
            # Initialize uniform random policy
            self.policy = np.ones((num_states, num_actions)) / num_actions
        
        self.value_function = np.zeros(num_states)
        self.convergence_history = []
        
        # Run policy evaluation
        self.value_function = self.policy_evaluation(environment, self.policy)
        
        # Final callback
        if self.update_callback:
            self.update_callback({
                'type': 'complete',
                'iterations': len(self.convergence_history),
                'value_function': self.value_function.tolist(),
                'convergence_history': self.convergence_history
            })
        
        return {
            'value_function': self.value_function.tolist(),
            'iterations': len(self.convergence_history),
            'convergence_history': self.convergence_history
        }
    
    def get_policy(self) -> np.ndarray:

        return self.policy
    
    def get_value_function(self) -> np.ndarray:

        return self.value_function


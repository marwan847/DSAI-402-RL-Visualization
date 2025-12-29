import numpy as np
import time
from typing import Dict, Any, List, Callable, Optional
from ..base import BaseAlgorithm
from .policy_evaluation import PolicyEvaluation
from ...environments.base import BaseEnvironment


class PolicyIteration(BaseAlgorithm):

    
    def __init__(self, gamma: float = 0.9, theta: float = 1e-6, visualization_speed: float = 0.0):

        self.gamma = gamma
        self.theta = theta
        self.visualization_speed = visualization_speed
        self.value_function = None
        self.policy = None
        self.convergence_history = []
        self.update_callback: Optional[Callable] = None
        # Use the existing PolicyEvaluation class instead of duplicating code
        self.policy_evaluator = PolicyEvaluation(gamma=gamma, theta=theta, visualization_speed=visualization_speed)
    
    def set_update_callback(self, callback: Callable):
        """Set callback function for real-time updates."""
        self.update_callback = callback
        # Also set callback on the policy evaluator
        self.policy_evaluator.set_update_callback(callback)
    
    def policy_improvement(self, environment: BaseEnvironment, V: np.ndarray) -> np.ndarray:

        num_states = environment.get_state_space_size()
        num_actions = environment.get_action_space_size()
        policy = np.zeros((num_states, num_actions))
        
        for s in range(num_states):
            # Compute action values
            action_values = np.zeros(num_actions)
            for a in range(num_actions):
                # Get transition probabilities for the action
                transitions = environment.get_transition_probabilities(s, a)
                # Sum over all possible next states
                for next_state, prob, reward in transitions:
                    # Q(s,a) = Σ_{s',r} p(s',r|s,a) [r + γV(s')] Bellman equation
                    action_values[a] += prob * (reward + self.gamma * V[next_state])
            
            # Greedy policy: choose best action(s)
            best_actions = np.where(action_values == np.max(action_values))[0]
            # Uniform distribution over best actions
            policy[s, best_actions] = 1.0 / len(best_actions)
        
        return policy
    
    def train(self, environment: BaseEnvironment, **kwargs) -> Dict[str, Any]:

        # Override parameters if provided
        self.gamma = kwargs.get('gamma', self.gamma)
        self.theta = kwargs.get('theta', self.theta)
        self.visualization_speed = kwargs.get('visualization_speed', self.visualization_speed)
        
        # Update policy evaluator parameters
        self.policy_evaluator.gamma = self.gamma
        self.policy_evaluator.theta = self.theta
        self.policy_evaluator.visualization_speed = self.visualization_speed
        
        num_states = environment.get_state_space_size()
        num_actions = environment.get_action_space_size()
        
        # Initialize random policy
        self.policy = np.ones((num_states, num_actions)) / num_actions
        self.value_function = np.zeros(num_states)
        self.convergence_history = []
        
        policy_iteration = 0
        
        while True:
            # Policy Evaluation - use the existing PolicyEvaluation class
            # Use previous value function as warm start (key optimization in policy iteration)
            # First iteration starts from zeros, subsequent iterations use previous V^π
            self.value_function = self.policy_evaluator.policy_evaluation(
                environment, 
                self.policy, 
                initial_V=self.value_function  # Warm start with previous value function
            )
            
            # Policy Improvement
            policy_new = self.policy_improvement(environment, self.value_function)
            
            # Check if policy changed
            policy_stable = np.array_equal(self.policy, policy_new)
            
            # Track convergence
            max_value_change = np.max(np.abs(self.value_function))
            self.convergence_history.append({
                'iteration': policy_iteration,
                'max_value': float(np.max(self.value_function)),
                'policy_stable': bool(policy_stable)
            })
            
            # Callback for policy update
            if self.update_callback:
                self.update_callback({
                    'type': 'policy_update',
                    'iteration': policy_iteration,
                    'policy': policy_new.tolist(),
                    'value_function': self.value_function.tolist()
                })
                # Add delay for visualization speed control
                if self.visualization_speed > 0:
                    time.sleep(self.visualization_speed)
            
            self.policy = policy_new
            policy_iteration += 1
            
            # Check convergence
            if policy_stable:
                break
        
        # Final callback
        if self.update_callback:
            self.update_callback({
                'type': 'complete',
                'iterations': policy_iteration,
                'value_function': self.value_function.tolist(),
                'policy': self.policy.tolist(),
                'convergence_history': self.convergence_history
            })
        
        return {
            'value_function': self.value_function.tolist(),
            'policy': self.policy.tolist(),
            'iterations': policy_iteration,
            'convergence_history': self.convergence_history
        }
    
    def get_policy(self) -> np.ndarray:
        """Get current policy."""
        return self.policy
    
    def get_value_function(self) -> np.ndarray:
        """Get current value function."""
        return self.value_function


from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple, List
import numpy as np


class BaseEnvironment(ABC):
    """Base class for all RL environments."""
    
    @abstractmethod
    def reset(self) -> Tuple[int, Dict[str, Any]]:
        """Reset the environment to initial state.
        
        Returns:
            Tuple of (initial_state, info_dict)
        """
        pass
    
    @abstractmethod
    def step(self, action: int) -> Tuple[int, float, bool, Dict[str, Any]]:
        """Execute one step in the environment.
        
        Args:
            action: Action to take
            
        Returns:
            Tuple of (next_state, reward, done, info_dict)
        """
        pass
    
    @abstractmethod
    def render(self) -> Dict[str, Any]:
        """Render the current state of the environment.
        
        Returns:
            Dictionary with visualization data
        """
        pass
    
    @abstractmethod
    def get_state(self) -> int:
        """Get the current state.
        
        Returns:
            Current state index
        """
        pass
    
    @abstractmethod
    def get_state_space_size(self) -> int:
        """Get the size of the state space.
        
        Returns:
            Number of states
        """
        pass
    
    @abstractmethod
    def get_action_space_size(self) -> int:
        """Get the size of the action space.
        
        Returns:
            Number of actions
        """
        pass
    
    @abstractmethod
    def get_transition_probabilities(self, state: int, action: int) -> List[Tuple[int, float, float]]:
        """Get transition probabilities for a state-action pair.
        
        Args:
            state: Current state
            action: Action to take
            
        Returns:
            List of (next_state, probability, reward) tuples
        """
        pass


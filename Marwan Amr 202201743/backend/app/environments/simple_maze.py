import numpy as np
from typing import Tuple, Dict, Any, List
from .base import BaseEnvironment


class SimpleMaze(BaseEnvironment):
    """A simple discrete maze environment for RL."""
    
    def __init__(self, size: int = 5, walls: List[Tuple[int, int]] = None, 
                 goal: Tuple[int, int] = None, start: Tuple[int, int] = None):
        """
        Initialize SimpleMaze environment.
        
        Args:
            size: Grid size (size x size)
            walls: List of (row, col) wall positions
            goal: (row, col) goal position
            start: (row, col) start position
        """
        self.size = size
        self.num_states = size * size
        self.num_actions = 4  # up, down, left, right
        
        # Default walls and goal
        if walls is None:
            walls = [(1, 1), (1, 2), (2, 1), (3, 2), (3, 3)]
        if goal is None:
            goal = (size - 1, size - 1)
        if start is None:
            start = (0, 0)
        
        self.walls = walls
        self.goal = goal
        self.start = start
        
        # State: current position (row, col)
        self.current_state = start
        self.state_index = self._position_to_index(start)
        
        # Action mapping: 0=up, 1=down, 2=left, 3=right
        self.action_map = {
            0: (-1, 0),  # up
            1: (1, 0),   # down
            2: (0, -1),  # left
            3: (0, 1)    # right
        }
    
    def _position_to_index(self, pos: Tuple[int, int]) -> int:
        """Convert (row, col) position to state index."""
        return pos[0] * self.size + pos[1]
    
    def _index_to_position(self, index: int) -> Tuple[int, int]:
        """Convert state index to (row, col) position."""
        return (index // self.size, index % self.size)
    
    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """Check if position is valid (within bounds and not wall)."""
        row, col = pos
        if row < 0 or row >= self.size or col < 0 or col >= self.size:
            return False
        if pos in self.walls:
            return False
        return True
    
    def _get_reward(self, pos: Tuple[int, int]) -> float:
        """Get reward for a position."""
        if pos == self.goal:
            return 10.0
        elif pos in self.walls:
            return -5.0
        else:
            return -0.1
    
    def _is_terminal(self, pos: Tuple[int, int]) -> bool:
        """Check if position is terminal."""
        return pos == self.goal
    
    def reset(self) -> Tuple[int, Dict[str, Any]]:
        """Reset environment to start state."""
        self.current_state = self.start
        self.state_index = self._position_to_index(self.start)
        info = {
            'position': self.current_state,
            'is_terminal': False
        }
        return self.state_index, info
    
    def step(self, action: int) -> Tuple[int, float, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        if self._is_terminal(self.current_state):
            return self.state_index, 0.0, True, {'position': self.current_state}
        
        # Get movement direction
        dr, dc = self.action_map[action]
        new_row = self.current_state[0] + dr
        new_col = self.current_state[1] + dc
        new_pos = (new_row, new_col)
        
        # Check if valid move
        if self._is_valid_position(new_pos):
            self.current_state = new_pos
        else:
            # Stay in place if invalid move (hit wall or boundary)
            new_pos = self.current_state
        
        self.state_index = self._position_to_index(self.current_state)
        reward = self._get_reward(self.current_state)
        done = self._is_terminal(self.current_state)
        
        info = {
            'position': self.current_state,
            'is_terminal': done
        }
        
        return self.state_index, reward, done, info
    
    def render(self) -> Dict[str, Any]:
        """Render the current state."""
        grid = np.zeros((self.size, self.size), dtype=object)
        
        # Fill grid
        for i in range(self.size):
            for j in range(self.size):
                pos = (i, j)
                if pos == self.goal:
                    grid[i, j] = 'goal'
                elif pos in self.walls:
                    grid[i, j] = 'wall'
                elif pos == self.current_state:
                    grid[i, j] = 'agent'
                else:
                    grid[i, j] = 'empty'
        
        return {
            'grid': grid.tolist(),
            'size': self.size,
            'current_position': self.current_state,
            'goal': self.goal,
            'walls': self.walls
        }
    
    def get_state(self) -> int:
        """Get current state index."""
        return self.state_index
    
    def get_state_space_size(self) -> int:
        """Get state space size."""
        return self.num_states
    
    def get_action_space_size(self) -> int:
        """Get action space size."""
        return self.num_actions
    
    def get_transition_probabilities(self, state: int, action: int) -> List[Tuple[int, float, float]]:
        """Get transition probabilities for state-action pair."""
        pos = self._index_to_position(state)
        
        # If terminal state, stay in place
        if self._is_terminal(pos):
            return [(state, 1.0, self._get_reward(pos))]
        
        # Get intended next position
        dr, dc = self.action_map[action]
        new_row = pos[0] + dr
        new_col = pos[1] + dc
        new_pos = (new_row, new_col)
        
        # Check if valid
        if self._is_valid_position(new_pos):
            next_state = self._position_to_index(new_pos)
            reward = self._get_reward(new_pos)
            return [(next_state, 1.0, reward)]
        else:
            # Stay in place (hit wall or boundary)
            reward = self._get_reward(pos)
            return [(state, 1.0, reward)]








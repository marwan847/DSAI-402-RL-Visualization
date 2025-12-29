import numpy as np
from typing import Tuple, Dict, Any, List, Optional
from .base import BaseEnvironment


class FrozenLake(BaseEnvironment):
    """Frozen Lake environment with stochastic transitions (slippery ice)."""
    
    # Predefined maps from Gymnasium
    MAPS = {
        "4x4": [
            "SFFF",
            "FHFH",
            "FFFH",
            "HFFG"
        ],
        "8x8": [
            "SFFFFFFF",
            "FFFFFFFF",
            "FFFHFFFF",
            "FFFFFHFF",
            "FFFHFFFF",
            "FHHFFFHF",
            "FHFFHFHF",
            "FFFHFFFG",
        ]
    }
    
    def __init__(self, size: int = 4, map_name: Optional[str] = None, desc: Optional[List[str]] = None,
                 holes: Optional[List[Tuple[int, int]]] = None, 
                 goal: Optional[Tuple[int, int]] = None, start: Optional[Tuple[int, int]] = None,
                 is_slippery: bool = True, hole_reward: float = 0.0, goal_reward: float = 1.0,
                 step_reward: float = 0.0):
        """
        Initialize FrozenLake environment.
        
        Args:
            size: Grid size (size x size) - used if map_name and desc are None
            map_name: Predefined map name ("4x4" or "8x8")
            desc: Custom map description (list of strings, e.g., ["SFFF", "FHFH", ...])
            holes: List of (row, col) hole positions (terminal, negative reward) - overrides map
            goal: (row, col) goal position (terminal, positive reward) - overrides map
            start: (row, col) start position - overrides map
            is_slippery: If True, actions have stochastic outcomes (33% intended, 33% left, 33% right)
            hole_reward: Reward for falling into a hole
            goal_reward: Reward for reaching the goal
            step_reward: Reward for each step (typically 0 or small negative)
        """
        self.num_actions = 4  # up, down, left, right
        self.is_slippery = is_slippery
        self.hole_reward = hole_reward
        self.goal_reward = goal_reward
        self.step_reward = step_reward
        
        # Parse map from description or map_name
        if desc is not None:
            map_desc = desc
        elif map_name is not None and map_name in self.MAPS:
            map_desc = self.MAPS[map_name]
        else:
            # Use default based on size
            map_desc = None
        
        if map_desc is not None:
            # Parse map description
            self.size = len(map_desc)
            holes = []
            goal = None
            start = None
            
            for i, row in enumerate(map_desc):
                for j, char in enumerate(row):
                    if char == 'S':
                        start = (i, j)
                    elif char == 'G':
                        goal = (i, j)
                    elif char == 'H':
                        holes.append((i, j))
        else:
            # Use provided parameters or defaults
            self.size = size
            if holes is None:
                # Default holes for 4x4: positions (1,1), (1,3), (2,3), (3,0)
                if size == 4:
                    holes = [(1, 1), (1, 3), (2, 3), (3, 0)]
                else:
                    holes = []
            if goal is None:
                goal = (size - 1, size - 1)
            if start is None:
                start = (0, 0)
        
        self.num_states = self.size * self.size
        self.holes = holes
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
        """Check if position is valid (within bounds)."""
        row, col = pos
        return 0 <= row < self.size and 0 <= col < self.size
    
    def _get_reward(self, pos: Tuple[int, int]) -> float:
        """Get reward for a position."""
        if pos == self.goal:
            return self.goal_reward
        elif pos in self.holes:
            return self.hole_reward
        else:
            return self.step_reward
    
    def _is_terminal(self, pos: Tuple[int, int]) -> bool:
        """Check if position is terminal (goal or hole)."""
        return pos == self.goal or pos in self.holes
    
    def _get_slippery_actions(self, intended_action: int) -> List[int]:
        """Get possible actions when slippery (intended, left, right)."""
        # When slippery, action can result in intended, left, or right turn
        # Actions: 0=up, 1=down, 2=left, 3=right
        # Left turn: up->left, down->right, left->down, right->up
        # Right turn: up->right, down->left, left->up, right->down
        
        left_turn_map = {0: 2, 1: 3, 2: 1, 3: 0}  # up->left, down->right, left->down, right->up
        right_turn_map = {0: 3, 1: 2, 2: 0, 3: 1}  # up->right, down->left, left->up, right->down
        
        return [
            intended_action,  # Intended action (33%)
            left_turn_map[intended_action],  # Slip left (33%)
            right_turn_map[intended_action]  # Slip right (33%)
        ]
    
    def _apply_action(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        """Apply action to position, returning new position (staying in place if invalid)."""
        dr, dc = self.action_map[action]
        new_row = pos[0] + dr
        new_col = pos[1] + dc
        new_pos = (new_row, new_col)
        
        # If invalid, stay in place
        if not self._is_valid_position(new_pos):
            return pos
        
        return new_pos
    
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
        
        # Handle stochastic transitions if slippery
        if self.is_slippery:
            # Get possible actions (intended, left slip, right slip)
            possible_actions = self._get_slippery_actions(action)
            # Randomly choose one (equal probability: 33% each)
            actual_action = np.random.choice(possible_actions)
        else:
            actual_action = action
        
        # Apply the action
        new_pos = self._apply_action(self.current_state, actual_action)
        self.current_state = new_pos
        self.state_index = self._position_to_index(self.current_state)
        
        reward = self._get_reward(self.current_state)
        done = self._is_terminal(self.current_state)
        
        info = {
            'position': self.current_state,
            'is_terminal': done,
            'intended_action': action,
            'actual_action': actual_action if self.is_slippery else action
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
                elif pos in self.holes:
                    grid[i, j] = 'hole'
                elif pos == self.current_state:
                    grid[i, j] = 'agent'
                else:
                    grid[i, j] = 'frozen'
        
        return {
            'grid': grid.tolist(),
            'size': self.size,
            'current_position': self.current_state,
            'goal': self.goal,
            'holes': self.holes,
            'is_slippery': self.is_slippery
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
        
        transitions = []
        
        if self.is_slippery:
            # Stochastic transitions: 33% intended, 33% left, 33% right
            possible_actions = self._get_slippery_actions(action)
            prob = 1.0 / len(possible_actions)  # 1/3 for each
            
            for actual_action in possible_actions:
                new_pos = self._apply_action(pos, actual_action)
                next_state = self._position_to_index(new_pos)
                reward = self._get_reward(new_pos)
                
                # Check if we already have this transition (can happen if multiple actions lead to same state)
                found = False
                for i, (ns, p, r) in enumerate(transitions):
                    if ns == next_state:
                        # Merge probabilities
                        transitions[i] = (ns, p + prob, r)
                        found = True
                        break
                
                if not found:
                    transitions.append((next_state, prob, reward))
        else:
            # Deterministic transition
            new_pos = self._apply_action(pos, action)
            next_state = self._position_to_index(new_pos)
            reward = self._get_reward(new_pos)
            transitions.append((next_state, 1.0, reward))
        
        return transitions



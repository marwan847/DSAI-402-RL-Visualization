from abc import ABC, abstractmethod
from typing import Any, Dict, List
import numpy as np


class BaseAlgorithm(ABC):
    
    @abstractmethod
    def train(self, environment, **kwargs) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def get_policy(self) -> np.ndarray:
        pass
    
    @abstractmethod
    def get_value_function(self) -> np.ndarray:
        pass


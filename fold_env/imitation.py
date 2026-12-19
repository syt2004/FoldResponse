"""Shared physical action units for wrists and finger joints."""
import numpy as np

ACTION_SCALE = np.tile(np.r_[np.full(3, .05), np.full(3, .5), np.ones(22)], 2)

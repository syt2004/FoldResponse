"""Training-only causal context resets, with unchanged future action labels.

The retained observations are real recent frames. Padding uses the same rule as
an observation buffer initialized at the earliest retained frame. This does not
change the simulator trajectory or claim a new executed demonstration.
"""
import torch


class CausalHistoryReset:
    def __init__(self, config):
        if config.get('version') != 'causal_recent_context_reset_v1':
            raise ValueError('Unknown history reset augmentation')
        self.probability = float(config['probability'])
        self.keep_recent = config['keep_recent']
        if not 0 <= self.probability <= 1 or type(self.keep_recent) is not int or self.keep_recent < 1:
            raise ValueError('Invalid context reset probability or retained frames')

    def __call__(self, observations, actions):
        if observations.ndim != 3 or self.keep_recent >= observations.shape[1]:
            raise ValueError('Context reset must retain a proper recent suffix')
        if self.probability == 0:
            return observations, actions
        selected = torch.rand(len(observations), device=observations.device) < self.probability
        result = observations.clone()
        prefix = observations.shape[1] - self.keep_recent
        result[:, :prefix] = torch.where(
            selected[:, None, None], observations[:, prefix:prefix+1], observations[:, :prefix])
        return result, actions

"""Inference runtime for exported Stage-3 neural portfolio models.

The MLP is deliberately small and dependency-free: row-major float32 dense
layers with tanh hidden activations and a sigmoid output.  The same JSON model
is consumed by export_model.py's parity harness and, in Stage 4, by C#.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

MODEL_SCHEMA = 1
SUPPORTED_ACTIVATIONS = {'tanh', 'relu', 'sigmoid', 'linear'}


def feature_config_hash(config):
    """Stable hash of a parsed feature config, independent of JSON formatting."""
    blob = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()


def load_feature_config(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def _activation(name, values):
    if name == 'tanh':
        return np.tanh(values)
    if name == 'relu':
        return np.maximum(values, 0.0)
    if name == 'sigmoid':
        return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))
    if name == 'linear':
        return values
    raise ValueError(f'Unsupported activation {name}')


class ExportedModel:
    """Loaded model_export.json with float32 forward inference."""

    def __init__(self, payload):
        if payload.get('schema_version') != MODEL_SCHEMA:
            raise ValueError('Unsupported model export schema')
        self.payload = payload
        self.model_id = payload['model_id']
        self.persona_name = payload['persona_name']
        self.action_mode = payload['action_mode']
        self.output_activation = payload.get('output_activation', 'sigmoid')
        self.feature_config_hash = payload['feature_config_hash']
        self.feature_names = list(payload['feature_names'])
        self.input_dim = len(self.feature_names)
        self.zero_channels = set(payload.get('preprocessing', {}).get('zero_channels', []))
        pre = payload['preprocessing']
        self.mean = np.asarray(pre['mean'], dtype=np.float32)
        self.std = np.asarray(pre['std'], dtype=np.float32)
        if self.mean.shape != (self.input_dim,) or self.std.shape != (self.input_dim,):
            raise ValueError('Preprocessing dimensions do not match feature_names')
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std <= 0):
            raise ValueError('Invalid preprocessing parameters')
        self.layers = []
        for layer in payload['layers']:
            if layer.get('type') != 'dense':
                raise ValueError('Only dense layers are supported')
            weights = np.asarray(layer['weights'], dtype=np.float32)
            bias = np.asarray(layer['bias'], dtype=np.float32)
            if weights.shape != (layer['in_features'], layer['out_features']) or bias.shape != (layer['out_features'],):
                raise ValueError('Dense layer shape mismatch')
            activation = layer['activation']
            if activation not in SUPPORTED_ACTIVATIONS:
                raise ValueError(f'Unsupported activation {activation}')
            self.layers.append((weights, bias, activation))
        if self.layers[0][0].shape[0] != self.input_dim:
            raise ValueError('First layer input width does not match feature count')
        if self.layers[-1][0].shape[1] != 1:
            raise ValueError('Stage-3 model must have a one-dimensional output')
        if self.layers[-1][2] != self.output_activation:
            raise ValueError('Output layer activation metadata mismatch')
        self.portfolio = payload.get('portfolio', {})

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding='utf-8') as stream:
            return cls(json.load(stream))

    def forward_raw(self, features):
        """Float32 forward pass on raw (un-normalised) feature rows."""
        values = np.asarray(features, dtype=np.float32)
        if values.ndim == 2:
            if values.shape[1] != self.input_dim:
                raise ValueError('Feature width mismatch')
        else:
            raise ValueError('Expected a 2-D feature matrix')
        values = values.copy()
        for channel in self.zero_channels:
            if 0 <= channel < self.input_dim:
                values[:, channel] = 0.0
        values = (values - self.mean) / self.std
        for weights, bias, activation in self.layers:
            values = _activation(activation, values @ weights + bias)
        return values.astype(np.float32)

    def score(self, features):
        """Attractiveness score in [0, 1] for each row."""
        return self.forward_raw(features)[:, 0]

    def verify_feature_config(self, config):
        if feature_config_hash(config) != self.feature_config_hash:
            raise ValueError('feature_config_hash mismatch')
        names = [item['name'] for item in config['features']]
        if names != self.feature_names:
            raise ValueError('feature_names do not match feature_config')


class NeuralPortfolioPolicy:
    """Top-K ranking policy on top of the exported attractiveness score.

    The network output is a continuous attractiveness score.  Each day the
    policy picks up to top_k symbols whose score clears score_threshold, with
    ties broken by symbol order, and sets target_weight for each.  Remaining
    names are targeted at zero, so the environment's shared TradeExecutor
    handles sells before buys and enforces the game's 40%/10% risk limits.
    """

    def __init__(self, model, top_k=2, target_weight=0.40, score_threshold=0.5):
        if not isinstance(model, ExportedModel):
            model = ExportedModel(model)
        if not 1 <= int(top_k) <= 5:
            raise ValueError('top_k outside supported range')
        if not 0.0 < float(target_weight) <= 0.40:
            raise ValueError('target_weight must be in (0, 0.40]')
        if not 0.0 <= float(score_threshold) <= 1.0:
            raise ValueError('score_threshold outside [0, 1]')
        self.model = model
        self.top_k = int(top_k)
        self.target_weight = float(target_weight)
        self.score_threshold = float(score_threshold)

    def scores(self, observation):
        width = len(self.model.feature_names)
        observation = np.asarray(observation)
        if observation.ndim != 2 or observation.shape[1] != 2 * width:
            raise ValueError('Observation width does not match the exported feature contract')
        return self.model.score(observation[:, :width])

    def target_weights(self, observation, prices, tradable=None):
        scores = self.scores(observation)
        prices = np.asarray(prices, dtype=float)
        count = len(prices)
        valid = np.isfinite(prices) & (prices > 0) & np.isfinite(scores) & (scores >= self.score_threshold)
        if tradable is not None:
            valid &= np.asarray(tradable, dtype=bool)
        order = sorted(np.flatnonzero(valid), key=lambda i: (-float(scores[i]), i))
        selected = order[:self.top_k]
        target = np.zeros(count, dtype=float)
        if selected:
            target[selected] = self.target_weight
        return target, scores

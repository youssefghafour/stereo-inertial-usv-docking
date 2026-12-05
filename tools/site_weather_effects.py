#!/usr/bin/env python3
"""Vectorized, deterministic image-space weather for the Selene stereo pair."""

from dataclasses import dataclass
import math

import numpy as np


EFFECT_NAMES = ('rain', 'fog', 'sea_spray', 'snow')


def validate_intensity(value, name):
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f'{name} must be finite and in [0.0, 1.0]')
    return value


def validate_effects(effects):
    return {name: validate_intensity(effects.get(name, 0.0), name)
            for name in EFFECT_NAMES}


@dataclass(frozen=True)
class WeatherLayers:
    fog_alpha: object = None
    spray_alpha: object = None
    rain_alpha: object = None
    snow_alpha: object = None
    rain_darkening: float = 0.0


def _rng(frame_key):
    key = int(frame_key) & 0xFFFFFFFFFFFFFFFF
    key ^= key >> 30
    key = (key * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    key ^= key >> 27
    key = (key * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    key ^= key >> 31
    return np.random.default_rng(key)


def _rain_layer(height, width, intensity, generator):
    mask = np.zeros((height, width), dtype=np.float32)
    count = max(1, int(height * width * intensity * (0.00018 + 0.00070 * intensity)))
    max_length = max(4, int(round(7 + 19 * intensity)))
    x0 = generator.integers(0, width, count)
    y0 = generator.integers(-max_length, height, count)
    lengths = generator.integers(max(3, max_length // 2), max_length + 1, count)
    offsets = np.arange(max_length, dtype=np.int32)
    valid = offsets[None, :] < lengths[:, None]
    yy = y0[:, None] + offsets[None, :]
    xx = x0[:, None] + offsets[None, :] // 4
    valid &= (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
    strength = intensity * (0.30 + 0.55 * offsets / max(1, max_length - 1))
    values = np.broadcast_to(strength, yy.shape)
    np.maximum.at(mask, (yy[valid], xx[valid]), values[valid])
    if intensity >= 0.65:
        xx2 = xx + 1
        valid2 = valid & (xx2 < width)
        np.maximum.at(mask, (yy[valid2], xx2[valid2]), values[valid2] * 0.45)
    return mask


def _flake_layer(height, width, intensity, generator):
    mask = np.zeros((height, width), dtype=np.float32)
    count = max(1, int(height * width * intensity * (0.00012 + 0.00055 * intensity)))
    max_radius = max(1, int(round(1 + 3 * intensity)))
    cx = generator.integers(0, width, count)
    cy = generator.integers(0, height, count)
    radius = generator.integers(1, max_radius + 1, count)
    offsets = np.arange(-max_radius, max_radius + 1, dtype=np.int32)
    dy, dx = np.meshgrid(offsets, offsets, indexing='ij')
    dx = dx.ravel()
    dy = dy.ravel()
    rr = radius[:, None]
    distance = np.sqrt(dx[None, :] ** 2 + dy[None, :] ** 2)
    valid = distance <= rr
    xx = cx[:, None] + dx[None, :]
    yy = cy[:, None] + dy[None, :]
    valid &= (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    values = intensity * (0.35 + 0.55 * (1.0 - distance / np.maximum(rr, 1)))
    np.maximum.at(mask, (yy[valid], xx[valid]), values[valid])
    return mask


def _spray_layer(height, width, intensity, generator):
    vertical = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    mist = intensity * 0.30 * np.clip((vertical - 0.35) / 0.65, 0.0, 1.0) ** 1.5
    mask = np.broadcast_to(mist, (height, width)).copy()

    count = max(1, int(round(5 + 65 * intensity)))
    max_radius = max(2, int(round(3 + 7 * intensity)))
    cx = generator.integers(0, width, count)
    cy = (height * (0.20 + 0.78 * np.sqrt(generator.random(count)))).astype(np.int32)
    radius = generator.integers(2, max_radius + 1, count)
    offsets = np.arange(-max_radius, max_radius + 1, dtype=np.int32)
    dy, dx = np.meshgrid(offsets, offsets, indexing='ij')
    dx = dx.ravel()
    dy = dy.ravel()
    rr = radius[:, None]
    distance = np.sqrt(dx[None, :] ** 2 + dy[None, :] ** 2)
    valid = distance <= rr
    xx = cx[:, None] + dx[None, :]
    yy = cy[:, None] + dy[None, :]
    valid &= (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    values = intensity * (0.12 + 0.38 * (1.0 - distance / np.maximum(rr, 1)))
    np.maximum.at(mask, (yy[valid], xx[valid]), values[valid])
    return mask


def build_weather_layers(height, width, effects, frame_key):
    """Build one shared field for both stereo images in a synchronized pair."""
    effects = validate_effects(effects)
    if height <= 0 or width <= 0:
        raise ValueError('image dimensions must be positive')
    generator = _rng(frame_key)

    fog_alpha = None
    if effects['fog'] > 0.0:
        vertical = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        fog_alpha = np.broadcast_to(
            effects['fog'] * 0.72 * (1.0 - 0.25 * vertical),
            (height, width),
        ).copy()

    spray_alpha = (
        _spray_layer(height, width, effects['sea_spray'], generator)
        if effects['sea_spray'] > 0.0 else None
    )
    rain_alpha = (
        _rain_layer(height, width, effects['rain'], generator)
        if effects['rain'] > 0.0 else None
    )
    snow_alpha = (
        _flake_layer(height, width, effects['snow'], generator)
        if effects['snow'] > 0.0 else None
    )
    return WeatherLayers(
        fog_alpha=fog_alpha,
        spray_alpha=spray_alpha,
        rain_alpha=rain_alpha,
        snow_alpha=snow_alpha,
        rain_darkening=0.18 * effects['rain'],
    )


def _blend(image, color, alpha):
    return image + (np.asarray(color, dtype=np.float32) - image) * alpha[..., None]


def apply_weather(rgb, effects, layers):
    """Apply precomputed shared layers to an RGB uint8 image."""
    effects = validate_effects(effects)
    if not any(effects.values()):
        return rgb
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('weather input must be an HxWx3 uint8 RGB array')

    output = rgb.astype(np.float32)
    if layers.fog_alpha is not None:
        output = _blend(output, (205.0, 214.0, 220.0), layers.fog_alpha)
    if layers.spray_alpha is not None:
        output = _blend(output, (218.0, 228.0, 232.0), layers.spray_alpha)
    if layers.rain_alpha is not None:
        output *= 1.0 - layers.rain_darkening
        output = _blend(output, (190.0, 215.0, 238.0), layers.rain_alpha)
    if layers.snow_alpha is not None:
        output = _blend(output, (248.0, 250.0, 252.0), layers.snow_alpha)
    return np.clip(np.rint(output), 0, 255).astype(np.uint8)

"""Sliding window buffer for streaming inference."""

from __future__ import annotations

import numpy as np
from typing import Optional


class WindowBuffer:
    """Circular buffer for maintaining sliding windows.

    Accumulates incoming sensor readings and produces complete
    sliding windows for model inference.

    Attributes:
        window_size: Number of timesteps per window.
        stride: Stride between windows.
        buffer: Circular buffer storing recent readings.
        num_sensors: Number of sensor channels (8 for SKAB).
    """

    def __init__(self, window_size: int = 64, stride: int = 1) -> None:
        """Initialize window buffer.

        Args:
            window_size: Window length in timesteps.
            stride: Step size between consecutive windows.
        """
        self.window_size = window_size
        self.stride = stride
        self.num_sensors = 8

        # Initialize circular buffer
        self.buffer = np.zeros((window_size * 2, self.num_sensors), dtype=np.float32)
        self.position = 0
        self.total_readings = 0

    def add_readings(self, readings: np.ndarray) -> Optional[np.ndarray]:
        """Add new readings to buffer and return completed windows.

        Args:
            readings: Array of shape (N, 8) where N is number of new readings.

        Returns:
            Array of windows with shape (num_windows, window_size, 8),
            or None if not enough data for a complete window.
        """
        if readings.ndim == 1:
            readings = readings.reshape(1, -1)

        n_new = readings.shape[0]

        if n_new == 0:
            return None

        # Add readings to buffer
        for i in range(n_new):
            idx = (self.position + i) % len(self.buffer)
            self.buffer[idx] = readings[i]

        self.position = (self.position + n_new) % len(self.buffer)
        self.total_readings += n_new

        # Check if we have enough data
        if self.total_readings < self.window_size:
            return None

        # Extract windows
        windows = []
        start_offset = self.total_readings - self.window_size

        # Generate windows with specified stride
        i = 0
        while start_offset + i * self.stride + self.window_size <= self.total_readings:
            window_start = start_offset + i * self.stride
            window = self._get_window_at(window_start)
            if window is not None:
                windows.append(window)
            i += 1

        if not windows:
            return None

        return np.stack(windows, axis=0)

    def _get_window_at(self, index: int) -> Optional[np.ndarray]:
        """Get window starting at given index.

        Args:
            index: Starting index in the reading sequence.

        Returns:
            Window array of shape (window_size, 8) or None if out of bounds.
        """
        if index < 0 or index + self.window_size > self.total_readings:
            return None

        window = np.zeros((self.window_size, self.num_sensors), dtype=np.float32)

        for i in range(self.window_size):
            buffer_idx = (index + i) % len(self.buffer)
            window[i] = self.buffer[buffer_idx]

        return window

    def get_window(self, window_index: int = -1) -> Optional[np.ndarray]:
        """Get a specific window by index.

        Args:
            window_index: Index of window (-1 for most recent).

        Returns:
            Window array or None.
        """
        if self.total_readings < self.window_size:
            return None

        # Calculate position of requested window
        if window_index < 0:
            # Most recent complete window
            window_start = self.total_readings - self.window_size
        else:
            window_start = max(0, self.total_readings - self.window_size - window_index * self.stride)

        return self._get_window_at(window_start)

    def reset(self) -> None:
        """Reset buffer to initial state."""
        self.buffer.fill(0)
        self.position = 0
        self.total_readings = 0

    @property
    def is_ready(self) -> bool:
        """Check if buffer has enough data for at least one window."""
        return self.total_readings >= self.window_size

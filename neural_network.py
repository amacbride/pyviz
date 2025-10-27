"""
Neural Network module with PyTorch implementation and visualization support.
"""
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
import logging

import torch
import torch.nn as nn
import numpy as np
import numpy.typing as npt

from config import network_config, viz_config

# Set up logging
logger = logging.getLogger(__name__)


@dataclass
class LayerInfo:
    """Information about a neural network layer."""

    layer_type: str  # 'input', 'hidden', or 'output'
    size: int
    layer_module: Optional[nn.Linear] = None


class SimpleNeuralNetwork(nn.Module):
    """
    A simple feedforward neural network with customizable architecture.

    Attributes:
        layers: List of linear transformation layers
        layer_info: List of LayerInfo objects describing each layer
        relu: ReLU activation function
    """

    def __init__(
        self,
        input_size: int = network_config.default_input_size,
        hidden_sizes: List[int] = list(network_config.default_hidden_sizes),
        output_size: int = network_config.default_output_size,
    ):
        """
        Initialize a neural network with the specified architecture.

        Args:
            input_size: Number of input neurons
            hidden_sizes: List of hidden layer sizes
            output_size: Number of output neurons

        Raises:
            ValueError: If any size parameter is invalid
        """
        super(SimpleNeuralNetwork, self).__init__()

        # Validate inputs
        self._validate_architecture(input_size, hidden_sizes, output_size)

        self.layers = nn.ModuleList()
        self.layer_info: List[LayerInfo] = []

        # Input layer to first hidden layer
        prev_size = input_size
        self.layer_info.append(LayerInfo("input", input_size, None))

        logger.info(f"Creating neural network: {input_size} -> {hidden_sizes} -> {output_size}")

        # Hidden layers
        for i, hidden_size in enumerate(hidden_sizes):
            layer = nn.Linear(prev_size, hidden_size)
            self.layers.append(layer)
            self.layer_info.append(LayerInfo("hidden", hidden_size, layer))
            prev_size = hidden_size

        # Output layer
        output_layer = nn.Linear(prev_size, output_size)
        self.layers.append(output_layer)
        self.layer_info.append(LayerInfo("output", output_size, output_layer))

        # Activation function
        self.relu = nn.ReLU()

        logger.debug(f"Network created with {len(self.layers)} layers")

    @staticmethod
    def _validate_architecture(
        input_size: int, hidden_sizes: List[int], output_size: int
    ) -> None:
        """
        Validate network architecture parameters.

        Args:
            input_size: Number of input neurons
            hidden_sizes: List of hidden layer sizes
            output_size: Number of output neurons

        Raises:
            ValueError: If any parameter is invalid
        """
        if input_size < 1:
            raise ValueError(f"Input size must be >= 1, got {input_size}")

        if output_size < 1:
            raise ValueError(f"Output size must be >= 1, got {output_size}")

        if not hidden_sizes:
            raise ValueError("Must have at least one hidden layer")

        for i, size in enumerate(hidden_sizes):
            if size < 1:
                raise ValueError(f"Hidden layer {i} size must be >= 1, got {size}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, input_size)

        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        for i, layer in enumerate(self.layers[:-1]):
            x = self.relu(layer(x))
        x = self.layers[-1](x)  # No activation on output layer
        return x
    
    def get_layer_positions(self) -> List[Dict[str, Any]]:
        """
        Calculate 3D positions for visualizing the network layers.

        Returns:
            List of dictionaries containing layer information:
                - type: Layer type ('input', 'hidden', 'output')
                - positions: numpy array of 3D coordinates for each neuron
                - size: Number of neurons in the layer
        """
        positions = []
        layer_spacing = viz_config.layer_spacing

        for i, layer_info in enumerate(self.layer_info):
            x = i * layer_spacing

            # Arrange neurons in a grid for better visualization
            if layer_info.size <= viz_config.small_layer_threshold:
                # Single column for small layers
                y_positions = np.linspace(-layer_info.size / 2, layer_info.size / 2, layer_info.size)
                z_positions = np.zeros(layer_info.size)
            else:
                # Grid arrangement for larger layers
                cols = int(np.ceil(np.sqrt(layer_info.size)))
                rows = int(np.ceil(layer_info.size / cols))
                y_positions = []
                z_positions = []

                for neuron_idx in range(layer_info.size):
                    row = neuron_idx // cols
                    col = neuron_idx % cols
                    y_positions.append((col - cols / 2) * viz_config.grid_spacing)
                    z_positions.append((row - rows / 2) * viz_config.grid_spacing)

            layer_positions = []
            for j in range(layer_info.size):
                layer_positions.append([x, y_positions[j], z_positions[j]])

            positions.append(
                {
                    "type": layer_info.layer_type,
                    "positions": np.array(layer_positions),
                    "size": layer_info.size,
                }
            )

        return positions
    
    def get_connections(self) -> List[List[Dict[str, Any]]]:
        """
        Get connection information between layers with weight values.

        Returns:
            List of lists, where each inner list contains connection dictionaries
            for connections between adjacent layers. Each connection dict contains:
                - start: Starting position (numpy array)
                - end: Ending position (numpy array)
                - weight: Weight value (absolute value)
                - raw_weight: Original weight value (with sign)
        """
        connections = []
        layer_positions = self.get_layer_positions()

        for i in range(len(layer_positions) - 1):
            current_layer = layer_positions[i]
            next_layer = layer_positions[i + 1]

            # Get weights for visualization
            if i < len(self.layers):
                weights = self.layers[i].weight.data.numpy()
            else:
                weights = np.ones((next_layer["size"], current_layer["size"]))

            layer_connections = []
            for j in range(current_layer["size"]):
                for k in range(next_layer["size"]):
                    start_pos = current_layer["positions"][j]
                    end_pos = next_layer["positions"][k]
                    raw_weight = float(weights[k, j]) if i < len(self.layers) else 0.5
                    weight = abs(raw_weight)

                    layer_connections.append(
                        {
                            "start": start_pos,
                            "end": end_pos,
                            "weight": weight,
                            "raw_weight": raw_weight,
                        }
                    )

            connections.append(layer_connections)

        return connections

    def get_activations(self, input_data: torch.Tensor) -> List[npt.NDArray[np.float32]]:
        """
        Get activation values for each layer given an input.

        Args:
            input_data: Input tensor of shape (batch_size, input_size)

        Returns:
            List of numpy arrays containing activation values for each layer
        """
        activations = []

        # Store input layer activations
        activations.append(input_data.detach().numpy())

        x = input_data
        # Forward pass through hidden layers
        for layer in self.layers[:-1]:
            x = self.relu(layer(x))
            activations.append(x.detach().numpy())

        # Output layer (no activation)
        x = self.layers[-1](x)
        activations.append(x.detach().numpy())

        return activations

    def summary(self) -> str:
        """
        Generate a summary string of the network architecture.

        Returns:
            Formatted string describing the network
        """
        summary_lines = ["Neural Network Architecture:"]
        summary_lines.append("=" * 40)

        total_params = 0
        for i, layer_info in enumerate(self.layer_info):
            layer_type = layer_info.layer_type.capitalize()
            layer_size = layer_info.size

            if layer_info.layer_module is not None:
                params = sum(p.numel() for p in layer_info.layer_module.parameters())
                total_params += params
                summary_lines.append(
                    f"Layer {i}: {layer_type:8s} - Size: {layer_size:4d} - Params: {params:6d}"
                )
            else:
                summary_lines.append(f"Layer {i}: {layer_type:8s} - Size: {layer_size:4d}")

        summary_lines.append("=" * 40)
        summary_lines.append(f"Total Parameters: {total_params:,}")

        return "\n".join(summary_lines)


def create_sample_network() -> SimpleNeuralNetwork:
    """
    Create a sample neural network for demonstration purposes.

    Returns:
        SimpleNeuralNetwork instance with default architecture
    """
    logger.info("Creating sample network")
    network = SimpleNeuralNetwork(
        input_size=network_config.default_input_size,
        hidden_sizes=list(network_config.default_hidden_sizes),
        output_size=network_config.default_output_size,
    )

    # Initialize with some sample data for demonstration
    sample_input = torch.randn(1, network_config.default_input_size)
    with torch.no_grad():
        output = network(sample_input)

    logger.debug(f"Sample network output shape: {output.shape}")
    return network
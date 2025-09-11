import torch
import torch.nn as nn
import numpy as np


class SimpleNeuralNetwork(nn.Module):
    def __init__(self, input_size=10, hidden_sizes=[64, 32, 16], output_size=3):
        super(SimpleNeuralNetwork, self).__init__()
        
        self.layers = nn.ModuleList()
        self.layer_info = []
        
        # Input layer to first hidden layer
        prev_size = input_size
        self.layer_info.append(('input', input_size, None))
        
        # Hidden layers
        for i, hidden_size in enumerate(hidden_sizes):
            layer = nn.Linear(prev_size, hidden_size)
            self.layers.append(layer)
            self.layer_info.append(('hidden', hidden_size, layer))
            prev_size = hidden_size
        
        # Output layer
        output_layer = nn.Linear(prev_size, output_size)
        self.layers.append(output_layer)
        self.layer_info.append(('output', output_size, output_layer))
        
        # Activation function
        self.relu = nn.ReLU()
        
    def forward(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = self.relu(layer(x))
        x = self.layers[-1](x)  # No activation on output layer
        return x
    
    def get_layer_positions(self):
        """Calculate 3D positions for visualizing the network"""
        positions = []
        layer_spacing = 3.0
        
        for i, (layer_type, size, _) in enumerate(self.layer_info):
            x = i * layer_spacing
            
            # Arrange neurons in a grid for better visualization
            if size <= 10:
                # Single column for small layers
                y_positions = np.linspace(-size/2, size/2, size)
                z_positions = np.zeros(size)
            else:
                # Grid arrangement for larger layers
                cols = int(np.ceil(np.sqrt(size)))
                rows = int(np.ceil(size / cols))
                y_positions = []
                z_positions = []
                
                for neuron_idx in range(size):
                    row = neuron_idx // cols
                    col = neuron_idx % cols
                    y_positions.append((col - cols/2) * 0.5)
                    z_positions.append((row - rows/2) * 0.5)
            
            layer_positions = []
            for j in range(size):
                layer_positions.append([x, y_positions[j], z_positions[j]])
            
            positions.append({
                'type': layer_type,
                'positions': np.array(layer_positions),
                'size': size
            })
        
        return positions
    
    def get_connections(self):
        """Get connection information between layers"""
        connections = []
        layer_positions = self.get_layer_positions()
        
        for i in range(len(layer_positions) - 1):
            current_layer = layer_positions[i]
            next_layer = layer_positions[i + 1]
            
            # Get weights for visualization
            if i < len(self.layers):
                weights = self.layers[i].weight.data.numpy()
            else:
                weights = np.ones((next_layer['size'], current_layer['size']))
            
            layer_connections = []
            for j in range(current_layer['size']):
                for k in range(next_layer['size']):
                    start_pos = current_layer['positions'][j]
                    end_pos = next_layer['positions'][k]
                    weight = abs(weights[k, j]) if i < len(self.layers) else 0.5
                    
                    layer_connections.append({
                        'start': start_pos,
                        'end': end_pos,
                        'weight': weight
                    })
            
            connections.append(layer_connections)
        
        return connections


# Create a sample network instance
def create_sample_network():
    network = SimpleNeuralNetwork(input_size=8, hidden_sizes=[12, 8, 4], output_size=2)
    
    # Initialize with some sample data for demonstration
    sample_input = torch.randn(1, 8)
    with torch.no_grad():
        output = network(sample_input)
    
    return network
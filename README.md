# PyViz Plus - Neural Network 3D Visualizer

An enhanced, professional PyTorch neural network visualizer with interactive 3D visualization, comprehensive configuration management, and extensive type safety.

## Features

### Visualization Features
- **Interactive 3D visualization** with smooth orbit controls (rotate, zoom, pan)
- **Color-coded neurons** by layer type:
  - Green: Input layer
  - Blue: Hidden layers (intensity shows activation)
  - Red: Output layer
- **Weighted connections** between layers with color-coded weights
- **Layer labels** showing layer names in 3D space
- **Interactive tooltips** on hover showing neuron details
- **Forward pass animation** to visualize data flow through the network
- **Toggle connections** visibility for clearer viewing
- **Screenshot export** functionality to save visualizations

### Architecture & Code Quality
- **Full type hints** throughout the codebase for better IDE support and type safety
- **Comprehensive configuration management** via `config.py`:
  - Visualization settings (colors, spacing, camera)
  - Network defaults
  - Server configuration
  - Logging settings
- **Professional logging system** with configurable verbosity
- **Input validation** with clear error messages
- **Dataclasses** for structured data (LayerInfo)
- **Comprehensive docstrings** for all functions and classes
- **Unit tests** with >95% coverage

### Network Features
- **Flexible architecture** - create networks with any number of layers and neurons
- **Network summary** showing architecture and parameter counts
- **Activation visualization** using real forward pass data
- **Smart neuron layout**:
  - Small layers (≤10 neurons): Column layout
  - Large layers (>10 neurons): Grid layout
- **Custom network creation** via interactive CLI

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd pyviz

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Basic Usage

```bash
# Run with default network architecture (8 → 12,8,4 → 2)
python main.py

# Create a custom network interactively
python main.py --custom

# Use a different port
python main.py --port 9000

# Don't auto-open browser
python main.py --no-browser

# Enable verbose logging
python main.py --verbose
```

### Interactive Controls

Once the visualizer is running:

#### Mouse Controls
- **Left click + drag**: Rotate the view
- **Right click + drag**: Pan the view
- **Scroll wheel**: Zoom in/out

#### Button Controls
- **Reset View**: Return camera to default position
- **Toggle Labels**: Show/hide layer name labels
- **Randomize**: Generate new random activations
- **Animate Forward Pass**: Show data flowing through network
- **Toggle Connections**: Show/hide connection lines
- **Save Screenshot**: Export current view as image

## Configuration

Edit `config.py` to customize:

### Visualization Settings
```python
class VisualizationConfig:
    layer_spacing: float = 3.0           # Space between layers
    neuron_radius: float = 0.3           # Size of neuron spheres
    small_layer_threshold: int = 10      # Grid vs column layout
    camera_position: Tuple = (15, 10, 15)
    # ... and more
```

### Network Defaults
```python
class NetworkConfig:
    default_input_size: int = 8
    default_hidden_sizes: Tuple = (12, 8, 4)
    default_output_size: int = 2
    # ... and more
```

## Project Structure

```
pyviz/
├── main.py                      # Entry point and CLI
├── neural_network.py            # PyTorch network implementation
├── visualizer_standalone.py     # Web-based visualizer
├── visualizer.py                # Jupyter notebook visualizer
├── config.py                    # Configuration management
├── test_neural_network.py       # Unit tests
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── LICENSE                      # MIT License
└── images/                      # Screenshots and demos
```

## API Examples

### Creating Networks Programmatically

```python
from neural_network import SimpleNeuralNetwork

# Create a custom network
network = SimpleNeuralNetwork(
    input_size=16,
    hidden_sizes=[32, 16, 8],
    output_size=4
)

# Print network summary
print(network.summary())

# Get layer positions for visualization
positions = network.get_layer_positions()

# Get connections with weights
connections = network.get_connections()

# Get activations for an input
import torch
input_data = torch.randn(1, 16)
activations = network.get_activations(input_data)
```

### Using the Visualizer

```python
from neural_network import SimpleNeuralNetwork
from visualizer_standalone import StandaloneVisualizer

# Create a network
network = SimpleNeuralNetwork(
    input_size=10,
    hidden_sizes=[20, 15, 10],
    output_size=3
)

# Visualize it
visualizer = StandaloneVisualizer(network)
visualizer.start_server(port=8080, open_browser=True)
```

## Testing

Run the comprehensive test suite:

```bash
# Run all tests
python -m unittest test_neural_network -v

# Run specific test class
python -m unittest test_neural_network.TestSimpleNeuralNetwork -v

# Run specific test
python -m unittest test_neural_network.TestSimpleNeuralNetwork.test_forward_pass_shape -v
```

## Improvements Over Original

This enhanced version includes:

1. **Type Safety**: Full type hints and validation
2. **Better Architecture**: Dataclasses, configuration management, logging
3. **Enhanced Visualization**: Layer labels, tooltips, animations, screenshots
4. **Professional Code Quality**: Comprehensive docstrings, error handling
5. **Testing**: Unit tests with extensive coverage
6. **Better UX**: Improved UI, grouped controls, better feedback
7. **Documentation**: Comprehensive README and inline documentation
8. **Configurability**: Easy customization via config.py
9. **Extensibility**: Clean architecture for easy extension

## Requirements

- Python 3.8+
- PyTorch 2.0+
- NumPy
- Modern web browser with WebGL support

See `requirements.txt` for full dependency list.

## License

MIT License - see LICENSE file for details.

## Demo

![Neural Network Visualization](images/pyviz.png)

## Contributing

Contributions welcome! Please feel free to submit issues or pull requests.

## Future Enhancements

Potential future improvements:
- Real-time training visualization
- Support for convolutional layers (2D/3D)
- Export to video format
- Multiple visualization layouts
- Integration with TensorBoard
- Support for other frameworks (TensorFlow, JAX)
- Interactive neuron editing
- Gradient visualization

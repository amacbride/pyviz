"""
Configuration file for Neural Network Visualizer
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class VisualizationConfig:
    """Configuration for 3D visualization settings"""

    # Layout settings
    layer_spacing: float = 3.0
    neuron_radius: float = 0.3
    small_layer_threshold: int = 10  # Layers with <= this many neurons use column layout
    grid_spacing: float = 0.5

    # Camera settings
    camera_position: Tuple[float, float, float] = (15.0, 10.0, 15.0)
    camera_fov: float = 75.0

    # Color settings (RGB hex)
    input_layer_color: int = 0x4CAF50  # Green
    hidden_layer_color: int = 0x2196F3  # Blue
    output_layer_color: int = 0xF44336  # Red
    positive_weight_color: int = 0xff6b6b  # Light red
    negative_weight_color: int = 0x4ecdc4  # Cyan
    background_color: int = 0xf0f0f0

    # Rendering settings
    neuron_opacity: float = 0.8
    connection_opacity_multiplier: float = 0.6
    min_connection_opacity: float = 0.1
    max_connection_opacity: float = 1.0

    # Animation settings
    animation_duration: float = 2.0  # seconds
    animation_fps: int = 60
    forward_pass_delay: float = 0.3  # delay between layers in seconds

    # Export settings
    export_width: int = 1920
    export_height: int = 1080
    export_quality: int = 95  # For JPEG, 0-100

    # High-quality export settings for thesis/publications
    thesis_export_width: int = 3840  # 4K resolution
    thesis_export_height: int = 2160
    svg_precision: int = 3  # Decimal precision for SVG coordinates


@dataclass
class NetworkConfig:
    """Configuration for neural network defaults"""

    default_input_size: int = 8
    default_hidden_sizes: Tuple[int, ...] = (12, 8, 4)
    default_output_size: int = 2

    # Activation settings
    min_random_activation: float = 0.2
    max_random_activation: float = 1.0

    # Weight initialization
    weight_init_mean: float = 0.0
    weight_init_std: float = 0.1


@dataclass
class ServerConfig:
    """Configuration for web server"""

    default_port: int = 8080
    host: str = "localhost"
    auto_open_browser: bool = True
    server_startup_delay: float = 1.0  # seconds


@dataclass
class LoggingConfig:
    """Configuration for logging"""

    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_to_file: bool = False
    log_file_path: str = "pyviz.log"


# Global configuration instances
viz_config = VisualizationConfig()
network_config = NetworkConfig()
server_config = ServerConfig()
logging_config = LoggingConfig()

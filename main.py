#!/usr/bin/env python3
"""
Neural Network 3D Visualizer
============================

A standalone PyTorch application that creates and visualizes neural networks in 3D using pythreejs.

Usage:
    python main.py                    # Run with default network
    python main.py --custom           # Create custom network interactively
    python main.py --port 9000        # Run on custom port
    python main.py --no-browser       # Don't auto-open browser
"""

import argparse
import sys
import logging
from typing import Optional

from neural_network import SimpleNeuralNetwork, create_sample_network
from visualizer_standalone import StandaloneVisualizer
from config import network_config, server_config, logging_config

# Set up logging
logging.basicConfig(
    level=getattr(logging, logging_config.log_level),
    format=logging_config.log_format,
)
logger = logging.getLogger(__name__)


def create_custom_network() -> SimpleNeuralNetwork:
    """
    Interactive creation of a custom neural network.

    Returns:
        SimpleNeuralNetwork instance based on user input

    Raises:
        KeyboardInterrupt: If user cancels the input
    """
    print("Creating Custom Neural Network")
    print("=" * 30)

    # Get user input for network architecture
    try:
        input_size = int(
            input(f"Enter input layer size (default {network_config.default_input_size}): ")
            or str(network_config.default_input_size)
        )

        print("Enter hidden layer sizes (comma-separated, e.g., '64,32,16'):")
        hidden_input = (
            input(f"Hidden layers (default '{','.join(map(str, network_config.default_hidden_sizes))}'): ")
            or ",".join(map(str, network_config.default_hidden_sizes))
        )
        hidden_sizes = [int(x.strip()) for x in hidden_input.split(",")]

        output_size = int(
            input(f"Enter output layer size (default {network_config.default_output_size}): ")
            or str(network_config.default_output_size)
        )

        print(f"\nCreating network: {input_size} -> {hidden_sizes} -> {output_size}")

        network = SimpleNeuralNetwork(
            input_size=input_size, hidden_sizes=hidden_sizes, output_size=output_size
        )

        print("\n" + network.summary())
        return network

    except ValueError as e:
        logger.error(f"Invalid input: {e}")
        print(f"Invalid input: {e}")
        print("Using default network instead.")
        return create_sample_network()
    except KeyboardInterrupt:
        print("\n\nInput cancelled by user. Using default network instead.")
        return create_sample_network()


def main() -> None:
    """
    Main entry point for the neural network visualizer application.
    """
    parser = argparse.ArgumentParser(
        description="Neural Network 3D Visualizer - Standalone App",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Default network on port 8080
  python main.py --custom           # Create custom network
  python main.py --port 9000        # Use port 9000
  python main.py --no-browser       # Don't open browser automatically
        """,
    )

    parser.add_argument(
        "--custom", "-c", action="store_true", help="Create custom network interactively"
    )

    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=server_config.default_port,
        help=f"Port for web server (default: {server_config.default_port})",
    )

    parser.add_argument(
        "--no-browser", action="store_true", help="Do not automatically open browser"
    )

    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging (DEBUG level)"
    )

    args = parser.parse_args()

    # Update logging level if verbose
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Verbose logging enabled")

    print("Neural Network 3D Visualizer - Standalone App")
    print("=" * 50)

    try:
        # Create network
        if args.custom:
            network = create_custom_network()
        else:
            print("Using default sample network...")
            network = create_sample_network()
            print("\n" + network.summary())

        # Create visualizer and start server
        logger.info("Creating visualizer")
        visualizer = StandaloneVisualizer(network)

        print(f"\nStarting web server on port {args.port}...")
        print("Press Ctrl+C to stop the server")
        print("\nFeatures:")
        print("  - Rotate: Left mouse drag")
        print("  - Zoom: Scroll wheel")
        print("  - Pan: Right mouse drag")
        print("  - Reset View: Click the Reset View button")
        print("  - Randomize Activations: Click the Randomize button")
        print("  - Toggle Connections: Show/hide connection lines")
        print("  - Animate Forward Pass: See data flow through network")

        # Start the visualization server
        visualizer.start_server(port=args.port, open_browser=not args.no_browser)

    except KeyboardInterrupt:
        print("\n\nServer stopped by user.")
        logger.info("Server stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.exception("An error occurred")
        print(f"\nError: {e}")
        print("Check the logs for more details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
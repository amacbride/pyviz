"""
Unit tests for the neural network visualizer
"""
import unittest
import torch
import numpy as np

from neural_network import SimpleNeuralNetwork, create_sample_network, LayerInfo


class TestLayerInfo(unittest.TestCase):
    """Tests for the LayerInfo dataclass"""

    def test_layer_info_creation(self):
        """Test creating a LayerInfo instance"""
        layer = LayerInfo("input", 10, None)
        self.assertEqual(layer.layer_type, "input")
        self.assertEqual(layer.size, 10)
        self.assertIsNone(layer.layer_module)


class TestSimpleNeuralNetwork(unittest.TestCase):
    """Tests for the SimpleNeuralNetwork class"""

    def setUp(self):
        """Set up test fixtures"""
        self.network = SimpleNeuralNetwork(input_size=4, hidden_sizes=[8, 4], output_size=2)

    def test_network_creation(self):
        """Test that network is created with correct architecture"""
        self.assertEqual(len(self.network.layers), 3)  # 2 hidden + 1 output
        self.assertEqual(len(self.network.layer_info), 4)  # input + 2 hidden + output

    def test_layer_sizes(self):
        """Test that layer sizes are correct"""
        expected_sizes = [4, 8, 4, 2]  # input, hidden1, hidden2, output
        actual_sizes = [info.size for info in self.network.layer_info]
        self.assertEqual(expected_sizes, actual_sizes)

    def test_layer_types(self):
        """Test that layer types are correct"""
        expected_types = ["input", "hidden", "hidden", "output"]
        actual_types = [info.layer_type for info in self.network.layer_info]
        self.assertEqual(expected_types, actual_types)

    def test_forward_pass_shape(self):
        """Test that forward pass produces correct output shape"""
        input_tensor = torch.randn(2, 4)  # batch_size=2, input_size=4
        output = self.network(input_tensor)
        self.assertEqual(output.shape, (2, 2))  # batch_size=2, output_size=2

    def test_get_layer_positions(self):
        """Test getting layer positions for visualization"""
        positions = self.network.get_layer_positions()

        self.assertEqual(len(positions), 4)  # 4 layers total

        for i, layer_pos in enumerate(positions):
            self.assertIn("type", layer_pos)
            self.assertIn("positions", layer_pos)
            self.assertIn("size", layer_pos)
            self.assertEqual(layer_pos["size"], self.network.layer_info[i].size)

    def test_get_connections(self):
        """Test getting connections between layers"""
        connections = self.network.get_connections()

        # Should have connections between each adjacent layer pair
        self.assertEqual(len(connections), 3)  # 4 layers = 3 connection sets

        # Check first connection set (input to hidden1)
        first_connections = connections[0]
        expected_conn_count = 4 * 8  # input_size * first_hidden_size
        self.assertEqual(len(first_connections), expected_conn_count)

        # Check that each connection has required fields
        for conn in first_connections:
            self.assertIn("start", conn)
            self.assertIn("end", conn)
            self.assertIn("weight", conn)
            self.assertIn("raw_weight", conn)

    def test_get_activations(self):
        """Test getting activations for each layer"""
        input_tensor = torch.randn(1, 4)
        activations = self.network.get_activations(input_tensor)

        # Should have activations for all layers including input
        self.assertEqual(len(activations), 4)

        # Check shapes
        self.assertEqual(activations[0].shape, (1, 4))  # input
        self.assertEqual(activations[1].shape, (1, 8))  # hidden1
        self.assertEqual(activations[2].shape, (1, 4))  # hidden2
        self.assertEqual(activations[3].shape, (1, 2))  # output

    def test_summary(self):
        """Test network summary generation"""
        summary = self.network.summary()

        self.assertIsInstance(summary, str)
        self.assertIn("Neural Network Architecture", summary)
        self.assertIn("Total Parameters", summary)

        # Check that each layer is mentioned
        for i in range(4):
            self.assertIn(f"Layer {i}", summary)

    def test_invalid_input_size(self):
        """Test that invalid input size raises ValueError"""
        with self.assertRaises(ValueError):
            SimpleNeuralNetwork(input_size=0, hidden_sizes=[8], output_size=2)

    def test_invalid_output_size(self):
        """Test that invalid output size raises ValueError"""
        with self.assertRaises(ValueError):
            SimpleNeuralNetwork(input_size=4, hidden_sizes=[8], output_size=0)

    def test_invalid_hidden_sizes(self):
        """Test that invalid hidden sizes raise ValueError"""
        with self.assertRaises(ValueError):
            SimpleNeuralNetwork(input_size=4, hidden_sizes=[], output_size=2)

        with self.assertRaises(ValueError):
            SimpleNeuralNetwork(input_size=4, hidden_sizes=[8, 0, 4], output_size=2)

    def test_single_hidden_layer(self):
        """Test network with single hidden layer"""
        network = SimpleNeuralNetwork(input_size=3, hidden_sizes=[5], output_size=2)
        self.assertEqual(len(network.layers), 2)  # 1 hidden + 1 output
        self.assertEqual(len(network.layer_info), 3)  # input + hidden + output

    def test_many_hidden_layers(self):
        """Test network with many hidden layers"""
        network = SimpleNeuralNetwork(
            input_size=10, hidden_sizes=[64, 32, 16, 8, 4], output_size=2
        )
        self.assertEqual(len(network.layers), 6)  # 5 hidden + 1 output
        self.assertEqual(len(network.layer_info), 7)  # input + 5 hidden + output


class TestCreateSampleNetwork(unittest.TestCase):
    """Tests for the create_sample_network function"""

    def test_create_sample_network(self):
        """Test creating a sample network"""
        network = create_sample_network()

        self.assertIsInstance(network, SimpleNeuralNetwork)
        self.assertEqual(len(network.layer_info), 5)  # input + 3 hidden + output

    def test_sample_network_forward_pass(self):
        """Test that sample network can perform forward pass"""
        network = create_sample_network()
        input_size = network.layer_info[0].size

        input_tensor = torch.randn(1, input_size)
        output = network(input_tensor)

        output_size = network.layer_info[-1].size
        self.assertEqual(output.shape, (1, output_size))


class TestNetworkVisualizationData(unittest.TestCase):
    """Tests for visualization data generation"""

    def setUp(self):
        """Set up test fixtures"""
        self.network = SimpleNeuralNetwork(input_size=3, hidden_sizes=[4], output_size=2)

    def test_position_data_structure(self):
        """Test that position data has correct structure"""
        positions = self.network.get_layer_positions()

        for layer_pos in positions:
            self.assertIsInstance(layer_pos["positions"], np.ndarray)
            self.assertEqual(layer_pos["positions"].shape[1], 3)  # 3D positions
            self.assertEqual(
                layer_pos["positions"].shape[0], layer_pos["size"]
            )  # One position per neuron

    def test_connection_weights(self):
        """Test that connection weights are within expected range"""
        connections = self.network.get_connections()

        for layer_connections in connections:
            for conn in layer_connections:
                # Weight should be non-negative (absolute value)
                self.assertGreaterEqual(conn["weight"], 0)

                # Raw weight can be positive or negative
                self.assertIsInstance(conn["raw_weight"], float)


if __name__ == "__main__":
    unittest.main()

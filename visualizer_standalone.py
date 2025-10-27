"""
Standalone web-based visualizer for neural networks using Three.js.
"""
from typing import Dict, Any, List
import numpy as np
import json
import webbrowser
import tempfile
import os
import threading
import logging
from http.server import HTTPServer, SimpleHTTPRequestHandler
import socketserver

import torch

from neural_network import SimpleNeuralNetwork
from config import viz_config, server_config, network_config

logger = logging.getLogger(__name__)


class StandaloneVisualizer:
    """
    Standalone web-based visualizer for neural networks.

    Creates an interactive 3D visualization of a neural network using Three.js,
    served via a local HTTP server.
    """

    def __init__(self, network: SimpleNeuralNetwork):
        """
        Initialize the visualizer with a neural network.

        Args:
            network: SimpleNeuralNetwork instance to visualize
        """
        self.network = network
        logger.info("Standalone visualizer initialized")
        
    def generate_network_data(self) -> Dict[str, Any]:
        """
        Generate JSON-serializable data for the neural network visualization.

        Returns:
            Dictionary containing:
                - layers: List of layer information with neurons
                - connections: List of connections between neurons
                - layer_names: List of layer names for display
        """
        logger.debug("Generating network data")
        layer_positions = self.network.get_layer_positions()
        connections = self.network.get_connections()

        # Generate sample activations
        sample_input = torch.randn(1, self.network.layer_info[0].size)
        with torch.no_grad():
            activations = self.network.get_activations(sample_input)

        # Convert numpy arrays to lists for JSON serialization
        network_data: Dict[str, Any] = {
            "layers": [],
            "connections": [],
            "layer_names": [],
        }

        # Process layers
        for layer_idx, layer_data in enumerate(layer_positions):
            layer_type = layer_data["type"]
            layer_name = f"{layer_type.capitalize()} Layer"
            if layer_type == "hidden":
                hidden_idx = sum(
                    1
                    for i in range(layer_idx)
                    if layer_positions[i]["type"] == "hidden"
                )
                layer_name = f"Hidden Layer {hidden_idx + 1}"

            network_data["layer_names"].append(layer_name)

            # Get activations for this layer
            layer_activations = activations[layer_idx][0]  # Remove batch dimension

            layer_info = {
                "id": layer_idx,
                "type": layer_type,
                "size": layer_data["size"],
                "name": layer_name,
                "neurons": [],
            }

            for neuron_idx, pos in enumerate(layer_data["positions"]):
                # Normalize activation to 0-1 range
                activation = float(layer_activations[neuron_idx])
                normalized_activation = max(
                    network_config.min_random_activation,
                    min(network_config.max_random_activation, abs(activation)),
                )

                neuron_info = {
                    "id": neuron_idx,
                    "position": pos.tolist(),
                    "activation": normalized_activation,
                }
                layer_info["neurons"].append(neuron_info)

            network_data["layers"].append(layer_info)

        # Process connections
        for layer_idx, layer_connections in enumerate(connections):
            for conn in layer_connections:
                connection_info = {
                    "from_layer": layer_idx,
                    "to_layer": layer_idx + 1,
                    "start_pos": conn["start"].tolist(),
                    "end_pos": conn["end"].tolist(),
                    "weight": float(conn["weight"]),
                    "raw_weight": float(conn["raw_weight"]),
                }
                network_data["connections"].append(connection_info)

        logger.debug(
            f"Generated data for {len(network_data['layers'])} layers with "
            f"{len(network_data['connections'])} connections"
        )
        return network_data
    
    def generate_html(self) -> str:
        """
        Generate HTML page with enhanced Three.js visualization.

        Returns:
            Complete HTML page as a string
        """
        logger.debug("Generating HTML")
        network_data = self.generate_network_data()

        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Neural Network 3D Visualizer Plus</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body {{
            margin: 0;
            padding: 0;
            overflow: hidden;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }}

        #container {{
            position: relative;
            width: 100vw;
            height: 100vh;
        }}

        #info-panel {{
            position: absolute;
            top: 20px;
            left: 20px;
            background: rgba(255, 255, 255, 0.95);
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
            max-width: 320px;
            z-index: 100;
            max-height: 80vh;
            overflow-y: auto;
        }}

        #controls {{
            position: absolute;
            top: 20px;
            right: 20px;
            background: rgba(255, 255, 255, 0.95);
            padding: 15px;
            border-radius: 12px;
            box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
            z-index: 100;
        }}

        #tooltip {{
            position: absolute;
            background: rgba(0, 0, 0, 0.9);
            color: white;
            padding: 10px 15px;
            border-radius: 8px;
            font-size: 12px;
            pointer-events: none;
            display: none;
            z-index: 1000;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.3);
        }}

        button {{
            display: block;
            width: 100%;
            margin: 5px 0;
            padding: 10px 16px;
            border: none;
            border-radius: 6px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            cursor: pointer;
            font-size: 14px;
            font-weight: 600;
            transition: transform 0.2s, box-shadow 0.2s;
        }}

        button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
        }}

        button:active {{
            transform: translateY(0);
        }}

        button:disabled {{
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }}

        h1 {{
            margin: 0 0 15px 0;
            color: #333;
            font-size: 24px;
        }}

        h2 {{
            margin: 15px 0 10px 0;
            color: #555;
            font-size: 18px;
        }}

        .layer-info {{
            margin: 8px 0;
            padding: 10px;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-radius: 8px;
            font-size: 14px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }}

        .legend {{
            margin-top: 20px;
        }}

        .legend-item {{
            display: flex;
            align-items: center;
            margin: 8px 0;
            font-size: 13px;
        }}

        .legend-color {{
            width: 24px;
            height: 24px;
            border-radius: 50%;
            margin-right: 12px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
        }}

        .control-group {{
            margin-bottom: 15px;
            padding-bottom: 15px;
            border-bottom: 1px solid #e0e0e0;
        }}

        .control-group:last-child {{
            border-bottom: none;
            margin-bottom: 0;
            padding-bottom: 0;
        }}

        .control-label {{
            font-size: 12px;
            color: #666;
            margin-bottom: 5px;
            font-weight: 600;
        }}

        /* Export Dialog Styles */
        #export-dialog {{
            display: none;
            position: fixed;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            background: white;
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            z-index: 2000;
            min-width: 400px;
        }}

        #export-overlay {{
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.5);
            z-index: 1999;
        }}

        .export-option {{
            margin: 15px 0;
            padding: 15px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s;
        }}

        .export-option:hover {{
            border-color: #667eea;
            background: #f5f7fa;
            transform: translateY(-2px);
        }}

        .export-option h3 {{
            margin: 0 0 5px 0;
            color: #333;
            font-size: 16px;
        }}

        .export-option p {{
            margin: 0;
            color: #666;
            font-size: 13px;
        }}

        .dialog-buttons {{
            display: flex;
            gap: 10px;
            margin-top: 20px;
        }}

        .dialog-buttons button {{
            flex: 1;
        }}

        .export-settings {{
            margin: 15px 0;
        }}

        .export-settings label {{
            display: block;
            margin: 10px 0 5px 0;
            font-size: 13px;
            color: #555;
            font-weight: 600;
        }}

        .export-settings select,
        .export-settings input {{
            width: 100%;
            padding: 8px;
            border: 1px solid #ddd;
            border-radius: 4px;
            font-size: 14px;
        }}

        #export-status {{
            margin-top: 15px;
            padding: 10px;
            background: #f0f0f0;
            border-radius: 6px;
            font-size: 13px;
            text-align: center;
            display: none;
        }}

        #export-status.success {{
            background: #d4edda;
            color: #155724;
        }}

        #export-status.error {{
            background: #f8d7da;
            color: #721c24;
        }}
    </style>
</head>
<body>
    <div id="container">
        <div id="info-panel">
            <h1>Neural Network Visualizer+</h1>
            <div id="network-info"></div>

            <div class="legend">
                <h2>Legend</h2>
                <div class="legend-item">
                    <div class="legend-color" style="background: #4CAF50;"></div>
                    Input Layer
                </div>
                <div class="legend-item">
                    <div class="legend-color" style="background: #2196F3;"></div>
                    Hidden Layer
                </div>
                <div class="legend-item">
                    <div class="legend-color" style="background: #F44336;"></div>
                    Output Layer
                </div>
            </div>
        </div>

        <div id="controls">
            <div class="control-group">
                <div class="control-label">View Controls</div>
                <button onclick="resetView()">Reset View</button>
                <button onclick="toggleLabels()">Toggle Labels</button>
            </div>

            <div class="control-group">
                <div class="control-label">Network Controls</div>
                <button onclick="randomizeActivations()">Randomize</button>
                <button onclick="animateForwardPass()" id="animate-btn">Animate Forward Pass</button>
            </div>

            <div class="control-group">
                <div class="control-label">Display Options</div>
                <button onclick="toggleConnections()">Toggle Connections</button>
                <button onclick="showExportDialog()">Export for Thesis</button>
            </div>
        </div>

        <div id="tooltip"></div>

        <!-- Export Dialog -->
        <div id="export-overlay" onclick="closeExportDialog()"></div>
        <div id="export-dialog">
            <h2 style="margin-top: 0; color: #333;">Export Visualization</h2>
            <p style="color: #666; margin-bottom: 20px;">Choose export format for your thesis:</p>

            <div class="export-option" onclick="exportAsSVG()">
                <h3>📄 SVG (Vector)</h3>
                <p>Perfect for thesis - scalable, crisp at any size. Recommended for LaTeX documents.</p>
            </div>

            <div class="export-option" onclick="exportAsPDF()">
                <h3>📕 PDF (Vector)</h3>
                <p>Ready for direct insertion into documents. High-quality vector graphics.</p>
            </div>

            <div class="export-option" onclick="exportAsPNG()">
                <h3>🖼️ PNG (High Resolution)</h3>
                <p>Raster image at 4K resolution. Good for presentations and Word documents.</p>
            </div>

            <div class="export-settings">
                <label for="export-filename">Filename:</label>
                <input type="text" id="export-filename" value="neural_network_visualization" />

                <label for="export-quality">Quality:</label>
                <select id="export-quality">
                    <option value="standard">Standard (1920x1080)</option>
                    <option value="high" selected>High Quality (2560x1440)</option>
                    <option value="thesis">Thesis Quality (3840x2160 - 4K)</option>
                </select>
            </div>

            <div id="export-status"></div>

            <div class="dialog-buttons">
                <button onclick="closeExportDialog()" style="background: #999;">Cancel</button>
            </div>
        </div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/renderers/SVGRenderer.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>
    
    <script>
        // Network data
        const networkData = {json.dumps(network_data, indent=2)};
        
        // Scene setup
        let scene, camera, renderer, controls;
        let neurons = [];
        let connections = [];
        let showConnections = true;
        
        function init() {{
            // Create scene
            scene = new THREE.Scene();
            scene.background = new THREE.Color(0xf0f0f0);
            
            // Create camera
            camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
            camera.position.set(15, 10, 15);
            
            // Create renderer
            renderer = new THREE.WebGLRenderer({{ antialias: true }});
            renderer.setSize(window.innerWidth, window.innerHeight);
            renderer.shadowMap.enabled = true;
            renderer.shadowMap.type = THREE.PCFSoftShadowMap;
            document.getElementById('container').appendChild(renderer.domElement);
            
            // Add controls
            controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;
            controls.dampingFactor = 0.1;
            
            // Add lighting
            const ambientLight = new THREE.AmbientLight(0x404040, 0.6);
            scene.add(ambientLight);
            
            const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
            directionalLight.position.set(10, 10, 10);
            directionalLight.castShadow = true;
            scene.add(directionalLight);
            
            // Create network visualization
            createNetworkVisualization();
            
            // Update info panel
            updateInfoPanel();
            
            // Start animation loop
            animate();
        }}
        
        function createNetworkVisualization() {{
            // Clear existing objects
            neurons.forEach(neuron => scene.remove(neuron));
            connections.forEach(connection => scene.remove(connection));
            neurons = [];
            connections = [];
            
            // Create neurons
            networkData.layers.forEach((layer, layerIndex) => {{
                layer.neurons.forEach((neuron, neuronIndex) => {{
                    const geometry = new THREE.SphereGeometry(0.3, 16, 12);
                    
                    let color;
                    if (layer.type === 'input') {{
                        color = 0x4CAF50;
                    }} else if (layer.type === 'output') {{
                        color = 0xF44336;
                    }} else {{
                        const intensity = neuron.activation;
                        const blue = Math.floor(255 * intensity);
                        color = (blue << 16) | (blue << 8) | 255;
                    }}
                    
                    const material = new THREE.MeshLambertMaterial({{
                        color: color,
                        transparent: true,
                        opacity: 0.8
                    }});
                    
                    const sphere = new THREE.Mesh(geometry, material);
                    sphere.position.set(...neuron.position);
                    sphere.castShadow = true;
                    sphere.receiveShadow = true;
                    
                    scene.add(sphere);
                    neurons.push(sphere);
                }});
            }});
            
            // Create connections
            networkData.connections.forEach(connection => {{
                const points = [
                    new THREE.Vector3(...connection.start_pos),
                    new THREE.Vector3(...connection.end_pos)
                ];
                
                const geometry = new THREE.BufferGeometry().setFromPoints(points);
                
                const weight = Math.abs(connection.weight);
                const normalizedWeight = Math.max(0.1, Math.min(1.0, weight));
                
                const color = connection.weight > 0 ? 0xff6b6b : 0x4ecdc4;
                const material = new THREE.LineBasicMaterial({{
                    color: color,
                    transparent: true,
                    opacity: normalizedWeight * 0.6,
                    linewidth: Math.max(1, normalizedWeight * 3)
                }});
                
                const line = new THREE.Line(geometry, material);
                line.visible = showConnections;
                
                scene.add(line);
                connections.push(line);
            }});
        }}
        
        function updateInfoPanel() {{
            const infoDiv = document.getElementById('network-info');
            let html = '';
            
            networkData.layers.forEach((layer, index) => {{
                html += `<div class="layer-info">
                    <strong>Layer ${{index}}: ${{layer.type.charAt(0).toUpperCase() + layer.type.slice(1)}}</strong><br>
                    Neurons: ${{layer.size}}
                </div>`;
            }});
            
            const totalConnections = networkData.connections.length;
            const totalNeurons = networkData.layers.reduce((sum, layer) => sum + layer.size, 0);
            
            html += `<div class="layer-info">
                <strong>Total Statistics</strong><br>
                Neurons: ${{totalNeurons}}<br>
                Connections: ${{totalConnections}}
            </div>`;
            
            infoDiv.innerHTML = html;
        }}
        
        function animate() {{
            requestAnimationFrame(animate);
            controls.update();
            renderer.render(scene, camera);
        }}
        
        function resetView() {{
            camera.position.set(15, 10, 15);
            controls.reset();
        }}
        
        function randomizeActivations() {{
            networkData.layers.forEach(layer => {{
                if (layer.type === 'hidden') {{
                    layer.neurons.forEach(neuron => {{
                        neuron.activation = Math.random() * 0.8 + 0.2;
                    }});
                }}
            }});
            createNetworkVisualization();
        }}
        
        function toggleConnections() {{
            showConnections = !showConnections;
            connections.forEach(connection => {{
                connection.visible = showConnections;
            }});
        }}

        function toggleLabels() {{
            // Placeholder for label toggle functionality
            console.log('Toggle labels - feature coming soon');
        }}

        function animateForwardPass() {{
            // Placeholder for animation functionality
            console.log('Animate forward pass - feature coming soon');
        }}

        // Export Dialog Functions
        function showExportDialog() {{
            document.getElementById('export-overlay').style.display = 'block';
            document.getElementById('export-dialog').style.display = 'block';
            document.getElementById('export-status').style.display = 'none';
        }}

        function closeExportDialog() {{
            document.getElementById('export-overlay').style.display = 'none';
            document.getElementById('export-dialog').style.display = 'none';
        }}

        function getExportDimensions() {{
            const quality = document.getElementById('export-quality').value;
            switch(quality) {{
                case 'standard':
                    return {{ width: 1920, height: 1080 }};
                case 'high':
                    return {{ width: 2560, height: 1440 }};
                case 'thesis':
                    return {{ width: 3840, height: 2160 }};
                default:
                    return {{ width: 1920, height: 1080 }};
            }}
        }}

        function showExportStatus(message, isSuccess) {{
            const statusDiv = document.getElementById('export-status');
            statusDiv.textContent = message;
            statusDiv.className = isSuccess ? 'success' : 'error';
            statusDiv.style.display = 'block';
        }}

        function exportAsSVG() {{
            try {{
                const filename = document.getElementById('export-filename').value || 'neural_network';
                showExportStatus('Generating SVG...', true);

                // Create SVG renderer
                const svgRenderer = new THREE.SVGRenderer();
                const dims = getExportDimensions();
                svgRenderer.setSize(dims.width, dims.height);
                svgRenderer.setQuality('high');

                // Store current background
                const originalBg = scene.background;
                scene.background = new THREE.Color(0xffffff);

                // Render scene to SVG
                svgRenderer.render(scene, camera);

                // Get SVG element and add proper XML declaration
                const svgElement = svgRenderer.domElement;
                svgElement.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
                svgElement.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');

                // Add title and description for accessibility
                const title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
                title.textContent = 'Neural Network Visualization';
                svgElement.insertBefore(title, svgElement.firstChild);

                const desc = document.createElementNS('http://www.w3.org/2000/svg', 'desc');
                desc.textContent = `Neural network architecture visualization with ${{networkData.layers.length}} layers`;
                svgElement.insertBefore(desc, svgElement.firstChild.nextSibling);

                // Convert to string
                const serializer = new XMLSerializer();
                let svgString = serializer.serializeToString(svgElement);

                // Add XML declaration
                svgString = '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\\n' + svgString;

                // Download
                const blob = new Blob([svgString], {{ type: 'image/svg+xml' }});
                const url = URL.createObjectURL(blob);
                const link = document.createElement('a');
                link.href = url;
                link.download = filename + '.svg';
                link.click();
                URL.revokeObjectURL(url);

                // Restore background
                scene.background = originalBg;

                showExportStatus('✓ SVG exported successfully!', true);
                setTimeout(closeExportDialog, 2000);
            }} catch (error) {{
                console.error('SVG export error:', error);
                showExportStatus('Error exporting SVG: ' + error.message, false);
            }}
        }}

        function exportAsPDF() {{
            try {{
                const filename = document.getElementById('export-filename').value || 'neural_network';
                showExportStatus('Generating PDF...', true);

                const dims = getExportDimensions();

                // Create a high-res canvas
                const exportRenderer = new THREE.WebGLRenderer({{
                    antialias: true,
                    preserveDrawingBuffer: true,
                    alpha: true
                }});
                exportRenderer.setSize(dims.width, dims.height);
                exportRenderer.setClearColor(0xffffff, 1);

                // Render at high quality
                exportRenderer.render(scene, camera);

                // Get canvas data
                const canvas = exportRenderer.domElement;
                const imgData = canvas.toDataURL('image/png');

                // Create PDF using jsPDF
                const {{ jsPDF }} = window.jspdf;

                // Calculate PDF dimensions (A4 landscape or custom based on aspect ratio)
                const aspectRatio = dims.width / dims.height;
                let pdfWidth, pdfHeight;

                if (aspectRatio > 1.4) {{
                    // Landscape
                    pdfWidth = 297; // A4 width in mm
                    pdfHeight = pdfWidth / aspectRatio;
                }} else {{
                    // Portrait or square
                    pdfHeight = 210; // A4 height in mm
                    pdfWidth = pdfHeight * aspectRatio;
                }}

                const pdf = new jsPDF({{
                    orientation: aspectRatio > 1 ? 'landscape' : 'portrait',
                    unit: 'mm',
                    format: 'a4'
                }});

                // Add title
                pdf.setFontSize(16);
                pdf.text('Neural Network Visualization', 10, 10);
                pdf.setFontSize(10);
                pdf.text(`Generated on ${{new Date().toLocaleDateString()}}`, 10, 17);
                pdf.text(`Architecture: ${{networkData.layers.map(l => l.size).join(' → ')}}`, 10, 24);

                // Add image
                const margin = 10;
                pdf.addImage(imgData, 'PNG', margin, 30, pdfWidth - 2*margin, pdfHeight - margin);

                // Save PDF
                pdf.save(filename + '.pdf');

                // Cleanup
                exportRenderer.dispose();

                showExportStatus('✓ PDF exported successfully!', true);
                setTimeout(closeExportDialog, 2000);
            }} catch (error) {{
                console.error('PDF export error:', error);
                showExportStatus('Error exporting PDF: ' + error.message, false);
            }}
        }}

        function exportAsPNG() {{
            try {{
                const filename = document.getElementById('export-filename').value || 'neural_network';
                showExportStatus('Generating high-resolution PNG...', true);

                const dims = getExportDimensions();

                // Create a high-res renderer
                const exportRenderer = new THREE.WebGLRenderer({{
                    antialias: true,
                    preserveDrawingBuffer: true,
                    alpha: false
                }});
                exportRenderer.setSize(dims.width, dims.height);
                exportRenderer.setClearColor(0xf0f0f0, 1);
                exportRenderer.shadowMap.enabled = true;
                exportRenderer.shadowMap.type = THREE.PCFSoftShadowMap;

                // Render scene
                exportRenderer.render(scene, camera);

                // Convert to PNG and download
                exportRenderer.domElement.toBlob((blob) => {{
                    const url = URL.createObjectURL(blob);
                    const link = document.createElement('a');
                    link.href = url;
                    link.download = filename + '.png';
                    link.click();
                    URL.revokeObjectURL(url);

                    // Cleanup
                    exportRenderer.dispose();

                    showExportStatus('✓ PNG exported successfully!', true);
                    setTimeout(closeExportDialog, 2000);
                }}, 'image/png');
            }} catch (error) {{
                console.error('PNG export error:', error);
                showExportStatus('Error exporting PNG: ' + error.message, false);
            }}
        }}

        // Handle window resize
        window.addEventListener('resize', () => {{
            camera.aspect = window.innerWidth / window.innerHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(window.innerWidth, window.innerHeight);
        }});
        
        // Initialize when page loads
        window.addEventListener('load', init);
    </script>
</body>
</html>
        """
        
        return html_content
    
    def start_server(self, port=8080, open_browser=True):
        """Start a simple HTTP server to serve the visualization"""
        # Create temporary directory for the HTML file
        temp_dir = tempfile.mkdtemp()
        html_file = os.path.join(temp_dir, 'index.html')
        
        # Write HTML content to file
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(self.generate_html())
        
        # Change to temp directory
        original_dir = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            # Create server
            handler = SimpleHTTPRequestHandler
            with socketserver.TCPServer(("", port), handler) as httpd:
                print(f"Server started at http://localhost:{port}")
                
                if open_browser:
                    # Open browser in a separate thread
                    def open_browser_delayed():
                        import time
                        time.sleep(1)  # Give server time to start
                        webbrowser.open(f'http://localhost:{port}')
                    
                    browser_thread = threading.Thread(target=open_browser_delayed)
                    browser_thread.daemon = True
                    browser_thread.start()
                
                # Serve forever
                httpd.serve_forever()
                
        finally:
            # Cleanup
            os.chdir(original_dir)
            try:
                os.remove(html_file)
                os.rmdir(temp_dir)
            except:
                pass  # Ignore cleanup errors
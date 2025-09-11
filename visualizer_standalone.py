import numpy as np
import json
import webbrowser
import tempfile
import os
import threading
from http.server import HTTPServer, SimpleHTTPRequestHandler
import socketserver
from neural_network import SimpleNeuralNetwork


class StandaloneVisualizer:
    def __init__(self, network):
        self.network = network
        
    def generate_network_data(self):
        """Generate JSON data for the neural network"""
        layer_positions = self.network.get_layer_positions()
        connections = self.network.get_connections()
        
        # Convert numpy arrays to lists for JSON serialization
        network_data = {
            'layers': [],
            'connections': []
        }
        
        # Process layers
        for layer_idx, layer_data in enumerate(layer_positions):
            layer_info = {
                'id': layer_idx,
                'type': layer_data['type'],
                'size': layer_data['size'],
                'neurons': []
            }
            
            for neuron_idx, pos in enumerate(layer_data['positions']):
                neuron_info = {
                    'id': neuron_idx,
                    'position': pos.tolist(),
                    'activation': np.random.random() * 0.8 + 0.2  # Random activation for demo
                }
                layer_info['neurons'].append(neuron_info)
            
            network_data['layers'].append(layer_info)
        
        # Process connections
        for layer_idx, layer_connections in enumerate(connections):
            for conn in layer_connections:
                connection_info = {
                    'from_layer': layer_idx,
                    'to_layer': layer_idx + 1,
                    'start_pos': conn['start'].tolist(),
                    'end_pos': conn['end'].tolist(),
                    'weight': float(conn['weight'])
                }
                network_data['connections'].append(connection_info)
        
        return network_data
    
    def generate_html(self):
        """Generate HTML page with Three.js visualization"""
        network_data = self.generate_network_data()
        
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Neural Network 3D Visualizer</title>
    <meta charset="utf-8">
    <style>
        body {{
            margin: 0;
            padding: 0;
            overflow: hidden;
            font-family: Arial, sans-serif;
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
            background: rgba(255, 255, 255, 0.9);
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            max-width: 300px;
            z-index: 100;
        }}
        
        #controls {{
            position: absolute;
            top: 20px;
            right: 20px;
            background: rgba(255, 255, 255, 0.9);
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            z-index: 100;
        }}
        
        button {{
            margin: 5px;
            padding: 8px 16px;
            border: none;
            border-radius: 5px;
            background: #667eea;
            color: white;
            cursor: pointer;
            font-size: 14px;
        }}
        
        button:hover {{
            background: #5a67d8;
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
            padding: 8px;
            background: #f0f0f0;
            border-radius: 5px;
            font-size: 14px;
        }}
        
        .legend {{
            margin-top: 15px;
        }}
        
        .legend-item {{
            display: flex;
            align-items: center;
            margin: 5px 0;
            font-size: 12px;
        }}
        
        .legend-color {{
            width: 20px;
            height: 20px;
            border-radius: 50%;
            margin-right: 10px;
        }}
    </style>
</head>
<body>
    <div id="container">
        <div id="info-panel">
            <h1>Neural Network</h1>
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
            <button onclick="resetView()">Reset View</button>
            <button onclick="randomizeActivations()">Randomize</button>
            <button onclick="toggleConnections()">Toggle Connections</button>
        </div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    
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
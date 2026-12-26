
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import "./App.css";

function App() {
  const mountRef = useRef(null);

  const [temperatureRange, setTemperatureRange] = useState({
    minimum: null,
    maximum: null
  });

  useEffect(() => {
    const container = mountRef.current;

    // Create the 3D scene
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101820);

    // Camera
    const camera = new THREE.PerspectiveCamera(
      45,
      container.clientWidth / container.clientHeight,
      0.1,
      100
    );

    camera.position.set(4, 3, 6);

    // Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.outputColorSpace = THREE.SRGBColorSpace;

    container.appendChild(renderer.domElement);

    // Create turbine blade geometry
    const spanSegments = 48;
    const radialSegments = 32;
    const vertices = [];
    const indices = [];

    for (let i = 0; i <= spanSegments; i++) {
      const v = i / spanSegments;

      const y = -1.7 + v * 3.4;
      const chord = 0.95 * (1 - 0.45 * v);
      const thickness = 0.13 * (1 - 0.5 * v);
      const twist = -0.35 + v * 0.65;
      const sweep = 0.15 * v;

      for (let j = 0; j <= radialSegments; j++) {
        const angle = (j / radialSegments) * Math.PI * 2;

        const localX = chord * 0.5 * Math.cos(angle);
        const localZ = thickness * Math.sin(angle);

        const rotatedX =
          localX * Math.cos(twist) +
          localZ * Math.sin(twist);

        const rotatedZ =
          -localX * Math.sin(twist) +
          localZ * Math.cos(twist);

        vertices.push(sweep + rotatedX, y, rotatedZ);
      }
    }

    // Connect vertices to form the blade
    for (let i = 0; i < spanSegments; i++) {
      for (let j = 0; j < radialSegments; j++) {
        const a = i * (radialSegments + 1) + j;
        const b = a + radialSegments + 1;

        indices.push(a, b, a + 1);
        indices.push(b, b + 1, a + 1);
      }
    }

    const geometry = new THREE.BufferGeometry();

    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(vertices, 3)
    );

    geometry.setIndex(indices);
    geometry.computeVertexNormals();

    const material = new THREE.MeshStandardMaterial({
      metalness: 0.4,
      roughness: 0.5,
      side: THREE.DoubleSide,
      vertexColors: true
    });

    const blade = new THREE.Mesh(geometry, material);
    blade.castShadow = true;
    blade.receiveShadow = true;

    scene.add(blade);

    // Load PINN temperature predictions
    fetch("/temperature_heatmap_data.csv")
      .then((response) => {
        if (!response.ok) {
          throw new Error("Could not load temperature CSV");
        }
        return response.text();
      })
      .then((csv) => {
        const rows = csv.trim().split("\n").slice(1);

        const temperatures = rows.map((row) =>
          Number(row.split(",")[4])
        ).filter(Number.isFinite);

        if (temperatures.length === 0) {
          throw new Error("No valid temperature values found");
        }

        const minimum = Math.min(...temperatures);
        const maximum = Math.max(...temperatures);

        // Update temperature legend values
        setTemperatureRange({
          minimum: minimum.toFixed(2),
          maximum: maximum.toFixed(2)
        });

        const positions = geometry.attributes.position;
        const colors = [];

        // Get actual blade coordinate boundaries
        geometry.computeBoundingBox();
        const bounds = geometry.boundingBox;

        const minX = bounds.min.x;
        const maxX = bounds.max.x;
        const minY = bounds.min.y;
        const maxY = bounds.max.y;
        const minZ = bounds.min.z;
        const maxZ = bounds.max.z;

        // Map each blade vertex to the normalized CSV grid
        for (let i = 0; i < positions.count; i++) {
          const x = positions.getX(i);
          const y = positions.getY(i);
          const z = positions.getZ(i);

          const ix = Math.max(0, Math.min(19,
            Math.round(((x - minX) / (maxX - minX)) * 19)
          ));

          const iy = Math.max(0, Math.min(19,
            Math.round(((y - minY) / (maxY - minY)) * 19)
          ));

          const iz = Math.max(0, Math.min(19,
            Math.round(((z - minZ) / (maxZ - minZ)) * 19)
          ));

          const index = iy * 400 + ix * 20 + iz;
          const temperature = temperatures[index];

          const value =
            (temperature - minimum) / (maximum - minimum || 1);

          const color = new THREE.Color();
          color.setRGB(value, 0.2, 1 - value);

          colors.push(color.r, color.g, color.b);
        }

        geometry.setAttribute(
          "color",
          new THREE.Float32BufferAttribute(colors, 3)
        );   

        geometry.attributes.color.needsUpdate = true;
        

        console.log("PINN temperature colours applied!");
      })
      .catch((error) => {
        console.error("Temperature data loading failed:", error);
      });

    // Blade base
    const baseGeometry = new THREE.CylinderGeometry(
      0.38, 0.48, 0.25, 48
    );

    const baseMaterial = new THREE.MeshStandardMaterial({
      color: 0x536779,
      metalness: 0.75,
      roughness: 0.35
    });

    const base = new THREE.Mesh(baseGeometry, baseMaterial);
    base.position.y = -1.85;
    base.castShadow = true;

    scene.add(base);

    // Ground grid
    const grid = new THREE.GridHelper(10, 20, 0x496477, 0x283b49);
    grid.position.y = -2;
    scene.add(grid);

    // Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 1.2);
    scene.add(ambientLight);

    const mainLight = new THREE.DirectionalLight(0xffffff, 2);
    mainLight.position.set(4, 6, 5);
    mainLight.castShadow = true;
    scene.add(mainLight);

    const fillLight = new THREE.PointLight(0x46b8e8, 35);
    fillLight.position.set(-4, 1, -3);
    scene.add(fillLight);

    // Mouse controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 0, 0);

    // Responsive screen
    const handleResize = () => {
      const width = container.clientWidth;
      const height = container.clientHeight;

      camera.aspect = width / height;
      camera.updateProjectionMatrix();

      renderer.setSize(width, height);
    };

    window.addEventListener("resize", handleResize);

    // Animation
    let animationId;

    const animate = () => {
      animationId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };

    animate();

    // Cleanup
    return () => {
      cancelAnimationFrame(animationId);
      window.removeEventListener("resize", handleResize);
      controls.dispose();
      geometry.dispose();
      material.dispose();
      baseGeometry.dispose();
      baseMaterial.dispose();
      renderer.dispose();

      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>AeroTwin</h1>
          <p>Physics-Informed Neural Network Simulation</p>
        </div>

        <span className="status">3D MODEL VIEW</span>
      </header>

      <main>
        <div className="model-heading">
          <h2>Turbine Blade Visualization</h2>
          <p>Interactive 3D engineering model</p>
        </div>

        <div className="visualization-layout">
          <div className="model-container" ref={mountRef}></div>

          <div className="temperature-legend">
            <h3>PINN Temperature Distribution</h3>

            <p className="legend-unit">Predicted Temperature</p>

            <div className="legend-scale">
              <div className="legend-ticks">
                {Array.from({ length: 5 }, (_, i) => {
                  const min = Number(temperatureRange.minimum);
                  const max = Number(temperatureRange.maximum);
                  const value = max - ((max - min) * i) / 4;

                  return (
                    <span key={i}>
                      {Number.isFinite(value)
                        ? value.toFixed(2)
                        : "--"}
                    </span>
                  );
                })}
              </div>

              <div className="color-gradient"></div>
            </div>

            <p className="legend-description">
              Blue = Lower Temperature
              <br />
              Red = Higher Temperature
            </p>
          </div>
        </div>

        <p className="instruction">
          Drag to rotate • Scroll to zoom • Right-click to pan
        </p>
      </main>
    </div>
  );
}

export default App;

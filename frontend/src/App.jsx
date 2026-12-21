
import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import "./App.css";

function App() {
  const mountRef = useRef(null);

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

    // Connect the vertices to form the blade surface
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
      color: 0x9eb6c9,
      metalness: 0.8,
      roughness: 0.3,
      side: THREE.DoubleSide
    });

    const blade = new THREE.Mesh(geometry, material);
    blade.castShadow = true;
    blade.receiveShadow = true;

    scene.add(blade);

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

        <div className="model-container" ref={mountRef}></div>

        <p className="instruction">
          Drag to rotate • Scroll to zoom • Right-click to pan
        </p>
      </main>
    </div>
  );
}

export default App;

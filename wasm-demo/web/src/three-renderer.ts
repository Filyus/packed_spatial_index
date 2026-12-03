import * as THREE from 'three/webgpu';
import type { Renderer, Scene } from './rendering';

export type ThreeBackendMode = 'webgl' | 'webgpu';
export type Point3D = { x: number; y: number; z: number };

export type Ray3D = {
  origin: Point3D;
  direction: Point3D;
  maxDistance: number;
};

export type QueryVolume3D = {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
};

export interface ThreeRenderer extends Renderer {
  setBackend(mode: ThreeBackendMode): Promise<void>;
  screenToPlane(clientX: number, clientY: number, z: number): Point3D | null;
  screenToViewPlane(clientX: number, clientY: number, anchor: Point3D): Point3D | null;
  projectToScreen(point: Point3D): { x: number; y: number } | null;
  screenRay(clientX: number, clientY: number): Ray3D;
  rotateCamera(deltaX: number, deltaY: number): void;
  zoomCamera(deltaY: number): void;
  resetCamera(): void;
  setQueryVolume(volume: QueryVolume3D | null, match: boolean | null): void;
  setMarker(point: Point3D | null, radius?: number): void;
  setQueryRay(ray: Ray3D | null): void;
}

const BACKGROUND = 0x070b12;
const GRID = 0x263746;
const WORLD_EDGE = 0x526477;
const MAX_CAMERA_ELEVATION = 1.48;

async function initBackendRenderer(mode: ThreeBackendMode): Promise<THREE.WebGPURenderer> {
  const renderer = new THREE.WebGPURenderer({
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
    forceWebGL: mode === 'webgl',
  });
  await renderer.init();
  renderer.domElement.className = 'three-canvas';
  renderer.domElement.setAttribute('aria-hidden', 'true');
  renderer.setClearColor(BACKGROUND, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  return renderer;
}

export async function createThreeRenderer(
  stage: HTMLElement,
  initialMode: ThreeBackendMode = 'webgpu',
): Promise<ThreeRenderer> {
  let currentBackend: ThreeBackendMode = initialMode;
  let renderer = await initBackendRenderer(currentBackend);
  stage.append(renderer.domElement);

  const scene3d = new THREE.Scene();
  scene3d.background = new THREE.Color(BACKGROUND);
  const camera = new THREE.PerspectiveCamera(42, 1, 1, 100_000);
  camera.up.set(0, 0, 1);
  const raycaster = new THREE.Raycaster();
  const worldGroup = new THREE.Group();
  const helperGroup = new THREE.Group();
  const hitGroup = new THREE.Group();
  const queryGroup = new THREE.Group();
  scene3d.add(worldGroup, helperGroup, hitGroup, queryGroup);

  let worldWidth = 10_000;
  let worldHeight = 10_000;
  let worldDepth = 10_000;
  let yaw = 0.72;
  let elevation = 0.62;
  let distance = 28_000;
  const target = new THREE.Vector3();
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  let viewportWidth = 0;
  let viewportHeight = 0;
  let lastItemCount = -1;
  let latestData: Float64Array<ArrayBufferLike> = new Float64Array();
  let latestStride = 6;
  let lastGeometry: 'boxes' | 'points' = 'boxes';

  function pointFromScreen(clientX: number, clientY: number): THREE.Vector2 {
    const rect = renderer.domElement.getBoundingClientRect();
    return new THREE.Vector2(
      ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1,
      -(((clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1),
    );
  }

  function updateCamera(): void {
    const horizontal = Math.cos(elevation) * distance;
    camera.position.set(
      target.x + horizontal * Math.cos(yaw),
      target.y + horizontal * Math.sin(yaw),
      target.z + Math.sin(elevation) * distance,
    );
    camera.lookAt(target);
    camera.updateMatrixWorld();
  }

  function removeChildren(group: THREE.Group): void {
    for (const child of [...group.children]) {
      group.remove(child);
      disposeObject(child);
    }
  }

  function addWorldHelpers(): void {
    const gridSize = Math.max(worldWidth, worldHeight);
    const grid = new THREE.GridHelper(gridSize, 10, GRID, GRID);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(worldWidth / 2, worldHeight / 2, 0);
    const gridMaterial = grid.material as THREE.Material;
    gridMaterial.transparent = true;
    gridMaterial.opacity = 0.48;
    helperGroup.add(grid);

    const axes = new THREE.AxesHelper(Math.min(worldWidth, worldHeight, worldDepth) * 0.14);
    axes.position.set(0, 0, 0);
    helperGroup.add(axes);

    const outlineGeometry = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0), new THREE.Vector3(worldWidth, 0, 0),
      new THREE.Vector3(worldWidth, 0, 0), new THREE.Vector3(worldWidth, worldHeight, 0),
      new THREE.Vector3(worldWidth, worldHeight, 0), new THREE.Vector3(0, worldHeight, 0),
      new THREE.Vector3(0, worldHeight, 0), new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0, worldDepth), new THREE.Vector3(worldWidth, 0, worldDepth),
      new THREE.Vector3(worldWidth, 0, worldDepth), new THREE.Vector3(worldWidth, worldHeight, worldDepth),
      new THREE.Vector3(worldWidth, worldHeight, worldDepth), new THREE.Vector3(0, worldHeight, worldDepth),
      new THREE.Vector3(0, worldHeight, worldDepth), new THREE.Vector3(0, 0, worldDepth),
      new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, worldDepth),
      new THREE.Vector3(worldWidth, 0, 0), new THREE.Vector3(worldWidth, 0, worldDepth),
      new THREE.Vector3(worldWidth, worldHeight, 0), new THREE.Vector3(worldWidth, worldHeight, worldDepth),
      new THREE.Vector3(0, worldHeight, 0), new THREE.Vector3(0, worldHeight, worldDepth),
    ]);
    helperGroup.add(new THREE.LineSegments(
      outlineGeometry,
      new THREE.LineBasicMaterial({ color: WORLD_EDGE, transparent: true, opacity: 0.6 }),
    ));
  }

  function updateViewport(): void {
    const width = Math.max(1, stage.clientWidth);
    const height = Math.max(1, stage.clientHeight);
    if (width === viewportWidth && height === viewportHeight) return;
    viewportWidth = width;
    viewportHeight = height;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }

  return {
    get canvas() {
      return renderer.domElement;
    },
    async setBackend(mode: ThreeBackendMode) {
      if (mode === currentBackend) return;
      const previous = renderer;
      const display = previous.domElement.style.display;
      const next = await initBackendRenderer(mode);
      next.domElement.style.display = display;
      previous.domElement.replaceWith(next.domElement);
      previous.dispose();
      renderer = next;
      currentBackend = mode;
      viewportWidth = 0;
      viewportHeight = 0;
    },
    uploadItems(data, frame) {
      latestData = data;
      latestStride = frame.itemStride;
      lastGeometry = frame.geometry;
      removeChildren(worldGroup);
      removeChildren(helperGroup);
      removeChildren(hitGroup);
      removeChildren(queryGroup);
      worldWidth = frame.worldView.width;
      worldHeight = frame.worldView.height;
      worldDepth = frame.worldZSize;
      target.set(worldWidth / 2, worldHeight / 2, worldDepth / 2);
      if (lastItemCount !== frame.itemCount) {
        distance = Math.hypot(worldWidth, worldHeight, worldDepth) * 1.4;
      }
      lastItemCount = frame.itemCount;
      updateCamera();
      addWorldHelpers();

      if (frame.geometry === 'boxes') {
        const geometry = new THREE.BoxGeometry(1, 1, 1);
        const material = new THREE.MeshBasicMaterial({
          color: 0xffffff,
          vertexColors: true,
          opacity: 0.18,
          transparent: true,
          depthWrite: false,
          toneMapped: false,
        });
        const mesh = new THREE.InstancedMesh(geometry, material, frame.itemCount);
        mesh.instanceMatrix.setUsage(THREE.StaticDrawUsage);
        for (let i = 0; i < frame.itemCount; i++) {
          const offset = i * frame.itemStride;
          const minX = data[offset];
          const minY = data[offset + 1];
          const minZ = data[offset + 2];
          const maxX = data[offset + 3];
          const maxY = data[offset + 4];
          const maxZ = data[offset + 5];
          dummy.position.set((minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2);
          dummy.scale.set(Math.max(2, maxX - minX), Math.max(2, maxY - minY), Math.max(2, maxZ - minZ));
          dummy.updateMatrix();
          mesh.setMatrixAt(i, dummy.matrix);
          const depth = Math.max(0, Math.min(1, ((minZ + maxZ) / 2) / worldDepth));
          color.setHSL(0.56 - depth * 0.24, 0.58, 0.36 + depth * 0.12);
          mesh.setColorAt(i, color);
        }
        mesh.instanceMatrix.needsUpdate = true;
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
        mesh.computeBoundingSphere();
        worldGroup.add(mesh);
        worldGroup.add(createBoxWireSample(data, frame.itemCount, frame.itemStride, worldDepth));
      } else {
        const positions = new Float32Array(frame.itemCount * 3);
        const colors = new Float32Array(frame.itemCount * 3);
        for (let i = 0; i < frame.itemCount; i++) {
          const offset = i * frame.itemStride;
          positions[i * 3] = data[offset];
          positions[i * 3 + 1] = data[offset + 1];
          positions[i * 3 + 2] = data[offset + 2];
          const depth = Math.max(0, Math.min(1, data[offset + 2] / worldDepth));
          color.setHSL(0.56 - depth * 0.24, 0.62, 0.42 + depth * 0.14);
          colors[i * 3] = color.r;
          colors[i * 3 + 1] = color.g;
          colors[i * 3 + 2] = color.b;
        }
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        geometry.computeBoundingSphere();
        worldGroup.add(new THREE.Points(
          geometry,
          new THREE.PointsMaterial({
            size: 3,
            sizeAttenuation: false,
            vertexColors: true,
            opacity: 0.48,
            transparent: true,
            depthWrite: false,
            toneMapped: false,
          }),
        ));
      }
    },
    uploadHits(hitIndices) {
      removeChildren(hitGroup);
      if (hitIndices.length === 0) return;
      if (lastItemCount <= 0) return;
      const span = Math.max(worldWidth, worldHeight, worldDepth);
      const sparse = hitIndices.length <= 250;
      const minHitSize = span * (sparse ? 0.005 : 0.004);
      if (lastGeometry === 'boxes') {
        const geometry = new THREE.BoxGeometry(1, 1, 1);
        const material = new THREE.MeshBasicMaterial({
          color: 0xffffff,
          vertexColors: true,
          transparent: true,
          opacity: sparse ? 0.92 : 0.85,
          depthTest: !sparse,
          depthWrite: !sparse,
          toneMapped: false,
        });
        const mesh = new THREE.InstancedMesh(geometry, material, hitIndices.length);
        mesh.renderOrder = sparse ? 11 : 6;
        for (let i = 0; i < hitIndices.length; i++) {
          const offset = hitIndices[i] * latestStride;
          const cx = (latestData[offset] + latestData[offset + 3]) / 2;
          const cy = (latestData[offset + 1] + latestData[offset + 4]) / 2;
          const cz = (latestData[offset + 2] + latestData[offset + 5]) / 2;
          dummy.position.set(cx, cy, cz);
          dummy.scale.set(
            Math.max(minHitSize, latestData[offset + 3] - latestData[offset]),
            Math.max(minHitSize, latestData[offset + 4] - latestData[offset + 1]),
            Math.max(minHitSize, latestData[offset + 5] - latestData[offset + 2]),
          );
          dummy.updateMatrix();
          mesh.setMatrixAt(i, dummy.matrix);
          const depth = Math.max(0, Math.min(1, cz / worldDepth));
          const jitter = ((hitIndices[i] * 2654435761) >>> 24) / 255;
          color.setHSL(0.02 + depth * 0.03, 0.86, 0.48 + depth * 0.14 + jitter * 0.08);
          mesh.setColorAt(i, color);
        }
        mesh.instanceMatrix.needsUpdate = true;
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
        hitGroup.add(mesh);
        if (sparse) {
          hitGroup.add(createHitBoxOutlines(latestData, hitIndices, latestStride, minHitSize));
        }
      } else {
        // WebGPU caps point primitives at 1px, so render hit points as instanced
        // boxes so they stay clearly visible on both WebGPU and WebGL.
        const geometry = new THREE.BoxGeometry(minHitSize, minHitSize, minHitSize);
        const material = new THREE.MeshBasicMaterial({
          color: 0xffffff,
          vertexColors: true,
          transparent: true,
          opacity: sparse ? 0.92 : 0.85,
          depthTest: !sparse,
          depthWrite: !sparse,
          toneMapped: false,
        });
        const mesh = new THREE.InstancedMesh(geometry, material, hitIndices.length);
        mesh.renderOrder = sparse ? 11 : 6;
        for (let i = 0; i < hitIndices.length; i++) {
          const offset = hitIndices[i] * latestStride;
          const cz = latestData[offset + 2];
          dummy.position.set(latestData[offset], latestData[offset + 1], cz);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          mesh.setMatrixAt(i, dummy.matrix);
          const depth = Math.max(0, Math.min(1, cz / worldDepth));
          const jitter = ((hitIndices[i] * 2654435761) >>> 24) / 255;
          color.setHSL(0.02 + depth * 0.03, 0.86, 0.48 + depth * 0.14 + jitter * 0.08);
          mesh.setColorAt(i, color);
        }
        mesh.instanceMatrix.needsUpdate = true;
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
        hitGroup.add(mesh);
      }
    },
    render(frame) {
      updateViewport();
      renderer.render(scene3d, camera);
    },
    screenToPlane(clientX, clientY, z) {
      raycaster.setFromCamera(pointFromScreen(clientX, clientY), camera);
      const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -z);
      const intersection = raycaster.ray.intersectPlane(plane, new THREE.Vector3());
      return intersection ? { x: intersection.x, y: intersection.y, z } : null;
    },
    screenToViewPlane(clientX, clientY, anchor) {
      raycaster.setFromCamera(pointFromScreen(clientX, clientY), camera);
      const normal = new THREE.Vector3();
      camera.getWorldDirection(normal);
      const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(
        normal,
        new THREE.Vector3(anchor.x, anchor.y, anchor.z),
      );
      const intersection = raycaster.ray.intersectPlane(plane, new THREE.Vector3());
      return intersection ? { x: intersection.x, y: intersection.y, z: intersection.z } : null;
    },
    projectToScreen(point) {
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const v = new THREE.Vector3(point.x, point.y, point.z).project(camera);
      if (v.z > 1) return null;
      return {
        x: rect.left + (v.x * 0.5 + 0.5) * rect.width,
        y: rect.top + (-v.y * 0.5 + 0.5) * rect.height,
      };
    },
    screenRay(clientX, clientY) {
      raycaster.setFromCamera(pointFromScreen(clientX, clientY), camera);
      const ray = raycaster.ray;
      return {
        origin: { x: ray.origin.x, y: ray.origin.y, z: ray.origin.z },
        direction: { x: ray.direction.x, y: ray.direction.y, z: ray.direction.z },
        maxDistance: Math.hypot(worldWidth, worldHeight, worldDepth) * 3,
      };
    },
    rotateCamera(deltaX, deltaY) {
      yaw -= deltaX * 0.006;
      elevation = Math.max(
        -MAX_CAMERA_ELEVATION,
        Math.min(MAX_CAMERA_ELEVATION, elevation + deltaY * 0.006),
      );
      updateCamera();
    },
    zoomCamera(deltaY) {
      distance = Math.max(Math.hypot(worldWidth, worldHeight, worldDepth) * 0.16,
        Math.min(Math.hypot(worldWidth, worldHeight, worldDepth) * 7, distance * Math.exp(deltaY * 0.001)));
      updateCamera();
    },
    resetCamera() {
      yaw = 0.72;
      elevation = 0.62;
      distance = Math.hypot(worldWidth, worldHeight, worldDepth) * 1.4;
      updateCamera();
    },
    setQueryVolume(volume, match) {
      removeChildren(queryGroup);
      if (!volume) return;
      const width = Math.max(1, volume.maxX - volume.minX);
      const height = Math.max(1, volume.maxY - volume.minY);
      const depth = Math.max(12, volume.maxZ - volume.minZ);
      const center = new THREE.Vector3(
        (volume.minX + volume.maxX) / 2,
        (volume.minY + volume.maxY) / 2,
        (volume.minZ + volume.maxZ) / 2,
      );
      const edgeTint = match === false ? 0xff6b57 : 0xf4f9ff;
      const fillTint = match === false ? 0xff6b57 : 0x72f2e8;
      const fill = new THREE.Mesh(
        new THREE.BoxGeometry(width, height, depth),
        new THREE.MeshBasicMaterial({ color: fillTint, transparent: true, opacity: 0.14, depthWrite: false, toneMapped: false }),
      );
      fill.position.copy(center);
      fill.renderOrder = 4;
      queryGroup.add(fill);

      // WebGL/WebGPU cap LineBasicMaterial to 1px, so draw the 12 box edges as
      // thin 3D bars that remain clearly readable against the dense green cloud.
      const span = Math.max(worldWidth, worldHeight, worldDepth);
      const bar = span * 0.002;
      const edges = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1, 1, 1),
        new THREE.MeshBasicMaterial({
          color: edgeTint,
          transparent: true,
          opacity: 0.92,
          depthTest: false,
          depthWrite: false,
          toneMapped: false,
        }),
        12,
      );
      edges.renderOrder = 9;
      let edgeIndex = 0;
      const pushEdge = (x: number, y: number, z: number, sx: number, sy: number, sz: number): void => {
        dummy.position.set(x, y, z);
        dummy.scale.set(sx, sy, sz);
        dummy.updateMatrix();
        edges.setMatrixAt(edgeIndex++, dummy.matrix);
      };
      for (const y of [volume.minY, volume.maxY]) {
        for (const z of [volume.minZ, volume.maxZ]) {
          pushEdge(center.x, y, z, width + bar, bar, bar);
        }
      }
      for (const x of [volume.minX, volume.maxX]) {
        for (const z of [volume.minZ, volume.maxZ]) {
          pushEdge(x, center.y, z, bar, height + bar, bar);
        }
      }
      for (const x of [volume.minX, volume.maxX]) {
        for (const y of [volume.minY, volume.maxY]) {
          pushEdge(x, y, center.z, bar, bar, depth + bar);
        }
      }
      edges.instanceMatrix.needsUpdate = true;
      queryGroup.add(edges);

      // Subtle 3D handles: top-face center (vertical Z resize) and max corner (XYZ resize).
      const handleSize = span * 0.0044;
      const topHandle = new THREE.Mesh(
        new THREE.OctahedronGeometry(handleSize, 0),
        new THREE.MeshBasicMaterial({ color: 0xffd166, transparent: true, opacity: 1, depthTest: false, depthWrite: false, toneMapped: false }),
      );
      topHandle.position.set(center.x, center.y, volume.maxZ);
      topHandle.renderOrder = 13;
      queryGroup.add(topHandle);

      const cornerHandle = new THREE.Mesh(
        new THREE.BoxGeometry(handleSize * 1.4, handleSize * 1.4, handleSize * 1.4),
        new THREE.MeshBasicMaterial({ color: edgeTint, transparent: true, opacity: 1, depthTest: false, depthWrite: false, toneMapped: false }),
      );
      cornerHandle.position.set(volume.maxX, volume.maxY, volume.maxZ);
      cornerHandle.renderOrder = 13;
      queryGroup.add(cornerHandle);
    },
    setMarker(point, radius = 0) {
      removeChildren(queryGroup);
      if (!point) return;
      const markerSize = Math.max(worldWidth, worldHeight, worldDepth) * 0.009;
      const marker = new THREE.Mesh(
        new THREE.SphereGeometry(markerSize, 16, 12),
        new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 1, depthTest: false, depthWrite: false, toneMapped: false }),
      );
      marker.position.set(point.x, point.y, point.z);
      marker.renderOrder = 13;
      queryGroup.add(marker);
      if (Number.isFinite(radius) && radius > 0) {
        const shell = new THREE.Mesh(
          new THREE.SphereGeometry(radius, 28, 20),
          new THREE.MeshBasicMaterial({ color: 0x72d7ef, wireframe: true, transparent: true, opacity: 0.35, depthWrite: false }),
        );
        shell.position.copy(marker.position);
        shell.renderOrder = 5;
        queryGroup.add(shell);
      }
    },
    setQueryRay(ray) {
      removeChildren(queryGroup);
      if (!ray) return;
      const span = Math.max(worldWidth, worldHeight, worldDepth);
      const origin = new THREE.Vector3(ray.origin.x, ray.origin.y, ray.origin.z);
      const direction = new THREE.Vector3(ray.direction.x, ray.direction.y, ray.direction.z).normalize();
      const length = Math.max(1, Math.min(ray.maxDistance, span * 3));
      const end = origin.clone().addScaledVector(direction, length);
      const midpoint = origin.clone().add(end).multiplyScalar(0.5);
      const orientation = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);

      const core = new THREE.Mesh(
        new THREE.CylinderGeometry(span * 0.0008, span * 0.0008, length, 8, 1, false),
        new THREE.MeshBasicMaterial({ color: 0xffe082, transparent: true, opacity: 0.95, depthTest: false, depthWrite: false, toneMapped: false }),
      );
      core.position.copy(midpoint);
      core.quaternion.copy(orientation);
      core.renderOrder = 8;
      queryGroup.add(core);

      const halo = new THREE.Mesh(
        new THREE.CylinderGeometry(span * 0.002, span * 0.002, length, 8, 1, false),
        new THREE.MeshBasicMaterial({
          color: 0xffc857,
          transparent: true,
          opacity: 0.16,
          depthTest: false,
          depthWrite: false,
          toneMapped: false,
        }),
      );
      halo.position.copy(midpoint);
      halo.quaternion.copy(orientation);
      halo.renderOrder = 7;
      queryGroup.add(halo);

      const originDot = new THREE.Mesh(
        new THREE.SphereGeometry(span * 0.0038, 12, 10),
        new THREE.MeshBasicMaterial({ color: 0xffd166, transparent: true, opacity: 1, depthTest: false, depthWrite: false, toneMapped: false }),
      );
      originDot.position.copy(origin);
      originDot.renderOrder = 13;
      queryGroup.add(originDot);

      const endDot = new THREE.Mesh(
        new THREE.SphereGeometry(span * 0.0034, 12, 10),
        new THREE.MeshBasicMaterial({ color: 0x72f2e8, transparent: true, opacity: 1, depthTest: false, depthWrite: false, toneMapped: false }),
      );
      endDot.position.copy(end);
      endDot.renderOrder = 13;
      queryGroup.add(endDot);
    },
  };

}

function disposeObject(object: THREE.Object3D): void {
  object.traverse((child) => {
    const drawable = child as THREE.Mesh | THREE.LineSegments | THREE.Points;
    drawable.geometry?.dispose();
    const material = drawable.material;
    if (Array.isArray(material)) {
      material.forEach((entry) => entry.dispose());
    } else {
      material?.dispose();
    }
  });
}

function createHitBoxOutlines(
  data: Float64Array<ArrayBufferLike>,
  hitIndices: Uint32Array,
  stride: number,
  minSize: number,
): THREE.LineSegments {
  const positions = new Float32Array(hitIndices.length * 12 * 2 * 3);
  let cursor = 0;
  const pushEdge = (x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): void => {
    positions[cursor++] = x0;
    positions[cursor++] = y0;
    positions[cursor++] = z0;
    positions[cursor++] = x1;
    positions[cursor++] = y1;
    positions[cursor++] = z1;
  };
  for (let i = 0; i < hitIndices.length; i++) {
    const offset = hitIndices[i] * stride;
    const cx = (data[offset] + data[offset + 3]) / 2;
    const cy = (data[offset + 1] + data[offset + 4]) / 2;
    const cz = (data[offset + 2] + data[offset + 5]) / 2;
    const hx = Math.max(minSize, data[offset + 3] - data[offset]) / 2;
    const hy = Math.max(minSize, data[offset + 4] - data[offset + 1]) / 2;
    const hz = Math.max(minSize, data[offset + 5] - data[offset + 2]) / 2;
    const x0 = cx - hx;
    const x1 = cx + hx;
    const y0 = cy - hy;
    const y1 = cy + hy;
    const z0 = cz - hz;
    const z1 = cz + hz;
    pushEdge(x0, y0, z0, x1, y0, z0);
    pushEdge(x1, y0, z0, x1, y1, z0);
    pushEdge(x1, y1, z0, x0, y1, z0);
    pushEdge(x0, y1, z0, x0, y0, z0);
    pushEdge(x0, y0, z1, x1, y0, z1);
    pushEdge(x1, y0, z1, x1, y1, z1);
    pushEdge(x1, y1, z1, x0, y1, z1);
    pushEdge(x0, y1, z1, x0, y0, z1);
    pushEdge(x0, y0, z0, x0, y0, z1);
    pushEdge(x1, y0, z0, x1, y0, z1);
    pushEdge(x1, y1, z0, x1, y1, z1);
    pushEdge(x0, y1, z0, x0, y1, z1);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const lines = new THREE.LineSegments(
    geometry,
    new THREE.LineBasicMaterial({
      color: 0xfff3e6,
      transparent: true,
      opacity: 0.78,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    }),
  );
  lines.renderOrder = 12;
  return lines;
}

function createBoxWireSample(
  data: Float64Array<ArrayBufferLike>,
  itemCount: number,
  stride: number,
  worldDepth: number,
): THREE.LineSegments {
  const sampleStep = Math.max(1, Math.ceil(itemCount / 2_400));
  const sampledCount = Math.ceil(itemCount / sampleStep);
  const positions = new Float32Array(sampledCount * 24 * 3);
  const colors = new Float32Array(sampledCount * 24 * 3);
  const color = new THREE.Color();
  const edges = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7];
  let vertex = 0;

  for (let item = 0; item < itemCount; item += sampleStep) {
    const offset = item * stride;
    const minX = data[offset];
    const minY = data[offset + 1];
    const minZ = data[offset + 2];
    const maxX = data[offset + 3];
    const maxY = data[offset + 4];
    const maxZ = data[offset + 5];
    const corners = [
      minX, minY, minZ, maxX, minY, minZ, maxX, maxY, minZ, minX, maxY, minZ,
      minX, minY, maxZ, maxX, minY, maxZ, maxX, maxY, maxZ, minX, maxY, maxZ,
    ];
    color.setHSL(0.56 - Math.max(0, Math.min(1, (minZ + maxZ) / (2 * worldDepth))) * 0.24, 0.55, 0.42);
    for (const cornerIndex of edges) {
      const point = cornerIndex * 3;
      positions[vertex * 3] = corners[point];
      positions[vertex * 3 + 1] = corners[point + 1];
      positions[vertex * 3 + 2] = corners[point + 2];
      colors[vertex * 3] = color.r;
      colors[vertex * 3 + 1] = color.g;
      colors[vertex * 3 + 2] = color.b;
      vertex++;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeBoundingSphere();
  return new THREE.LineSegments(
    geometry,
    new THREE.LineBasicMaterial({
      vertexColors: true,
      opacity: 0.22,
      transparent: true,
      depthWrite: false,
      toneMapped: false,
    }),
  );
}

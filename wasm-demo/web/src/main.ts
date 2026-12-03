import init, { WasmIndex2D, WasmIndex3D } from '../pkg/packed_spatial_index_wasm_demo';
import {
  SCENE_COLORS,
  hitSizeForCount,
  itemStrideFor,
  pointSizeForCount,
  zValueForBox,
  zValueForPoint,
  type Dimension,
  type Geometry,
  type Renderer,
  type Scene,
  type WorldView,
} from './rendering';
import { clampCoordinate, generateDataset, type Distribution } from './dataset';
import { mustQuery } from './dom';
import { createOverlays, type QueryPoint, type QueryRay as QueryRay2D, type QueryRect } from './overlays';
import { parsePsiHeader, reconstructItems } from './psi-format';
import { validateWasmWrapper } from './wasm-validate';
import { createWebGlRenderer } from './webgl-renderer';
import { createWebGpuRenderer } from './webgpu-renderer';
import type { QueryVolume3D, Ray3D, ThreeRenderer } from './three-renderer';

type QueryMode = 'range' | 'nearest' | 'within' | 'estimate' | 'aggregate' | 'heaviest' | 'raycast';
type ResultMode = 'all' | 'any' | 'first' | 'closest';
type RendererMode = 'webgl' | 'webgpu';
type WasmIndex = WasmIndex2D | WasmIndex3D;

type DepthSlice = {
  min: number;
  max: number;
  center: number;
  thickness: number;
};

type SearchProfile = {
  hits: Uint32Array<ArrayBufferLike>;
  traverseMs: number;
  convertMs: number;
  copyMs: number;
  totalMs: number;
};

const WORLD_SIZE = 10_000;
const WORLD_Z_SIZE = 10_000;

const stage = mustQuery<HTMLElement>('.stage');
const glCanvas = mustQuery<HTMLCanvasElement>('#glCanvas');
const gpuCanvas = mustQuery<HTMLCanvasElement>('#gpuCanvas');
const errorOverlayEl = mustQuery<HTMLElement>('#errorOverlay');
const loaderOverlayEl = mustQuery<HTMLElement>('#loaderOverlay');
const errorMessageEl = mustQuery<HTMLPreElement>('#errorMessage');
const reloadDemoButton = mustQuery<HTMLButtonElement>('#reloadDemo');
const depthLegendEl = mustQuery<HTMLDivElement>('#depthLegend');
const pointCountInput = mustQuery<HTMLInputElement>('#pointCount');
const dimensionSelect = mustQuery<HTMLSelectElement>('#dimension');
const geometrySelect = mustQuery<HTMLSelectElement>('#geometry');
const rendererSelect = mustQuery<HTMLSelectElement>('#renderer');
const nodeSizeSelect = mustQuery<HTMLSelectElement>('#nodeSize');
const modeSelect = mustQuery<HTMLSelectElement>('#mode');
const modeTabsEl = mustQuery<HTMLDivElement>('#modeTabs');
const modeTabButtons = Array.from(modeTabsEl.querySelectorAll<HTMLButtonElement>('.mode-tab'));
const resultControlEl = mustQuery<HTMLLabelElement>('#resultControl');
const resultModeSelect = mustQuery<HTMLSelectElement>('#resultMode');
const topKControlEl = mustQuery<HTMLLabelElement>('#topKControl');
const neighborCountInput = mustQuery<HTMLInputElement>('#neighborCount');
const radiusControlEl = mustQuery<HTMLLabelElement>('#radiusControl');
const maxDistanceInput = mustQuery<HTMLInputElement>('#maxDistance');
const estimateControlEl = mustQuery<HTMLLabelElement>('#estimateControl');
const estimateLevelInput = mustQuery<HTMLInputElement>('#estimateLevel');
const topKLabelEl = mustQuery<HTMLElement>('#topKLabel');
const radiusLabelEl = mustQuery<HTMLElement>('#radiusLabel');
const queryHelpEl = mustQuery<HTMLParagraphElement>('#queryHelp');
const depthInput = mustQuery<HTMLInputElement>('#depth');
const depthValueInput = mustQuery<HTMLInputElement>('#depthValue');
const thicknessInput = mustQuery<HTMLInputElement>('#thickness');
const thicknessValueInput = mustQuery<HTMLInputElement>('#thicknessValue');
const distributionSelect = mustQuery<HTMLSelectElement>('#distribution');
const saveIndexButton = mustQuery<HTMLButtonElement>('#saveIndex');
const loadIndexButton = mustQuery<HTMLButtonElement>('#loadIndex');
const loadIndexFileInput = mustQuery<HTMLInputElement>('#loadIndexFile');
const regenerateButton = mustQuery<HTMLButtonElement>('#regenerate');
const statusEl = mustQuery<HTMLSpanElement>('#status');
const buildLabelEl = mustQuery<HTMLElement>('#buildLabel');
const buildTimeEl = mustQuery<HTMLElement>('#buildTime');
const queryTimeEl = mustQuery<HTMLElement>('#queryTime');
const coreTimeEl = mustQuery<HTMLElement>('#coreTime');
const convertTimeEl = mustQuery<HTMLElement>('#convertTime');
const copyTimeEl = mustQuery<HTMLElement>('#copyTime');
const resultLabelEl = mustQuery<HTMLElement>('#resultLabel');
const hitCountEl = mustQuery<HTMLElement>('#hitCount');
const pointTotalEl = mustQuery<HTMLElement>('#pointTotal');
const statsEl = mustQuery<HTMLElement>('.stats');
const resetCameraButton = mustQuery<HTMLButtonElement>('#resetCamera');
const dragModeToggle = mustQuery<HTMLButtonElement>('#dragModeToggle');
const dragModeHint = mustQuery<HTMLElement>('#dragModeHint');

const webglRenderer: Renderer = createWebGlRenderer(glCanvas);
let threeRenderer: ThreeRenderer | null = null;
let threeRendererPromise: Promise<ThreeRenderer> | null = null;
let webgpuRenderer: Renderer | null = null;
const overlays = createOverlays(stage);

let items: Float64Array<ArrayBufferLike> = new Float64Array();
let itemCount = 0;
let index: WasmIndex | null = null;
let hits: Uint32Array<ArrayBufferLike> = new Uint32Array();
let query: QueryRect | null = null;
let queryPoint: QueryPoint | null = null;
let queryRay2d: QueryRay2D | null = null;
let queryRay3d: Ray3D | null = null;
let depthSlice: DepthSlice = defaultDepthSlice();
let dragStart: { x: number; y: number } | null = null;
let dragStartClient: { x: number; y: number } | null = null;
let orbitPointerId: number | null = null;
let dragMode3d: 'rotate' | 'query' = 'query';
type Drag3DState =
  | { kind: 'move-box'; startHit: { x: number; y: number; z: number }; startQuery: QueryRect; startDepth: number }
  | { kind: 'resize-z'; startHit: { x: number; y: number; z: number }; startThickness: number }
  | { kind: 'resize-corner'; anchor: { x: number; y: number; z: number }; fixedMin: { x: number; y: number; z: number } }
  | { kind: 'draw-box'; start: { x: number; y: number } }
  | { kind: 'move-point'; anchor: { x: number; y: number; z: number } }
  | { kind: 'ray-origin'; anchor: { x: number; y: number; z: number }; fixedEnd: { x: number; y: number; z: number } }
  | { kind: 'ray-end'; anchor: { x: number; y: number; z: number }; fixedOrigin: { x: number; y: number; z: number } }
  | { kind: 'draw-ray'; anchor: { x: number; y: number; z: number }; start: { x: number; y: number; z: number } };
let drag3d: Drag3DState | null = null;
let buildMs = 0;
let buildLabel: 'Build' | 'Load' = 'Build';
let queryMs = 0;
let coreMs = 0;
let convertMs = 0;
let copyMs = 0;
let resultSummary: string | null = null;
let anyResult: boolean | null = null;
let renderPending = false;
let worldView: WorldView = { width: WORLD_SIZE, height: WORLD_SIZE };
let hasBuiltInitialDataset = false;
let observedStageWidth = 0;
let observedStageHeight = 0;
let errorVisible = false;

window.addEventListener('error', (event) => {
  if (event.message.includes('ResizeObserver loop')) {
    event.preventDefault();
    return;
  }
  showBuildError(event.error ?? event.message);
});

window.addEventListener('unhandledrejection', (event) => {
  showBuildError(event.reason);
});

syncModeControls();
syncDragModeControls();

await init();
validateWasmWrapper();
setStatus('WASM module loaded');
webgpuRenderer = await createWebGpuRenderer(gpuCanvas, showBuildError);
if (webgpuRenderer) {
  // Prefer WebGPU when the browser supports it; WebGL stays the HTML default so
  // the first paint before this async probe resolves always has a backend.
  rendererSelect.value = 'webgpu';
} else {
  // Without WebGPU the picker only offers WebGL, so hide it entirely rather than
  // showing a one-option dropdown.
  hideRendererControl();
}
if (currentDimension() === '3d') {
  try {
    await ensureThreeRenderer();
  } catch (error) {
    showBuildError(error);
  }
}
rebuild();
syncDragModeControls();

regenerateButton.addEventListener('click', rebuild);
pointCountInput.addEventListener('change', rebuild);
dimensionSelect.addEventListener('change', async () => {
  syncModeControls();
  try {
    if (currentDimension() === '3d') await ensureThreeRenderer();
  } catch (error) {
    showBuildError(error);
    return;
  }
  rebuild();
});
geometrySelect.addEventListener('change', rebuild);
rendererSelect.addEventListener('change', async () => {
  try {
    if (!index) {
      showBuildError(new Error('No index is available; the previous build failed or has not completed'));
      scheduleRender();
      return;
    }
    if (currentDimension() === '3d') {
      const renderer = await ensureThreeRenderer();
      await renderer.setBackend(currentRendererMode());
      scheduleRender();
      return;
    }
    activeRenderer().uploadItems(items, scene());
    search();
  } catch (error) {
    showBuildError(error);
  }
});
nodeSizeSelect.addEventListener('change', rebuildIndex);
modeSelect.addEventListener('change', () => {
  syncModeControls();
  search();
});
for (const tab of modeTabButtons) {
  tab.addEventListener('click', () => {
    const nextMode = tab.dataset.mode;
    if (!nextMode || modeSelect.value === nextMode) return;
    modeSelect.value = nextMode;
    syncModeControls();
    search();
  });
}
resultModeSelect.addEventListener('change', search);
neighborCountInput.addEventListener('change', search);
maxDistanceInput.addEventListener('change', search);
estimateLevelInput.addEventListener('change', search);
depthInput.addEventListener('input', () => {
  syncDepthInputs('slider');
  search();
});
depthValueInput.addEventListener('change', () => {
  syncDepthInputs('number');
  search();
});
thicknessInput.addEventListener('input', () => {
  syncThicknessInputs('slider');
  search();
});
thicknessValueInput.addEventListener('change', () => {
  syncThicknessInputs('number');
  search();
});
distributionSelect.addEventListener('change', rebuild);
saveIndexButton.addEventListener('click', saveIndex);
loadIndexButton.addEventListener('click', () => loadIndexFileInput.click());
loadIndexFileInput.addEventListener('change', () => {
  const file = loadIndexFileInput.files?.[0];
  if (file) {
    loadIndex(file);
  }
  loadIndexFileInput.value = '';
});
reloadDemoButton.addEventListener('click', () => {
  window.location.reload();
});
resetCameraButton.addEventListener('click', () => {
  threeRenderer?.resetCamera();
  scheduleRender();
});
dragModeToggle.addEventListener('click', () => {
  dragMode3d = dragMode3d === 'rotate' ? 'query' : 'rotate';
  syncDragModeControls();
});
for (const eventName of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'click']) {
  dragModeToggle.addEventListener(eventName, (event) => event.stopPropagation());
}
for (const eventName of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'click']) {
  errorOverlayEl.addEventListener(eventName, (event) => {
    event.stopPropagation();
  });
}

depthLegendEl.addEventListener('pointerdown', (event) => {
  event.stopPropagation();
});
depthLegendEl.addEventListener('pointermove', (event) => {
  event.stopPropagation();
});
depthLegendEl.addEventListener('pointerup', (event) => {
  event.stopPropagation();
});

stage.addEventListener('dblclick', (event) => {
  if (currentDimension() === '3d') {
    event.preventDefault();
    threeRenderer?.resetCamera();
    scheduleRender();
  }
});
stage.addEventListener('wheel', (event) => {
  if (currentDimension() !== '3d' || (event.target instanceof Element && event.target.closest('.depth-legend'))) return;
  event.preventDefault();
  threeRenderer?.zoomCamera(event.deltaY);
  scheduleRender();
}, { passive: false });

stage.addEventListener('pointerdown', (event) => {
  if (event.target instanceof Element && event.target.closest('.depth-legend')) return;
  event.preventDefault();

  const rotateWithLeftDrag =
    currentDimension() === '3d' && event.button === 0 && dragMode3d === 'rotate' && !event.shiftKey;
  if (currentDimension() === '3d' && (event.button === 1 || event.altKey || rotateWithLeftDrag)) {
    if (!threeRenderer) return;
    stage.setPointerCapture(event.pointerId);
    orbitPointerId = event.pointerId;
    dragStartClient = { x: event.clientX, y: event.clientY };
    stage.classList.add('is-orbiting');
    return;
  }
  if (event.button !== 0) return;
  stage.setPointerCapture(event.pointerId);
  dragStartClient = { x: event.clientX, y: event.clientY };

  if (currentDimension() === '3d') {
    if (!threeRenderer) return;
    if (currentMode() === 'raycast') {
      ensureQueryRay(true);
      if (!queryRay3d) return;
      const origin = queryRay3d.origin;
      const end = {
        x: origin.x + queryRay3d.direction.x * queryRay3d.maxDistance,
        y: origin.y + queryRay3d.direction.y * queryRay3d.maxDistance,
        z: origin.z + queryRay3d.direction.z * queryRay3d.maxDistance,
      };
      const originPx = threeRenderer.projectToScreen(origin);
      const endPx = threeRenderer.projectToScreen(end);
      const distOrigin = originPx
        ? Math.hypot(event.clientX - originPx.x, event.clientY - originPx.y)
        : Infinity;
      const distEnd = endPx
        ? Math.hypot(event.clientX - endPx.x, event.clientY - endPx.y)
        : Infinity;
      if (distOrigin <= 28 && distOrigin <= distEnd) {
        drag3d = { kind: 'ray-origin', anchor: origin, fixedEnd: end };
      } else if (distEnd <= 28) {
        drag3d = { kind: 'ray-end', anchor: end, fixedOrigin: origin };
      } else {
        const anchor = { x: worldView.width * 0.5, y: worldView.height * 0.5, z: WORLD_Z_SIZE * 0.5 };
        const hit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, anchor);
        if (!hit) return;
        const start = clampPoint3d(hit, 0.08);
        drag3d = { kind: 'draw-ray', anchor, start };
      }
    } else if (currentMode() === 'nearest') {
      const anchor = queryPoint
        ? { x: queryPoint.x, y: queryPoint.y, z: depthSlice.center }
        : { x: worldView.width * 0.5, y: worldView.height * 0.5, z: depthSlice.center };
      const hit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, anchor);
      if (!hit) return;
      const clamped = clampPoint3d(hit, 0);
      queryPoint = { x: clamped.x, y: clamped.y };
      setDepthCenter(clamped.z);
      drag3d = { kind: 'move-point', anchor: clamped };
    } else {
      const boxCenter = query
        ? { x: (query.minX + query.maxX) * 0.5, y: (query.minY + query.maxY) * 0.5, z: depthSlice.center }
        : null;
      const topHandlePt = query
        ? { x: (query.minX + query.maxX) * 0.5, y: (query.minY + query.maxY) * 0.5, z: depthSlice.max }
        : null;
      const cornerHandlePt = query
        ? { x: query.maxX, y: query.maxY, z: depthSlice.max }
        : null;
      const topPx = topHandlePt ? threeRenderer.projectToScreen(topHandlePt) : null;
      const cornerPx = cornerHandlePt ? threeRenderer.projectToScreen(cornerHandlePt) : null;
      const distTop = topPx ? Math.hypot(event.clientX - topPx.x, event.clientY - topPx.y) : Infinity;
      const distCorner = cornerPx ? Math.hypot(event.clientX - cornerPx.x, event.clientY - cornerPx.y) : Infinity;

      if (query && topHandlePt && distTop <= 24 && distTop <= distCorner) {
        const startHit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, topHandlePt) ?? topHandlePt;
        drag3d = { kind: 'resize-z', startHit, startThickness: depthSlice.thickness };
      } else if (query && cornerHandlePt && distCorner <= 24) {
        drag3d = {
          kind: 'resize-corner',
          anchor: cornerHandlePt,
          fixedMin: { x: query.minX, y: query.minY, z: depthSlice.min },
        };
      } else {
        const onPlane = threeRenderer.screenToPlane(event.clientX, event.clientY, depthSlice.center);
        const insideBox =
          query !== null &&
          onPlane !== null &&
          onPlane.x >= query.minX &&
          onPlane.x <= query.maxX &&
          onPlane.y >= query.minY &&
          onPlane.y <= query.maxY;
        const nearCenter =
          boxCenter !== null &&
          (() => {
            const px = threeRenderer.projectToScreen(boxCenter);
            return px !== null && Math.hypot(event.clientX - px.x, event.clientY - px.y) <= 28;
          })();
        if (query && boxCenter && (insideBox || nearCenter)) {
          const startHit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, boxCenter) ?? boxCenter;
          drag3d = { kind: 'move-box', startHit, startQuery: { ...query }, startDepth: depthSlice.center };
        } else {
          const raw = onPlane ?? threeRenderer.screenToViewPlane(event.clientX, event.clientY, {
            x: worldView.width * 0.5,
            y: worldView.height * 0.5,
            z: depthSlice.center,
          });
          if (!raw) return;
          const clamped = clampPoint3d(raw, 0);
          drag3d = { kind: 'draw-box', start: { x: clamped.x, y: clamped.y } };
          query = { minX: clamped.x, minY: clamped.y, maxX: clamped.x, maxY: clamped.y };
        }
      }
    }
  } else {
    const point = canvasToWorld(event);
    if (currentMode() === 'raycast') {
      dragStart = point;
      queryRay2d = makeRay2d(point, point);
    } else if (currentMode() === 'nearest') {
      queryPoint = point;
    } else {
      dragStart = point;
      query = { minX: point.x, minY: point.y, maxX: point.x, maxY: point.y };
    }
  }
  search();
});

stage.addEventListener('pointermove', (event) => {
  if (orbitPointerId === event.pointerId && dragStartClient) {
    threeRenderer?.rotateCamera(event.clientX - dragStartClient.x, event.clientY - dragStartClient.y);
    dragStartClient = { x: event.clientX, y: event.clientY };
    scheduleRender();
    return;
  }

  if (currentDimension() === '3d') {
    if (!threeRenderer || !drag3d) return;
    if (drag3d.kind === 'ray-origin') {
      const hit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, drag3d.anchor);
      if (!hit) return;
      updateRay3dFromEndpoints(clampPoint3d(hit, 0.12), drag3d.fixedEnd);
    } else if (drag3d.kind === 'ray-end') {
      const hit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, drag3d.anchor);
      if (!hit) return;
      updateRay3dFromEndpoints(drag3d.fixedOrigin, clampPoint3d(hit, 0.12));
    } else if (drag3d.kind === 'draw-ray') {
      const hit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, drag3d.anchor);
      if (!hit) return;
      updateRay3dFromEndpoints(drag3d.start, clampPoint3d(hit, 0.12));
    } else if (drag3d.kind === 'move-point') {
      const hit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, drag3d.anchor);
      if (!hit) return;
      const clamped = clampPoint3d(hit, 0);
      queryPoint = { x: clamped.x, y: clamped.y };
      setDepthCenter(clamped.z);
    } else if (drag3d.kind === 'resize-z') {
      const hit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, drag3d.startHit);
      if (!hit) return;
      const nextThickness = clampCoordinate(drag3d.startThickness + (hit.z - drag3d.startHit.z) * 2, 40, WORLD_Z_SIZE);
      setDepthThickness(nextThickness);
    } else if (drag3d.kind === 'resize-corner') {
      const hit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, drag3d.anchor);
      if (!hit) return;
      const clamped = clampPoint3d(hit, 0);
      query = normalizeRect(drag3d.fixedMin.x, drag3d.fixedMin.y, clamped.x, clamped.y);
      const minZ = Math.min(drag3d.fixedMin.z, clamped.z);
      const maxZ = Math.max(drag3d.fixedMin.z, clamped.z);
      setDepthRange(minZ, Math.max(minZ + 40, maxZ));
    } else if (drag3d.kind === 'move-box') {
      const hit = threeRenderer.screenToViewPlane(event.clientX, event.clientY, drag3d.startHit);
      if (!hit) return;
      const w = drag3d.startQuery.maxX - drag3d.startQuery.minX;
      const h = drag3d.startQuery.maxY - drag3d.startQuery.minY;
      const minX = clampCoordinate(drag3d.startQuery.minX + (hit.x - drag3d.startHit.x), 0, Math.max(0, worldView.width - w));
      const minY = clampCoordinate(drag3d.startQuery.minY + (hit.y - drag3d.startHit.y), 0, Math.max(0, worldView.height - h));
      query = { minX, minY, maxX: minX + w, maxY: minY + h };
      setDepthCenter(clampCoordinate(drag3d.startDepth + (hit.z - drag3d.startHit.z), 0, WORLD_Z_SIZE));
    } else {
      const raw = threeRenderer.screenToPlane(event.clientX, event.clientY, depthSlice.center);
      if (!raw) return;
      const clamped = clampPoint3d(raw, 0);
      query = normalizeRect(drag3d.start.x, drag3d.start.y, clamped.x, clamped.y);
    }
  } else {
    const current = canvasToWorld(event);
    if (currentMode() === 'raycast') {
      if (!dragStart) return;
      queryRay2d = makeRay2d(dragStart, current);
    } else if (currentMode() === 'nearest') {
      if (event.buttons !== 1 || !queryPoint) return;
      queryPoint = current;
    } else {
      if (!dragStart) return;
      query = normalizeRect(dragStart.x, dragStart.y, current.x, current.y);
    }
  }
  search();
});

stage.addEventListener('pointerup', (event) => {
  if (stage.hasPointerCapture(event.pointerId)) stage.releasePointerCapture(event.pointerId);
  if (orbitPointerId === event.pointerId) {
    orbitPointerId = null;
    stage.classList.remove('is-orbiting');
  }
  dragStart = null;
  dragStartClient = null;
  drag3d = null;
});

stage.addEventListener('pointercancel', () => {
  dragStart = null;
  dragStartClient = null;
  drag3d = null;
  orbitPointerId = null;
  stage.classList.remove('is-orbiting');
});

new ResizeObserver(() => {
  const resized = rememberStageSize();
  updateWorldView();
  if (hasBuiltInitialDataset && resized) {
    scheduleRender();
    if (!errorVisible) {
      setStatus('View resized; data unchanged');
    }
  }
}).observe(stage);
syncModeControls();
updateWorldView();

async function rebuild(): Promise<void> {
  const previous = snapshotScene();
  showLoader();
  setStatus('Generating…');
  try {
    // Yield a frame so the loader and status paint before the synchronous
    // generate+build blocks the main thread.
    await nextPaint();
    updateWorldView();
    rememberStageSize();
    syncZInputs();
    const count = normalizePointCount(Number(pointCountInput.value));
    pointCountInput.value = String(count);
    const distribution = distributionSelect.value as Distribution;

    const nextItems = generateDataset({
      count,
      geometry: currentGeometry(),
      distribution,
      dimension: currentDimension(),
      worldView,
      worldZSize: WORLD_Z_SIZE,
    });
    const nodeSize = Number(nodeSizeSelect.value);
    const started = performance.now();
    const nextIndex = buildCurrentIndex(nextItems, nodeSize);
    const nextBuildMs = performance.now() - started;

    items = nextItems;
    itemCount = count;
    index = nextIndex;
    buildMs = nextBuildMs;
    buildLabel = 'Build';
    query ??= defaultQuery();
    queryPoint ??= defaultQueryPoint();
    activeRenderer().uploadItems(items, scene());
    hasBuiltInitialDataset = true;
    setStatus('Dataset generated');
    search();
  } catch (error) {
    restoreScene(previous);
    restoreRenderedScene(previous);
    showBuildError(error);
  } finally {
    hideLoader();
  }
}

function showLoader(): void {
  loaderOverlayEl.classList.add('is-visible');
  loaderOverlayEl.setAttribute('aria-hidden', 'false');
}

function hideLoader(): void {
  loaderOverlayEl.classList.remove('is-visible');
  loaderOverlayEl.setAttribute('aria-hidden', 'true');
}

function nextPaint(): Promise<void> {
  return new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
  });
}

function rebuildIndex(): void {
  try {
    const nodeSize = Number(nodeSizeSelect.value);

    const started = performance.now();
    const nextIndex = buildCurrentIndex(items, nodeSize);
    buildMs = performance.now() - started;
    buildLabel = 'Build';
    index = nextIndex;
    setStatus('Index rebuilt');
    query ??= defaultQuery();
    queryPoint ??= defaultQueryPoint();
    search();
  } catch (error) {
    showBuildError(error);
  }
}

type SceneSnapshot = {
  items: Float64Array<ArrayBufferLike>;
  itemCount: number;
  index: WasmIndex | null;
  hits: Uint32Array<ArrayBufferLike>;
  buildMs: number;
  buildLabel: 'Build' | 'Load';
  queryMs: number;
  coreMs: number;
  convertMs: number;
  copyMs: number;
  resultSummary: string | null;
  anyResult: boolean | null;
  hasBuiltInitialDataset: boolean;
};

function snapshotScene(): SceneSnapshot {
  return {
    items,
    itemCount,
    index,
    hits,
    buildMs,
    buildLabel,
    queryMs,
    coreMs,
    convertMs,
    copyMs,
    resultSummary,
    anyResult,
    hasBuiltInitialDataset,
  };
}

function restoreScene(snapshot: SceneSnapshot): void {
  items = snapshot.items;
  itemCount = snapshot.itemCount;
  index = snapshot.index;
  hits = snapshot.hits;
  buildMs = snapshot.buildMs;
  buildLabel = snapshot.buildLabel;
  queryMs = snapshot.queryMs;
  coreMs = snapshot.coreMs;
  convertMs = snapshot.convertMs;
  copyMs = snapshot.copyMs;
  resultSummary = snapshot.resultSummary;
  anyResult = snapshot.anyResult;
  hasBuiltInitialDataset = snapshot.hasBuiltInitialDataset;
}

function restoreRenderedScene(snapshot: SceneSnapshot): void {
  if (!snapshot.hasBuiltInitialDataset) {
    return;
  }
  try {
    const current = scene();
    activeRenderer().uploadItems(items, current);
    activeRenderer().uploadHits(hits);
  } catch (error) {
    console.warn('failed to restore previous rendered scene', error);
  }
}

function clearEmptyScene(): void {
  items = new Float64Array();
  itemCount = 0;
  index = null;
  hits = new Uint32Array();
  buildMs = 0;
  queryMs = 0;
  coreMs = 0;
  convertMs = 0;
  copyMs = 0;
  resultSummary = null;
  anyResult = null;
  hasBuiltInitialDataset = false;
}

function showBuildError(error: unknown): void {
  if (!hasBuiltInitialDataset) {
    clearEmptyScene();
  }
  setError(errorMessage(error));
  scheduleRender();
}

function setStatus(message: string): void {
  errorVisible = false;
  errorOverlayEl.classList.remove('is-visible');
  errorMessageEl.textContent = '';
  statusEl.textContent = statusText(message);
}

function setError(message: string): void {
  errorVisible = true;
  errorMessageEl.textContent = formatErrorForOverlay(message);
  errorOverlayEl.classList.add('is-visible');
  statusEl.textContent = statusText(`Build failed: ${message.split('\n')[0] ?? message}`);
}

function formatErrorForOverlay(message: string): string {
  if (message.includes('rust_oom') || message.includes('RuntimeError: unreachable')) {
    return `WASM ran out of memory while building the index. Reload the demo to reset the WASM instance.\n\n${message}`;
  }
  return message;
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) {
    return error.stack ?? error.message;
  }
  return String(error);
}

function search(): void {
  if (!index) {
    return;
  }
  const mode = currentMode();
  const is3d = currentDimension() === '3d';
  const box = query;
  const started = performance.now();
  convertMs = 0;
  copyMs = 0;
  resultSummary = null;
  anyResult = null;

  if (mode === 'nearest') {
    if (!queryPoint) return;
    const maxDistance = normalizeMaxDistance(maxDistanceInput.value);
    const maxResults = normalizeNeighborCount(Number(neighborCountInput.value));
    hits = is3d
      ? searchNearest3d(index as WasmIndex3D, queryPoint, depthSlice.center, maxResults, maxDistance)
      : searchNearest2d(index as WasmIndex2D, queryPoint, maxResults, maxDistance);
  } else if (mode === 'range') {
    if (!box) return;
    if (currentResultMode() === 'any') {
      const found = is3d
        ? (index as WasmIndex3D).any(box.minX, box.minY, depthSlice.min, box.maxX, box.maxY, depthSlice.max)
        : (index as WasmIndex2D).any(box.minX, box.minY, box.maxX, box.maxY);
      hits = new Uint32Array();
      resultSummary = found ? 'true' : 'false';
      anyResult = found;
    } else if (currentResultMode() === 'first') {
      const first = is3d
        ? (index as WasmIndex3D).first(box.minX, box.minY, depthSlice.min, box.maxX, box.maxY, depthSlice.max)
        : (index as WasmIndex2D).first(box.minX, box.minY, box.maxX, box.maxY);
      hits = first >= 0 ? new Uint32Array([first]) : new Uint32Array();
      resultSummary = first >= 0 ? `#${first.toLocaleString()}` : 'none';
    } else {
      const profile = is3d
        ? (index as WasmIndex3D).search_profile(box.minX, box.minY, depthSlice.min, box.maxX, box.maxY, depthSlice.max)
        : (index as WasmIndex2D).search_profile(box.minX, box.minY, box.maxX, box.maxY);
      const result = profile as SearchProfile;
      hits = result.hits;
      queryMs = result.totalMs;
      coreMs = result.traverseMs;
      convertMs = result.convertMs;
      copyMs = result.copyMs;
    }
  } else if (mode === 'within') {
    if (!box) return;
    const radius = normalizeWithinDistance(maxDistanceInput.value);
    hits = is3d
      ? (index as WasmIndex3D).search_within(
          box.minX, box.minY, depthSlice.min, box.maxX, box.maxY, depthSlice.max, radius,
        )
      : (index as WasmIndex2D).search_within(box.minX, box.minY, box.maxX, box.maxY, radius);
    anyResult = hits.length > 0;
  } else if (mode === 'estimate') {
    if (!box) return;
    const level = normalizeEstimateLevel(Number(estimateLevelInput.value));
    const estimate = (is3d
      ? (index as WasmIndex3D).estimate_count(box.minX, box.minY, depthSlice.min, box.maxX, box.maxY, depthSlice.max, level)
      : (index as WasmIndex2D).estimate_count(box.minX, box.minY, box.maxX, box.maxY, level)) as {
        lower: number; upper: number; estimate: number; nodesTested: number;
      };
    hits = new Uint32Array();
    resultSummary = `~${formatCompact(estimate.estimate)} [${formatCompact(estimate.lower)}–${formatCompact(estimate.upper)}] · ${estimate.nodesTested} nodes`;
  } else if (mode === 'aggregate') {
    if (!box) return;
    const aggregate = (is3d
      ? (index as WasmIndex3D).aggregate(box.minX, box.minY, depthSlice.min, box.maxX, box.maxY, depthSlice.max)
      : (index as WasmIndex2D).aggregate(box.minX, box.minY, box.maxX, box.maxY)) as {
        available: boolean; count?: number; sum?: number; min?: number; max?: number;
      };
    hits = new Uint32Array();
    if (!aggregate.available) {
      resultSummary = 'No aggregate column';
    } else if (aggregate.sum === undefined) {
      resultSummary = `${aggregate.count?.toLocaleString() ?? '0'} hits · no scalar column`;
    } else {
      resultSummary = `${aggregate.count?.toLocaleString() ?? '0'} hits · Σ ${formatCompact(aggregate.sum)} · ${formatCompact(aggregate.min ?? 0)}–${formatCompact(aggregate.max ?? 0)}`;
      anyResult = (aggregate.count ?? 0) > 0;
    }
  } else if (mode === 'heaviest') {
    if (!box) return;
    const maxResults = normalizeNeighborCount(Number(neighborCountInput.value));
    try {
      hits = is3d
        ? (index as WasmIndex3D).search_heaviest(
            box.minX, box.minY, depthSlice.min, box.maxX, box.maxY, depthSlice.max, maxResults,
          )
        : (index as WasmIndex2D).search_heaviest(box.minX, box.minY, box.maxX, box.maxY, maxResults);
    } catch {
      hits = new Uint32Array();
      resultSummary = 'No weight column';
    }
  } else {
    ensureQueryRay(is3d);
    if (is3d ? !queryRay3d : !queryRay2d) return;
    const originX = is3d ? queryRay3d!.origin.x : queryRay2d!.originX;
    const originY = is3d ? queryRay3d!.origin.y : queryRay2d!.originY;
    const originZ = is3d ? queryRay3d!.origin.z : 0;
    const directionX = is3d ? queryRay3d!.direction.x : queryRay2d!.directionX;
    const directionY = is3d ? queryRay3d!.direction.y : queryRay2d!.directionY;
    const directionZ = is3d ? queryRay3d!.direction.z : 0;
    const maxDistance = is3d ? queryRay3d!.maxDistance : queryRay2d!.maxDistance;
    const resultMode = currentResultMode();
    if (resultMode === 'any') {
      const found = is3d
        ? (index as WasmIndex3D).raycast_any(
            originX, originY, originZ, directionX, directionY, directionZ, maxDistance,
          )
        : (index as WasmIndex2D).raycast_any(
            originX, originY, directionX, directionY, maxDistance,
          );
      hits = new Uint32Array();
      anyResult = found;
      resultSummary = found ? 'hit' : 'miss';
    } else if (resultMode === 'closest') {
      const closest = (is3d
        ? (index as WasmIndex3D).raycast_closest(
            originX, originY, originZ, directionX, directionY, directionZ, maxDistance,
          )
        : (index as WasmIndex2D).raycast_closest(
            originX, originY, directionX, directionY, maxDistance,
          )) as { found: boolean; id?: number; distance?: number };
      hits = closest.found && closest.id !== undefined ? new Uint32Array([closest.id]) : new Uint32Array();
      resultSummary = closest.found ? `#${closest.id} · ${formatCompact(closest.distance ?? 0)}` : 'miss';
      anyResult = closest.found;
    } else {
      hits = is3d
        ? (index as WasmIndex3D).raycast(
            originX, originY, originZ, directionX, directionY, directionZ, maxDistance,
          )
        : (index as WasmIndex2D).raycast(
            originX, originY, directionX, directionY, maxDistance,
          );
      anyResult = hits.length > 0;
    }
  }

  if (!(mode === 'range' && currentResultMode() === 'all')) {
    queryMs = performance.now() - started;
    coreMs = queryMs;
  }
  activeRenderer().uploadHits(hits);
  scheduleRender();
}

function queryVolume(expand = 0): QueryVolume3D | null {
  if (!query) return null;
  return {
    minX: Math.max(0, query.minX - expand),
    minY: Math.max(0, query.minY - expand),
    minZ: Math.max(0, depthSlice.min - expand),
    maxX: Math.min(worldView.width, query.maxX + expand),
    maxY: Math.min(worldView.height, query.maxY + expand),
    maxZ: Math.min(WORLD_Z_SIZE, depthSlice.max + expand),
  };
}

function makeRay2d(origin: QueryPoint, target: QueryPoint): QueryRay2D {
  const dx = target.x - origin.x;
  const dy = target.y - origin.y;
  const length = Math.hypot(dx, dy);
  return {
    originX: origin.x,
    originY: origin.y,
    directionX: length > 0 ? dx / length : 1,
    directionY: length > 0 ? dy / length : 0,
    maxDistance: maxDistanceInput.value.trim() === '' ? Math.max(1, length) : normalizeWithinDistance(maxDistanceInput.value),
  };
}

function rayFor3dPointer(event: PointerEvent): Ray3D {
  const ray = threeRenderer!.screenRay(event.clientX, event.clientY);
  const requestedDistance = maxDistanceInput.value.trim() === '' ? ray.maxDistance : normalizeWithinDistance(maxDistanceInput.value);
  return { ...ray, maxDistance: Math.min(ray.maxDistance, requestedDistance) };
}

function clampPoint3d(point: { x: number; y: number; z: number }, margin: number): { x: number; y: number; z: number } {
  const mx = worldView.width * margin;
  const my = worldView.height * margin;
  const mz = WORLD_Z_SIZE * margin;
  return {
    x: clampCoordinate(point.x, -mx, worldView.width + mx),
    y: clampCoordinate(point.y, -my, worldView.height + my),
    z: clampCoordinate(point.z, -mz, WORLD_Z_SIZE + mz),
  };
}

function setDepthCenter(z: number): void {
  depthValueInput.value = String(Math.round(clampCoordinate(z, 0, WORLD_Z_SIZE)));
  syncZInputs();
}

function setDepthThickness(thickness: number): void {
  thicknessValueInput.value = String(Math.round(clampCoordinate(thickness, 40, WORLD_Z_SIZE)));
  syncZInputs();
}

function setDepthRange(minZ: number, maxZ: number): void {
  const lo = clampCoordinate(minZ, 0, WORLD_Z_SIZE);
  const hi = clampCoordinate(maxZ, 0, WORLD_Z_SIZE);
  depthValueInput.value = String(Math.round((lo + hi) * 0.5));
  thicknessValueInput.value = String(Math.round(Math.max(40, hi - lo)));
  syncZInputs();
}

function updateRay3dFromEndpoints(
  origin: { x: number; y: number; z: number },
  end: { x: number; y: number; z: number },
): void {
  const dx = end.x - origin.x;
  const dy = end.y - origin.y;
  const dz = end.z - origin.z;
  const len = Math.hypot(dx, dy, dz);
  if (len <= 1e-6) return;
  const requestedDistance =
    maxDistanceInput.value.trim() === ''
      ? len
      : normalizeWithinDistance(maxDistanceInput.value);
  queryRay3d = {
    origin,
    direction: { x: dx / len, y: dy / len, z: dz / len },
    maxDistance: Math.max(1, requestedDistance),
  };
}

function ensureQueryRay(is3d: boolean): void {
  if (is3d && !threeRenderer) return;
  if (is3d && !queryRay3d) {
    const ox = -worldView.width * 0.06;
    const oy = worldView.height * 0.22;
    const oz = WORLD_Z_SIZE * 0.25;
    const dx = worldView.width * 1.12;
    const dy = worldView.height * 0.56;
    const dz = WORLD_Z_SIZE * 0.5;
    const len = Math.hypot(dx, dy, dz);
    queryRay3d = {
      origin: { x: ox, y: oy, z: oz },
      direction: { x: dx / len, y: dy / len, z: dz / len },
      maxDistance: len,
    };
  } else if (!is3d && !queryRay2d) {
    const origin = defaultQueryPoint();
    queryRay2d = makeRay2d(origin, { x: worldView.width, y: origin.y });
  }
}

function formatCompact(value: number): string {
  return new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 }).format(value);
}

function saveIndex(): void {
  if (!index) {
    return;
  }
  const bytes = index.to_bytes();
  const copy = new Uint8Array(bytes);
  const blob = new Blob([copy], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  const distributionPrefix = distributionSelect.value === 'uniform' ? '' : `${distributionSelect.value}-`;
  a.download = `${distributionPrefix}${currentGeometry()}-${itemCount}-${currentDimension()}.psi`;
  a.click();
  URL.revokeObjectURL(url);
  setStatus('Index saved');
}

function loadIndex(file: File): void {
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const buffer = reader.result as ArrayBuffer;
      const header = parsePsiHeader(new DataView(buffer));
      if (header.isF32) {
        throw new Error('This demo builds f64 indexes; f32 .psi files are not supported here');
      }

      const dimension: Dimension = header.is3d ? '3d' : '2d';
      if (dimension === '3d') await ensureThreeRenderer();
      const bytes = new Uint8Array(buffer);
      const started = performance.now();
      const nextIndex = header.is3d ? WasmIndex3D.from_bytes(bytes) : WasmIndex2D.from_bytes(bytes);
      const elapsed = performance.now() - started;
      const { items: nextItems, geometry } = reconstructItems(buffer, header);

      // Sync the UI to the loaded index so rendering and stats match it.
      dimensionSelect.value = dimension;
      geometrySelect.value = geometry;
      if (Array.from(nodeSizeSelect.options).some((option) => Number(option.value) === header.nodeSize)) {
        nodeSizeSelect.value = String(header.nodeSize);
      }
      pointCountInput.value = String(header.numItems);

      items = nextItems;
      itemCount = header.numItems;
      index = nextIndex;
      buildMs = elapsed;
      buildLabel = 'Load';
      hasBuiltInitialDataset = true;
      query ??= defaultQuery();
      queryPoint ??= defaultQueryPoint();
      syncModeControls();
      updateWorldView();
      activeRenderer().uploadItems(items, scene());
      setStatus('Index loaded');
      search();
    } catch (error) {
      showBuildError(error);
    }
  };
  reader.readAsArrayBuffer(file);
}

function scheduleRender(): void {
  if (renderPending) {
    return;
  }
  renderPending = true;
  requestAnimationFrame(() => {
    renderPending = false;
    render();
  });
}

function render(): void {
  const is3d = currentDimension() === '3d';
  stage.classList.toggle('is-3d', is3d);
  resetCameraButton.hidden = !is3d;
  if (is3d && !threeRenderer) {
    void ensureThreeRenderer().then(scheduleRender).catch(showBuildError);
    return;
  }
  const gpu = usingGpu();
  glCanvas.style.display = !is3d && !gpu ? 'block' : 'none';
  gpuCanvas.style.display = !is3d && gpu ? 'block' : 'none';
  if (threeRenderer) threeRenderer.canvas.style.display = is3d ? 'block' : 'none';
  if (is3d) {
    if (currentMode() === 'raycast') {
      threeRenderer?.setQueryRay(queryRay3d);
    } else if (currentMode() === 'nearest' && queryPoint) {
      const radius = maxDistanceInput.value.trim() === '' ? 0 : normalizeWithinDistance(maxDistanceInput.value);
      threeRenderer?.setMarker({ x: queryPoint.x, y: queryPoint.y, z: depthSlice.center }, radius);
    } else {
      const radius = currentMode() === 'within' ? normalizeWithinDistance(maxDistanceInput.value) : 0;
      threeRenderer?.setQueryVolume(
        ['range', 'within', 'estimate', 'aggregate', 'heaviest'].includes(currentMode())
          ? queryVolume(radius)
          : null,
        anyResult,
      );
    }
  }
  activeRenderer().render(scene());
  overlays.render({
    mode: currentMode(),
    resultMode: currentResultMode(),
    dimension: currentDimension(),
    geometry: currentGeometry(),
    query,
    queryPoint,
    queryRay: queryRay2d,
    anyResult,
    hits,
    items,
    worldView,
  });

  buildLabelEl.textContent = buildLabel;
  buildTimeEl.textContent = formatDuration(buildMs);
  queryTimeEl.textContent = formatQueryDuration(queryMs);
  coreTimeEl.textContent = formatQueryDuration(coreMs);
  convertTimeEl.textContent = formatQueryDuration(convertMs);
  copyTimeEl.textContent = formatQueryDuration(copyMs);
  resultLabelEl.textContent = resultLabel();
  hitCountEl.textContent = resultSummary ?? hits.length.toLocaleString();
  pointTotalEl.textContent = itemCount.toLocaleString();
  statsEl.classList.toggle(
    'is-detail-result',
    ['estimate', 'aggregate', 'raycast'].includes(currentMode()),
  );
}

function syncDragModeControls(): void {
  const rotate = dragMode3d === 'rotate';
  dragModeToggle.textContent = `Drag: ${rotate ? 'Rotate' : 'Query'}`;
  dragModeToggle.setAttribute('aria-pressed', String(rotate));
  dragModeToggle.setAttribute(
    'aria-label',
    `3D drag mode: ${rotate ? 'rotate' : 'query'}. Activate to switch modes`,
  );
  dragModeToggle.title = rotate
    ? 'Switch left-drag to query selection. Shift-drag also queries.'
    : 'Switch left-drag to camera rotation.';
  dragModeHint.textContent = rotate
    ? 'SHIFT + DRAG TO QUERY · DRAG TO ROTATE · SCROLL TO ZOOM'
    : 'DRAG TO QUERY · ALT + DRAG OR SWITCH MODE TO ROTATE · SCROLL TO ZOOM';
  stage.classList.toggle('is-query-drag', !rotate);
  updateQueryHelp();
}

function formatDuration(ms: number): string {
  return `${roundToChromeTimerStep(ms).toFixed(1)} ms`;
}

function formatQueryDuration(ms: number): string {
  return `${roundToChromeTimerStep(ms).toFixed(1)} ms`;
}

function roundToChromeTimerStep(ms: number): number {
  return Math.round(ms * 10) / 10;
}

function defaultQuery(): QueryRect {
  return {
    minX: worldView.width * 0.32,
    minY: worldView.height * 0.32,
    maxX: worldView.width * 0.68,
    maxY: worldView.height * 0.68,
  };
}

function defaultQueryPoint(): QueryPoint {
  return {
    x: worldView.width * 0.5,
    y: worldView.height * 0.5,
  };
}

function currentMode(): QueryMode {
  return modeSelect.value as QueryMode;
}

function currentDimension(): Dimension {
  return dimensionSelect.value as Dimension;
}

function currentResultMode(): ResultMode {
  return resultModeSelect.value as ResultMode;
}

function currentGeometry(): Geometry {
  return geometrySelect.value as Geometry;
}

function currentRendererMode(): RendererMode {
  return rendererSelect.value as RendererMode;
}

function usingGpu(): boolean {
  return currentRendererMode() === 'webgpu' && webgpuRenderer !== null;
}

async function ensureThreeRenderer(): Promise<ThreeRenderer> {
  const mode = currentRendererMode();
  if (threeRenderer) {
    await threeRenderer.setBackend(mode);
    return threeRenderer;
  }
  if (!threeRendererPromise) {
    threeRendererPromise = import('./three-renderer').then(async ({ createThreeRenderer }) => {
      const renderer = await createThreeRenderer(stage, mode);
      threeRenderer = renderer;
      return renderer;
    });
  }
  const renderer = await threeRendererPromise;
  await renderer.setBackend(currentRendererMode());
  return renderer;
}

function activeRenderer(): Renderer {
  if (currentDimension() === '3d') {
    if (!threeRenderer) throw new Error('The 3D renderer has not been initialized');
    return threeRenderer;
  }
  return usingGpu() ? (webgpuRenderer as Renderer) : webglRenderer;
}

function scene(): Scene {
  const dimension = currentDimension();
  return {
    geometry: currentGeometry(),
    dimension,
    itemCount,
    itemStride: itemStride(),
    worldView,
    worldZSize: WORLD_Z_SIZE,
    pointSize: pointSizeForCount(itemCount),
    hitSize: hitSizeForCount(itemCount),
    colors: SCENE_COLORS,
    zValueForPoint: (data, offset) => zValueForPoint(data, offset, dimension, WORLD_Z_SIZE),
    zValueForBox: (data, offset) => zValueForBox(data, offset, dimension, WORLD_Z_SIZE),
  };
}

function hideRendererControl(): void {
  // WebGL is the only remaining backend, so force it and hide the picker.
  rendererSelect.value = 'webgl';
  const control = rendererSelect.closest('label');
  if (control) {
    control.hidden = true;
  }
}

function syncModeControls(): void {
  const mode = currentMode();
  for (const tab of modeTabButtons) {
    const active = tab.dataset.mode === mode;
    tab.classList.toggle('is-active', active);
    tab.setAttribute('aria-selected', String(active));
  }
  const nearest = mode === 'nearest';
  const within = mode === 'within';
  const raycast = mode === 'raycast';
  const heaviest = mode === 'heaviest';
  const estimate = mode === 'estimate';
  const is3d = currentDimension() === '3d';
  const showResult = mode === 'range' || raycast;
  const showTopK = nearest || heaviest;
  const showRadius = nearest || within || raycast;

  resultControlEl.hidden = !showResult;
  topKControlEl.hidden = !showTopK;
  radiusControlEl.hidden = !showRadius;
  estimateControlEl.hidden = !estimate;

  neighborCountInput.disabled = !showTopK;
  maxDistanceInput.disabled = !showRadius;
  estimateLevelInput.disabled = !estimate;
  resultModeSelect.disabled = !showResult;
  for (const option of resultModeSelect.options) {
    option.hidden = mode === 'range'
      ? option.value === 'closest'
      : raycast
        ? option.value === 'first'
        : option.value !== 'all';
  }
  if ((mode === 'range' && resultModeSelect.value === 'closest') || (raycast && resultModeSelect.value === 'first')) {
    resultModeSelect.value = 'all';
  }
  if (!showResult) resultModeSelect.value = 'all';
  topKLabelEl.textContent = heaviest ? 'Top K' : 'Neighbors';
  radiusLabelEl.textContent = raycast ? 'Ray length' : within ? 'Distance radius' : 'Max distance';
  const depthAvailable = is3d && !raycast;
  depthInput.disabled = !depthAvailable;
  depthValueInput.disabled = !depthAvailable;
  thicknessInput.disabled = !depthAvailable || nearest;
  thicknessValueInput.disabled = !depthAvailable || nearest;
  updateQueryHelp();
}

function updateQueryHelp(): void {
  const mode = currentMode();
  const is3d = currentDimension() === '3d';
  const dragAction = is3d && dragMode3d === 'rotate' ? 'Shift+drag' : 'Drag';
  const clickAction = is3d && dragMode3d === 'rotate' ? 'Shift+click/drag' : 'Click or drag';
  const descriptions: Record<QueryMode, [string, string]> = {
    range: ['search / any / first', `${dragAction} inside the box to move in 3D, top/corner handle to resize, or outside to redraw.`],
    nearest: ['neighbors', `${clickAction} to move the 3D query point and highlight the K closest items.`],
    within: ['search_within', `${dragAction} inside the box to move it, top/corner handle to resize, or outside to redraw.`],
    estimate: ['estimate_count', `${dragAction} inside the box to move it and bracket [lower..upper] hits at Stop level.`],
    aggregate: ['aggregate', `${dragAction} inside the box to move it and fold count, sum, min, max and mask.`],
    heaviest: ['search_heaviest', `${dragAction} inside the box to move it and return the Top K items by weight.`],
    raycast: ['raycast', `${dragAction} either endpoint handle (gold/cyan) or drag anywhere to cast a new 3D ray.`],
  };
  const [api, text] = descriptions[mode];
  queryHelpEl.innerHTML = `<code>${api}</code> ${text}`;
}

function syncZInputs(): void {
  const center = clampCoordinate(normalizeZ(Number(depthValueInput.value), WORLD_Z_SIZE * 0.5), 0, WORLD_Z_SIZE);
  const thickness = normalizeThickness(thicknessValueInput.value);
  const half = thickness * 0.5;
  depthSlice = {
    min: center - half,
    max: center + half,
    center,
    thickness,
  };
  const roundedCenter = String(Math.round(depthSlice.center));
  depthInput.value = String(Math.round(clampCoordinate(depthSlice.center, 0, WORLD_Z_SIZE)));
  depthValueInput.value = roundedCenter;
  const roundedThickness = String(Math.round(depthSlice.thickness));
  thicknessInput.value = String(Math.round(clampCoordinate(depthSlice.thickness, 0, WORLD_Z_SIZE)));
  thicknessValueInput.value = roundedThickness;
}

function syncDepthInputs(source: 'slider' | 'number'): void {
  const sourceValue = source === 'slider' ? depthInput.value : depthValueInput.value;
  depthValueInput.value = sourceValue;
  syncZInputs();
}

function syncThicknessInputs(source: 'slider' | 'number'): void {
  const sourceValue = source === 'slider' ? thicknessInput.value : thicknessValueInput.value;
  thicknessValueInput.value = sourceValue;
  syncZInputs();
}

function normalizeNeighborCount(value: number): number {
  if (!Number.isFinite(value)) {
    return 500;
  }
  const count = Math.max(1, Math.round(value));
  neighborCountInput.value = String(count);
  return count;
}

function normalizeMaxDistance(rawValue: string): number {
  if (rawValue.trim() === '') {
    return Number.POSITIVE_INFINITY;
  }
  const value = Number(rawValue);
  return Number.isFinite(value) ? Math.max(0, value) : Number.POSITIVE_INFINITY;
}

function normalizeWithinDistance(rawValue: string): number {
  const value = rawValue.trim() === '' ? 1000 : Number(rawValue);
  return Number.isFinite(value) ? Math.max(0, value) : 1000;
}

function normalizeEstimateLevel(value: number): number {
  const level = Number.isFinite(value) ? Math.max(0, Math.min(8, Math.round(value))) : 2;
  estimateLevelInput.value = String(level);
  return level;
}

function normalizeZ(value: number, fallback: number): number {
  if (!Number.isFinite(value)) {
    return fallback;
  }
  return value;
}

function normalizeThickness(rawValue: string): number {
  const value = rawValue.trim() === '' ? Number.NaN : Number(rawValue);
  if (!Number.isFinite(value)) {
    return 1000;
  }
  return Math.max(0, value);
}

function resultLabel(): string {
  switch (currentMode()) {
    case 'nearest': return 'Neighbors';
    case 'within': return 'Within radius';
    case 'estimate': return 'Estimated hits';
    case 'aggregate': return 'Count · sum';
    case 'heaviest': return 'Top weights';
    case 'raycast': return currentResultMode() === 'any' ? 'Ray hit' : currentResultMode() === 'closest' ? 'Closest' : 'Ray hits';
    case 'range': return currentResultMode() === 'any' ? 'Any hit' : currentResultMode() === 'first' ? 'First hit' : 'Hits';
  }
}

function defaultDepthSlice(): DepthSlice {
  const center = WORLD_Z_SIZE * 0.5;
  const thickness = 1000;
  return {
    min: center - thickness * 0.5,
    max: center + thickness * 0.5,
    center,
    thickness,
  };
}

function itemStride(): number {
  return itemStrideFor(currentDimension(), currentGeometry());
}

function buildCurrentIndex(data: Float64Array<ArrayBufferLike>, nodeSize: number): WasmIndex {
  if (currentDimension() === '3d') {
    return currentGeometry() === 'boxes'
      ? new WasmIndex3D(data, nodeSize)
      : WasmIndex3D.from_points(data, nodeSize);
  }
  return currentGeometry() === 'boxes' ? new WasmIndex2D(data, nodeSize) : WasmIndex2D.from_points(data, nodeSize);
}

function searchNearest2d(
  index: WasmIndex2D,
  point: QueryPoint,
  maxResults: number,
  maxDistance: number,
): Uint32Array<ArrayBufferLike> {
  return Number.isFinite(maxDistance)
    ? index.neighbors_within(point.x, point.y, maxResults, maxDistance)
    : index.neighbors(point.x, point.y, maxResults);
}

function searchNearest3d(
  index: WasmIndex3D,
  point: QueryPoint,
  z: number,
  maxResults: number,
  maxDistance: number,
): Uint32Array<ArrayBufferLike> {
  return Number.isFinite(maxDistance)
    ? index.neighbors_within(point.x, point.y, z, maxResults, maxDistance)
    : index.neighbors(point.x, point.y, z, maxResults);
}

function statusText(message: string): string {
  if (currentDimension() === '3d') {
    return `${message}; 3D volume, depth ${Math.round(depthSlice.center).toLocaleString()} +/- ${Math.round(
      depthSlice.thickness * 0.5,
    ).toLocaleString()}`;
  }
  return message;
}

function normalizeRect(x0: number, y0: number, x1: number, y1: number): QueryRect {
  return {
    minX: Math.min(x0, x1),
    minY: Math.min(y0, y1),
    maxX: Math.max(x0, x1),
    maxY: Math.max(y0, y1),
  };
}

function canvasToWorld(event: PointerEvent): { x: number; y: number } {
  const rect = stage.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * worldView.width;
  const y = ((event.clientY - rect.top) / rect.height) * worldView.height;
  return {
    x: clampCoordinate(x, 0, worldView.width),
    y: clampCoordinate(y, 0, worldView.height),
  };
}

function clampNumber(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.min(max, Math.max(min, Math.round(value)));
}

function normalizePointCount(value: number): number {
  if (!Number.isFinite(value)) {
    return 50_000;
  }
  return Math.max(1_000, Math.round(value));
}

function updateWorldView(): void {
  const width = Math.max(1, stage.clientWidth);
  const height = Math.max(1, stage.clientHeight);
  if (width >= height) {
    worldView = {
      width: WORLD_SIZE * (width / height),
      height: WORLD_SIZE,
    };
  } else {
    worldView = {
      width: WORLD_SIZE,
      height: WORLD_SIZE * (height / width),
    };
  }
}

function rememberStageSize(): boolean {
  const width = Math.round(stage.clientWidth);
  const height = Math.round(stage.clientHeight);
  const changed = width !== observedStageWidth || height !== observedStageHeight;
  observedStageWidth = width;
  observedStageHeight = height;
  return changed;
}


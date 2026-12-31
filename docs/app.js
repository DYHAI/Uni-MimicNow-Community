import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const PI = Math.PI;
const VIEWER_DATA = window.UNI_MIMICNOW_VIEWER;

let renderer;
let scene;
let camera;
let controls;
let modelData = null;
let demoData = null;
let motionBuffer = null;
let solidRobot = null;
let ghostRobot = null;
let currentClip = null;
let currentFailure = null;
let clipByName = new Map();
let failureByName = new Map();
let orderedClips = [];
let showcaseCount = 0;
let loadToken = 0;
let geometryDispose = new Set();
let materialDispose = new Set();
const loadedMotion = new Map();

const state = {
  ready: false,
  robot: null,
  playing: true,
  time: 0,
  speed: 1,
  loop: true,
  follow: true,
  ghost: false,
  rotate: false,
  groundFix: true,
  lastFrame: 0,
};

const rootPosition = new THREE.Vector3();
const tmpVec = new THREE.Vector3();
const tmpQuatA = new THREE.Quaternion();
const tmpQuatB = new THREE.Quaternion();

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[char]));
}

function fmt(value, digits = 4) {
  const number = Number(value);
  if (!Number.isFinite(number)) return '—';
  return number.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function integer(value) {
  return Number(value).toLocaleString('en-US', {
    maximumFractionDigits: 0,
  });
}

function pct(value, digits = 2) {
  const number = Number(value);
  if (!Number.isFinite(number)) return '—';
  return `${(number * 100).toFixed(digits)}%`;
}

function fail(message, title = '页面无法启动') {
  showLoading(title, '', message);
  $('loading').classList.add('error');
  $('load-retry').hidden = false;
  console.error('[Uni-MimicNow]', message);
}

function showLoading(title, sub = '', text = '准备中…') {
  const card = $('loading');
  card.classList.remove('done', 'error');
  $('loading-title').textContent = title;
  $('load-sub').textContent = sub;
  $('load-text').textContent = text;
  $('load-retry').hidden = true;
  $('load-bar').style.width = '0%';
}

function setLoad(progress, text, sub = '') {
  $('load-bar').style.width = `${Math.max(0, Math.min(100, progress * 100))}%`;
  if (text) $('load-text').textContent = text;
  if (sub) $('load-sub').textContent = sub;
}

function hideLoading() {
  $('loading').classList.add('done');
}

function toast(text) {
  const element = $('toast');
  element.textContent = text;
  element.classList.add('show');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => element.classList.remove('show'), 1700);
}

async function fetchChecked(url, kind) {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) {
    throw new Error(`${kind} 加载失败（HTTP ${response.status}）`);
  }
  return response;
}

async function fetchBinary(url, kind, onProgress = () => {}) {
  const response = await fetchChecked(url, kind);
  const expected = Number(response.headers.get('content-length') || 0);
  if (!response.body?.getReader) {
    const buffer = await response.arrayBuffer();
    onProgress(buffer.byteLength);
    return buffer;
  }
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress(loaded, expected);
  }
  const output = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    output.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return output.buffer;
}

function wxyzToQuaternion(q, target = new THREE.Quaternion()) {
  return target.set(q[1], q[2], q[3], q[0]).normalize();
}

function cachedGeometryBuilder(meta, bin) {
  const cachedMeshes = meta.meshes.map((mesh) => {
    const positions = new Float32Array(
      bin,
      mesh.vert_offset,
      mesh.vert_count * 3,
    );
    const indices = new Uint32Array(
      bin,
      mesh.face_offset,
      mesh.face_count * 3,
    );
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      'position',
      new THREE.BufferAttribute(positions, 3),
    );
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    geometryDispose.add(geometry);
    return geometry;
  });

  return meta.geoms.map((geom) => {
    if (geom.type === 'mesh') return cachedMeshes[geom.mesh];
    let geometry;
    if (geom.type === 'sphere') {
      geometry = new THREE.SphereGeometry(geom.size[0], 24, 16);
    } else if (geom.type === 'box') {
      geometry = new THREE.BoxGeometry(
        geom.size[0] * 2,
        geom.size[1] * 2,
        geom.size[2] * 2,
      );
    } else if (geom.type === 'cylinder') {
      geometry = new THREE.CylinderGeometry(
        geom.size[0],
        geom.size[0],
        geom.size[1] * 2,
        24,
      );
      geometry.rotateX(PI / 2);
    } else if (geom.type === 'capsule') {
      geometry = new THREE.CapsuleGeometry(
        geom.size[0],
        geom.size[1] * 2,
        6,
        16,
      );
      geometry.rotateX(PI / 2);
    } else if (geom.type === 'ellipsoid') {
      geometry = new THREE.SphereGeometry(1, 24, 18);
      geometry.scale(geom.size[0], geom.size[1], geom.size[2]);
    } else {
      geometry = new THREE.BufferGeometry();
    }
    geometryDispose.add(geometry);
    return geometry;
  });
}

function robotMaterial(geom, ghost, cache) {
  if (ghost) {
    return new THREE.MeshStandardMaterial({
      color: 0x4f86ff,
      roughness: 0.72,
      metalness: 0.0,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
  }
  const rgba = geom.rgba ?? [0.78, 0.8, 0.84, 1];
  const key = rgba.map((x) => Number(x).toFixed(3)).join(',');
  if (cache.has(key)) return cache.get(key);
  const transparent = rgba[3] < 0.985;
  const material = new THREE.MeshStandardMaterial({
    color: new THREE.Color(rgba[0], rgba[1], rgba[2]),
    roughness: 0.48,
    metalness: 0.12,
    transparent,
    opacity: transparent ? Math.max(0.08, rgba[3]) : 1,
    depthWrite: !transparent,
  });
  cache.set(key, material);
  materialDispose.add(material);
  return material;
}

function createRobot(meta, geometries, ghost = false) {
  const root = new THREE.Group();
  root.name = ghost ? 'motion trail' : meta.robot;
  const groups = new Map();
  const contents = new Map();
  const pivots = new Map();
  const jointsByBody = new Map(
    meta.joints.map((joint) => [joint.body, joint]),
  );
  const materialCache = new Map();

  for (const body of meta.bodies) {
    const group = new THREE.Group();
    group.name = body.name;
    group.position.fromArray(body.pos);
    wxyzToQuaternion(body.quat_wxyz, group.quaternion);
    groups.set(body.id, group);

    let content = group;
    const joint = jointsByBody.get(body.id);
    if (joint) {
      const pivot = new THREE.Group();
      pivot.position.fromArray(joint.pos);
      group.add(pivot);
      content = new THREE.Group();
      content.position.fromArray(joint.pos.map((x) => -x));
      pivot.add(content);
      pivots.set(joint.name, {
        pivot,
        axis: new THREE.Vector3().fromArray(joint.axis).normalize(),
        zero: Number(joint.zero || 0),
      });
    }
    contents.set(body.id, content);
  }

  const rootBodyId = meta.root_body_id;
  const rootBodyGroup = groups.get(rootBodyId);
  rootBodyGroup.position.set(0, 0, 0);
  rootBodyGroup.quaternion.identity();
  for (const body of meta.bodies) {
    if (body.id === rootBodyId) continue;
    const group = groups.get(body.id);
    const parentContent = contents.get(body.parent);
    if (parentContent) parentContent.add(group);
  }
  root.add(rootBodyGroup);

  const bodyById = new Map(meta.bodies.map((body) => [body.id, body]));
  meta.geoms.forEach((geom, index) => {
    const body = bodyById.get(geom.body);
    const mesh = new THREE.Mesh(
      geometries[index],
      robotMaterial(geom, ghost, materialCache),
    );
    mesh.position.fromArray(geom.pos);
    wxyzToQuaternion(geom.quat_wxyz, mesh.quaternion);
    const transparent = !ghost && (geom.rgba?.[3] ?? 1) < 0.985;
    mesh.castShadow = !ghost && !transparent;
    mesh.receiveShadow = !ghost && !transparent;
    mesh.renderOrder = ghost ? 3 : 0;
    contents.get(geom.body)?.add(mesh);
  });
  return { root, pivots };
}

function clearCurrentRobot() {
  for (const robot of [solidRobot, ghostRobot]) {
    if (robot?.root && scene) scene.remove(robot.root);
  }
  for (const geometry of geometryDispose) geometry.dispose();
  for (const material of materialDispose) material.dispose();
  geometryDispose = new Set();
  materialDispose = new Set();
  solidRobot = null;
  ghostRobot = null;
}

function makeFloorTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d');
  context.fillStyle = '#f3f4f6';
  context.fillRect(0, 0, size, size);
  context.fillStyle = '#eef0f3';
  context.fillRect(0, 0, size / 2, size / 2);
  context.fillRect(size / 2, size / 2, size / 2, size / 2);
  context.strokeStyle = '#dde0e6';
  context.lineWidth = 2;
  context.strokeRect(1, 1, size - 2, size - 2);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(36, 36);
  texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return texture;
}

function setupThree() {
  const canvas = $('view');
  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.04;

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf5f6f8);
  scene.fog = new THREE.Fog(0xf5f6f8, 12, 34);
  camera = new THREE.PerspectiveCamera(37, 1, 0.02, 120);
  camera.up.set(0, 0, 1);
  camera.position.set(2.05, -2.4, 1.2);

  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.075;
  controls.minDistance = 0.55;
  controls.maxDistance = 18;
  controls.maxPolarAngle = PI * 0.495;
  controls.target.set(0, 0, 0.5);
  controls.autoRotateSpeed = 0.85;

  scene.add(new THREE.HemisphereLight(0xffffff, 0xb5bdc9, 1.35));
  const sun = new THREE.DirectionalLight(0xffffff, 2.1);
  sun.position.set(4.0, -5.0, 8.5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.00035;
  sun.shadow.normalBias = 0.01;
  Object.assign(sun.shadow.camera, {
    left: -4.0,
    right: 4.0,
    top: 4.0,
    bottom: -4.0,
    near: 0.5,
    far: 22,
  });
  sun.target.position.set(0, 0, 0.5);
  scene.add(sun, sun.target);

  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(80, 80),
    new THREE.MeshStandardMaterial({
      map: makeFloorTexture(),
      roughness: 0.97,
      metalness: 0,
    }),
  );
  floor.receiveShadow = true;
  scene.add(floor);

  const resize = () => {
    const width = window.innerWidth;
    const height = window.innerHeight;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    if (width > 1280) {
      const leftCover = 354;
      const rightCover = 384;
      camera.setViewOffset(
        width,
        height,
        (rightCover - leftCover) / 2,
        0,
        width,
        height,
      );
    } else if (width > 860) {
      camera.setViewOffset(
        width,
        height,
        190,
        0,
        width,
        height,
      );
    } else {
      camera.clearViewOffset();
    }
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(canvas);
  window.addEventListener('resize', resize);
  resize();
}

function clipAtFrame(clip, frame) {
  const f = ((frame % clip.frames) + clip.frames) % clip.frames;
  const f0 = Math.floor(f);
  const f1 = Math.min(clip.frames - 1, f0 + 1);
  const alpha = f - f0;
  const stride = clip.stride || demoData.stride;
  return {
    a: clip.frame_offset * stride + f0 * stride,
    b: clip.frame_offset * stride + f1 * stride,
    stride,
    alpha,
  };
}

function poseRobot(robot, clip, seconds, trail = false) {
  if (!robot || !clip) return;
  const duration = clip.frames / demoData.control_fps;
  const localSeconds = trail
    ? ((seconds - 0.18) % duration + duration) % duration
    : seconds;
  const frame = localSeconds * demoData.control_fps;
  const { a, b, stride, alpha } = clipAtFrame(clip, frame);
  const liftA = motionBuffer[a + stride - 1];
  const liftB = motionBuffer[b + stride - 1];
  rootPosition.set(
    motionBuffer[a] + (motionBuffer[b] - motionBuffer[a]) * alpha,
    motionBuffer[a + 1] + (motionBuffer[b + 1] - motionBuffer[a + 1]) * alpha,
    motionBuffer[a + 2] + (motionBuffer[b + 2] - motionBuffer[a + 2]) * alpha
      + (state.groundFix ? liftA + (liftB - liftA) * alpha : 0),
  );
  robot.root.position.copy(rootPosition);

  tmpQuatA.fromArray(motionBuffer, a + 3).normalize();
  tmpQuatB.fromArray(motionBuffer, b + 3).normalize();
  robot.root.quaternion.slerpQuaternions(tmpQuatA, tmpQuatB, alpha);

  demoData.joint_names.forEach((name, index) => {
    const item = robot.pivots.get(name);
    if (!item) return;
    const q0 = motionBuffer[a + 7 + index];
    const q1 = motionBuffer[b + 7 + index];
    const angle = q0 + (q1 - q0) * alpha - item.zero;
    item.pivot.quaternion.setFromAxisAngle(item.axis, angle);
  });
  robot.root.updateMatrixWorld(true);
}

function flattenDemo() {
  clipByName.clear();
  failureByName.clear();
  orderedClips = [];
  showcaseCount = 0;
  for (const category of demoData.categories) {
    for (const clip of category.clips) {
      clipByName.set(clip.name, clip);
      orderedClips.push(clip);
      showcaseCount++;
    }
  }
  for (const clip of demoData.failures) {
    failureByName.set(clip.name, clip);
    if (!clipByName.has(clip.name)) {
      clipByName.set(clip.name, clip);
      orderedClips.push(clip);
    }
  }
}

function searchTerms() {
  return $('filter').value.toLowerCase().trim().split(/\s+/).filter(Boolean);
}

function matchesSearch(clip, terms = searchTerms()) {
  if (!terms.length) return true;
  const text = `${clip.label} ${clip.name} ${clip.category} ${clip.category_en}`.toLowerCase();
  return terms.every((term) => text.includes(term));
}

function rebuildMotionUi() {
  const terms = searchTerms();
  const select = $('clip-select');
  select.innerHTML = '';
  let shown = 0;
  for (const category of demoData.categories) {
    const visible = category.clips.filter((clip) => matchesSearch(clip, terms));
    if (!visible.length) continue;
    const group = document.createElement('optgroup');
    group.label = category.name;
    for (const clip of visible) {
      group.append(new Option(
        `${clip.label} · ${clip.duration.toFixed(1)} s`,
        clip.name,
      ));
      shown++;
    }
    select.append(group);
  }
  if (
    currentClip
    && matchesSearch(currentClip, terms)
    && clipByName.has(currentClip.name)
  ) {
    select.value = currentClip.name;
  }

  const list = $('clips');
  list.innerHTML = '';
  for (const category of demoData.categories) {
    const visible = category.clips.filter((clip) => matchesSearch(clip, terms));
    if (!visible.length) continue;
    const heading = document.createElement('div');
    heading.className = 'cat';
    heading.innerHTML = `<span>${escapeHtml(category.name)}</span><span class="cat-en">${escapeHtml(category.name_en)}</span>`;
    list.append(heading);
    for (const clip of visible) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'clip';
      button.dataset.name = clip.name;
      button.setAttribute('role', 'option');
      const failed = clip.evaluation?.failed;
      button.innerHTML = `
        <span class="clip-label-wrap">
          ${failed ? '<span class="fail-dot" title="全库评测判定失败"></span>' : ''}
          <span class="clip-name">${escapeHtml(clip.label)}</span>
        </span>
        <span class="clip-dur">${clip.duration.toFixed(1)} s</span>`;
      button.title = `${clip.name} · ${category.name}`;
      button.onclick = () => selectClip(clip.name, 'showcase');
      list.append(button);
    }
  }
  if (!shown) {
    list.innerHTML = '<div class="empty">没有匹配的动作</div>';
  }
  $('motion-count').textContent = terms.length
    ? `${shown} / ${showcaseCount}`
    : `${showcaseCount} 段`;
  syncActiveButtons();
}

function rebuildFailureUi() {
  const failures = demoData.failures;
  const group = $('failure-group');
  group.open = false;
  $('failure-title').textContent = '失败动作';
  $('failure-select-label').textContent = '下拉查看失败动作';
  $('failure-note').textContent =
    `来自 ${integer(demoData.workspace_evaluation.evaluated_clips)} 段真实评测 · 展示 ${failures.length} 个样本`;
  $('failure-count').textContent = String(failures.length);
  $('failure-count').classList.remove('pending');
  const select = $('failure-select');
  select.innerHTML = '';
  select.append(new Option('选择失败动作…', ''));
  for (const clip of failures) {
    const suffix = clip.evaluation?.first_failure_seconds != null
      ? ` · ${clip.evaluation.first_failure_seconds.toFixed(2)} s 失败`
      : '';
    select.append(new Option(`${clip.label}${suffix}`, clip.name));
    failureByName.set(clip.name, clip);
  }
  const list = $('failed-clips');
  list.innerHTML = '';
  if (!failures.length) {
    list.innerHTML = '<div class="empty">完整评测未发现失败动作</div>';
  }
  for (const clip of failures) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'failed-item';
    button.dataset.name = clip.name;
    button.setAttribute('role', 'option');
    const meta = clip.evaluation?.first_failure_seconds != null
      ? `${clip.evaluation.first_failure_seconds.toFixed(2)} s 失败`
      : '终止';
    button.innerHTML = `
      <span class="clip-name">${escapeHtml(clip.label)}</span>
      <span class="failed-meta">${meta}</span>`;
    button.title = clip.name;
    button.onclick = () => selectClip(clip.name, 'failure');
    list.append(button);
  }
  select.value = currentFailure?.name ?? '';
  syncActiveButtons();
}

function syncActiveButtons() {
  const name = currentClip?.name;
  for (const element of $$('#clips .clip, #failed-clips .failed-item')) {
    const active = element.dataset.name === name;
    element.classList.toggle('active', active);
    element.setAttribute('aria-selected', active ? 'true' : 'false');
  }
  const select = $('clip-select');
  if (
    currentClip
    && [...select.options].some((option) => option.value === name)
  ) {
    select.value = name;
  }
  $('failure-select').value = currentFailure?.name ?? '';
}

function updateCurrentClipSummary(clip) {
  const rec = clip.evaluation;
  const box = $('eval-summary');
  if (!rec) {
    box.innerHTML = '<div class="eval-placeholder">该动作没有独立评测记录。</div>';
    return;
  }
  const failedText = rec.failed ? '失败' : '成功';
  const failureTime = rec.first_failure_seconds != null
    ? `首次失败 ${rec.first_failure_seconds.toFixed(2)} s`
    : '完整播放至动作结束';
  box.innerHTML = `
    <div class="eval-grid">
      <div class="eval-cell ${rec.failed ? 'red' : ''}">
        <span>当前动作</span><b>${failedText}</b>
      </div>
      <div class="eval-cell">
        <span>归一化回报</span><b>${fmt(rec.norm_return, 4)}</b>
      </div>
      <div class="eval-cell">
        <span>位置 RMSE</span><b>${fmt(rec.body_position_rmse_m * 1000, 1)} mm</b>
      </div>
      <div class="eval-cell">
        <span>最大 Margin</span><b>${fmt(rec.max_termination_margin, 2)}</b>
      </div>
    </div>
    <p class="eval-note">
      ${failureTime}；存活 ${integer(rec.survived_steps)} / ${integer(rec.full_reference_steps)} 步。
      失败阈值：骨盆高度误差 0.25 m 或姿态倾角误差 0.8。
    </p>`;
}

function updateEvaluationUi(clip) {
  const rec = clip.evaluation;
  const outcome = $('clip-outcome');
  updateCurrentClipSummary(clip);
  if (!rec) {
    outcome.className = 'outcome neutral';
    outcome.textContent = '无记录';
    $('margin-val').textContent = '—';
    $('margin-fill').style.width = '0%';
    $('fall-state').textContent = '—';
    $('fall-state').classList.remove('fell');
    $('rmse-val').textContent = '';
    return;
  }
  outcome.className = `outcome ${rec.failed ? 'failed' : 'success'}`;
  outcome.textContent = rec.failed ? '失败' : '成功';
  const margin = Number(rec.max_termination_margin);
  $('margin-val').textContent = margin.toFixed(2);
  const fill = $('margin-fill');
  fill.style.width = `${Math.min(100, margin / 1.5 * 100)}%`;
  fill.style.background = rec.failed
    ? 'var(--red)'
    : margin > 0.6 ? '#e5a128' : 'var(--green)';
  if (rec.failed) {
    const time = rec.first_failure_seconds;
    $('fall-state').textContent = time == null
      ? '终止条件触发'
      : `第 ${time.toFixed(2)} s 失败`;
    $('fall-state').classList.add('fell');
  } else {
    $('fall-state').textContent = '完整追踪成功';
    $('fall-state').classList.remove('fell');
  }
  $('rmse-val').textContent =
    `位置 RMSE ${(rec.body_position_rmse_m * 1000).toFixed(0)} mm`;
}

function updatePlayButton() {
  const button = $('btn-play');
  button.classList.toggle('paused', !state.playing);
  button.setAttribute('aria-label', state.playing ? '暂停' : '播放');
}

function setPlaying(playing) {
  state.playing = playing;
  updatePlayButton();
}

function robotHeight(robotName = state.robot) {
  const height = Number(VIEWER_DATA.robots[robotName]?.height_m);
  return Number.isFinite(height) ? height : 0.6;
}

function resetCameraForMotion() {
  if (!currentClip) return;
  const height = robotHeight();
  const root = solidRobot.root.position;
  const target = new THREE.Vector3(root.x, root.y, height * 1.12);
  const offset = new THREE.Vector3(
    height * 4.9,
    height * -5.7,
    height * 1.85,
  );
  controls.minDistance = Math.max(0.45, height * 1.7);
  controls.maxDistance = Math.max(6, height * 18);
  controls.target.copy(target);
  camera.position.copy(target).add(offset);
  controls.update();
}

function selectClip(name, source = 'showcase', resetCamera = true) {
  const clip = clipByName.get(name);
  if (!clip) return;
  currentClip = clip;
  currentFailure = failureByName.get(name) ?? null;
  state.time = 0;
  setPlaying(true);
  $('clip-name').textContent = clip.label;
  $('clip-name').title = `${clip.category} · ${clip.name}`;
  $('clip-phase').textContent = clip.category;
  updateEvaluationUi(clip);
  syncActiveButtons();
  renderLeaderboard(clip.name, clip.label);
  updateUrl();
  if (resetCamera) {
    poseRobot(solidRobot, currentClip, 0);
    resetCameraForMotion();
  }
  const active = document.querySelector(
    `#clips .clip[data-name="${CSS.escape(name)}"]`,
  );
  active?.scrollIntoView({ block: 'nearest' });
}

function nextClip(delta) {
  if (!orderedClips.length) return;
  const index = orderedClips.findIndex(
    (clip) => clip.name === currentClip?.name,
  );
  const next = orderedClips[
    (index + delta + orderedClips.length) % orderedClips.length
  ];
  selectClip(
    next.name,
    failureByName.has(next.name) ? 'failure' : 'showcase',
  );
}

function readyRobotNames() {
  return VIEWER_DATA.robot_order.filter(
    (name) => VIEWER_DATA.robots[name]?.selectable,
  );
}

function nextRobot(delta) {
  const names = readyRobotNames();
  if (names.length < 2) return;
  const index = names.indexOf(state.robot);
  const target = names[(index + delta + names.length) % names.length];
  if (target && target !== state.robot) {
    switchRobot(target, currentClip?.name);
  }
}

function restart() {
  state.time = 0;
  setPlaying(true);
}

function updateUrl() {
  const url = new URL(window.location.href);
  if (state.robot) url.searchParams.set('robot', state.robot);
  if (currentClip) url.searchParams.set('clip', currentClip.name);
  try {
    history.replaceState(null, '', url);
  } catch {
    // file:// history updates are blocked; HTTP deployment is unaffected.
  }
}

function renderLeaderboard(clipName, clipLabel) {
  const container = $('leaderboard');
  const records = VIEWER_DATA.clip_eval?.[clipName] ?? {};
  const names = readyRobotNames();
  const rows = names.map((name) => ({
    name,
    record: records[name] ?? null,
    display: VIEWER_DATA.robots[name].display_name,
  }));
  rows.sort((left, right) => {
    if (left.record && right.record) {
      if (left.record.failed !== right.record.failed) {
        return left.record.failed ? 1 : -1;
      }
      return right.record.norm_return - left.record.norm_return;
    }
    if (left.record) return -1;
    if (right.record) return 1;
    return left.name.localeCompare(right.name);
  });
  const compared = rows.filter((row) => row.record).length;
  $('comparison-subtitle').textContent =
    `${clipLabel} · ${compared} 台有记录`;
  container.innerHTML = '';
  if (!compared) {
    container.innerHTML = '<div class="leader-empty">该动作暂无跨机器人评测记录</div>';
    return;
  }
  rows.forEach((row, index) => {
    if (!row.record) return;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'leader-row';
    button.classList.toggle('current', row.name === state.robot);
    button.dataset.robot = row.name;
    button.title =
      `${row.display} · RMSE ${fmt(row.record.body_position_rmse_m * 1000, 1)} mm`
      + ` · max margin ${fmt(row.record.max_termination_margin, 2)}`;
    button.innerHTML = `
      <span class="leader-rank">${row.record.failed ? '—' : index + 1}</span>
      <span class="leader-dot ${row.record.failed ? 'failed' : ''}"></span>
      <span class="leader-name">${escapeHtml(row.display)}</span>
      <span class="leader-return">${fmt(row.record.norm_return, 3)}</span>
      <span class="leader-outcome ${row.record.failed ? 'fail' : 'ok'}">${row.record.failed ? '失败' : '成功'}</span>`;
    button.onclick = () => {
      if (row.name !== state.robot) {
        switchRobot(row.name, clipName);
      }
    };
    container.append(button);
  });
  if (rows.length > compared) {
    const empty = document.createElement('div');
    empty.className = 'leader-empty';
    empty.textContent = `${rows.length - compared} 台机器人无该动作记录`;
    container.append(empty);
  }
}

function renderRobotDashboard(robot, demo) {
  const summary = robot.summary;
  const ready = readyRobotNames().length;
  $('ready-count').textContent = `${ready} / ${VIEWER_DATA.robot_order.length}`;
  $('robot-image').src = robot.image;
  $('robot-image').alt = robot.display_name;
  $('robot-title').textContent = robot.display_name;
  $('robot-group').textContent = robot.group;
  const status = $('robot-status');
  status.textContent = robot.status_label;
  status.className = `outcome ${
    summary?.n_failed === summary?.evaluated_clips ? 'failed' : 'success'
  }`;
  $('robot-source-link').href = robot.source_url;
  $('robot-dofs').textContent = `${robot.active_dofs} DoF`;
  $('robot-height').textContent = `${fmt(robot.height_m, 3)} m`;
  $('robot-mass').textContent = `${fmt(robot.mass_kg, 2)} kg`;
  $('robot-license').textContent = robot.license;
  $('robot-license').title = robot.license;
  $('metric-failures').textContent = integer(summary.n_failed);
  $('metric-failure-rate').textContent =
    `${pct(summary.failure_rate, 3)} · 共 ${integer(summary.evaluated_clips)} 段`;
  $('metric-failures').parentElement.classList.toggle(
    'bad',
    summary.failure_rate > 0.5,
  );
  $('metric-return').textContent = fmt(summary.norm_return, 4);
  $('metric-rmse').textContent =
    `${fmt(summary.mean_body_position_rmse_m * 1000, 1)} mm`;
  $('metric-margin').textContent = integer(summary.n_margin_over_0p8);
  $('eval-round').textContent =
    `${integer(summary.iterations)} iter · ${fmt(summary.environment_steps / 1e6, 1)}M steps`;
  $('weight-link').href = robot.weight_url;
  $('weight-link').textContent = `下载 ${robot.display_name} 独立权重 ↗`;
  const file = robot.weight_url.split('/').pop() || 'weights';
  $('weight-file').textContent = decodeURIComponent(file);
  $('about').textContent =
    `${robot.display_name}：${robot.active_dofs} 自由度 · ${robot.source} · `
    + `${demo.library_motion_count.toLocaleString()} 段动作库 · `
    + `${demo.stride} floats/frame @ ${demo.control_fps} Hz`;
  $('status-pill').className = 'status-pill ready';
  $('status-pill').textContent = 'EVAL READY';
  $('repo-link').href = VIEWER_DATA.repo_url;
  $('research-link').href = 'research.html';
}

function populateRobotSelect() {
  const select = $('robot-select');
  select.innerHTML = '';
  const groups = new Map();
  for (const name of VIEWER_DATA.robot_order) {
    const robot = VIEWER_DATA.robots[name];
    const ready = Boolean(robot.selectable);
    const key = `${ready ? 'ready' : 'pending'}:${robot.group}`;
    if (!groups.has(key)) {
      const group = document.createElement('optgroup');
      group.label = ready ? robot.group : `${robot.group} · 待完成`;
      groups.set(key, group);
      select.append(group);
    }
    const option = new Option(
      `${robot.display_name} · ${robot.status_label}`,
      name,
    );
    if (!robot.selectable) {
      option.disabled = true;
    }
    groups.get(key).append(option);
  }
}

function bindUi() {
  $('robot-select').onchange = (event) => {
    switchRobot(event.target.value, currentClip?.name);
    event.target.blur();
  };
  $('clip-select').onchange = (event) => {
    if (event.target.value) selectClip(event.target.value, 'showcase');
    event.target.blur();
  };
  $('failure-select').onchange = (event) => {
    if (event.target.value) selectClip(event.target.value, 'failure');
    event.target.blur();
  };
  $('filter').oninput = rebuildMotionUi;
  $('filter').onkeydown = (event) => {
    if (event.key === 'Enter') {
      const first = demoData.categories
        .flatMap((category) => category.clips)
        .find((clip) => matchesSearch(clip));
      if (first) selectClip(first.name, 'showcase');
    } else if (event.key === 'Escape') {
      event.target.value = '';
      rebuildMotionUi();
      event.target.blur();
    }
  };
  $('opt-speed').oninput = (event) => {
    state.speed = Number(event.target.value);
    $('out-speed').textContent = `${state.speed.toFixed(2)}×`;
  };
  $('opt-ghost').onchange = (event) => {
    state.ghost = event.target.checked;
    if (ghostRobot) ghostRobot.root.visible = state.ghost;
  };
  $('opt-loop').onchange = (event) => {
    state.loop = event.target.checked;
  };
  $('opt-follow').onchange = (event) => {
    state.follow = event.target.checked;
  };
  $('opt-rotate').onchange = (event) => {
    state.rotate = event.target.checked;
    controls.autoRotate = state.rotate;
  };
  $('opt-ground').onchange = (event) => {
    state.groundFix = event.target.checked;
  };
  $('btn-play').onclick = () => setPlaying(!state.playing);
  $('btn-restart').onclick = restart;
  $('robot-open').onclick = () => $('robot-panel').classList.add('open');
  $('robot-close').onclick = () => $('robot-panel').classList.remove('open');
  $('side-open').onclick = () => $('side').classList.add('open');
  $('side-close').onclick = () => $('side').classList.remove('open');

  window.addEventListener('keydown', (event) => {
    const tag = event.target?.tagName;
    if (
      tag === 'INPUT'
      || tag === 'SELECT'
      || event.ctrlKey
      || event.metaKey
      || event.altKey
    ) return;
    const key = event.key.toLowerCase();
    if (key === ' ') {
      setPlaying(!state.playing);
      event.preventDefault();
    } else if (key === 'r') {
      restart();
    } else if (key === 'n' || key === 'arrowdown') {
      nextClip(1);
      event.preventDefault();
    } else if (key === 'b' || key === 'arrowup') {
      nextClip(-1);
      event.preventDefault();
    } else if (event.key === ']') {
      nextRobot(1);
    } else if (event.key === '[') {
      nextRobot(-1);
    } else if (key === 'g') {
      $('opt-ghost').checked = !$('opt-ghost').checked;
      $('opt-ghost').onchange({ target: $('opt-ghost') });
    } else if (key === 'l') {
      $('opt-loop').checked = !$('opt-loop').checked;
      $('opt-loop').onchange({ target: $('opt-loop') });
    } else if (key === 'f') {
      $('opt-follow').checked = !$('opt-follow').checked;
      $('opt-follow').onchange({ target: $('opt-follow') });
    } else if (key === 'a') {
      $('opt-rotate').checked = !$('opt-rotate').checked;
      $('opt-rotate').onchange({ target: $('opt-rotate') });
    } else if (key === 'c') {
      $('opt-ground').checked = !$('opt-ground').checked;
      $('opt-ground').onchange({ target: $('opt-ground') });
    } else if (key === '/') {
      $('filter').focus();
      event.preventDefault();
    }
  });

  let resumeAfterHidden = false;
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      resumeAfterHidden = state.playing;
      setPlaying(false);
    } else if (resumeAfterHidden) {
      setPlaying(true);
      resumeAfterHidden = false;
    }
  });
}

function renderFrame(now) {
  requestAnimationFrame(renderFrame);
  if (!state.ready || !currentClip || !solidRobot) return;
  const dt = Math.min(0.1, Math.max(0, (now - state.lastFrame) / 1000 || 0));
  state.lastFrame = now;
  const duration = currentClip.frames / demoData.control_fps;

  if (state.playing) {
    state.time += dt * state.speed;
    if (state.time >= duration) {
      if (state.loop) {
        state.time %= duration;
      } else {
        state.time = duration;
        setPlaying(false);
      }
    }
  }

  poseRobot(solidRobot, currentClip, state.time, false);
  if (ghostRobot && state.ghost) {
    poseRobot(ghostRobot, currentClip, state.time, true);
  }
  const root = solidRobot.root.position;
  if (state.follow) {
    const targetZ = robotHeight() * 1.12;
    tmpVec.set(root.x, root.y, targetZ).sub(controls.target)
      .multiplyScalar(0.07);
    controls.target.add(tmpVec);
    camera.position.add(tmpVec);
  }
  controls.update(dt);
  renderer.render(scene, camera);

  const ratio = Math.min(1, Math.max(0, state.time / duration));
  $('clip-progress').style.width = `${ratio * 100}%`;
  $('clip-time').textContent =
    `${state.time.toFixed(2)} / ${duration.toFixed(2)} s`;
  $('clip-phase').textContent = state.playing
    ? currentClip.category
    : ratio >= 1 ? '播放结束' : '已暂停';
}

function assetUrl(relativePath) {
  return `./assets/viewer/${relativePath}`;
}

async function loadMotionBundle(robotName, robot) {
  if (loadedMotion.has(robotName)) return loadedMotion.get(robotName);
  const [demoResponse, motionResponse] = await Promise.all([
    fetchChecked(assetUrl(robot.demo_json), `${robotName} 动作目录`),
    fetchChecked(assetUrl(robot.motion_bin), `${robotName} 动作数据`),
  ]);
  const [demo, motionBin] = await Promise.all([
    demoResponse.json(),
    motionResponse.arrayBuffer(),
  ]);
  const bundle = {
    demo,
    buffer: new Float32Array(motionBin),
  };
  loadedMotion.set(robotName, bundle);
  return bundle;
}

async function switchRobot(robotName, requestedClip = null) {
  const robot = VIEWER_DATA.robots[robotName];
  if (!robot?.selectable) return;
  const token = ++loadToken;
  showLoading(
    `正在加载 ${robot.display_name}`,
    '异构人形机器人动作浏览器',
    `正在读取 ${robot.display_name} 模型与动作目录…`,
  );
  try {
    let loadedModel = 0;
    let loadedMotionBytes = 0;
    const totalBytes = Math.max(
      1,
      Number(robot.model_bytes || 0) + Number(robot.motion_bytes || 0),
    );
    const updateProgress = () => {
      if (token !== loadToken) return;
      const ratio = (loadedModel + loadedMotionBytes) / totalBytes;
      setLoad(
        0.12 + ratio * 0.78,
        `正在加载 ${robot.display_name} 模型与 ${robot.main_clip_count} 段动作…`,
      );
    };
    const [modelMetaResponse, modelBin, motionBundle] = await Promise.all([
      fetchChecked(assetUrl(robot.model_json), `${robotName} 模型描述`),
      fetchBinary(
        assetUrl(robot.model_bin),
        `${robotName} 模型`,
        (loaded) => {
          loadedModel = loaded;
          updateProgress();
        },
      ),
      loadMotionBundle(robotName, robot),
    ]);
    const modelMeta = await modelMetaResponse.json();
    if (token !== loadToken) return;
    if (motionBundle.buffer.length * 4) {
      loadedMotionBytes = motionBundle.buffer.length * 4;
      updateProgress();
    }

    clearCurrentRobot();
    modelData = modelMeta;
    demoData = motionBundle.demo;
    motionBuffer = motionBundle.buffer;
    const geometries = cachedGeometryBuilder(modelData, modelBin);
    solidRobot = createRobot(modelData, geometries, false);
    ghostRobot = createRobot(modelData, geometries, true);
    ghostRobot.root.visible = state.ghost;
    scene.add(ghostRobot.root, solidRobot.root);

    state.robot = robotName;
    state.time = 0;
    flattenDemo();
    $('robot-select').value = robotName;
    renderRobotDashboard(robot, demoData);
    rebuildFailureUi();
    const target = (
      requestedClip && clipByName.has(requestedClip)
        ? requestedClip
        : clipByName.has(VIEWER_DATA.default_clip)
          ? VIEWER_DATA.default_clip
          : demoData.default_clip
    );
    state.ready = true;
    state.lastFrame = performance.now();
    rebuildMotionUi();
    selectClip(
      target,
      failureByName.has(target) ? 'failure' : 'showcase',
    );
    state.ready = true;
    updatePlayButton();
    setLoad(1, '加载完成');
    // Reveal the page only after the first WebGL frame has been submitted.
    requestAnimationFrame((now) => {
      renderFrame(now);
      hideLoading();
    });
  } catch (error) {
    if (token !== loadToken) return;
    fail(error?.message || String(error), `无法加载 ${robot.display_name}`);
  }
}

async function boot() {
  if (!VIEWER_DATA) {
    fail('assets/viewer/data.js 未加载。');
    return;
  }
  setupThree();
  populateRobotSelect();
  bindUi();
  const params = new URLSearchParams(window.location.search);
  const requestedRobot = params.get('robot');
  const requestedClip = params.get('clip');
  const initialRobot = (
    requestedRobot
    && VIEWER_DATA.robots[requestedRobot]?.selectable
  )
    ? requestedRobot
    : VIEWER_DATA.default_robot;
  setLoad(
    0.05,
    `正在加载 ${VIEWER_DATA.robot_order.length} 台机器人配置…`,
  );
  $('status-pill').className = 'status-pill pending';
  $('status-pill').textContent = 'LOADING';
  await switchRobot(initialRobot, requestedClip);
}

$('load-retry').onclick = () => location.reload();
window.addEventListener('error', (event) => {
  if (!state.ready) fail(event.message || '未知脚本错误');
});
window.addEventListener('unhandledrejection', (event) => {
  if (!state.ready) fail(String(event.reason?.message || event.reason));
});

let readyResolve;
const ready = new Promise((resolve) => {
  readyResolve = resolve;
});
window.uniViewer = {
  ready,
  state: () => ({
    robot: state.robot,
    clip: currentClip?.name,
    label: currentClip?.label,
    time: state.time,
    playing: state.playing,
    speed: state.speed,
    groundFix: state.groundFix,
    evaluation: currentClip?.evaluation,
  }),
  robots: () => readyRobotNames(),
  clips: () => ({
    showcase: demoData?.categories.flatMap(
      (category) => category.clips.map((clip) => clip.name),
    ) || [],
    failures: demoData?.failures.map((clip) => clip.name) || [],
  }),
  clip: (name) => selectClip(
    name,
    failureByName.has(name) ? 'failure' : 'showcase',
  ),
  robot: (name, clip = currentClip?.name) => switchRobot(name, clip),
  next: () => nextClip(1),
  prev: () => nextClip(-1),
  restart,
};

boot()
  .then(() => readyResolve())
  .catch((error) => fail(error?.message || String(error)));

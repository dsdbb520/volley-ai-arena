// AI 3D 2v2 沙滩排球 · Three.js 电影级夜场转播渲染器
// 参考 meow-ai-arena/soccer/renderer/src/stage/stage.js 视觉管线：
// ACESFilmic + PCFSoftShadowMap 双泛光灯影 + UnrealBloomPass + 2048px 程序化沙地纹理 +
// LED 滚动围板 + 三面看台 + 4 座灯塔光晕 + 可形变 3D 球网 + 清漆底座球员 + 3D 拖尾/火花/彩带。
//
// 世界坐标映射（米，Y 向上）：
//   worldX = simX - 8.0   (左半场 [-8, 0]，球网 X=0，右半场 [0, +8])
//   worldY = simZ         (高度 >= 0)
//   worldZ = simY - 4.0   (宽度 [-4, +4])

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, k) => a + (b - a) * k;

function hash(n) {
  let x = (n | 0) ^ 0x9e3779b9;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
  x ^= x >>> 16;
  return (x >>> 0) / 4294967296;
}

function canvasTex(cv, srgb = true) {
  const t = new THREE.CanvasTexture(cv);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

function radialTex(size = 128, stops = [[0, 'rgba(255,255,255,1)'], [1, 'rgba(255,255,255,0)']]) {
  const cv = document.createElement('canvas');
  cv.width = cv.height = size;
  const g = cv.getContext('2d');
  const gr = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  for (const [k, c] of stops) gr.addColorStop(k, c);
  g.fillStyle = gr;
  g.fillRect(0, 0, size, size);
  return canvasTex(cv, false);
}

// ── Renderer, Scene, Camera, Post-processing ──────────────────────────────────
const shell = document.querySelector('.stage-shell');
const canvas = $('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x060912);
scene.fog = new THREE.Fog(0x060912, 34, 82);

const camera = new THREE.PerspectiveCamera(36, 16 / 9, 0.1, 180);
camera.position.set(0, 11.5, 16.5);
camera.lookAt(0, 1.3, 0);

// Verify HalfFloat FBO completeness before enabling post-processing bloom pipeline
function checkHalfFloatFBO() {
  try {
    const gl = renderer.getContext();
    const hasExt = renderer.capabilities.isWebGL2
      ? !!gl.getExtension('EXT_color_buffer_float')
      : !!(gl.getExtension('EXT_color_buffer_half_float') || gl.getExtension('WEBGL_color_buffer_float'));
    if (!hasExt) return false;
    const testRt = new THREE.WebGLRenderTarget(16, 16, { type: THREE.HalfFloatType });
    renderer.setRenderTarget(testRt);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    renderer.setRenderTarget(null);
    testRt.dispose();
    return status === gl.FRAMEBUFFER_COMPLETE;
  } catch {
    return false;
  }
}

const useComposer = checkHalfFloatFBO();
let composer = null, bloom = null, gradePass = null;
if (useComposer) {
  const initW = Math.max(320, shell.clientWidth);
  const initH = Math.max(240, shell.clientHeight);
  renderer.setSize(initW, initH, false);
  const rt = new THREE.WebGLRenderTarget(initW, initH, { type: THREE.HalfFloatType });
  composer = new EffectComposer(renderer, rt);
  composer.setPixelRatio(renderer.getPixelRatio());
  composer.addPass(new RenderPass(scene, camera));
  bloom = new UnrealBloomPass(new THREE.Vector2(initW, initH), 0.36, 0.50, 0.85);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());
  gradePass = new ShaderPass({
    uniforms: {
      tDiffuse: { value: null },
      uVig: { value: 0.24 },
      uFlash: { value: 0.0 },
    },
    vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `
      uniform sampler2D tDiffuse; uniform float uVig, uFlash; varying vec2 vUv;
      void main() {
        vec3 c = texture2D(tDiffuse, vUv).rgb;
        float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
        c += vec3(-0.006, 0.003, 0.010) * (1.0 - l) + vec3(0.012, 0.005, -0.008) * l;
        vec2 q = vUv - 0.5; q.x *= 1.25;
        float v = smoothstep(0.94, 0.22, length(q));
        c *= mix(1.0 - uVig, 1.0, v);
        c += uFlash;
        gl_FragColor = vec4(c, 1.0);
      }`,
  });
  composer.addPass(gradePass);
}

function resizeTo(w, h) {
  w = Math.max(320, Math.round(w));
  h = Math.max(240, Math.round(h));
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
  if (composer) {
    composer.setPixelRatio(renderer.getPixelRatio());
    composer.setSize(w, h);
  }
}

function resize() {
  if (document.body.classList.contains('v3-broadcast')) {
    resizeTo(1388, 781);
    return;
  }
  resizeTo(shell.clientWidth, shell.clientHeight);
}
window.addEventListener('resize', resize);
resize();

// ── Night Stadium Dual Floodlights ────────────────────────────────────────────
scene.add(new THREE.HemisphereLight(0xb4ceff, 0x2a2318, 0.62));
scene.add(new THREE.AmbientLight(0xffffff, 0.14));

function addFloodLight(hex, intensity, pos, mapSize) {
  const l = new THREE.DirectionalLight(hex, intensity);
  l.position.set(...pos);
  l.target.position.set(0, 0, 0);
  l.castShadow = true;
  l.shadow.mapSize.set(mapSize, mapSize);
  const c = l.shadow.camera;
  c.left = -13; c.right = 13; c.top = 9; c.bottom = -9; c.near = 1; c.far = 55;
  l.shadow.bias = -0.0004;
  l.shadow.normalBias = 0.02;
  l.shadow.radius = 3;
  scene.add(l);
  scene.add(l.target);
  return l;
}
addFloodLight(0xfff1dc, 2.25, [-11, 18, 9], 2048);   // Warm primary floodlight
addFloodLight(0xcfe0ff, 1.05, [12, 15, -8], 1024);   // Cool fill floodlight (double shadow!)
const fxLight = new THREE.PointLight(0xffffff, 0, 10, 1.6);
scene.add(fxLight);

// ── Procedural 2048px Groomed Beach Sand Court ────────────────────────────────
const PIT_W = 20.8;  // 16m court + 2.4m runoff each side
const PIT_D = 12.8;  // 8m court + 2.4m runoff each side

function buildSandTexture() {
  const PX = 110;
  const w = Math.round(PIT_W * PX), h = Math.round(PIT_D * PX);
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const g = cv.getContext('2d');
  const X = (wx) => (wx + PIT_W / 2) * PX;
  const Z = (wz) => (wz + PIT_D / 2) * PX;

  // Base warm golden beach sand
  g.fillStyle = '#d9b578';
  g.fillRect(0, 0, w, h);

  // Subtle horizontal raked grooming stripes (beach-arena equivalent of mowed grass!)
  for (let i = -10; i <= 10; i++) {
    g.fillStyle = (i & 1) ? 'rgba(255, 244, 214, 0.08)' : 'rgba(120, 82, 32, 0.07)';
    g.fillRect(X(i), 0, PX, h);
  }

  // Fine sand grain noise
  const id = g.getImageData(0, 0, w, h);
  const d = id.data;
  let s = 424242;
  for (let p = 0; p < d.length; p += 4) {
    s = (Math.imul(s, 1103515245) + 12345) | 0;
    const r = ((s >>> 8) & 255) / 255 - 0.5;
    const k = 1 + r * 0.14;
    d[p] = clamp(d[p] * k, 0, 255);
    d[p + 1] = clamp(d[p + 1] * (k + r * 0.02), 0, 255);
    d[p + 2] = clamp(d[p + 2] * k, 0, 255);
  }
  g.putImageData(id, 0, 0);

  // Soft sand contour & foot-wear patches (heavier near net & service zones)
  for (let i = 0; i < 85; i++) {
    const cx = hash(i * 3 + 1) * w, cy = hash(i * 3 + 2) * h;
    const rad = (0.5 + hash(i * 3 + 3) * 1.4) * PX;
    const gr = g.createRadialGradient(cx, cy, 0, cx, cy, rad);
    gr.addColorStop(0, hash(i * 7) < 0.5 ? 'rgba(110,72,28,0.06)' : 'rgba(255,245,215,0.05)');
    gr.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = gr;
    g.fillRect(cx - rad, cy - rad, rad * 2, rad * 2);
  }
  for (const sx of [-1.2, 1.2]) {
    const gr = g.createRadialGradient(X(sx), Z(0), 0, X(sx), Z(0), 3.0 * PX);
    gr.addColorStop(0, 'rgba(110, 74, 30, 0.13)');
    gr.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = gr;
    g.fillRect(X(sx) - 3 * PX, Z(0) - 3 * PX, 6 * PX, 6 * PX);
  }

  // Slightly brighter in-bounds court sand [X in -8..8, Z in -4..4]
  g.fillStyle = 'rgba(255, 245, 215, 0.14)';
  g.fillRect(X(-8), Z(-4), 16 * PX, 8 * PX);

  // Subtle team color baseline stripes (Blue left, Red right)
  g.fillStyle = 'rgba(37, 99, 235, 0.28)';
  g.fillRect(X(-8), Z(-4), 0.36 * PX, 8 * PX);
  g.fillStyle = 'rgba(220, 38, 38, 0.28)';
  g.fillRect(X(8 - 0.36), Z(-4), 0.36 * PX, 8 * PX);

  // Official crisp white court boundary tape (8cm wide)
  g.strokeStyle = 'rgba(250, 252, 255, 0.96)';
  g.lineWidth = 0.08 * PX;
  g.strokeRect(X(-8), Z(-4), 16 * PX, 8 * PX);

  // Center line under net & subtle attack / lane dashes
  g.beginPath();
  g.moveTo(X(0), Z(-4));
  g.lineTo(X(0), Z(4));
  g.stroke();

  g.save();
  g.strokeStyle = 'rgba(255, 255, 255, 0.35)';
  g.lineWidth = 0.04 * PX;
  g.setLineDash([0.3 * PX, 0.25 * PX]);
  for (const ax of [-2.6, 2.6]) {
    g.beginPath(); g.moveTo(X(ax), Z(-4)); g.lineTo(X(ax), Z(4)); g.stroke();
  }
  g.beginPath(); g.moveTo(X(-8), Z(0)); g.lineTo(X(8), Z(0)); g.stroke();
  g.restore();

  return canvasTex(cv, true);
}

function buildCourtAndApron() {
  const sandMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(PIT_W, PIT_D),
    new THREE.MeshStandardMaterial({ map: buildSandTexture(), roughness: 0.94, metalness: 0.0 })
  );
  sandMesh.rotation.x = -Math.PI / 2;
  sandMesh.receiveShadow = true;
  scene.add(sandMesh);

  // Deep turquoise-slate stadium arena surround outside sand pit
  const apron = new THREE.Mesh(
    new THREE.PlaneGeometry(96, 76),
    new THREE.MeshStandardMaterial({ color: 0x0b1622, roughness: 0.95 })
  );
  apron.rotation.x = -Math.PI / 2;
  apron.position.y = -0.015;
  apron.receiveShadow = true;
  scene.add(apron);
}

// ── Emissive LED Perimeter Boards (Ep8 Style) ─────────────────────────────────
let ledTex = null, ledMat = null, boardTopMat = null;
function buildLedBoards() {
  const cv = document.createElement('canvas');
  cv.width = 2048; cv.height = 96;
  const g = cv.getContext('2d');
  const gr = g.createLinearGradient(0, 0, 0, 96);
  gr.addColorStop(0, '#0c204a'); gr.addColorStop(1, '#06112b');
  g.fillStyle = gr; g.fillRect(0, 0, 2048, 96);
  g.font = '900 46px -apple-system, "PingFang SC", sans-serif';
  g.fillStyle = '#e8f1ff';
  g.textBaseline = 'middle';
  const txt = 'AI 算法对抗大赛   ·   3D 2v2 沙滩排球   ·   VOLLEY ARENA   ·   ';
  const wd = g.measureText(txt).width;
  let x = 16;
  while (x < 2048) { g.fillText(txt, x, 50); x += wd + 40; }
  // LED dot-matrix scanlines
  g.fillStyle = 'rgba(0,0,0,0.32)';
  for (let y = 0; y < 96; y += 4) g.fillRect(0, y, 2048, 1);
  for (let xx = 0; xx < 2048; xx += 4) g.fillRect(xx, 0, 1, 96);

  ledTex = canvasTex(cv, true);
  ledTex.wrapS = THREE.RepeatWrapping;
  ledMat = new THREE.MeshStandardMaterial({ color: 0x000000, emissive: 0xffffff, emissiveMap: ledTex, emissiveIntensity: 0.62, roughness: 0.35 });
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x131a28, roughness: 0.38, metalness: 0.3 });
  boardTopMat = new THREE.MeshStandardMaterial({ color: 0x000000, emissive: 0x7dd3fc, emissiveIntensity: 1.25 });

  const BH = 0.52, T = 0.12;
  const hw = PIT_W / 2 + 0.1, hd = PIT_D / 2 + 0.1;
  const segs = [
    [[-hw, -hd], [hw, -hd]],
    [[hw, -hd], [hw, hd]],
    [[hw, hd], [-hw, hd]],
    [[-hw, hd], [-hw, -hd]],
  ];
  for (const [[x0, z0], [x1, z1]] of segs) {
    const L = Math.hypot(x1 - x0, z1 - z0);
    const ang = Math.atan2(z1 - z0, x1 - x0);
    const grp = new THREE.Group();
    grp.position.set((x0 + x1) / 2, 0, (z0 + z1) / 2);
    grp.rotation.y = -ang;

    const body = new THREE.Mesh(new THREE.BoxGeometry(L + T, BH, T), bodyMat);
    body.position.y = BH / 2; body.castShadow = true; body.receiveShadow = true;
    grp.add(body);

    const pg = new THREE.PlaneGeometry(L, BH * 0.66);
    const uv = pg.attributes.uv;
    for (let i = 0; i < uv.count; i++) uv.setX(i, uv.getX(i) * (L / 7.5));
    const ledA = new THREE.Mesh(pg, ledMat);
    ledA.position.set(0, BH * 0.52, T / 2 + 0.004);
    const ledB = ledA.clone();
    ledB.position.z = -T / 2 - 0.004;
    ledB.rotation.y = Math.PI;
    grp.add(ledA, ledB);

    const top = new THREE.Mesh(new THREE.BoxGeometry(L + T, 0.025, T + 0.015), boardTopMat);
    top.position.y = BH + 0.012;
    grp.add(top);
    scene.add(grp);
  }
}

// ── Night-Stadium Stands & 4 Floodlight Pylons (Ep8 Style) ────────────────────
function buildStadium() {
  const cv = document.createElement('canvas');
  cv.width = 1024; cv.height = 256;
  const g = cv.getContext('2d');
  g.fillStyle = '#090d16'; g.fillRect(0, 0, 1024, 256);
  const cc = ['#3b4b6b', '#5a6a8a', '#2a3550', '#7c6552', '#4a6085', '#8791a3'];
  for (let y = 4; y < 256; y += 10) {
    g.fillStyle = 'rgba(38, 48, 68, 0.9)'; g.fillRect(0, y + 6, 1024, 2);
    for (let x = 0; x < 1024; x += 5) {
      if (hash(x * 977 + y * 13) < 0.58) {
        g.fillStyle = cc[Math.floor(hash(x + y * 31) * cc.length)];
        g.globalAlpha = 0.35 + 0.45 * hash(x * 3 + y);
        g.fillRect(x, y, 3, 5);
      }
    }
  }
  g.globalAlpha = 1;
  const ct = canvasTex(cv, true);
  ct.wrapS = THREE.RepeatWrapping;
  ct.repeat.set(3, 1);
  const standMat = new THREE.MeshStandardMaterial({ map: ct, roughness: 1, color: 0x707a90, emissive: 0x0c111b, emissiveIntensity: 0.55 });

  const addStand = (w, x, z, ry) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, 7.2), standMat);
    m.position.set(x, 2.8, z);
    m.rotation.set(0, ry, 0);
    m.rotateX(-0.52);
    scene.add(m);
  };
  addStand(34, 0, -10.8, 0);
  addStand(22, -14.2, 0, Math.PI / 2);
  addStand(22, 14.2, 0, -Math.PI / 2);

  // 4 Floodlight Towers with Warm Additive Glow Halos
  const glow = radialTex(128, [[0, 'rgba(255,255,255,1)'], [0.16, 'rgba(255,244,220,0.92)'], [0.5, 'rgba(255,220,170,0.16)'], [1, 'rgba(0,0,0,0)']]);
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x1c2230, metalness: 0.4, roughness: 0.5 });
  for (const [tx, tz] of [[-13.5, -10.2], [13.5, -10.2], [-14.2, 9.2], [14.2, 9.2]]) {
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.10, 0.16, 11.5, 10), poleMat);
    pole.position.set(tx, 5.75, tz);
    scene.add(pole);
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: glow, color: 0xfff4e0, blending: THREE.AdditiveBlending, depthWrite: false, fog: false }));
    sp.position.set(tx, 11.4, tz);
    sp.scale.set(4.2, 4.2, 1);
    scene.add(sp);
  }
}

// ── Realistic 3D Bulging Beach Volleyball Net + Antennas ──────────────────────
let netMeshGeo = null, netBasePos = null;
const NET_H = 2.42, NET_BOT = 1.20;
let netImpact = { life: 0, z: 0, y: 2.0, dir: 1, strength: 0 };

function buildVolleyballNet() {
  const grp = new THREE.Group();
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x2a3345, metalness: 0.5, roughness: 0.35 });
  const tapeMat = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x3b82f6, emissiveIntensity: 0.18, roughness: 0.3 });

  // Steel posts outside sidelines (Z = -4.35 and +4.35)
  for (const pz of [-4.35, 4.35]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.065, NET_H + 0.12, 16), poleMat);
    post.position.set(0, (NET_H + 0.12) / 2, pz);
    post.castShadow = true;
    grp.add(post);
  }

  // Red & white striped official sideline antennas at Z = -4.0 and +4.0
  const antCv = document.createElement('canvas'); antCv.width = 16; antCv.height = 128;
  const ag = antCv.getContext('2d');
  for (let i = 0; i < 8; i++) {
    ag.fillStyle = (i & 1) ? '#ef4444' : '#ffffff';
    ag.fillRect(0, i * 16, 16, 16);
  }
  const antMat = new THREE.MeshStandardMaterial({ map: canvasTex(antCv, true), roughness: 0.4 });
  for (const az of [-4.0, 4.0]) {
    const ant = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 1.55, 8), antMat);
    ant.position.set(0, NET_H + 0.15, az);
    grp.add(ant);
  }

  // Crisp glowing top & bottom tapes
  const topTape = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.09, 8.7), tapeMat);
  topTape.position.set(0, NET_H, 0);
  topTape.castShadow = true;
  grp.add(topTape);

  const botTape = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.05, 8.7), tapeMat);
  botTape.position.set(0, NET_BOT, 0);
  grp.add(botTape);

  // Woven translucent net mesh (subdivided so it visibly bulges on ball impact!)
  const ncv = document.createElement('canvas'); ncv.width = ncv.height = 128;
  const ng = ncv.getContext('2d');
  ng.clearRect(0, 0, 128, 128);
  ng.strokeStyle = 'rgba(240, 248, 255, 0.85)';
  ng.lineWidth = 3.5;
  ng.beginPath();
  for (let i = 0; i <= 128; i += 32) { ng.moveTo(i, 0); ng.lineTo(i, 128); ng.moveTo(0, i); ng.lineTo(128, i); }
  ng.stroke();
  const nt = canvasTex(ncv, true);
  nt.wrapS = nt.wrapT = THREE.RepeatWrapping;
  nt.repeat.set(28, 5);

  netMeshGeo = new THREE.PlaneGeometry(8.1, NET_H - NET_BOT, 32, 8);
  netBasePos = netMeshGeo.attributes.position.array.slice();
  const netMat = new THREE.MeshStandardMaterial({
    map: nt, transparent: true, opacity: 0.72, side: THREE.DoubleSide, depthWrite: false, roughness: 0.9,
  });
  const mesh = new THREE.Mesh(netMeshGeo, netMat);
  mesh.rotation.y = Math.PI / 2;
  mesh.position.set(0, (NET_H + NET_BOT) / 2, 0);
  grp.add(mesh);

  scene.add(grp);
}

function updateNetRipple(dt) {
  if (!netMeshGeo) return;
  const pos = netMeshGeo.attributes.position;
  const arr = pos.array;
  if (netImpact.life > 0) {
    netImpact.life = Math.max(0, netImpact.life - dt);
    const wave = Math.sin(netImpact.life * 28) * netImpact.life * netImpact.strength * 0.42;
    for (let i = 0; i < pos.count; i++) {
      const lx = netBasePos[i * 3];       // maps to -worldZ
      const ly = netBasePos[i * 3 + 1];   // maps to worldY - midY
      const wz = -lx;
      const wy = ly + (NET_H + NET_BOT) / 2;
      const dz = wz - netImpact.z;
      const dy = wy - netImpact.y;
      const d = wave * Math.exp(-(dz * dz) / 0.9 - (dy * dy) / 0.35);
      arr[i * 3 + 2] = netBasePos[i * 3 + 2] + d * netImpact.dir;
    }
    pos.needsUpdate = true;
  }
}

// ── 3D Beach Volleyball + Drop Shadow + Height Guide + Additive 3D Ribbon Trail ─
const BALL_R = 0.36;
let ballMesh, ballShadow, ballRing, heightLine;
const TRAIL_N = 28;
let trailMesh;

function buildVolleyballTexture() {
  const w = 512, h = 256;
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  const g = cv.getContext('2d');
  // Classic vibrant 3-color Olympic beach volleyball stripes (white / sunlit yellow / cobalt blue)
  g.fillStyle = '#f8fafc'; g.fillRect(0, 0, w, h);
  const bands = [
    { x: 0, w: 85, c: '#facc15' },
    { x: 85, w: 85, c: '#2563eb' },
    { x: 170, w: 86, c: '#f8fafc' },
    { x: 256, w: 85, c: '#facc15' },
    { x: 341, w: 85, c: '#2563eb' },
    { x: 426, w: 86, c: '#f8fafc' },
  ];
  for (const b of bands) {
    g.fillStyle = b.c;
    g.fillRect(b.x, 0, b.w, h);
    g.strokeStyle = 'rgba(15, 23, 42, 0.45)';
    g.lineWidth = 3;
    g.strokeRect(b.x, 0, b.w, h);
  }
  // Curved seam bands across equator
  g.strokeStyle = 'rgba(15, 23, 42, 0.45)';
  g.lineWidth = 3.5;
  g.beginPath(); g.moveTo(0, h * 0.33); g.lineTo(w, h * 0.33); g.moveTo(0, h * 0.67); g.lineTo(w, h * 0.67); g.stroke();
  return canvasTex(cv, true);
}

function buildBallAndTrail() {
  ballMesh = new THREE.Mesh(
    new THREE.SphereGeometry(BALL_R, 36, 24),
    new THREE.MeshStandardMaterial({ map: buildVolleyballTexture(), roughness: 0.36, metalness: 0.04, emissive: 0xff6b00, emissiveIntensity: 0.0 })
  );
  ballMesh.castShadow = true;
  scene.add(ballMesh);

  ballShadow = new THREE.Mesh(
    new THREE.CircleGeometry(BALL_R * 1.45, 32),
    new THREE.MeshBasicMaterial({ map: radialTex(64, [[0, 'rgba(0,0,0,0.62)'], [1, 'rgba(0,0,0,0)']]), transparent: true, depthWrite: false })
  );
  ballShadow.rotation.x = -Math.PI / 2;
  ballShadow.position.y = 0.008;
  scene.add(ballShadow);

  // Target landing indicator ring on sand (white = in-bounds, crimson = out!)
  ballRing = new THREE.Mesh(
    new THREE.RingGeometry(BALL_R * 1.1, BALL_R * 1.38, 40),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.65, side: THREE.DoubleSide, depthWrite: false })
  );
  ballRing.rotation.x = -Math.PI / 2;
  ballRing.position.y = 0.012;
  scene.add(ballRing);

  const hlGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 1, 0)]);
  heightLine = new THREE.Line(hlGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.28 }));
  scene.add(heightLine);

  // Additive 3D Ribbon Trail (Ep8 Style!)
  const tGeo = new THREE.BufferGeometry();
  tGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TRAIL_N * 2 * 3), 3));
  tGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(TRAIL_N * 2 * 4), 4));
  const idx = [];
  for (let i = 0; i < TRAIL_N - 1; i++) { const a = i * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
  tGeo.setIndex(idx);
  trailMesh = new THREE.Mesh(tGeo, new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, fog: false,
  }));
  trailMesh.frustumCulled = false;
  scene.add(trailMesh);
}

// ── 3D Clearcoat Glossy Players + Neon Halo + Floating Nameplate Sprites ──────
const players3D = [];
const glowRingTex = (() => {
  const cv = document.createElement('canvas'); cv.width = cv.height = 256;
  const g = cv.getContext('2d');
  const gr = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  gr.addColorStop(0, 'rgba(255,255,255,0)');
  gr.addColorStop(0.58, 'rgba(255,255,255,0)');
  gr.addColorStop(0.68, 'rgba(255,255,255,0.92)');
  gr.addColorStop(0.76, 'rgba(255,255,255,0.35)');
  gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 256, 256);
  return canvasTex(cv, false);
})();

function makeBadgeCanvas(label, numStr, hexColor, staminaPct) {
  const cv = document.createElement('canvas');
  cv.width = 256; cv.height = 112;
  const g = cv.getContext('2d');
  g.clearRect(0, 0, 256, 112);

  // Pill background
  g.fillStyle = 'rgba(10, 14, 24, 0.86)';
  g.strokeStyle = hexColor;
  g.lineWidth = 4;
  g.beginPath();
  g.roundRect(14, 14, 228, 60, 30);
  g.fill();
  g.stroke();

  // Circle number badge
  g.fillStyle = hexColor;
  g.beginPath();
  g.arc(46, 44, 22, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = '#ffffff';
  g.font = '900 26px sans-serif';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText(numStr, 46, 45);

  // Player short label
  g.fillStyle = '#f8fafc';
  g.font = '800 22px -apple-system, "PingFang SC", sans-serif';
  g.textAlign = 'left';
  g.fillText(label.slice(0, 8), 78, 45);

  // Crisp stamina bar below pill
  g.fillStyle = 'rgba(0,0,0,0.65)';
  g.beginPath(); g.roundRect(42, 84, 172, 12, 6); g.fill();
  g.fillStyle = staminaPct > 35 ? '#34d399' : '#f87171';
  g.beginPath(); g.roundRect(44, 86, Math.max(4, 168 * clamp(staminaPct / 100, 0, 1)), 8, 4); g.fill();
  return cv;
}

function buildAthleteBodyGeo() {
  // Glossy sporty dome-puck silhouette (inspired by Ep8 LatheGeometry, taller for volleyball!)
  const pts = [
    [0, 0], [0.46, 0], [0.54, 0.08], [0.56, 0.35],
    [0.54, 0.85], [0.46, 1.15], [0.30, 1.32], [0.0, 1.38],
  ].map(([r, y]) => new THREE.Vector2(r, y));
  return new THREE.LatheGeometry(pts, 48);
}

function buildPlayers(teamNames, teamColors, individualNames) {
  for (const p of players3D) {
    scene.remove(p.grp, p.glow, p.sprite, p.blockShield);
  }
  players3D.length = 0;

  const bodyGeo = buildAthleteBodyGeo();
  const shieldGeo = new THREE.PlaneGeometry(1.5, 1.35);

  for (let i = 0; i < 4; i++) {
    const team = i < 2 ? 0 : 1;
    const slot = i % 2;
    const baseHex = team === 0 ? (slot === 0 ? '#2563eb' : '#0284c7') : (slot === 0 ? '#dc2626' : '#ea580c');
    const c = new THREE.Color(baseHex);

    const grp = new THREE.Group();
    const body = new THREE.Mesh(
      bodyGeo,
      new THREE.MeshPhysicalMaterial({ color: c, roughness: 0.28, metalness: 0.06, clearcoat: 1.0, clearcoatRoughness: 0.14 })
    );
    body.castShadow = true;
    body.receiveShadow = true;
    grp.add(body);

    // Neon team halo ring around waist/shoulders
    const ringM = new THREE.MeshStandardMaterial({ color: 0x000000, emissive: c, emissiveIntensity: 2.3 });
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.56, 0.032, 10, 48), ringM);
    ring.rotation.x = Math.PI / 2;
    ring.position.y = 0.72;
    grp.add(ring);

    // Expressive visor eyes facing the net!
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const pupMat = new THREE.MeshBasicMaterial({ color: 0x0f172a });
    const faceX = team === 0 ? 1 : -1;
    for (const ez of [-0.18, 0.18]) {
      const eye = new THREE.Mesh(new THREE.SphereGeometry(0.11, 14, 12), eyeMat);
      eye.position.set(faceX * 0.44, 0.98, ez);
      const pup = new THREE.Mesh(new THREE.SphereGeometry(0.055, 10, 8), pupMat);
      pup.position.set(faceX * 0.52, 0.98, ez);
      grp.add(eye, pup);
    }

    // Orbiting dizzy stars group (visible only when bonked!)
    const stars = new THREE.Group();
    stars.position.y = 1.62;
    const starMat = new THREE.MeshBasicMaterial({ color: 0xfde047 });
    for (let k = 0; k < 3; k++) {
      const st = new THREE.Mesh(new THREE.OctahedronGeometry(0.11, 0), starMat);
      const a = (k * Math.PI * 2) / 3;
      st.position.set(Math.cos(a) * 0.42, 0, Math.sin(a) * 0.42);
      stars.add(st);
    }
    stars.visible = false;
    grp.add(stars);

    // Ground glow ring (stays pinned on sand Y=0.01 even when jumping!)
    const glow = new THREE.Mesh(
      new THREE.PlaneGeometry(1.85, 1.85),
      new THREE.MeshBasicMaterial({ map: glowRingTex, color: c, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.78 })
    );
    glow.rotation.x = -Math.PI / 2;
    glow.position.y = 0.01;
    scene.add(glow);

    // Translucent cyan 3D Net Block Shield (flashes when blocking!)
    const blockShield = new THREE.Mesh(
      shieldGeo,
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.0, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    blockShield.rotation.y = Math.PI / 2;
    scene.add(blockShield);

    // Floating Nameplate + Stamina Billboard Sprite (supports 4 individual AI model names!)
    const rawName = (individualNames && individualNames[i]) || teamNames[team] || (team === 0 ? '蓝队' : '红队');
    const shortName = rawName.replace(/^bot_/, '');
    const badgeCv = makeBadgeCanvas(shortName, `#${slot + 1}`, baseHex, 100);
    const badgeTex = canvasTex(badgeCv, true);
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: badgeTex, depthTest: false, depthWrite: false, fog: false }));
    sprite.scale.set(1.65, 0.72, 1);
    sprite.renderOrder = 20;
    scene.add(sprite);

    scene.add(grp);
    players3D.push({
      grp, ringM, stars, glow, blockShield, sprite, badgeTex,
      shortName, numStr: `#${slot + 1}`, baseHex, color: c, lastStam: 100, team,
    });
  }
}

// ── Impact Shockwaves, Spark Bursts & 240-Piece Confetti (Ep8 Style!) ─────────
const flareTex = radialTex(128, [[0, 'rgba(255,255,255,1)'], [0.25, 'rgba(255,255,255,0.55)'], [1, 'rgba(255,255,255,0)']]);
const sparkTex = radialTex(64, [[0, 'rgba(255,255,255,1)'], [0.4, 'rgba(255,255,255,0.6)'], [1, 'rgba(255,255,255,0)']]);
const activeBursts = [];

function spawnBurst(wx, wy, wz, hexColor, scale = 1.0) {
  const c = new THREE.Color(hexColor);
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(0.4, 0.52, 48),
    new THREE.MeshBasicMaterial({ color: c, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, fog: false })
  );
  ring.position.set(wx, Math.max(0.03, wy), wz);
  ring.rotation.x = -Math.PI / 2;
  scene.add(ring);

  const flare = new THREE.Sprite(new THREE.SpriteMaterial({ map: flareTex, color: c, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, fog: false }));
  flare.position.set(wx, wy, wz);
  scene.add(flare);

  const N = 26;
  const pos = new Float32Array(N * 3);
  const vel = [];
  for (let i = 0; i < N; i++) {
    pos[i * 3] = wx; pos[i * 3 + 1] = wy; pos[i * 3 + 2] = wz;
    const th = Math.random() * Math.PI * 2;
    const sp = (2.0 + Math.random() * 5.0) * scale;
    vel.push([Math.cos(th) * sp, 1.5 + Math.random() * 4.5 * scale, Math.sin(th) * sp]);
  }
  const pg = new THREE.BufferGeometry();
  pg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const pts = new THREE.Points(pg, new THREE.PointsMaterial({ map: sparkTex, color: c, size: 0.22 * scale, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, fog: false }));
  scene.add(pts);

  activeBursts.push({ ring, flare, pts, vel, life: 0.55, maxLife: 0.55, scale });
}

function updateBursts(dt) {
  for (let i = activeBursts.length - 1; i >= 0; i--) {
    const b = activeBursts[i];
    b.life -= dt;
    if (b.life <= 0) {
      scene.remove(b.ring, b.flare, b.pts);
      b.ring.geometry.dispose(); b.pts.geometry.dispose();
      activeBursts.splice(i, 1);
      continue;
    }
    const a = 1 - b.life / b.maxLife;
    b.ring.scale.setScalar((0.6 + 2.4 * Math.sqrt(a)) * b.scale);
    b.ring.material.opacity = Math.pow(1 - a, 2.0) * 0.9;
    b.flare.scale.setScalar((1.6 + 1.2 * (1 - a)) * b.scale);
    b.flare.material.opacity = Math.pow(1 - a, 2.4);

    const arr = b.pts.geometry.attributes.position.array;
    for (let k = 0; k < b.vel.length; k++) {
      b.vel[k][1] -= 11 * dt;
      arr[k * 3] += b.vel[k][0] * dt;
      arr[k * 3 + 1] = Math.max(0.03, arr[k * 3 + 1] + b.vel[k][1] * dt);
      arr[k * 3 + 2] += b.vel[k][2] * dt;
    }
    b.pts.geometry.attributes.position.needsUpdate = true;
    b.pts.material.opacity = Math.pow(1 - a, 1.4);
  }
}

// 240-Piece Instanced Confetti (Ep8 Style!)
const CONF_N = 220;
let confettiMesh;
let confState = { active: false, t: 0, origin: [0, 2, 0], color: new THREE.Color(0x2563eb) };
function buildConfetti() {
  confettiMesh = new THREE.InstancedMesh(
    new THREE.PlaneGeometry(0.11, 0.065),
    new THREE.MeshStandardMaterial({ side: THREE.DoubleSide, roughness: 0.55, emissive: 0xffffff, emissiveIntensity: 0.12 }),
    CONF_N
  );
  confettiMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  confettiMesh.frustumCulled = false;
  confettiMesh.visible = false;
  scene.add(confettiMesh);
}

function triggerConfetti(wx, wz, hexColor) {
  confState = { active: true, t: 0, origin: [wx, 0.8, wz], color: new THREE.Color(hexColor) };
  confettiMesh.visible = true;
}

const _m4 = new THREE.Matrix4(), _q = new THREE.Quaternion(), _eu = new THREE.Euler(), _sc = new THREE.Vector3(1, 1, 1), _v3 = new THREE.Vector3();
function updateConfetti(dt) {
  if (!confState.active) return;
  confState.t += dt;
  if (confState.t > 2.2) {
    confState.active = false;
    confettiMesh.visible = false;
    return;
  }
  const tt = confState.t;
  const pal = [confState.color, confState.color, new THREE.Color(0xffce54), new THREE.Color(0xffffff)];
  const [ox, oy, oz] = confState.origin;
  for (let i = 0; i < CONF_N; i++) {
    const h = (k) => hash(i * 37 + k * 911);
    const th = h(1) * Math.PI * 2;
    const sp = 1.6 + 5.2 * h(2);
    const vx = Math.cos(th) * sp, vy = 4.2 + 4.8 * h(3), vz = Math.sin(th) * sp;
    const drag = 1.45;
    const ex = (1 - Math.exp(-drag * tt)) / drag;
    _v3.set(
      ox + vx * ex,
      Math.max(0.03, oy + vy * ex - 4.2 * tt * tt * 0.5),
      oz + vz * ex + Math.sin(tt * 4 + i) * 0.12
    );
    _eu.set(tt * (4 + 6 * h(4)), tt * (3 + 5 * h(5)), tt * 2.5);
    _q.setFromEuler(_eu);
    _sc.setScalar(clamp(1.2 - tt * 0.5, 0, 1));
    _m4.compose(_v3, _q, _sc);
    confettiMesh.setMatrixAt(i, _m4);
    confettiMesh.setColorAt(i, pal[i % 4]);
  }
  confettiMesh.instanceMatrix.needsUpdate = true;
  if (confettiMesh.instanceColor) confettiMesh.instanceColor.needsUpdate = true;
}

// Build static 3D world once!
buildCourtAndApron();
buildLedBoards();
buildStadium();
buildVolleyballNet();
buildBallAndTrail();
buildConfetti();

// ── Playback & Event State ────────────────────────────────────────────────────
const REPLAY_FPS = 30;
let matchData = null;
let rallyIdx = 0;
let frameFloat = 0;
let playing = true;
let speed = 1.0;
let slowMoEnabled = true;
let slowMoTimer = 0;
let rallyPauseTimer = 0;
let lastTs = 0;
let lastEventFrame = -1;
let camMode = 'broadcast';
let bannerTimer = 0;
let flashTimer = 0;
let celebColor = null;
let celebTimer = 0;
let trailPts = [];
let smoothCamPos = new THREE.Vector3(0, 11.5, 16.5);
let smoothCamLook = new THREE.Vector3(0, 1.3, 0);

function showBanner(big, sub, bgCss, duration = 1.35) {
  $('bannerBig').textContent = big;
  $('bannerSub').textContent = sub;
  $('bannerSlab').style.background = bgCss;
  $('banner').classList.add('show');
  bannerTimer = duration;
}

function updateWindBadge(wind) {
  if (!wind) return;
  const wx = wind[0] || 0, wy = wind[1] || 0;
  const spd = Math.hypot(wx, wy);
  const dirs = ['→', '↘', '↓', '↙', '←', '↖', '↑', '↗'];
  const idx = ((Math.round(Math.atan2(wy, wx) / (Math.PI / 4)) % 8) + 8) % 8;
  $('windTag').textContent = spd < 0.2 ? '场风 微风' : `场风 ${dirs[idx]} ${spd.toFixed(1)} m/s²`;
}

function setRally(idx) {
  if (!matchData) return;
  const rallies = matchData.replay?.rallies || [];
  if (!rallies.length) return;
  rallyIdx = clamp(idx, 0, rallies.length - 1);
  frameFloat = 0;
  lastEventFrame = -1;
  rallyPauseTimer = 0;
  slowMoTimer = 0;
  trailPts = [];
  netImpact.life = 0;
  updateWindBadge(rallies[rallyIdx].wind);
  updateHudHeader();
}

function updateHudHeader() {
  const rallies = matchData.replay?.rallies || [];
  const cur = rallies[rallyIdx];
  const prev = rallyIdx > 0 ? rallies[rallyIdx - 1] : null;
  const sc = (frameFloat >= (cur?.frames?.length || 1) - 1.5)
    ? (cur?.score_after || [0, 0])
    : (prev?.score_after || [0, 0]);
  $('s0').textContent = sc[0];
  $('s1').textContent = sc[1];
  document.querySelectorAll('.r-pill').forEach((el, i) => el.classList.toggle('active', i === rallyIdx));
}

function loadMatch(data) {
  matchData = data;
  const p0 = data.players?.[0]?.name || '蓝队';
  const p1 = data.players?.[1]?.name || '红队';
  const c0 = data.players?.[0]?.color || '#2563eb';
  const c1 = data.players?.[1]?.color || '#dc2626';
  $('name0').textContent = p0;
  $('name1').textContent = p1;
  $('chip0').style.background = c0;
  $('chip1').style.background = c1;

  buildPlayers([p0, p1], [c0, c1], data.individual_names || null);

  const rallies = data.replay?.rallies || [];
  $('rallyPills').innerHTML = rallies.map((r, i) =>
    `<button class="r-pill win-${r.scorer_idx}" data-i="${i}">R${i + 1}</button>`
  ).join('');
  $('rallyPills').querySelectorAll('.r-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      setRally(Number(btn.dataset.i));
      playing = true;
      $('playBtn').textContent = '⏸ 暂停';
    });
  });

  setRally(0);
  playing = true;
  $('playBtn').textContent = '⏸ 暂停';
}

function processEvents(evList) {
  if (!evList || !evList.length) return;
  const pNames = [matchData.players[0].name, matchData.players[1].name];
  const pCols = [matchData.players[0].color, matchData.players[1].color];
  for (const ev of evList) {
    const wx = (ev.x ?? 8) - 8, wy = ev.z ?? 1.2, wz = (ev.y ?? 4) - 4;
    if (ev.type === 'combo_spike') {
      showBanner('配合扣杀', `${pNames[ev.team]} · 速度 +22%`, 'linear-gradient(90deg, #ea580c, #dc2626)', 1.25);
      spawnBurst(wx, wy, wz, '#f97316', 1.35);
      fxLight.position.set(wx, wy, wz); fxLight.color.set('#f97316'); fxLight.intensity = 10;
      if (slowMoEnabled) slowMoTimer = 0.65;
    } else if (ev.type === 'spike') {
      spawnBurst(wx, wy, wz, pCols[ev.team], 0.85);
    } else if (ev.type === 'block') {
      showBanner('拦网封死', `${pNames[ev.team]} 网前硬封`, 'linear-gradient(90deg, #0284c7, #0d9488)', 1.2);
      spawnBurst(wx, wy, wz, '#38bdf8', 1.3);
      fxLight.position.set(wx, wy, wz); fxLight.color.set('#38bdf8'); fxLight.intensity = 10;
      if (slowMoEnabled) slowMoTimer = 0.58;
    } else if (ev.type === 'block_tool') {
      showBanner('打手变线', '球擦拦网手飞出', 'linear-gradient(90deg, #0891b2, #0369a1)', 1.0);
      spawnBurst(wx, wy, wz, '#67e8f9', 0.9);
    } else if (ev.type === 'bonk') {
      showBanner('队友撞头', `${pNames[ev.team]} 抢球撞车`, 'linear-gradient(90deg, #7c3aed, #6d28d9)', 1.15);
      spawnBurst(wx, wy, wz, '#facc15', 1.1);
      if (slowMoEnabled) slowMoTimer = 0.48;
    } else if (ev.type === 'dive') {
      spawnBurst(wx, 0.15, wz, '#f59e0b', 0.8);
    } else if (ev.type === 'double_hit') {
      showBanner('连击违例', `${pNames[ev.team]} 同一人连触两次`, 'linear-gradient(90deg, #b91c1c, #7f1d1d)', 1.35);
      spawnBurst(wx, wy, wz, '#ef4444', 1.15);
    } else if (ev.type === 'net_hit') {
      netImpact = { life: 0.55, z: (ev.y ?? 4) - 4, y: ev.z ?? 2.0, dir: ev.dir ?? 1, strength: ev.strength ?? 0.8 };
    } else if (ev.type === 'point') {
      const sc = matchData.replay.rallies[rallyIdx].score_after;
      $('s0').textContent = sc[0];
      $('s1').textContent = sc[1];
      const box = $('scoreBox');
      box.style.transform = 'scale(1.16)';
      box.style.background = '#ffce54';
      setTimeout(() => { box.style.transform = 'scale(1)'; box.style.background = '#f4f6fa'; }, 320);

      const isOut = ev.reason === 'out_of_bounds';
      const colHex = pCols[ev.scorer];
      showBanner(
        isOut ? '界外球 OUT' : '得分',
        `${pNames[ev.scorer]} 得分  (${sc[0]} : ${sc[1]})`,
        isOut ? 'linear-gradient(90deg, #b45309, #92400e)' : colHex,
        1.45
      );
      spawnBurst(wx, 0.25, wz, isOut ? '#f59e0b' : colHex, 1.35);
      triggerConfetti(wx, wz, colHex);
      celebColor = new THREE.Color(colHex);
      celebTimer = 1.3;
      flashTimer = 0.22;
      fxLight.position.set(wx, 1.8, wz); fxLight.color.set(colHex); fxLight.intensity = 12;
    }
  }
}

function updateTrailGeometry(comboFire, spinTop) {
  const pos = trailMesh.geometry.attributes.position.array;
  const col = trailMesh.geometry.attributes.color.array;
  const n = trailPts.length;
  const baseCol = comboFire
    ? new THREE.Color(0xf97316)
    : (Math.abs(spinTop) > 0.55 ? new THREE.Color(0x38bdf8) : new THREE.Color(0xe2e8f0));

  for (let i = 0; i < TRAIL_N; i++) {
    const idx = Math.max(0, n - 1 - i);
    const p = trailPts[idx] || trailPts[0] || [0, 1, 0];
    const pPrev = trailPts[Math.max(0, idx - 1)] || p;
    const pNext = trailPts[Math.min(n - 1, idx + 1)] || p;
    let tx = pNext[0] - pPrev[0], ty = pNext[1] - pPrev[1], tz = pNext[2] - pPrev[2];
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;

    const dx = camera.position.x - p[0], dy = camera.position.y - p[1], dz = camera.position.z - p[2];
    let sx = ty * dz - tz * dy, sy = tz * dx - tx * dz, sz = tx * dy - ty * dx;
    const sl = Math.hypot(sx, sy, sz) || 1;
    const k = i / (TRAIL_N - 1);
    const valid = i < n ? 1 : 0;
    const w = BALL_R * (comboFire ? 1.15 : 0.72) * (1 - k) * valid;

    for (let side = 0; side < 2; side++) {
      const sg = side ? -1 : 1;
      const o = (i * 2 + side) * 3;
      pos[o] = p[0] + (sg * sx / sl) * w;
      pos[o + 1] = p[1] + (sg * sy / sl) * w;
      pos[o + 2] = p[2] + (sg * sz / sl) * w;

      const c = new THREE.Color(1, 1, 1).lerp(baseCol, Math.min(1, k * 1.5));
      const al = Math.pow(1 - k, 1.55) * valid * (comboFire ? 0.95 : 0.65);
      const oc = (i * 2 + side) * 4;
      col[oc] = c.r * al; col[oc + 1] = c.g * al; col[oc + 2] = c.b * al; col[oc + 3] = al;
    }
  }
  trailMesh.geometry.attributes.position.needsUpdate = true;
  trailMesh.geometry.attributes.color.needsUpdate = true;
}

const IS_STUDIO = new URLSearchParams(window.location.search).get('studio') === '1';
if (IS_STUDIO) document.body.classList.add('studio-mode');

function renderFrame(rawDt, skipRender = false) {
  if (ledTex) ledTex.offset.x += rawDt * 0.045;
  fxLight.intensity = Math.max(0, fxLight.intensity - rawDt * 22);

  if (bannerTimer > 0) {
    bannerTimer -= rawDt;
    if (bannerTimer <= 0) $('banner').classList.remove('show');
  }
  if (flashTimer > 0) {
    flashTimer = Math.max(0, flashTimer - rawDt);
    if (gradePass) gradePass.uniforms.uFlash.value = (flashTimer / 0.22) * 0.14;
  } else if (gradePass) {
    gradePass.uniforms.uFlash.value = 0;
  }

  if (celebTimer > 0 && celebColor) {
    celebTimer = Math.max(0, celebTimer - rawDt);
    const k = clamp(celebTimer / 1.3, 0, 1);
    boardTopMat.emissive.copy(new THREE.Color(0x7dd3fc)).lerp(celebColor, k);
    boardTopMat.emissiveIntensity = 1.25 + 1.4 * Math.abs(Math.sin(celebTimer * 12)) * k;
    ledMat.emissive.copy(new THREE.Color(0xffffff)).lerp(celebColor, 0.7 * k);
  } else if (boardTopMat) {
    boardTopMat.emissive.set(0x7dd3fc);
    boardTopMat.emissiveIntensity = 1.25;
    ledMat.emissive.set(0xffffff);
  }

  updateNetRipple(rawDt);
  updateBursts(rawDt);
  updateConfetti(rawDt);

  if (matchData) {
    const rallies = matchData.replay?.rallies || [];
    const curRally = rallies[rallyIdx];
    const frames = curRally?.frames || [];
    if (frames.length) {
      if (playing) {
        if (rallyPauseTimer > 0) {
          rallyPauseTimer -= rawDt;
          if (rallyPauseTimer <= 0) {
            if (rallyIdx < rallies.length - 1) setRally(rallyIdx + 1);
            else { playing = false; $('playBtn').textContent = '▶ 重播'; }
          }
        } else {
          let eff = speed;
          if (slowMoTimer > 0) {
            slowMoTimer = Math.max(0, slowMoTimer - rawDt);
            eff *= 0.34;
          }
          frameFloat += rawDt * REPLAY_FPS * eff;
          if (frameFloat >= frames.length - 1) {
            frameFloat = frames.length - 1;
            rallyPauseTimer = 1.25;
          }
        }
      }

      const lb = $('liveBadge');
      if (slowMoTimer > 0) {
        lb.classList.add('slowmo');
        $('liveTxt').textContent = '◀◀ 慢动作回放';
      } else {
        lb.classList.remove('slowmo');
        $('liveTxt').textContent = 'LIVE';
      }

      const idxA = clamp(Math.floor(frameFloat), 0, frames.length - 1);
      const idxB = Math.min(frames.length - 1, idxA + 1);
      const alpha = frameFloat - idxA;

      if (idxA > lastEventFrame) {
        for (let f = Math.max(0, lastEventFrame + 1); f <= idxA; f++) processEvents(frames[f].ev);
        lastEventFrame = idxA;
      }

      const fA = frames[idxA], fB = frames[idxB];
      const bx = lerp(fA.b[0], fB.b[0], alpha) - 8.0;
      const by = lerp(fA.b[2], fB.b[2], alpha);
      const bz = lerp(fA.b[1], fB.b[1], alpha) - 4.0;
      const bvx = lerp(fA.b[3], fB.b[3], alpha);
      const bvy = lerp(fA.b[5], fB.b[5], alpha);
      const bvz = lerp(fA.b[4], fB.b[4], alpha);
      const touches = fA.b[6];
      const comboFire = fA.b[7] > 0;
      const spinTop = fA.b[8] || 0;

      // Update Ball + Quaternion Spin + Sand Shadow + Height Tether
      ballMesh.position.set(bx, by, bz);
      if (playing && rallyPauseTimer <= 0) {
        ballMesh.rotation.z -= bvx * rawDt * 1.1;
        ballMesh.rotation.x += bvz * rawDt * 1.1;
        trailPts.push([bx, by, bz]);
        if (trailPts.length > TRAIL_N) trailPts.shift();
      }
      ballMesh.material.emissiveIntensity = comboFire ? 1.1 : 0.0;
      if (bloom) bloom.strength = comboFire ? 0.56 : 0.36;

      ballShadow.position.set(bx, 0.008, bz);
      const shSc = clamp(1.15 - by * 0.08, 0.4, 1.15);
      ballShadow.scale.setScalar(shSc);

      const isIn = (bx >= -8 && bx <= 8 && bz >= -4 && bz <= 4);
      ballRing.position.set(bx, 0.012, bz);
      ballRing.material.color.set(isIn ? 0xffffff : 0xef4444);
      ballRing.scale.setScalar(clamp(1.3 - by * 0.06, 0.5, 1.3));

      const hlPos = heightLine.geometry.attributes.position.array;
      hlPos[0] = bx; hlPos[1] = 0.02; hlPos[2] = bz;
      hlPos[3] = bx; hlPos[4] = Math.max(0.02, by - BALL_R); hlPos[5] = bz;
      heightLine.geometry.attributes.position.needsUpdate = true;
      heightLine.visible = by > 0.7;

      updateTrailGeometry(comboFire, spinTop);

      // Update 4 3D Players
      for (let i = 0; i < 4 && i < players3D.length; i++) {
        const pa = fA.p[i], pb = fB.p[i];
        const px = lerp(pa[0], pb[0], alpha) - 8.0;
        const py = lerp(pa[2], pb[2], alpha);
        const pz = lerp(pa[1], pb[1], alpha) - 4.0;
        const pvz = lerp(pa[5], pb[5], alpha);
        const stam = pa[6];
        const diving = pa[7] > 0;
        const recovering = pa[8] > 0;
        const bonked = pa[9] > 0;
        const spiking = pa[10] > 0;
        const blocking = pa[11] > 0;

        const P = players3D[i];
        P.grp.position.set(px, py, pz);
        if (diving) {
          P.grp.rotation.z = P.team === 0 ? -0.68 : 0.68;
          P.grp.scale.set(1.12, 0.84, 1.0);
        } else if (recovering) {
          P.grp.rotation.z = P.team === 0 ? -0.32 : 0.32;
          P.grp.scale.set(1.06, 0.78, 1.06);
        } else {
          P.grp.rotation.z = 0;
          const st = clamp(pvz * 0.015, -0.09, 0.14);
          P.grp.scale.set(1 - st * 0.45, 1 + st, 1 - st * 0.45);
        }

        P.ringM.emissiveIntensity = spiking ? 5.0 : (blocking ? 4.2 : 2.2);
        P.stars.visible = bonked;
        if (bonked) P.stars.rotation.y += rawDt * 9.0;

        P.glow.position.set(px, 0.01, pz);
        P.glow.scale.setScalar(clamp(1.05 - py * 0.12, 0.55, 1.15));

        P.blockShield.position.set(px + (P.team === 0 ? 0.55 : -0.55), py + 1.35, pz);
        P.blockShield.material.opacity = blocking ? 0.52 : 0.0;

        P.sprite.position.set(px, py + 1.92, pz);
        if (Math.abs(stam - P.lastStam) >= 4) {
          P.lastStam = stam;
          const ncv = makeBadgeCanvas(P.shortName, P.numStr, P.baseHex, stam);
          P.badgeTex.image = ncv;
          P.badgeTex.needsUpdate = true;
        }
      }

      // Dynamic Broadcast Camera Tracking!
      let goalPos, goalLook;
      if (camMode === 'tactical') {
        goalPos = new THREE.Vector3(0, 17.5, 11.2);
        goalLook = new THREE.Vector3(0, 0.4, 0.2);
      } else if (camMode === 'net') {
        goalPos = new THREE.Vector3(-12.6, 5.2, 8.8);
        goalLook = new THREE.Vector3(bx * 0.35 + 1.0, Math.max(1.2, by * 0.5), bz * 0.35);
      } else {
        // Ep8-style smooth TV Broadcast camera tracking the 3D ball!
        goalPos = new THREE.Vector3(bx * 0.26, 9.8 + by * 0.22, 16.4 + bz * 0.15);
        goalLook = new THREE.Vector3(bx * 0.38, 0.9 + by * 0.26, bz * 0.30);
      }
      const kCam = 1 - Math.exp(-4.5 * rawDt);
      smoothCamPos.lerp(goalPos, kCam);
      smoothCamLook.lerp(goalLook, kCam);
      camera.position.copy(smoothCamPos);
      camera.lookAt(smoothCamLook);

      // Update HUD clock/scrubber
      $('clkTxt').innerHTML = `第 ${rallyIdx + 1}/${rallies.length} 球<small>触球 ${touches}/3</small>`;
      $('clkBar').style.width = `${((idxA / Math.max(1, frames.length - 1)) * 100).toFixed(1)}%`;
      $('scrubber').max = String(Math.max(1, frames.length - 1));
      $('scrubber').value = String(idxA);
      $('timeLbl').textContent = `${fA.t.toFixed(1)}s`;
    }
  }

  if (!skipRender) {
    if (composer) composer.render();
    else renderer.render(scene, camera);
  }
}

function animate(ts) {
  requestAnimationFrame(animate);
  if (!lastTs) lastTs = ts;
  const rawDt = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;
  renderFrame(rawDt);
}

// ── UI Event Bindings ─────────────────────────────────────────────────────────
$('playBtn').addEventListener('click', () => {
  if (!matchData) return;
  const rallies = matchData.replay.rallies;
  if (!playing && rallyIdx === rallies.length - 1 && frameFloat >= rallies[rallyIdx].frames.length - 1) setRally(0);
  playing = !playing;
  $('playBtn').textContent = playing ? '⏸ 暂停' : '▶ 播放';
});
$('prevRallyBtn').addEventListener('click', () => setRally(rallyIdx - 1));
$('nextRallyBtn').addEventListener('click', () => setRally(rallyIdx + 1));
$('scrubber').addEventListener('input', (e) => {
  frameFloat = Number(e.target.value);
  lastEventFrame = Math.floor(frameFloat);
  rallyPauseTimer = 0;
});
document.querySelectorAll('.speed-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    speed = Number(btn.dataset.spd);
    document.querySelectorAll('.speed-btn').forEach((b) => b.classList.toggle('active', b === btn));
  });
});
document.querySelectorAll('.cam-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    camMode = btn.dataset.cam;
    document.querySelectorAll('.cam-btn').forEach((b) => b.classList.toggle('active', b === btn));
  });
});
$('slowMoBtn').addEventListener('click', () => {
  slowMoEnabled = !slowMoEnabled;
  $('slowMoBtn').classList.toggle('active', slowMoEnabled);
});
async function readReplayFile(file) {
  if (!file) return;
  try {
    let txt;
    if (file.name.endsWith('.gz')) {
      if (typeof DecompressionStream === 'undefined') {
        throw new Error('当前浏览器不支持 gzip 在线解压，请先解压 .json.gz 后打开');
      }
      const ds = new DecompressionStream('gzip');
      txt = await new Response(file.stream().pipeThrough(ds)).text();
    } else {
      txt = await file.text();
    }
    loadMatch(JSON.parse(txt));
  } catch (err) {
    alert('回放文件解析失败: ' + err);
  }
}
$('openBtn').addEventListener('click', () => $('fileInput').click());
$('fileInput').addEventListener('change', (e) => readReplayFile(e.target.files?.[0]));
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => {
  e.preventDefault();
  const f = e.dataTransfer?.files?.[0];
  if (f) readReplayFile(f);
});
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space') { e.preventDefault(); $('playBtn').click(); }
  else if (e.code === 'ArrowRight') setRally(rallyIdx + 1);
  else if (e.code === 'ArrowLeft') setRally(rallyIdx - 1);
});

// Auto-load curated 21 sampled replays from /replays/selection.json
async function initShowcase() {
  try {
    const resp = await fetch('/replays/selection.json');
    if (!resp.ok) return;
    const items = await resp.json();
    if (!Array.isArray(items) || !items.length) return;
    const sel = document.createElement('select');
    sel.className = 'pill';
    sel.style.maxWidth = '300px';
    items.forEach((m, idx) => {
      const opt = document.createElement('option');
      const tag = m.phase === 'final' ? '团队' : '个人';
      opt.value = '/' + m.file;
      opt.textContent = `[${tag}] ${m.id} (${m.score[0]}:${m.score[1]})`;
      if (idx === 0) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.addEventListener('change', async () => {
      const r = await fetch(sel.value);
      if (r.ok) loadMatch(await r.json());
    });
    $('presetGroup').innerHTML = '';
    $('presetGroup').appendChild(sel);
    const first = await fetch('/' + items[0].file);
    if (first.ok) loadMatch(await first.json());
  } catch (err) {
    console.warn('No default replay selection loaded:', err);
  }
}

if (IS_STUDIO) {
  let studioSubPages = [];
  let studioCues = null;
  let studioElapsed = 0;
  let v3BroadcastCfg = null;
  let v3DemoSpec = null;
  const demoGroup = new THREE.Group();
  demoGroup.visible = false;
  scene.add(demoGroup);

  const easeOut3 = (x) => { const c = clamp(x, 0, 1); return 1 - Math.pow(1 - c, 3); };
  const easeInOut3 = (x) => { const c = clamp(x, 0, 1); return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2; };
  const winEase = (p, a, b) => easeOut3((p - a) / Math.max(1e-4, b - a));

  function clearTransientFx() {
    while (activeBursts.length) {
      const b = activeBursts.pop();
      scene.remove(b.ring, b.flare, b.pts);
      b.ring.geometry.dispose();
      b.pts.geometry.dispose();
    }
    if (confettiMesh) confettiMesh.visible = false;
  }

  function clearDemoGroup() {
    clearTransientFx();
    while (demoGroup.children.length) {
      const ch = demoGroup.children[0];
      demoGroup.remove(ch);
      ch.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) {
          if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose());
          else o.material.dispose();
        }
      });
    }
  }

  function setMatchVis(vis) {
    if (ballMesh) ballMesh.visible = vis;
    if (ballShadow) ballShadow.visible = vis;
    if (ballRing) ballRing.visible = vis;
    if (heightLine) heightLine.visible = vis;
    if (trailMesh) trailMesh.visible = vis;
    for (const p of players3D) {
      p.grp.visible = vis;
      p.glow.visible = vis;
      p.sprite.visible = vis;
      p.blockShield.visible = vis;
    }
  }

  function setStageMode(mode) {
    document.body.classList.remove('v3-broadcast', 'v3-demo3d');
    const ov = $('v3OverlayCanvas');
    const ctx = ov.getContext('2d');
    ctx.clearRect(0, 0, ov.width, ov.height);
    $('v3FreezePill').classList.remove('show');
    if (mode === 'broadcast') {
      document.body.classList.add('v3-broadcast');
      ov.width = 1388; ov.height = 781;
      resizeTo(1388, 781);
      demoGroup.visible = false;
      setMatchVis(true);
    } else if (mode === 'demo3d') {
      document.body.classList.add('v3-demo3d');
      ov.width = 1920; ov.height = 1080;
      resizeTo(1920, 1080);
      demoGroup.visible = true;
      setMatchVis(false);
    } else {
      ov.width = 1920; ov.height = 1080;
      resizeTo(1920, 1080);
      demoGroup.visible = false;
      setMatchVis(true);
    }
  }

  function renderTopRail(rail) {
    if (!rail) return;
    $('v3RailPhase').textContent = rail.phase || '赛场直击';
    $('v3RailTag').textContent = rail.tag || '';
    const total = Math.max(2, Number(rail.total || 10));
    const idx = clamp(Number(rail.index || 0), 0, total - 1);
    $('v3RailFill').style.width = `${((idx / (total - 1)) * 100).toFixed(1)}%`;
    $('v3RailNodes').innerHTML = Array.from({ length: total }, (_, i) => {
      const cls = i < idx ? 'done' : (i === idx ? 'cur' : '');
      return `<span class="v3-rail-node ${cls}"></span>`;
    }).join('');
  }

  function projectToOverlay(wx, wy, wz, ovW, ovH) {
    const v = new THREE.Vector3(wx, wy, wz).project(camera);
    if (v.z > 1.0) return null;
    return { x: (v.x * 0.5 + 0.5) * ovW, y: (-v.y * 0.5 + 0.5) * ovH };
  }

  function drawCalloutTag(ctx, px, py, text, accent = '#ffcf58', offsetX = 0, offsetY = -48, alpha = 1) {
    if (alpha <= 0.01) return;
    ctx.save();
    ctx.globalAlpha = clamp(alpha, 0, 1);
    ctx.font = '800 22px -apple-system, "PingFang SC", "Noto Sans SC", sans-serif';
    const tw = ctx.measureText(text).width;
    const bw = tw + 28, bh = 38;
    const tx = clamp(px + offsetX - bw / 2, 28, ctx.canvas.width - bw - 28);
    const ty = clamp(py + offsetY - bh / 2, 224, ctx.canvas.height - 238);
    // Leader line
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(tx + bw / 2, ty + (ty < py ? bh : 0));
    ctx.stroke();
    // Anchor dot
    ctx.fillStyle = accent;
    ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2); ctx.fill();
    // Tag pill
    ctx.fillStyle = 'rgba(8, 14, 28, 0.90)';
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.roundRect(tx, ty, bw, bh, 10); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, tx + bw / 2, ty + bh / 2 + 1);
    ctx.restore();
  }

  function drawSpotlightRing(ctx, px, py, metric, alpha = 1) {
    if (alpha <= 0.01) return;
    const a = clamp(alpha, 0, 1);
    ctx.save();
    ctx.globalAlpha = a;
    const r = 46 + (1 - a) * 24;
    // Outer dark contrast halo
    ctx.strokeStyle = 'rgba(6, 10, 20, 0.85)';
    ctx.lineWidth = 9;
    ctx.beginPath(); ctx.arc(px, py, r, 0, Math.PI * 2); ctx.stroke();
    // Bright golden ring
    ctx.strokeStyle = '#ffcf58';
    ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(px, py, r, 0, Math.PI * 2); ctx.stroke();
    // Leader arrow pointing toward spotlight
    const dirX = px < ctx.canvas.width * 0.5 ? 1 : -1;
    const dirY = py > ctx.canvas.height * 0.55 ? -1 : 1;
    const sx = px + dirX * 145, sy = py + dirY * 95;
    const ex = px + dirX * (r + 10), ey = py + dirY * (r + 6);
    ctx.strokeStyle = '#ffcf58';
    ctx.lineWidth = 4.5;
    ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
    const ang = Math.atan2(ey - sy, ex - sx);
    ctx.fillStyle = '#ffcf58';
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - 16 * Math.cos(ang - 0.42), ey - 16 * Math.sin(ang - 0.42));
    ctx.lineTo(ex - 16 * Math.cos(ang + 0.42), ey - 16 * Math.sin(ang + 0.42));
    ctx.closePath(); ctx.fill();
    if (metric) {
      ctx.font = '900 24px -apple-system, "PingFang SC", sans-serif';
      const tw = ctx.measureText(metric).width;
      const bw = tw + 30, bh = 42;
      const bx = clamp(sx - bw / 2, 20, ctx.canvas.width - bw - 20);
      const by = clamp(sy + (dirY > 0 ? 8 : -bh - 8), 96, ctx.canvas.height - bh - 24);
      ctx.fillStyle = 'rgba(8, 13, 25, 0.94)';
      ctx.strokeStyle = '#ffcf58';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.roundRect(bx, by, bw, bh, 11); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#ffcf58';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(metric, bx + bw / 2, by + bh / 2 + 1);
    }
    ctx.restore();
  }

  function updateSubtitleAt(tSec) {
    const subWrap = $('studioSubWrap');
    if (studioCues && studioCues.length) {
      let active = null;
      for (const c of studioCues) {
        if (tSec >= c.t0 && tSec <= c.t1) { active = c; break; }
      }
      if (!active) {
        subWrap.classList.remove('show');
        return;
      }
      subWrap.classList.add('show');
      const sp = $('studioSubSp');
      if (active.speakerBadge) {
        sp.classList.remove('hidden');
        sp.textContent = active.speakerBadge;
        sp.style.background = active.speakerBg || '#2563eb';
        sp.style.color = active.speakerFg || '#ffffff';
      } else {
        sp.classList.add('hidden');
      }
      $('studioSubTxt').textContent = active.text || '';
      return;
    }
    if (studioSubPages.length > 1) {
      let chosen = studioSubPages[studioSubPages.length - 1].text;
      for (const pg of studioSubPages) {
        if (tSec < pg.t1) { chosen = pg.text; break; }
      }
      const el = $('studioSubTxt');
      if (el && el.textContent !== chosen) el.textContent = chosen;
    }
  }

  function makeDemoPawn(hexColor, facingDir = 1) {
    const c = new THREE.Color(hexColor);
    const grp = new THREE.Group();
    const body = new THREE.Mesh(
      buildAthleteBodyGeo(),
      new THREE.MeshPhysicalMaterial({ color: c, roughness: 0.28, metalness: 0.06, clearcoat: 1.0, clearcoatRoughness: 0.14 })
    );
    body.castShadow = true; body.receiveShadow = true;
    grp.add(body);
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(0.56, 0.036, 10, 48),
      new THREE.MeshStandardMaterial({ color: 0x000000, emissive: c, emissiveIntensity: 2.6 })
    );
    ring.rotation.x = Math.PI / 2; ring.position.y = 0.72;
    grp.add(ring);
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const pupMat = new THREE.MeshBasicMaterial({ color: 0x0f172a });
    for (const ez of [-0.18, 0.18]) {
      const eye = new THREE.Mesh(new THREE.SphereGeometry(0.11, 14, 12), eyeMat);
      eye.position.set(facingDir * 0.44, 0.98, ez);
      const pup = new THREE.Mesh(new THREE.SphereGeometry(0.055, 10, 8), pupMat);
      pup.position.set(facingDir * 0.52, 0.98, ez);
      grp.add(eye, pup);
    }
    const gRing = new THREE.Mesh(
      new THREE.PlaneGeometry(1.9, 1.9),
      new THREE.MeshBasicMaterial({ map: glowRingTex, color: c, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.85 })
    );
    gRing.rotation.x = -Math.PI / 2; gRing.position.y = 0.015;
    demoGroup.add(grp, gRing);
    return { grp, gRing, ring, color: c };
  }

  function makeDemoBall() {
    const m = new THREE.Mesh(
      new THREE.SphereGeometry(BALL_R * 1.08, 36, 24),
      new THREE.MeshStandardMaterial({ map: buildVolleyballTexture(), roughness: 0.32, emissive: 0xff9f1c, emissiveIntensity: 0.45 })
    );
    m.castShadow = true;
    const sh = new THREE.Mesh(
      new THREE.CircleGeometry(BALL_R * 1.5, 32),
      new THREE.MeshBasicMaterial({ map: radialTex(64, [[0, 'rgba(0,0,0,0.65)'], [1, 'rgba(0,0,0,0)']]), transparent: true, depthWrite: false })
    );
    sh.rotation.x = -Math.PI / 2; sh.position.y = 0.01;
    const tether = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 1, 0)]),
      new THREE.LineBasicMaterial({ color: 0xffcf58, transparent: true, opacity: 0.55 })
    );
    demoGroup.add(m, sh, tether);
    return { mesh: m, shadow: sh, tether };
  }

  function addArcTube(pts, hexColor, radius = 0.06, opacity = 0.88) {
    const curve = new THREE.CatmullRomCurve3(pts);
    const geo = new THREE.TubeGeometry(curve, 64, radius, 12, false);
    const mat = new THREE.MeshStandardMaterial({
      color: hexColor, emissive: hexColor, emissiveIntensity: 1.5,
      transparent: true, opacity, roughness: 0.2,
    });
    const mesh = new THREE.Mesh(geo, mat);
    demoGroup.add(mesh);
    return { curve, mesh, mat };
  }

  function addFloorRing(wx, wz, rIn, rOut, hexColor, opacity = 0.85) {
    const mesh = new THREE.Mesh(
      new THREE.RingGeometry(rIn, rOut, 48),
      new THREE.MeshBasicMaterial({ color: hexColor, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false })
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(wx, 0.024, wz);
    demoGroup.add(mesh);
    return mesh;
  }

  let demoObjs = {};
  function buildDemo3DScene(spec) {
    clearDemoGroup();
    demoObjs = {};
    const kind = spec.preset || 'court_physics';
    if (kind === 'miss_underfoot') {
      // Cold open: MiniMax jumping to 1.76m while ball passes underneath at 0.65m!
      demoObjs.p1 = makeDemoPawn('#fb7185', 1);
      demoObjs.p2 = makeDemoPawn('#f97316', 1);
      demoObjs.ball = makeDemoBall();
      const arcPts = [];
      for (let i = 0; i <= 32; i++) {
        const u = i / 32;
        const x = lerp(5.2, -7.2, u);
        // Passes over net (x=0, u=0.42) at y~2.28m, then drops to EXACT 0.65m right under MiniMax at x=-3.6 (u=0.71)!
        const y = u < 0.42
          ? lerp(2.5, 2.28, u / 0.42) + Math.sin((u / 0.42) * Math.PI) * 0.45
          : lerp(2.28, 0.24, Math.pow((u - 0.42) / 0.58, 0.85));
        arcPts.push(new THREE.Vector3(x, Math.max(0.24, y), lerp(-0.5, 0.12, u)));
      }
      demoObjs.arc = addArcTube(arcPts, 0xffcf58, 0.055, 0.88);
      demoObjs.jumpRing = addFloorRing(-3.6, 0.05, 0.72, 0.92, 0x38bdf8, 0.85);
      demoObjs.jumpCol = new THREE.Mesh(
        new THREE.CylinderGeometry(0.04, 0.04, 1.76, 12),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.75 })
      );
      demoObjs.jumpCol.position.set(-3.6, 0.88, 0.05);
      demoGroup.add(demoObjs.jumpCol);
    } else if (kind === 'court_physics') {
      // 16m x 8m court outline beams + 2.15m net highlight + wind ribbons + no-wind vs wind 3D trajectories!
      const beamMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x38bdf8, emissiveIntensity: 1.8, transparent: true, opacity: 0.85 });
      const bLen = new THREE.Mesh(new THREE.BoxGeometry(16.06, 0.06, 0.12), beamMat);
      bLen.position.set(0, 0.04, 4.02);
      const bWid = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.06, 8.06), beamMat);
      bWid.position.set(-8.02, 0.04, 0);
      const netBar = new THREE.Mesh(
        new THREE.BoxGeometry(0.10, 0.10, 8.15),
        new THREE.MeshStandardMaterial({ color: 0xffcf58, emissive: 0xffcf58, emissiveIntensity: 2.4 })
      );
      netBar.position.set(0, 2.15, 0);
      demoGroup.add(bLen, bWid, netBar);
      demoObjs.ball = makeDemoBall();
      const noWind = [], withWind = [];
      for (let i = 0; i <= 32; i++) {
        const u = i / 32;
        const y = 1.2 + 4.0 * Math.sin(u * Math.PI) - u * 0.95;
        noWind.push(new THREE.Vector3(lerp(-5.6, 5.1, u), Math.max(0.24, y), lerp(0.5, 0.5, u)));
        withWind.push(new THREE.Vector3(lerp(-5.6, 6.4, u) + u * u * 0.6, Math.max(0.24, y), lerp(0.5, -2.1, u)));
      }
      demoObjs.noWind = addArcTube(noWind, 0x64748b, 0.045, 0.50);
      demoObjs.withWind = addArcTube(withWind, 0xffcf58, 0.065, 0.92);
      demoObjs.target = addFloorRing(7.0, -2.1, 0.42, 0.72, 0xffcf58, 0.92);
      // 3D Wind ribbons floating at y=2.6
      demoObjs.winds = [];
      for (let k = 0; k < 5; k++) {
        const wMesh = new THREE.Mesh(
          new THREE.BoxGeometry(2.6, 0.05, 0.09),
          new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.62 })
        );
        wMesh.position.set(-4 + k * 2.2, 2.3 + (k % 2) * 0.55, -2.4 + k * 1.15);
        wMesh.rotation.y = 0.36;
        demoGroup.add(wMesh);
        demoObjs.winds.push(wMesh);
      }
    } else if (kind === 'combo_spike') {
      // 3-touch combo spike +22% turbo boost in real 3D!
      demoObjs.pA = makeDemoPawn('#38bdf8', 1);
      demoObjs.pB = makeDemoPawn('#0ea5e9', 1);
      demoObjs.pOpp = makeDemoPawn('#ef4444', -1);
      demoObjs.ball = makeDemoBall();
      const passPts = [], spikePts = [];
      for (let i = 0; i <= 24; i++) {
        const u = i / 24;
        passPts.push(new THREE.Vector3(lerp(-5.8, -1.5, u), 0.9 + Math.sin(u * Math.PI) * 3.1 + u * 1.5, lerp(1.6, -0.7, u)));
      }
      for (let i = 0; i <= 24; i++) {
        const u = i / 24;
        spikePts.push(new THREE.Vector3(lerp(-1.5, 6.6, u), lerp(2.85, 0.25, Math.pow(u, 1.18)), lerp(-0.7, 2.5, u)));
      }
      demoObjs.passArc = addArcTube(passPts, 0x38bdf8, 0.055, 0.85);
      demoObjs.spikeArc = addArcTube(spikePts, 0xf97316, 0.085, 0.96);
      demoObjs.hitRing = addFloorRing(6.6, 2.5, 0.38, 0.72, 0xf97316, 0.92);
      demoObjs.burstFired = false;
    } else if (kind === 'y_lanes_block') {
      // Phase 1: Grok's actual 3x3 nine-grid (X: 0-3.2/3.2-5.6/5.6-8 x Y: 3 rows) on 3D sand!
      // Phase 2: Morphs into Neon's 8 equal-width Y-lanes + 0.58m red net danger zone + 3D off-center deflection out of bounds!
      demoObjs.grokGrid = [];
      const xBounds = [-8.0, -4.8, -2.4, 0.0];
      const zBounds = [-4.0, -1.33, 1.33, 4.0];
      const zIds = [['Z=0 左后', 'Z=4 中后', 'Z=2 左前'], ['Z=7 后中', 'Z=5 中前', 'Z=6 网前中'], ['Z=1 右后', 'Z=4 中后', 'Z=3 右前']];
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          const w = xBounds[c + 1] - xBounds[c] - 0.12;
          const h = zBounds[r + 1] - zBounds[r] - 0.12;
          const cx = (xBounds[c] + xBounds[c + 1]) * 0.5;
          const cz = (zBounds[r] + zBounds[r + 1]) * 0.5;
          const cell = new THREE.Mesh(
            new THREE.PlaneGeometry(w, h),
            new THREE.MeshBasicMaterial({
              color: c === 2 ? 0xf59e0b : (c === 1 ? 0x38bdf8 : 0x64748b),
              transparent: true, opacity: 0.34, side: THREE.DoubleSide, depthWrite: false,
            })
          );
          cell.rotation.x = -Math.PI / 2;
          cell.position.set(cx, 0.025, cz);
          demoGroup.add(cell);
          demoObjs.grokGrid.push({ mesh: cell, cx, cz, label: zIds[r][c], col: c });
        }
      }
      demoObjs.lanes = [];
      for (let l = 0; l < 8; l++) {
        const lane = new THREE.Mesh(
          new THREE.PlaneGeometry(7.8, 0.90),
          new THREE.MeshBasicMaterial({
            color: l % 2 === 0 ? 0x6366f1 : 0x3b82f6,
            transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false,
          })
        );
        lane.rotation.x = -Math.PI / 2;
        lane.position.set(-4.0, 0.028, -3.5 + l * 1.0);
        demoGroup.add(lane);
        demoObjs.lanes.push(lane);
      }
      demoObjs.blockStrip = new THREE.Mesh(
        new THREE.PlaneGeometry(0.62, 8.0),
        new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.blockStrip.rotation.x = -Math.PI / 2;
      demoObjs.blockStrip.position.set(-0.35, 0.035, 0);
      demoGroup.add(demoObjs.blockStrip);
      // Incoming spike -> off-center block -> sideways deflection out of bounds!
      const inPts = [], oobPts = [];
      for (let i = 0; i <= 18; i++) {
        const u = i / 18;
        inPts.push(new THREE.Vector3(lerp(4.8, -0.35, u), 1.6 + Math.sin(u * Math.PI) * 1.6 + u * 0.9, lerp(0.8, 0.25, u)));
        oobPts.push(new THREE.Vector3(lerp(-0.35, -3.4, u), lerp(2.55, 0.24, Math.pow(u, 1.25)), lerp(0.25, 5.15, u)));
      }
      demoObjs.inArc = addArcTube(inPts, 0x38bdf8, 0.05, 0.0);
      demoObjs.oobArc = addArcTube(oobPts, 0xef4444, 0.075, 0.0);
      demoObjs.oobRing = addFloorRing(-3.4, 5.15, 0.35, 0.65, 0xef4444, 0.0);
      demoObjs.neon = makeDemoPawn('#818cf8', 1);
      demoObjs.grok = makeDemoPawn('#f59e0b', 1);
      demoObjs.ball = makeDemoBall();
      demoObjs.oobBurstFired = false;
    } else if (kind === 'astra_serve_2touch') {
      // Astra's 45s rule discovery: serve softly sets to teammate at net X=7.1m -> 2nd-touch +22% spike!
      demoObjs.server = makeDemoPawn('#14b8a6', 1);
      demoObjs.spiker = makeDemoPawn('#10b981', 1);
      demoObjs.opp1 = makeDemoPawn('#64748b', -1);
      demoObjs.opp2 = makeDemoPawn('#475569', -1);
      demoObjs.ball = makeDemoBall();
      const setPts = [], spkPts = [];
      for (let i = 0; i <= 24; i++) {
        const u = i / 24;
        setPts.push(new THREE.Vector3(lerp(-6.2, -0.9, u), 1.05 + Math.sin(u * Math.PI) * 2.85 + u * 2.25, lerp(1.4, -0.6, u)));
        spkPts.push(new THREE.Vector3(lerp(-0.9, 6.8, u), lerp(3.35, 0.25, Math.pow(u, 1.18)), lerp(-0.6, -2.8, u)));
      }
      demoObjs.setArc = addArcTube(setPts, 0x34d399, 0.055, 0.90);
      demoObjs.spkArc = addArcTube(spkPts, 0xffcf58, 0.085, 0.96);
      demoObjs.hitRing = addFloorRing(6.8, -2.8, 0.36, 0.68, 0xffcf58, 0.92);
      demoObjs.burstFired = false;
    } else if (kind === 'neon_ground_wall') {
      // Phase 1: Net jump-block deflects out of bounds (5/16 wins).
      // Phase 2: 4.4m + 2.6m twin ground-defense iron wall absorbs spike & counters (16/16 wins)!
      demoObjs.p1 = makeDemoPawn('#3b82f6', 1);
      demoObjs.p2 = makeDemoPawn('#60a5fa', 1);
      demoObjs.opp = makeDemoPawn('#ef4444', -1);
      demoObjs.ball = makeDemoBall();
      demoObjs.noBlockZone = new THREE.Mesh(
        new THREE.PlaneGeometry(1.4, 7.8),
        new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.36, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.noBlockZone.rotation.x = -Math.PI / 2; demoObjs.noBlockZone.position.set(-0.75, 0.026, 0);
      demoObjs.zoneFront = new THREE.Mesh(
        new THREE.PlaneGeometry(2.1, 7.6),
        new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.zoneFront.rotation.x = -Math.PI / 2; demoObjs.zoneFront.position.set(-3.6, 0.025, 0);
      demoObjs.zoneBack = new THREE.Mesh(
        new THREE.PlaneGeometry(2.4, 7.6),
        new THREE.MeshBasicMaterial({ color: 0x3b82f6, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.zoneBack.rotation.x = -Math.PI / 2; demoObjs.zoneBack.position.set(-5.8, 0.025, 0);
      demoGroup.add(demoObjs.noBlockZone, demoObjs.zoneFront, demoObjs.zoneBack);
      const badIn = [], badOut = [], goodIn = [], goodCnt = [];
      for (let i = 0; i <= 20; i++) {
        const u = i / 20;
        badIn.push(new THREE.Vector3(lerp(4.4, -0.4, u), lerp(3.0, 2.35, u), lerp(0.5, 0.1, u)));
        badOut.push(new THREE.Vector3(lerp(-0.4, -3.2, u), lerp(2.35, 0.24, Math.pow(u, 1.2)), lerp(0.1, 5.2, u)));
        goodIn.push(new THREE.Vector3(lerp(4.4, -3.6, u), lerp(3.1, 0.95, Math.pow(u, 1.1)), lerp(0.5, -0.8, u)));
        goodCnt.push(new THREE.Vector3(lerp(-3.6, 5.8, u), 0.95 + Math.sin(u * Math.PI) * 3.1, lerp(-0.8, 2.2, u)));
      }
      demoObjs.badIn = addArcTube(badIn, 0xf97316, 0.055, 0.85);
      demoObjs.badOut = addArcTube(badOut, 0xef4444, 0.075, 0.92);
      demoObjs.goodIn = addArcTube(goodIn, 0x38bdf8, 0.055, 0.0);
      demoObjs.goodCnt = addArcTube(goodCnt, 0x34d399, 0.08, 0.0);
    } else if (kind === 'opus_lob_26s') {
      // Opus 25.75s timed rainbow lob crossing the net 0.25s before 26.00s buzzer!
      demoObjs.opus = makeDemoPawn('#f59e0b', 1);
      demoObjs.mate = makeDemoPawn('#fb923c', 1);
      demoObjs.opp1 = makeDemoPawn('#38bdf8', -1);
      demoObjs.opp2 = makeDemoPawn('#0284c7', -1);
      demoObjs.ball = makeDemoBall();
      const lobPts = [];
      for (let i = 0; i <= 36; i++) {
        const u = i / 36;
        // High slow rainbow lob: launches x=-4.6, crosses net x=0 at u=0.68 (t=25.75s!), hovers opp half at u=1.0 (t=26.00s!)
        const x = lerp(-4.6, 2.2, u);
        const y = 1.25 + Math.sin(u * Math.PI * 0.86) * 4.35;
        lobPts.push(new THREE.Vector3(x, y, lerp(0.4, -1.2, u)));
      }
      demoObjs.lobArc = addArcTube(lobPts, 0xffcf58, 0.075, 0.92);
      demoObjs.oppHalfGlow = new THREE.Mesh(
        new THREE.PlaneGeometry(7.9, 7.9),
        new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.oppHalfGlow.rotation.x = -Math.PI / 2; demoObjs.oppHalfGlow.position.set(4.0, 0.03, 0);
      demoGroup.add(demoObjs.oppHalfGlow);
    } else if (kind === 'hy4_topspin_fix') {
      // HY4 Half-2 31-min bug fix: red arc overshoots backline X=16m vs emerald calibrated arc diving inside!
      demoObjs.hy4 = makeDemoPawn('#10b981', 1);
      demoObjs.opp = makeDemoPawn('#64748b', -1);
      demoObjs.ball = makeDemoBall();
      const badPts = [], goodPts = [];
      for (let i = 0; i <= 28; i++) {
        const u = i / 28;
        badPts.push(new THREE.Vector3(lerp(-1.2, 9.6, u), 3.25 * (1 - Math.pow(u, 1.35)) + Math.sin(u * Math.PI) * 0.75 + 0.24, lerp(0.4, -1.0, u)));
        goodPts.push(new THREE.Vector3(lerp(-1.2, 6.2, u), 3.25 * (1 - Math.pow(u, 1.15)) + Math.sin(u * Math.PI) * 0.25 + 0.24, lerp(0.4, -1.0, u)));
      }
      demoObjs.badArc = addArcTube(badPts, 0xef4444, 0.065, 0.90);
      demoObjs.goodArc = addArcTube(goodPts, 0x10b981, 0.08, 0.0);
      demoObjs.outRing = addFloorRing(9.6, -1.0, 0.35, 0.68, 0xef4444, 0.90);
      demoObjs.inRing = addFloorRing(6.2, -1.0, 0.35, 0.68, 0x10b981, 0.0);
    } else if (kind === 'astra_oob_lob') {
      // MiniMax's black-box shock: Astra jumps OUTSIDE sideline (Y=8.83 -> z=+4.83) and lobs front dead corner (X=7.26 -> x=-0.74)!
      demoObjs.astra = makeDemoPawn('#10b981', -1);
      demoObjs.mini = makeDemoPawn('#f59e0b', 1);
      demoObjs.opus = makeDemoPawn('#fb923c', 1);
      demoObjs.ball = makeDemoBall();
      const oobLob = [];
      for (let i = 0; i <= 28; i++) {
        const u = i / 28;
        oobLob.push(new THREE.Vector3(lerp(1.4, -0.74, u), 2.85 + Math.sin(u * Math.PI) * 1.9 - Math.pow(u, 1.7) * 2.6, lerp(4.83, 3.45, u)));
      }
      demoObjs.lobArc = addArcTube(oobLob, 0x34d399, 0.075, 0.95);
      demoObjs.oobSpot = addFloorRing(1.4, 4.83, 0.42, 0.72, 0x10b981, 0.92);
      demoObjs.deadSpot = addFloorRing(-0.74, 3.45, 0.38, 0.68, 0xffcf58, 0.96);
    } else if (kind === 'grok_coord_bug') {
      // Grok searching for opponent blocker at x > 5.5 (own half!) while real blockers stand across net at X = 9.2m!
      demoObjs.grok = makeDemoPawn('#f59e0b', 1);
      demoObjs.neon = makeDemoPawn('#3b82f6', 1);
      demoObjs.opp1 = makeDemoPawn('#ef4444', -1);
      demoObjs.opp2 = makeDemoPawn('#dc2626', -1);
      demoObjs.ball = makeDemoBall();
      // Wrong search zone (own half x in [5.5, 8.0] -> world x in [-2.5, 0])
      demoObjs.wrongZone = new THREE.Mesh(
        new THREE.PlaneGeometry(2.4, 7.6),
        new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.36, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.wrongZone.rotation.x = -Math.PI / 2; demoObjs.wrongZone.position.set(-1.25, 0.028, 0);
      // True enemy net zone (x in [8.0, 10.5] -> world x in [0, 2.5])
      demoObjs.rightZone = new THREE.Mesh(
        new THREE.PlaneGeometry(2.5, 7.6),
        new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.rightZone.rotation.x = -Math.PI / 2; demoObjs.rightZone.position.set(1.25, 0.028, 0);
      demoObjs.oppRing = addFloorRing(1.2, 0.8, 0.68, 0.92, 0xef4444, 0.88);
      demoGroup.add(demoObjs.wrongZone, demoObjs.rightZone);
    } else if (kind === 'doubao_diagonal_gap') {
      // Both Team_6 pawns crowd near net leaving huge empty backcourt diagonal -> enemy slams it -> _separate() pulls one pawn back!
      demoObjs.db = makeDemoPawn('#8b5cf6', 1);
      demoObjs.st = makeDemoPawn('#a855f7', 1);
      demoObjs.opp = makeDemoPawn('#ef4444', -1);
      demoObjs.ball = makeDemoBall();
      demoObjs.gapZone = new THREE.Mesh(
        new THREE.PlaneGeometry(4.4, 3.6),
        new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.38, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.gapZone.rotation.x = -Math.PI / 2; demoObjs.gapZone.position.set(-5.5, 0.028, 2.0);
      demoObjs.coverRing = addFloorRing(-5.4, 2.0, 0.85, 1.08, 0x34d399, 0.0);
      demoGroup.add(demoObjs.gapZone);
      const killPts = [];
      for (let i = 0; i <= 24; i++) {
        const u = i / 24;
        killPts.push(new THREE.Vector3(lerp(2.2, -5.5, u), lerp(3.1, 0.25, Math.pow(u, 1.15)), lerp(-2.2, 2.0, u)));
      }
      demoObjs.killArc = addArcTube(killPts, 0xef4444, 0.075, 0.92);
    } else if (kind === 'astra_3touch') {
      // Astra back-row pass -> Kimi set -> Astra net spike to Y=0.07m sideline!
      demoObjs.astra = makeDemoPawn('#10b981', -1);
      demoObjs.kimi = makeDemoPawn('#38bdf8', -1);
      demoObjs.opp1 = makeDemoPawn('#2563eb', 1);
      demoObjs.opp2 = makeDemoPawn('#0284c7', 1);
      demoObjs.ball = makeDemoBall();
      const s1 = [], s2 = [], s3 = [];
      for (let i = 0; i <= 20; i++) {
        const u = i / 20;
        s1.push(new THREE.Vector3(lerp(5.6, 2.2, u), 0.9 + Math.sin(u * Math.PI) * 2.5, lerp(1.5, -1.2, u)));
        s2.push(new THREE.Vector3(lerp(2.2, 1.3, u), 1.4 + Math.sin(u * Math.PI) * 2.3 + u * 1.6, lerp(-1.2, 0.4, u)));
        s3.push(new THREE.Vector3(lerp(1.3, -2.2, u), lerp(3.4, 0.25, Math.pow(u, 1.2)), lerp(0.4, -3.93, u)));
      }
      demoObjs.arc1 = addArcTube(s1, 0x34d399, 0.05, 0.82);
      demoObjs.arc2 = addArcTube(s2, 0x38bdf8, 0.055, 0.88);
      demoObjs.arc3 = addArcTube(s3, 0xffcf58, 0.08, 0.96);
      demoObjs.pin = addFloorRing(-2.2, -3.93, 0.28, 0.56, 0xffcf58, 0.96);
    } else if (kind === 'dive_vs_block') {
      // Left: diving rescue trails & anti-collision spacing halo; Right: Carbon/Haiku twin net block shields!
      demoObjs.b1 = makeDemoPawn('#2563eb', 1);
      demoObjs.b2 = makeDemoPawn('#0284c7', 1);
      demoObjs.r1 = makeDemoPawn('#f59e0b', -1);
      demoObjs.r2 = makeDemoPawn('#fb923c', -1);
      demoObjs.ball = makeDemoBall();
      demoObjs.halo1 = addFloorRing(-4.2, -1.6, 1.15, 1.32, 0x38bdf8, 0.72);
      demoObjs.halo2 = addFloorRing(-4.2, 1.6, 1.15, 1.32, 0x34d399, 0.72);
      demoObjs.shield1 = new THREE.Mesh(
        new THREE.PlaneGeometry(2.6, 2.1),
        new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.42, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false })
      );
      demoObjs.shield1.rotation.y = Math.PI / 2;
      demoObjs.shield1.position.set(0.32, 2.25, -1.4);
      demoObjs.shield2 = demoObjs.shield1.clone();
      demoObjs.shield2.position.set(0.32, 2.25, 1.4);
      demoGroup.add(demoObjs.shield1, demoObjs.shield2);
    } else if (kind === 'heatmap_3d') {
      // Real 8x8 heatmap data extruded as glowing 3D crystal pillars rising off the beach sand!
      demoObjs.pillars = [];
      const sides = [
        { grid: spec.left_grid || [], x0: -7.5, dx: 0.95, colHigh: 0xffcf58, colLow: 0x38bdf8 },
        { grid: spec.right_grid || [], x0: 0.85, dx: 0.95, colHigh: 0xf97316, colLow: 0xa855f7 },
      ];
      for (const sd of sides) {
        for (let r = 0; r < sd.grid.length; r++) {
          const row = sd.grid[r];
          for (let c = 0; c < row.length; c++) {
            const val = clamp(Number(row[c]) || 0, 0, 1);
            if (val < 0.02) continue;
            const maxH = 0.16 + Math.pow(val, 0.82) * 3.4;
            const col = new THREE.Color(sd.colLow).lerp(new THREE.Color(sd.colHigh), Math.min(1, val * 1.45));
            const geo = new THREE.BoxGeometry(0.76, 1.0, 0.76);
            geo.translate(0, 0.5, 0);
            const mat = new THREE.MeshStandardMaterial({
              color: col, emissive: col, emissiveIntensity: 0.36 + val * 0.68,
              transparent: true, opacity: 0.50 + val * 0.44, roughness: 0.28,
            });
            const m = new THREE.Mesh(geo, mat);
            // Map grid columns: col 0 = backline, col 7 = net on left side; mirrored on right side
            const wx = sd.x0 < 0 ? (sd.x0 + c * sd.dx) : (7.5 - c * sd.dx);
            const wz = -3.5 + r * 1.0;
            m.position.set(wx, 0.02, wz);
            m.scale.set(1, 0.01, 1);
            demoGroup.add(m);
            demoObjs.pillars.push({ mesh: m, maxH, delay: (c + r * 0.35) * 0.035 });
          }
        }
      }
    } else if (kind === 'role_split_3d') {
      // Left-Right vs Front-Back dynamic 3D responsibility zones on the sand!
      demoObjs.zoneA = new THREE.Mesh(
        new THREE.PlaneGeometry(7.6, 3.85),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.28, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.zoneA.rotation.x = -Math.PI / 2; demoObjs.zoneA.position.set(-4.0, 0.025, -2.0);
      demoObjs.zoneB = new THREE.Mesh(
        new THREE.PlaneGeometry(7.6, 3.85),
        new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.28, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.zoneB.rotation.x = -Math.PI / 2; demoObjs.zoneB.position.set(-4.0, 0.025, 2.0);
      demoObjs.zoneFront = new THREE.Mesh(
        new THREE.PlaneGeometry(3.6, 7.8),
        new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.28, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.zoneFront.rotation.x = -Math.PI / 2; demoObjs.zoneFront.position.set(2.0, 0.025, 0);
      demoObjs.zoneBack = new THREE.Mesh(
        new THREE.PlaneGeometry(4.0, 7.8),
        new THREE.MeshBasicMaterial({ color: 0xa855f7, transparent: true, opacity: 0.26, side: THREE.DoubleSide, depthWrite: false })
      );
      demoObjs.zoneBack.rotation.x = -Math.PI / 2; demoObjs.zoneBack.position.set(5.9, 0.025, 0);
      demoGroup.add(demoObjs.zoneA, demoObjs.zoneB, demoObjs.zoneFront, demoObjs.zoneBack);
      demoObjs.pL1 = makeDemoPawn('#38bdf8', 1);
      demoObjs.pL2 = makeDemoPawn('#34d399', 1);
      demoObjs.pR1 = makeDemoPawn('#f97316', -1);
      demoObjs.pR2 = makeDemoPawn('#a855f7', -1);
      demoObjs.ball = makeDemoBall();
    }
  }

  function stepDemo3DAt(tSec, dur, dt) {
    const p = clamp(tSec / Math.max(0.5, dur), 0, 1);
    const spec = v3DemoSpec || {};
    const kind = spec.preset || 'court_physics';
    const ov = $('v3OverlayCanvas');
    const ctx = ov.getContext('2d');
    ctx.clearRect(0, 0, ov.width, ov.height);

    // Update dynamic beat pill if spec.pills provided
    if (Array.isArray(spec.pills) && spec.pills.length) {
      let pillTxt = spec.pills[0].text || '';
      for (const pl of spec.pills) {
        if (p >= (pl.at || 0)) pillTxt = pl.text || '';
      }
      $('v3DemoPill').textContent = pillTxt;
    }

    if (kind === 'miss_underfoot') {
      const u = clamp(p * 1.12, 0, 1);
      const bPos = demoObjs.arc.curve.getPoint(u);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      // MiniMax jumps to peak 1.76m right as the ball passes underneath at x=-3.6 (u~0.71, y~0.65m)!
      const jPhase = clamp((u - 0.49) / 0.44, 0, 1);
      const jumpY = Math.sin(jPhase * Math.PI) * 1.76;
      demoObjs.p1.grp.position.set(-3.6, jumpY, 0.05);
      demoObjs.p1.gRing.position.set(-3.6, 0.015, 0.05);
      demoObjs.p2.grp.position.set(-5.8, 0, 2.2);
      demoObjs.p2.gRing.position.set(-5.8, 0.015, 2.2);
      demoObjs.jumpCol.scale.y = Math.max(0.05, jumpY / 1.76);
      demoObjs.jumpCol.position.y = jumpY * 0.5;
      camera.position.set(lerp(-8.2, -4.4, easeInOut3(p)), lerp(4.8, 3.6, easeInOut3(p)), lerp(12.2, 9.6, easeInOut3(p)));
      camera.lookAt(-2.6, 1.35, 0);
      camera.updateMatrixWorld();
      const topPt = projectToOverlay(-3.6, jumpY + 1.35, 0.05, 1920, 1080);
      const ballPt = projectToOverlay(bPos.x, bPos.y, bPos.z, 1920, 1080);
      if (topPt && jumpY > 0.6) drawCalloutTag(ctx, topPt.x, topPt.y, `MiniMax 起跳 ${jumpY.toFixed(2)} m`, '#38bdf8', -190, -18, winEase(p, 0.45, 0.60));
      if (ballPt) drawCalloutTag(ctx, ballPt.x, ballPt.y, `来球高度 ${bPos.y.toFixed(2)} m`, '#ffcf58', 150, 48, winEase(p, 0.48, 0.62));
    } else if (kind === 'court_physics') {
      const u = (p * 1.15) % 1.0;
      const bPos = demoObjs.withWind.curve.getPoint(u);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      demoObjs.winds.forEach((w, idx) => {
        const shift = ((tSec * 2.4 + idx * 1.3) % 12) - 6;
        w.position.x = shift;
      });
      demoObjs.target.scale.setScalar(0.9 + 0.16 * Math.sin(tSec * 4.5));
      const ang = lerp(-0.35, 0.38, easeInOut3(p));
      camera.position.set(Math.sin(ang) * 14.5, lerp(12.2, 8.6, easeInOut3(p)), Math.cos(ang) * 16.5);
      camera.lookAt(0, 1.3, 0);
      camera.updateMatrixWorld();
      const netPt = projectToOverlay(0, 2.25, 0, 1920, 1080);
      const lenPt = projectToOverlay(-6.2, 0.1, 3.9, 1920, 1080);
      const tgtPt = projectToOverlay(7.0, 0.1, -2.1, 1920, 1080);
      if (netPt) drawCalloutTag(ctx, netPt.x, netPt.y, '球网高度 2.15 m', '#ffcf58', 0, -54, winEase(p, 0.06, 0.22));
      if (lenPt) drawCalloutTag(ctx, lenPt.x, lenPt.y, '球场 16 m × 8 m', '#38bdf8', -40, -68, winEase(p, 0.12, 0.28));
      if (tgtPt) drawCalloutTag(ctx, tgtPt.x, tgtPt.y, '风速 + 阻力偏移落点', '#ffcf58', -80, -64, winEase(p, 0.45, 0.65));
    } else if (kind === 'combo_spike') {
      const split = Number(spec.split_frac ?? 0.52);
      let bPos;
      if (p < split) {
        const u = clamp(p / split, 0, 1);
        bPos = demoObjs.passArc.curve.getPoint(u);
        demoObjs.pA.grp.position.set(-5.8, 0, 1.6);
        demoObjs.pB.grp.position.set(lerp(-3.4, -1.5, easeOut3(u)), u > 0.72 ? Math.sin(((u - 0.72) / 0.28) * Math.PI * 0.5) * 1.45 : 0, lerp(0.5, -0.7, easeOut3(u)));
      } else {
        const u = clamp((p - split) / (1 - split), 0, 1);
        bPos = demoObjs.spikeArc.curve.getPoint(u);
        demoObjs.pA.grp.position.set(-5.8, 0, 1.6);
        demoObjs.pB.grp.position.set(-1.5, Math.max(0, 1.45 * (1 - u * 1.6)), -0.7);
        if (!demoObjs.burstFired && u > 0.04) {
          demoObjs.burstFired = true;
          spawnBurst(-1.5, 2.85, -0.7, '#f97316', 1.5);
        }
      }
      demoObjs.pA.gRing.position.set(demoObjs.pA.grp.position.x, 0.015, demoObjs.pA.grp.position.z);
      demoObjs.pB.gRing.position.set(demoObjs.pB.grp.position.x, 0.015, demoObjs.pB.grp.position.z);
      demoObjs.pOpp.grp.position.set(lerp(4.2, 5.4, p), 0, lerp(0.2, 1.8, p));
      demoObjs.pOpp.gRing.position.set(demoObjs.pOpp.grp.position.x, 0.015, demoObjs.pOpp.grp.position.z);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      camera.position.set(lerp(-3.5, 3.2, easeInOut3(p)), lerp(8.8, 7.6, easeInOut3(p)), lerp(15.2, 13.8, easeInOut3(p)));
      camera.lookAt(lerp(-1.5, 2.2, easeInOut3(p)), 1.6, 0.3);
      camera.updateMatrixWorld();
      const setPt = projectToOverlay(-3.6, 3.6, 0.5, 1920, 1080);
      const spkPt = projectToOverlay(2.2, 2.2, 0.8, 1920, 1080);
      if (setPt) drawCalloutTag(ctx, setPt.x, setPt.y, '队友垫传 / 二传', '#38bdf8', -40, -45, winEase(p, 0.08, 0.25));
      if (spkPt) drawCalloutTag(ctx, spkPt.x, spkPt.y, '配合扣杀 · 球速 +22%', '#f97316', 40, -55, winEase(p, 0.54, 0.70));
    } else if (kind === 'y_lanes_block') {
      // Phase 1 (0..split): Grok's actual 3x3 Nine-Grid (Z=0..7) on 3D sand!
      // Phase 2 (split..1.0): Morphs into Neon's 8 Y-lanes + 0.58m red danger zone + off-center block deflection OOB!
      const split = Number(spec.split_frac ?? 0.44);
      const deflAt = Number(spec.defl_frac ?? 0.72);
      const pGrok = p < split ? 1.0 : clamp(1 - (p - split) / 0.08, 0, 1);
      const pNeon = p < split ? 0.0 : clamp((p - split) / 0.10, 0, 1);
      const activeCell = Math.floor(clamp(p / split, 0, 0.999) * 9);
      demoObjs.grokGrid.forEach((gc, idx) => {
        gc.mesh.material.opacity = pGrok * (idx === activeCell ? 0.68 : 0.22);
      });
      const activeLane = Math.floor(clamp((p - split) / (1 - split), 0, 0.999) * 8);
      demoObjs.lanes.forEach((ln, idx) => {
        ln.material.opacity = pNeon * (idx === activeLane ? 0.56 : 0.16);
      });
      demoObjs.blockStrip.material.opacity = pNeon * (0.42 + 0.18 * Math.sin(tSec * 6));
      demoObjs.inArc.mesh.material.opacity = pNeon * 0.85;
      const pDefl = clamp((p - deflAt) / Math.max(0.12, 0.96 - deflAt), 0, 1);
      demoObjs.oobArc.mesh.material.opacity = pDefl > 0.02 ? 0.92 : 0.0;
      demoObjs.oobRing.material.opacity = pDefl > 0.55 ? 0.92 : 0.0;

      if (p < split) {
        const gc = demoObjs.grokGrid[activeCell];
        demoObjs.grok.grp.position.set(gc.cx, 0, gc.cz);
        demoObjs.grok.gRing.position.set(gc.cx, 0.015, gc.cz);
        demoObjs.neon.grp.position.set(-6.0, 0, 2.2);
        demoObjs.neon.gRing.position.set(-6.0, 0.015, 2.2);
        demoObjs.ball.mesh.position.set(gc.cx, 2.2 + Math.sin(tSec * 4) * 0.4, gc.cz);
        demoObjs.ball.shadow.position.set(gc.cx, 0.01, gc.cz);
        demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(gc.cx, 0.02, gc.cz), demoObjs.ball.mesh.position]);
      } else {
        const uN = clamp((p - split) / (1 - split), 0, 1);
        demoObjs.neon.grp.position.set(lerp(-5.6, -2.6, easeOut3(uN)), 0, lerp(1.8, -1.2, easeOut3(uN)));
        demoObjs.neon.gRing.position.set(demoObjs.neon.grp.position.x, 0.015, demoObjs.neon.grp.position.z);
        const gJump = Math.sin(clamp((p - (deflAt - 0.12)) / 0.24, 0, 1) * Math.PI) * 1.45;
        demoObjs.grok.grp.position.set(-0.45, gJump, -0.45);
        demoObjs.grok.gRing.position.set(-0.45, 0.015, -0.45);
        let bPos;
        if (p < deflAt) {
          bPos = demoObjs.inArc.curve.getPoint(clamp((p - split) / Math.max(0.08, deflAt - split), 0, 1));
        } else {
          const du = pDefl;
          bPos = demoObjs.oobArc.curve.getPoint(du);
          if (!demoObjs.oobBurstFired && du > 0.04) {
            demoObjs.oobBurstFired = true;
            spawnBurst(-0.35, 2.55, 0.25, '#ef4444', 1.45);
          }
        }
        demoObjs.ball.mesh.position.copy(bPos);
        demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
        demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      }
      camera.position.set(lerp(-5.2, -1.6, easeInOut3(p)), lerp(14.0, 9.6, easeInOut3(p)), lerp(13.6, 12.2, easeInOut3(p)));
      camera.lookAt(-2.6, 0.9, 0.3);
      camera.updateMatrixWorld();
      if (p < split) {
        const gc = demoObjs.grokGrid[activeCell];
        const cellPt = projectToOverlay(gc.cx, 0.15, gc.cz, 1920, 1080);
        if (cellPt) drawCalloutTag(ctx, cellPt.x, cellPt.y, `Grok 3×3 九宫格 · ${gc.label}`, '#f59e0b', -60, -54, winEase(p, 0.04, 0.14));
      } else {
        const lanePt = projectToOverlay(-4.8, 0.1, -3.5 + activeLane, 1920, 1080);
        const oobPt = projectToOverlay(-2.4, 1.0, 4.2, 1920, 1080);
        if (lanePt) drawCalloutTag(ctx, lanePt.x, lanePt.y, `Neon 8 条 Y 通道 · 槽位 ${activeLane} (步长 0.9m)`, '#818cf8', -110, -54, winEase(p, split + 0.02, split + 0.10));
        if (oobPt) drawCalloutTag(ctx, oobPt.x, oobPt.y, '|dy| > 0.58 m 拦网打手飞出界！', '#ef4444', 60, -48, winEase(p, deflAt, deflAt + 0.08));
      }
    } else if (kind === 'astra_serve_2touch') {
      const split = 0.50;
      let bPos;
      if (p < split) {
        const u = clamp(p / split, 0, 1);
        bPos = demoObjs.setArc.curve.getPoint(u);
        demoObjs.server.grp.position.set(-6.2, 0, 1.4);
        demoObjs.spiker.grp.position.set(lerp(-2.8, -0.9, easeOut3(u)), u > 0.72 ? ((u - 0.72) / 0.28) * 1.55 : 0, lerp(0.2, -0.6, easeOut3(u)));
      } else {
        const u = clamp((p - split) / (1 - split), 0, 1);
        bPos = demoObjs.spkArc.curve.getPoint(u);
        demoObjs.server.grp.position.set(-6.2, 0, 1.4);
        demoObjs.spiker.grp.position.set(-0.9, Math.max(0, 1.55 * (1 - u * 1.5)), -0.6);
        if (!demoObjs.burstFired && u > 0.04) {
          demoObjs.burstFired = true;
          spawnBurst(-0.9, 3.35, -0.6, '#ffcf58', 1.6);
        }
      }
      demoObjs.server.gRing.position.set(-6.2, 0.015, 1.4);
      demoObjs.spiker.gRing.position.set(demoObjs.spiker.grp.position.x, 0.015, demoObjs.spiker.grp.position.z);
      demoObjs.opp1.grp.position.set(4.2, 0, 1.2); demoObjs.opp1.gRing.position.set(4.2, 0.015, 1.2);
      demoObjs.opp2.grp.position.set(5.4, 0, -0.4); demoObjs.opp2.gRing.position.set(5.4, 0.015, -0.4);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      camera.position.set(lerp(-4.5, 2.5, easeInOut3(p)), lerp(9.4, 8.2, easeInOut3(p)), lerp(15.2, 14.0, easeInOut3(p)));
      camera.lookAt(lerp(-1.8, 2.0, easeInOut3(p)), 1.6, -0.5);
      camera.updateMatrixWorld();
      const sPt = projectToOverlay(-3.8, 3.6, 0.4, 1920, 1080);
      const kPt = projectToOverlay(2.8, 2.2, -1.6, 1920, 1080);
      if (sPt) drawCalloutTag(ctx, sPt.x, sPt.y, '发球不过网！先轻高传喂网前 X = 7.1 m', '#34d399', -60, -45, winEase(p, 0.08, 0.24));
      if (kPt) drawCalloutTag(ctx, kPt.x, kPt.y, '2 触直接暴扣 · 白嫖 +22% 配合加速！', '#ffcf58', 40, -52, winEase(p, 0.54, 0.70));
    } else if (kind === 'neon_ground_wall') {
      const split = Number(spec.split_frac ?? 0.48);
      const inPhase2 = p >= split;
      demoObjs.badIn.mesh.material.opacity = inPhase2 ? 0.0 : 0.85;
      demoObjs.badOut.mesh.material.opacity = inPhase2 ? 0.0 : 0.92;
      demoObjs.goodIn.mesh.material.opacity = inPhase2 ? 0.85 : 0.0;
      demoObjs.goodCnt.mesh.material.opacity = inPhase2 ? 0.92 : 0.0;
      demoObjs.zoneFront.material.opacity = inPhase2 ? 0.34 : 0.0;
      demoObjs.zoneBack.material.opacity = inPhase2 ? 0.32 : 0.0;
      demoObjs.noBlockZone.material.opacity = inPhase2 ? 0.30 : 0.16;
      demoObjs.opp.grp.position.set(4.4, 0, 0.5); demoObjs.opp.gRing.position.set(4.4, 0.015, 0.5);
      let bPos;
      if (!inPhase2) {
        const u = clamp(p / split, 0, 1);
        const jY = Math.sin(clamp((u - 0.18) / 0.52, 0, 1) * Math.PI) * 1.45;
        demoObjs.p1.grp.position.set(-0.55, jY, -0.55);
        demoObjs.p2.grp.position.set(-5.0, 0, 1.5);
        bPos = u < 0.45 ? demoObjs.badIn.curve.getPoint(u / 0.45) : demoObjs.badOut.curve.getPoint((u - 0.45) / 0.55);
      } else {
        const u = clamp((p - split) / (1 - split), 0, 1);
        demoObjs.p1.grp.position.set(-3.6, 0, -0.8);
        demoObjs.p2.grp.position.set(-5.8, 0, 1.4);
        bPos = u < 0.44 ? demoObjs.goodIn.curve.getPoint(u / 0.44) : demoObjs.goodCnt.curve.getPoint((u - 0.44) / 0.56);
      }
      demoObjs.p1.gRing.position.set(demoObjs.p1.grp.position.x, 0.015, demoObjs.p1.grp.position.z);
      demoObjs.p2.gRing.position.set(demoObjs.p2.grp.position.x, 0.015, demoObjs.p2.grp.position.z);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      camera.position.set(lerp(-3.2, -1.4, easeInOut3(p)), lerp(10.8, 12.6, easeInOut3(p)), lerp(14.8, 14.0, easeInOut3(p)));
      camera.lookAt(-1.6, 1.0, 0.4);
      camera.updateMatrixWorld();
      if (!inPhase2) {
        const bp = projectToOverlay(-2.2, 1.2, 3.8, 1920, 1080);
        if (bp) drawCalloutTag(ctx, bp.x, bp.y, '旧版跳拦：打手出界 · 仅 5 / 16 胜', '#ef4444', 50, -45, winEase(p, 0.16, 0.30));
      } else {
        const fp = projectToOverlay(-3.6, 1.5, -0.8, 1920, 1080);
        const bp = projectToOverlay(-5.8, 1.3, 1.4, 1920, 1080);
        if (fp) drawCalloutTag(ctx, fp.x, fp.y, '前中防反 X = 4.4 m', '#34d399', -40, -56, winEase(p, 0.52, 0.64));
        if (bp) drawCalloutTag(ctx, bp.x, bp.y, '后排兜底 X = 2.6 m · 16 / 16 全胜！', '#38bdf8', -60, 48, winEase(p, 0.60, 0.72));
      }
    } else if (kind === 'opus_lob_26s') {
      const u = clamp(p * 1.04, 0, 1);
      const bPos = demoObjs.lobArc.curve.getPoint(u);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      demoObjs.opus.grp.position.set(-4.6, 0, 0.4); demoObjs.opus.gRing.position.set(-4.6, 0.015, 0.4);
      demoObjs.mate.grp.position.set(-2.6, 0, -2.0); demoObjs.mate.gRing.position.set(-2.6, 0.015, -2.0);
      demoObjs.opp1.grp.position.set(lerp(4.4, 2.8, u), 0, lerp(-0.5, -1.2, u)); demoObjs.opp1.gRing.position.set(demoObjs.opp1.grp.position.x, 0.015, demoObjs.opp1.grp.position.z);
      demoObjs.opp2.grp.position.set(5.4, 0, 1.6); demoObjs.opp2.gRing.position.set(5.4, 0.015, 1.6);
      const simClock = Math.min(26.00, 24.20 + u * 2.02);
      const buzzer = simClock >= 25.99;
      demoObjs.oppHalfGlow.material.opacity = buzzer ? 0.34 : 0.0;
      camera.position.set(lerp(-3.5, 2.2, easeInOut3(p)), lerp(9.4, 8.6, easeInOut3(p)), lerp(15.8, 14.5, easeInOut3(p)));
      camera.lookAt(lerp(-1.2, 1.2, easeInOut3(p)), 2.2, -0.3);
      camera.updateMatrixWorld();
      // Draw bold live 26.00s stadium stopwatch card at top-right!
      ctx.save();
      const cw = 300, ch = 92, cx = 1560, cy = 128;
      ctx.fillStyle = buzzer ? 'rgba(127,29,29,0.94)' : 'rgba(8,14,28,0.92)';
      ctx.strokeStyle = buzzer ? '#ef4444' : '#ffcf58';
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.roundRect(cx, cy, cw, ch, 16); ctx.fill(); ctx.stroke();
      ctx.fillStyle = buzzer ? '#fecaca' : '#94a3b8';
      ctx.font = '800 18px "PingFang SC",sans-serif';
      ctx.fillText(buzzer ? '回合超时哨响！' : '回合计时器（上限 26.00s）', cx + 24, cy + 30);
      ctx.fillStyle = buzzer ? '#ffffff' : '#ffcf58';
      ctx.font = '900 42px "SF Mono",ui-monospace,monospace';
      ctx.fillText(`${simClock.toFixed(2)} s`, cx + 24, cy + 76);
      ctx.restore();
      const netPt = projectToOverlay(0, 4.1, -0.5, 1920, 1080);
      const oppPt = projectToOverlay(2.2, 2.5, -1.2, 1920, 1080);
      if (netPt) drawCalloutTag(ctx, netPt.x, netPt.y, 't = 25.75 s 压哨过网！', '#ffcf58', -50, -40, winEase(p, 0.56, 0.68));
      if (oppPt && buzzer) drawCalloutTag(ctx, oppPt.x, oppPt.y, '26.00 s 球在对手半场 → 对手直接丢分！', '#ef4444', 60, -40, 1.0);
    } else if (kind === 'hy4_topspin_fix') {
      const split = Number(spec.split_frac ?? 0.48);
      const fixed = p >= split;
      demoObjs.badArc.mesh.material.opacity = fixed ? 0.22 : 0.92;
      demoObjs.outRing.material.opacity = fixed ? 0.24 : 0.92;
      demoObjs.goodArc.mesh.material.opacity = fixed ? 0.96 : 0.0;
      demoObjs.inRing.material.opacity = fixed ? 0.96 : 0.0;
      const u = fixed ? clamp((p - split) / (1 - split), 0, 1) : clamp(p / split, 0, 1);
      const jY = Math.sin(clamp(u / 0.35, 0, 1) * Math.PI) * 1.45;
      demoObjs.hy4.grp.position.set(-1.2, jY, 0.4); demoObjs.hy4.gRing.position.set(-1.2, 0.015, 0.4);
      demoObjs.opp.grp.position.set(4.5, 0, 1.2); demoObjs.opp.gRing.position.set(4.5, 0.015, 1.2);
      const bPos = (fixed ? demoObjs.goodArc : demoObjs.badArc).curve.getPoint(u);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      camera.position.set(lerp(1.5, 4.2, easeInOut3(p)), lerp(9.2, 8.2, easeInOut3(p)), lerp(15.6, 14.2, easeInOut3(p)));
      camera.lookAt(3.6, 1.2, -0.4);
      camera.updateMatrixWorld();
      const outPt = projectToOverlay(9.2, 0.3, -1.0, 1920, 1080);
      const inPt = projectToOverlay(6.2, 0.3, -1.0, 1920, 1080);
      if (outPt && !fixed) drawCalloutTag(ctx, outPt.x, outPt.y, '修复前：上旋乘两遍 → 飘出底线！', '#ef4444', -90, -56, winEase(p, 0.16, 0.30));
      if (inPt && fixed) drawCalloutTag(ctx, inPt.x, inPt.y, '修复后：精准急坠界内 · 32 战全胜 224:17！', '#10b981', -80, -56, winEase(p, 0.56, 0.70));
    } else if (kind === 'astra_oob_lob') {
      const u = clamp(p * 1.08, 0, 1);
      const jY = Math.sin(clamp(u / 0.38, 0, 1) * Math.PI) * 1.65;
      demoObjs.astra.grp.position.set(1.4, jY, 4.83); demoObjs.astra.gRing.position.set(1.4, 0.015, 4.83);
      demoObjs.mini.grp.position.set(-4.4, 0, 0.2); demoObjs.mini.gRing.position.set(-4.4, 0.015, 0.2);
      demoObjs.opus.grp.position.set(-5.6, 0, -2.0); demoObjs.opus.gRing.position.set(-5.6, 0.015, -2.0);
      const bPos = demoObjs.lobArc.curve.getPoint(u);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      camera.position.set(lerp(-3.5, 2.2, easeInOut3(p)), lerp(9.8, 8.6, easeInOut3(p)), lerp(14.8, 13.6, easeInOut3(p)));
      camera.lookAt(-0.5, 1.2, 2.4);
      camera.updateMatrixWorld();
      const aPt = projectToOverlay(1.4, 2.6, 4.83, 1920, 1080);
      const dPt = projectToOverlay(-0.74, 0.3, 3.45, 1920, 1080);
      const mPt = projectToOverlay(-4.4, 1.5, 0.2, 1920, 1080);
      if (aPt) drawCalloutTag(ctx, aPt.x, aPt.y, 'Astra 从场外 Y = 8.83 m 起跳！', '#34d399', 90, -45, winEase(p, 0.08, 0.24));
      if (dPt) drawCalloutTag(ctx, dPt.x, dPt.y, '急坠网前死角 X = 7.26 m', '#ffcf58', -80, -48, winEase(p, 0.48, 0.64));
      if (mPt) drawCalloutTag(ctx, mPt.x, mPt.y, 'MiniMax 守在后场 X = 3.6 m 够不到', '#f59e0b', -120, 42, winEase(p, 0.35, 0.50));
    } else if (kind === 'grok_coord_bug') {
      const split = Number(spec.split_frac ?? 0.50);
      const fixed = p >= split;
      demoObjs.wrongZone.material.opacity = fixed ? 0.10 : (0.32 + 0.16 * Math.sin(tSec * 6));
      demoObjs.rightZone.material.opacity = fixed ? (0.34 + 0.14 * Math.sin(tSec * 6)) : 0.0;
      demoObjs.grok.grp.position.set(-2.6, 0, Math.sin(tSec * 2.4) * 1.4);
      demoObjs.grok.gRing.position.set(-2.6, 0.015, demoObjs.grok.grp.position.z);
      demoObjs.neon.grp.position.set(-5.4, 0, -1.5); demoObjs.neon.gRing.position.set(-5.4, 0.015, -1.5);
      demoObjs.opp1.grp.position.set(1.2, 0, 0.8); demoObjs.opp1.gRing.position.set(1.2, 0.015, 0.8);
      demoObjs.opp2.grp.position.set(4.8, 0, -1.8); demoObjs.opp2.gRing.position.set(4.8, 0.015, -1.8);
      demoObjs.ball.mesh.position.set(lerp(-3.0, 2.2, p), 2.3 + Math.sin(p * Math.PI) * 1.4, 0.4);
      demoObjs.ball.shadow.position.set(demoObjs.ball.mesh.position.x, 0.01, 0.4);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(demoObjs.ball.mesh.position.x, 0.02, 0.4), demoObjs.ball.mesh.position]);
      camera.position.set(lerp(-2.5, 2.0, easeInOut3(p)), 12.2, 14.8);
      camera.lookAt(0.2, 0.8, 0);
      camera.updateMatrixWorld();
      const wPt = projectToOverlay(-1.25, 0.15, -1.8, 1920, 1080);
      const rPt = projectToOverlay(1.2, 1.5, 0.8, 1920, 1080);
      if (wPt && !fixed) drawCalloutTag(ctx, wPt.x, wPt.y, "Grok 写错：o['x'] > 5.5（在自家半场找敌人！）", '#f59e0b', -140, -48, winEase(p, 0.08, 0.22));
      if (rPt) drawCalloutTag(ctx, rPt.x, rPt.y, fixed ? "Neon 修正：对方近网在 8.7~10.5 m（x < 10.5）" : "真实对手拦网手（X = 9.2 m）", fixed ? '#10b981' : '#ef4444', 110, -48, winEase(p, 0.18, 0.34));
    } else if (kind === 'doubao_diagonal_gap') {
      const split = Number(spec.split_frac ?? 0.52);
      const fixed = p >= split;
      const u = fixed ? clamp((p - split) / (1 - split), 0, 1) : clamp(p / split, 0, 1);
      demoObjs.opp.grp.position.set(2.2, Math.sin(clamp(u / 0.35, 0, 1) * Math.PI) * 1.3, -2.2);
      demoObjs.opp.gRing.position.set(2.2, 0.015, -2.2);
      if (!fixed) {
        demoObjs.db.grp.position.set(-1.3, 0, -1.2);
        demoObjs.st.grp.position.set(-1.6, 0, 0.3);
        demoObjs.gapZone.material.opacity = 0.32 + 0.16 * Math.sin(tSec * 6);
        demoObjs.coverRing.material.opacity = 0.0;
        demoObjs.killArc.mesh.material.color.setHex(0xef4444);
      } else {
        const mv = easeOut3(clamp(u / 0.45, 0, 1));
        demoObjs.db.grp.position.set(lerp(-1.3, -5.4, mv), 0, lerp(-1.2, 2.0, mv));
        demoObjs.st.grp.position.set(-1.8, 0, -1.2);
        demoObjs.gapZone.material.opacity = lerp(0.35, 0.08, mv);
        demoObjs.coverRing.material.opacity = mv * 0.90;
        demoObjs.killArc.mesh.material.color.setHex(0x34d399);
      }
      demoObjs.db.gRing.position.set(demoObjs.db.grp.position.x, 0.015, demoObjs.db.grp.position.z);
      demoObjs.st.gRing.position.set(demoObjs.st.grp.position.x, 0.015, demoObjs.st.grp.position.z);
      const bPos = demoObjs.killArc.curve.getPoint(u);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      camera.position.set(lerp(-3.5, -1.5, easeInOut3(p)), 12.2, 14.6);
      camera.lookAt(-2.6, 0.8, 0.5);
      camera.updateMatrixWorld();
      const gPt = projectToOverlay(-5.5, 0.2, 2.0, 1920, 1080);
      const nPt = projectToOverlay(-1.4, 1.5, -0.4, 1920, 1080);
      if (nPt && !fixed) drawCalloutTag(ctx, nPt.x, nPt.y, '双人挤在网前 · 撞头又漏防', '#a855f7', 40, -52, winEase(p, 0.06, 0.20));
      if (gPt) drawCalloutTag(ctx, gPt.x, gPt.y, fixed ? '补 7 处 _separate() · 后排补防大斜线！' : '后场大斜线漏成大草原！', fixed ? '#34d399' : '#ef4444', -90, 48, winEase(p, 0.18, 0.34));
    } else if (kind === 'astra_3touch') {
      let bPos;
      if (p < 0.33) {
        const u = p / 0.33;
        bPos = demoObjs.arc1.curve.getPoint(u);
        demoObjs.astra.grp.position.set(lerp(5.6, 3.8, u), 0, lerp(1.5, 0.9, u));
        demoObjs.kimi.grp.position.set(2.2, 0, -1.2);
      } else if (p < 0.66) {
        const u = (p - 0.33) / 0.33;
        bPos = demoObjs.arc2.curve.getPoint(u);
        demoObjs.astra.grp.position.set(lerp(3.8, 1.3, u), u > 0.7 ? ((u - 0.7) / 0.3) * 1.6 : 0, lerp(0.9, 0.4, u));
        demoObjs.kimi.grp.position.set(2.2, 0, -1.2);
      } else {
        const u = (p - 0.66) / 0.34;
        bPos = demoObjs.arc3.curve.getPoint(u);
        demoObjs.astra.grp.position.set(1.3, Math.max(0, 1.6 * (1 - u * 1.5)), 0.4);
        demoObjs.kimi.grp.position.set(2.2, 0, -1.2);
      }
      demoObjs.astra.gRing.position.set(demoObjs.astra.grp.position.x, 0.015, demoObjs.astra.grp.position.z);
      demoObjs.kimi.gRing.position.set(2.2, 0.015, -1.2);
      demoObjs.opp1.grp.position.set(-4.5, 0, 0.5); demoObjs.opp1.gRing.position.set(-4.5, 0.015, 0.5);
      demoObjs.opp2.grp.position.set(-5.8, 0, 2.4); demoObjs.opp2.gRing.position.set(-5.8, 0.015, 2.4);
      demoObjs.ball.mesh.position.copy(bPos);
      demoObjs.ball.shadow.position.set(bPos.x, 0.01, bPos.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(bPos.x, 0.02, bPos.z), bPos]);
      camera.position.set(lerp(6.5, -1.2, easeInOut3(p)), lerp(10.5, 8.8, easeInOut3(p)), lerp(14.8, 13.4, easeInOut3(p)));
      camera.lookAt(lerp(2.2, -1.2, easeInOut3(p)), 1.3, -1.0);
      camera.updateMatrixWorld();
      const pinPt = projectToOverlay(-2.2, 0.1, -3.93, 1920, 1080);
      const kmPt = projectToOverlay(2.2, 2.0, -1.2, 1920, 1080);
      if (kmPt) drawCalloutTag(ctx, kmPt.x, kmPt.y, 'Kimi 精准二传喂球', '#38bdf8', 70, -42, winEase(p, 0.25, 0.42));
      if (pinPt) drawCalloutTag(ctx, pinPt.x, pinPt.y, '落点 Y = 0.07 m（离边线 7 cm）', '#ffcf58', -80, -56, winEase(p, 0.68, 0.84));
    } else if (kind === 'dive_vs_block') {
      const diveT = clamp((p - 0.22) / 0.45, 0, 1);
      demoObjs.b1.grp.position.set(lerp(-4.6, -2.5, easeOut3(diveT)), 0, lerp(-1.8, -0.4, easeOut3(diveT)));
      demoObjs.b1.grp.rotation.z = diveT > 0.1 && diveT < 0.8 ? -0.62 : 0;
      demoObjs.b1.gRing.position.set(demoObjs.b1.grp.position.x, 0.015, demoObjs.b1.grp.position.z);
      demoObjs.halo1.position.set(demoObjs.b1.grp.position.x, 0.02, demoObjs.b1.grp.position.z);
      demoObjs.b2.grp.position.set(-5.2, 0, 1.8); demoObjs.b2.gRing.position.set(-5.2, 0.015, 1.8);
      demoObjs.halo2.position.set(-5.2, 0.02, 1.8);
      const blkY = Math.sin(clamp((p - 0.42) / 0.40, 0, 1) * Math.PI) * 1.35;
      demoObjs.r1.grp.position.set(0.65, blkY, -1.4); demoObjs.r1.gRing.position.set(0.65, 0.015, -1.4);
      demoObjs.r2.grp.position.set(0.65, blkY * 0.65, 1.4); demoObjs.r2.gRing.position.set(0.65, 0.015, 1.4);
      demoObjs.shield1.material.opacity = 0.25 + 0.42 * clamp(blkY / 1.35, 0, 1);
      demoObjs.shield2.material.opacity = 0.25 + 0.35 * clamp(blkY / 1.35, 0, 1);
      demoObjs.ball.mesh.position.set(lerp(-2.5, 0.1, p), 1.2 + Math.sin(p * Math.PI) * 2.1, lerp(-0.4, -1.2, p));
      demoObjs.ball.shadow.position.set(demoObjs.ball.mesh.position.x, 0.01, demoObjs.ball.mesh.position.z);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(demoObjs.ball.mesh.position.x, 0.02, demoObjs.ball.mesh.position.z), demoObjs.ball.mesh.position]);
      camera.position.set(lerp(-3.5, 2.5, easeInOut3(p)), 9.6, 15.2);
      camera.lookAt(-0.6, 1.3, 0);
      camera.updateMatrixWorld();
      const lPt = projectToOverlay(demoObjs.b1.grp.position.x, 1.4, demoObjs.b1.grp.position.z, 1920, 1080);
      const rPt = projectToOverlay(0.65, 2.8, -1.4, 1920, 1080);
      if (lPt) drawCalloutTag(ctx, lPt.x, lPt.y, spec.left_tag || '后场鱼跃救球 + 防撞距', '#38bdf8', -90, -52, winEase(p, 0.14, 0.32));
      if (rPt) drawCalloutTag(ctx, rPt.x, rPt.y, spec.right_tag || '双人网前高空封网', '#ffcf58', 110, -45, winEase(p, 0.42, 0.60));
    } else if (kind === 'heatmap_3d') {
      for (const pl of demoObjs.pillars) {
        const u = easeOut3((p - pl.delay) / 0.42);
        pl.mesh.scale.y = Math.max(0.01, pl.maxH * u);
      }
      const ang = lerp(-0.32, 0.32, easeInOut3(p));
      camera.position.set(Math.sin(ang) * 14.0, lerp(13.8, 10.6, easeInOut3(p)), Math.cos(ang) * 16.5);
      camera.lookAt(0, 1.0, 0);
      camera.updateMatrixWorld();
      const lp = projectToOverlay(-4.8, 2.4, -2.4, 1920, 1080);
      const rp = projectToOverlay(4.8, 2.4, -2.4, 1920, 1080);
      if (lp && spec.left_label) drawCalloutTag(ctx, lp.x, lp.y, `${spec.left_label} · 前半区 ${spec.left_pct}%`, '#38bdf8', -190, -28, winEase(p, 0.25, 0.45));
      if (rp && spec.right_label) drawCalloutTag(ctx, rp.x, rp.y, `${spec.right_label} · 前半区 ${spec.right_pct}%`, '#ffcf58', 190, -28, winEase(p, 0.35, 0.55));
    } else if (kind === 'role_split_3d') {
      demoObjs.pL1.grp.position.set(-4.0, 0, -2.0 + Math.sin(tSec * 2.0) * 0.4);
      demoObjs.pL2.grp.position.set(-4.0, 0, 2.0 - Math.sin(tSec * 2.0) * 0.4);
      demoObjs.pR1.grp.position.set(1.8, 0, Math.sin(tSec * 2.2) * 1.2);
      demoObjs.pR2.grp.position.set(5.8, 0, -Math.sin(tSec * 1.8) * 1.0);
      [demoObjs.pL1, demoObjs.pL2, demoObjs.pR1, demoObjs.pR2].forEach((pw) => {
        pw.gRing.position.set(pw.grp.position.x, 0.015, pw.grp.position.z);
      });
      demoObjs.ball.mesh.position.set(Math.sin(p * Math.PI * 2) * 4.8, 1.4 + Math.abs(Math.cos(p * Math.PI * 2)) * 2.2, 0);
      demoObjs.ball.shadow.position.set(demoObjs.ball.mesh.position.x, 0.01, 0);
      demoObjs.ball.tether.geometry.setFromPoints([new THREE.Vector3(demoObjs.ball.mesh.position.x, 0.02, 0), demoObjs.ball.mesh.position]);
      camera.position.set(lerp(-2.5, 2.5, easeInOut3(p)), 13.2, 14.5);
      camera.lookAt(0, 0.6, 0);
      camera.updateMatrixWorld();
      const lPt = projectToOverlay(-4.0, 0.2, -3.5, 1920, 1080);
      const rPt = projectToOverlay(4.0, 0.2, -3.5, 1920, 1080);
      if (lPt) drawCalloutTag(ctx, lPt.x, lPt.y, spec.left_tag || '左右分边：Y < 4 / Y >= 4', '#38bdf8', -40, -35, winEase(p, 0.10, 0.28));
      if (rPt) drawCalloutTag(ctx, rPt.x, rPt.y, spec.right_tag || '前后动态分工：网前扣杀 / 后排一传', '#f97316', 40, -35, winEase(p, 0.30, 0.50));
    }

    if (ledTex) ledTex.offset.x += dt * 0.045;
    updateBursts(dt);
    if (composer) composer.render();
    else renderer.render(scene, camera);
    updateSubtitleAt(tSec);
  }

  function renderBroadcastAt(tSec, dt) {
    const cfg = v3BroadcastCfg;
    if (!cfg || !matchData) return;
    const rallies = matchData.replay?.rallies || [];
    const curRally = rallies[rallyIdx];
    const frames = curRally?.frames || [];
    if (!frames.length) return;

    const cuts = cfg.cuts || [];
    const baseStartF = Number(cfg.start_frame || 0);
    let targetFrame = clamp(baseStartF + tSec * REPLAY_FPS * (cfg.speed || 1.0), 0, frames.length - 1);
    let activeFreeze = null;
    let freezeAlpha = 0;

    if (!cuts.length && cfg.replay_split_t && tSec >= cfg.replay_split_t) {
      const t2 = tSec - Number(cfg.replay_split_t);
      const spd2 = Number(cfg.replay_speed || 0.6);
      targetFrame = clamp(baseStartF + t2 * REPLAY_FPS * spd2, 0, frames.length - 1);
      if (t2 < 0.06) {
        lastEventFrame = Math.max(-1, Math.floor(baseStartF) - 1);
        trailPts = [];
      }
    }

    if (cuts.length) {
      let prevFrame = baseStartF;
      let matched = false;
      for (const c of cuts) {
        const cFrame = clamp(Number(c.frame), 0, frames.length - 1);
        const tPlay0 = Number(c.t_play_start || 0);
        const tFrz0 = Number(c.t_freeze_start || 0);
        const tFrz1 = Number(c.t_freeze_end || tFrz0);
        if (tSec <= tFrz0) {
          const u = clamp((tSec - tPlay0) / Math.max(0.05, tFrz0 - tPlay0), 0, 1);
          // Smooth natural speed with gentle deceleration right into the freeze frame (zero sudden speedups)
          const eased = u < 0.85 ? u : 0.85 + 0.15 * easeOut3((u - 0.85) / 0.15);
          targetFrame = lerp(prevFrame, cFrame, eased);
          matched = true;
          break;
        }
        if (tSec <= tFrz1) {
          targetFrame = cFrame;
          activeFreeze = c;
          const inA = easeOut3((tSec - tFrz0) / 0.24);
          const outA = easeOut3((tFrz1 - tSec) / 0.18);
          freezeAlpha = Math.min(inA, outA);
          matched = true;
          break;
        }
        prevFrame = cFrame;
      }
      if (!matched) {
        const lastC = cuts[cuts.length - 1];
        const postStart = Number(lastC.t_freeze_end || 0);
        const postSpd = Number(lastC.post_speed || cfg.speed || 0.75);
        targetFrame = clamp(Number(lastC.frame) + (tSec - postStart) * REPLAY_FPS * postSpd, 0, frames.length - 1);
      }
    }

    playing = false;
    frameFloat = targetFrame;
    const idxA = clamp(Math.floor(frameFloat), 0, frames.length - 1);
    const idxB = Math.min(frames.length - 1, idxA + 1);
    const alpha = frameFloat - idxA;
    if (idxA > lastEventFrame) {
      for (let f = Math.max(0, lastEventFrame + 1); f <= idxA; f++) {
        // Trigger subtle bursts & confetti without DOM banner popups
        const evs = frames[f].ev || [];
        for (const ev of evs) {
          const wx = (ev.x ?? 8) - 8, wy = ev.z ?? 1.2, wz = (ev.y ?? 4) - 4;
          if (ev.type === 'combo_spike') spawnBurst(wx, wy, wz, '#f97316', 1.25);
          else if (ev.type === 'block') spawnBurst(wx, wy, wz, '#38bdf8', 1.2);
          else if (ev.type === 'bonk') spawnBurst(wx, wy, wz, '#facc15', 1.1);
          else if (ev.type === 'double_hit') spawnBurst(wx, wy, wz, '#ef4444', 1.15);
          else if (ev.type === 'net_hit') netImpact = { life: 0.55, z: wz, y: wy, dir: ev.dir ?? 1, strength: ev.strength ?? 0.8 };
          else if (ev.type === 'point') {
            const pCols = [matchData.players[0].color, matchData.players[1].color];
            triggerConfetti(wx, wz, pCols[ev.scorer] || '#38bdf8');
          }
        }
      }
      lastEventFrame = idxA;
    }

    const fA = frames[idxA], fB = frames[idxB];
    const bx = lerp(fA.b[0], fB.b[0], alpha) - 8.0;
    const by = lerp(fA.b[2], fB.b[2], alpha);
    const bz = lerp(fA.b[1], fB.b[1], alpha) - 4.0;
    if (!activeFreeze) {
      trailPts.push([bx, by, bz]);
      if (trailPts.length > TRAIL_N) trailPts.shift();
    }

    // Determine focus 3D world coordinate for freeze spotlight & subtle camera zoom
    let focX = bx, focY = by, focZ = bz;
    if (activeFreeze) {
      if (Array.isArray(activeFreeze.focus_xyz)) {
        focX = activeFreeze.focus_xyz[0] - 8.0;
        focY = activeFreeze.focus_xyz[2];
        focZ = activeFreeze.focus_xyz[1] - 4.0;
      } else if (activeFreeze.focus === 'bonk') {
        const bonkEv = (fA.ev || []).find((e) => e.type === 'bonk');
        if (bonkEv) {
          const p0 = fA.p[2 * bonkEv.team];
          focX = p0[0] - 8.0; focY = 1.05; focZ = p0[1] - 4.0;
        }
      } else if (typeof activeFreeze.focus === 'string' && activeFreeze.focus.startsWith('player_')) {
        const pi = Number(activeFreeze.focus.split('_')[1]);
        if (fA.p[pi]) {
          focX = fA.p[pi][0] - 8.0; focY = fA.p[pi][2] + 0.9; focZ = fA.p[pi][1] - 4.0;
        }
      }
    }

    // Temporarily override camera tracking for smooth tactical broadcast + freeze zoom
    const baseCamPos = camMode === 'tactical'
      ? new THREE.Vector3(0, 17.0, 11.2)
      : new THREE.Vector3(bx * 0.24, 10.6 + by * 0.18, 16.0 + bz * 0.12);
    const baseLook = camMode === 'tactical'
      ? new THREE.Vector3(0, 0.4, 0.15)
      : new THREE.Vector3(bx * 0.34, 0.9 + by * 0.22, bz * 0.26);
    if (activeFreeze && freezeAlpha > 0.01) {
      const zoomK = 0.10 * freezeAlpha;
      baseCamPos.lerp(new THREE.Vector3(focX, Math.max(3.5, focY + 5.2), focZ + 9.2), zoomK);
      baseLook.lerp(new THREE.Vector3(focX, Math.max(0.5, focY), focZ), 0.28 * freezeAlpha);
    }

    // Advance standard Three.js frame visuals without letting match auto-play advance frameFloat
    renderFrame(activeFreeze ? 0.0001 : dt, true);
    smoothCamPos.lerp(baseCamPos, 1 - Math.exp(-5.0 * Math.max(dt, 0.016)));
    smoothCamLook.lerp(baseLook, 1 - Math.exp(-5.0 * Math.max(dt, 0.016)));
    camera.position.copy(smoothCamPos);
    camera.lookAt(smoothCamLook);
    camera.updateMatrixWorld();
    if (composer) composer.render();
    else renderer.render(scene, camera);

    // Update right telemetry sidebar
    const prevRally = rallyIdx > 0 ? rallies[rallyIdx - 1] : null;
    const scNow = (idxA >= frames.length - 1) ? (curRally.score_after || [0, 0]) : (prevRally?.score_after || [0, 0]);
    $('v3SbS0').textContent = String(scNow[0]);
    $('v3SbS1').textContent = String(scNow[1]);
    $('v3SbDots0').innerHTML = Array.from({ length: 7 }, (_, d) => `<span class="v3-sb-dot ${d < scNow[0] ? 'on-blue' : ''}"></span>`).join('');
    $('v3SbDots1').innerHTML = Array.from({ length: 7 }, (_, d) => `<span class="v3-sb-dot ${d < scNow[1] ? 'on-red' : ''}"></span>`).join('');
    $('v3SbRally').textContent = `第 ${rallyIdx + 1} 球 · 第 ${Math.floor(idxA / 2) + 1} 步`;
    $('v3SbBar').style.width = `${((idxA / Math.max(1, frames.length - 1)) * 100).toFixed(1)}%`;

    // Draw Freeze-Frame spotlight ring + leader arrow + pill
    const ov = $('v3OverlayCanvas');
    const ctx = ov.getContext('2d');
    ctx.clearRect(0, 0, ov.width, ov.height);
    const fp = $('v3FreezePill');
    if (activeFreeze && freezeAlpha > 0.02) {
      fp.classList.add('show');
      fp.style.opacity = freezeAlpha.toFixed(2);
      $('v3FreezeTxt').textContent = activeFreeze.label || '战术定格';
      const pt = projectToOverlay(focX, focY, focZ, ov.width, ov.height);
      if (pt) drawSpotlightRing(ctx, pt.x, pt.y, activeFreeze.metric || '', freezeAlpha);
    } else {
      fp.classList.remove('show');
    }

    updateSubtitleAt(tSec);
  }

  function paginateStudioSub(text, totalDur) {
    const s = String(text || '').trim();
    const dur = Math.max(1.0, Number(totalDur) || 6.0);
    if (!s || s.length <= 42) return [{ t0: 0, t1: dur + 10, text: s }];
    const raw = s.split(/(?<=[。！？；])/).map(x => x.trim()).filter(Boolean);
    const pieces = [];
    for (const part of raw) {
      if (part.length <= 44) { pieces.push(part); continue; }
      const subs = part.split(/(?<=[，、：])|(?=——)/).map(x => x.trim()).filter(Boolean);
      let buf = '';
      for (const seg of subs) {
        if (buf && (buf.length + seg.length) > 42) { pieces.push(buf); buf = seg; }
        else buf += seg;
      }
      if (buf) pieces.push(buf);
    }
    const merged = [];
    for (const p of pieces) {
      if (merged.length && (merged[merged.length - 1].length + p.length) <= 40) merged[merged.length - 1] += p;
      else merged.push(p);
    }
    const weights = merged.map(m => Math.max(4, m.replace(/\s+/g, '').length));
    const totalW = weights.reduce((a, b) => a + b, 0) || 1;
    const usable = Math.max(0.8, dur - 0.12);
    let cur = 0;
    return merged.map((txt, idx) => {
      const span = usable * (weights[idx] / totalW);
      const seg = { t0: cur, t1: idx === merged.length - 1 ? dur + 10 : cur + span, text: txt };
      cur += span;
      return seg;
    });
  }

  window.__STUDIO__ = {
    async loadUrl(url) {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`HTTP ${r.status} loading ${url}`);
      loadMatch(await r.json());
      return { rallies: (matchData?.replay?.rallies || []).length };
    },
    setRally(idx, startSec = 0) {
      setStageMode('normal');
      v3BroadcastCfg = null;
      v3DemoSpec = null;
      setRally(idx);
      const cur = matchData?.replay?.rallies?.[rallyIdx];
      if (cur && startSec > 0) {
        const target = clamp(startSec * REPLAY_FPS, 0, Math.max(0, cur.frames.length - 1));
        frameFloat = target;
        lastEventFrame = Math.floor(target);
      }
      playing = true;
      rallyPauseTimer = 0;
      renderFrame(0.001);
      smoothCamPos.copy(camera.position);
    },
    setCam(mode) { camMode = mode || 'broadcast'; },
    setStageTag(txt) { if (txt) $('stageTag').textContent = txt; },
    setSpeed(s) { speed = Number(s) || 1.0; },
    setSlowMo(flag) { slowMoEnabled = Boolean(flag); },
    setTopRail(rail) { renderTopRail(rail); },
    setCues(cues) {
      studioCues = Array.isArray(cues) && cues.length ? cues : null;
      if (studioCues) updateSubtitleAt(0);
    },
    async loadBroadcastReplay(cfg) {
      clearTransientFx();
      v3DemoSpec = null;
      v3BroadcastCfg = cfg;
      setStageMode('broadcast');
      if (cfg.rail) renderTopRail(cfg.rail);
      camMode = cfg.cam || 'broadcast';
      speed = Number(cfg.speed || 1.0);
      slowMoEnabled = false;
      setRally(Number(cfg.rally_idx || 0));
      const startF = Number(cfg.start_frame || 0);
      frameFloat = startF;
      lastEventFrame = Math.max(-1, Math.floor(startF) - 1);
      playing = false;
      trailPts = [];

      // Populate sidebar teams, avatars, and wind
      $('v3SbHead').textContent = cfg.stage_title || '终场团队赛';
      $('v3SbName0').textContent = cfg.left_label || '蓝队';
      $('v3SbName1').textContent = cfg.right_label || '红队';
      const mkAvs = (arr, cls) => (arr || []).map((u) => `<img class="v3-sb-av ${cls}" src="${u}" />`).join('');
      $('v3SbAvs0').innerHTML = mkAvs(cfg.left_avatars, '');
      $('v3SbAvs1').innerHTML = mkAvs(cfg.right_avatars, 'red');
      // Wait for avatar images to load
      await Promise.all(Array.from(document.querySelectorAll('#v3Sidebar img')).map((img) =>
        img.complete ? Promise.resolve() : new Promise((res) => { img.onload = res; img.onerror = res; })
      ));
      const curR = matchData?.replay?.rallies?.[rallyIdx];
      if (curR && curR.wind) {
        const spd = Math.hypot(curR.wind[0] || 0, curR.wind[1] || 0);
        const dirs = ['→', '↘', '↓', '↙', '←', '↖', '↑', '↗'];
        const di = ((Math.round(Math.atan2(curR.wind[1] || 0, curR.wind[0] || 0) / (Math.PI / 4)) % 8) + 8) % 8;
        $('v3SbWind').textContent = spd < 0.2 ? '微风' : `风 ${dirs[di]} ${spd.toFixed(1)}`;
      } else {
        $('v3SbWind').textContent = '';
      }
      // Snap initial camera cleanly
      renderBroadcastAt(0, 0.001);
      smoothCamPos.copy(camera.position);
    },
    stepBroadcast(tSec, dt) {
      renderBroadcastAt(tSec, dt);
    },
    async loadDemo3D(spec) {
      v3BroadcastCfg = null;
      v3DemoSpec = spec;
      setStageMode('demo3d');
      if (spec.rail) renderTopRail(spec.rail);
      $('v3DemoTitle').textContent = spec.title || '';
      $('v3DemoPill').textContent = (spec.pills && spec.pills[0]?.text) || spec.pill || '';
      buildDemo3DScene(spec);
      stepDemo3DAt(0, spec.duration || 8.0, 0.001);
    },
    stepDemo3D(tSec, dur, dt) {
      stepDemo3DAt(tSec, dur, dt);
    },
    async setOverlay(opts) {
      const subWrap = $('studioSubWrap');
      const corner = $('studioCornerChar');
      studioElapsed = 0;
      studioCues = null;
      if (opts && opts.subtitle) {
        subWrap.classList.add('show');
        const sp = $('studioSubSp');
        if (opts.speakerBadge) {
          sp.classList.remove('hidden');
          sp.textContent = opts.speakerBadge;
          sp.style.background = opts.speakerBg || '#2563eb';
          sp.style.color = opts.speakerFg || '#ffffff';
        } else {
          sp.classList.add('hidden');
        }
        studioSubPages = paginateStudioSub(opts.subtitle, opts.duration || 7.5);
        $('studioSubTxt').textContent = studioSubPages[0] ? studioSubPages[0].text : opts.subtitle;
      } else {
        studioSubPages = [];
        subWrap.classList.remove('show');
      }
      if (opts && opts.charImg) {
        corner.classList.remove('left', 'right');
        corner.classList.add(opts.charSide === 'right' ? 'right' : 'left');
        corner.classList.add('show');
        const img = $('studioCornerImg');
        img.src = opts.charImg;
        $('studioCornerTag').textContent = opts.charLabel || '';
        $('studioCornerTag').style.borderColor = opts.charColor || 'rgba(255,255,255,0.3)';
        if (!img.complete) {
          await new Promise((res) => { img.onload = res; img.onerror = res; });
        }
      } else {
        corner.classList.remove('show');
      }
    },
    step(dt, energy = 0) {
      studioElapsed += dt;
      updateSubtitleAt(studioElapsed);
      const img = $('studioCornerImg');
      if (img && $('studioCornerChar').classList.contains('show')) {
        const e = Math.max(0, Math.min(1, Number(energy) || 0));
        img.style.transform = `translateY(${(-e * 12).toFixed(1)}px) scale(${(1 + e * 0.025).toFixed(4)})`;
      }
      renderFrame(dt);
      return { rallyIdx, frameFloat, playing, slowMo: slowMoTimer > 0 };
    },
  };
} else {
  initShowcase();
  requestAnimationFrame(animate);
}

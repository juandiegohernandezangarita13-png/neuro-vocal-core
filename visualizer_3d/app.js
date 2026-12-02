import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const canvas = document.getElementById('brain-canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
renderer.autoClear = false;

const urlParams = new URLSearchParams(window.location.search);
let viewMode = ['classroom', 'brain', 'split'].includes(urlParams.get('view'))
  ? urlParams.get('view')
  : 'classroom';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x05070e);
scene.fog = new THREE.FogExp2(0x05070e, 0.0085);

const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 450);
camera.position.set(-26, 12, 34);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.065;
controls.autoRotate = false;
controls.autoRotateSpeed = 0.35;
controls.minDistance = 8;
controls.maxDistance = 220;
controls.target.set(0, 1.5, 0);

// Subtle atmospheric reference halo ring
const ringGeo = new THREE.RingGeometry(24.5, 24.75, 96);
const ringMat = new THREE.MeshBasicMaterial({
  color: 0x1e335c,
  side: THREE.DoubleSide,
  transparent: true,
  opacity: 0.35,
});
const haloRing = new THREE.Mesh(ringGeo, ringMat);
haloRing.rotation.x = Math.PI * 0.5;
haloRing.position.y = -11.5;
scene.add(haloRing);

// Custom GLSL shaders for GPU-accelerated 10k-100k+ spiking neurons ("thought" flash + decay)
const NEURON_VERT = `
  attribute vec3 aColor;
  attribute float aRegion;
  attribute float aBaseSize;
  attribute float aVoltage;
  attribute float aRate;
  attribute float aFlash;
  attribute float aNeuro;

  uniform float uRegionMask[11];
  uniform float uTime;
  uniform float uGlowBoost;
  uniform float uPixelRatio;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vFlash;
  varying float vVoltage;
  varying float vNeuro;

  void main() {
    int rid = int(clamp(aRegion + 0.5, 0.0, 10.0));
    float vis = 0.0;
    for (int i = 0; i < 11; i++) {
      if (i == rid) vis = uRegionMask[i];
    }

    vColor = aColor;
    vFlash = aFlash;
    vVoltage = aVoltage;
    vNeuro = aNeuro;

    if (vis < 0.5) {
      vAlpha = 0.0;
      gl_PointSize = 0.0;
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    float shimmer = aNeuro > 0.5 ? (0.20 + 0.15 * sin(uTime * 3.8 + position.x * 0.7 + position.z * 0.5)) : 0.0;
    float sizePx = aBaseSize * (0.85 + 0.55 * aVoltage + 2.35 * aFlash * uGlowBoost + 0.45 * aNeuro);
    gl_PointSize = clamp(sizePx * uPixelRatio * (38.0 / max(4.0, -mvPos.z)), 1.5, 42.0);
    vAlpha = clamp(0.24 + 0.34 * aVoltage + 0.35 * aRate + 0.85 * aFlash + shimmer, 0.08, 1.0);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const NEURON_FRAG = `
  varying vec3 vColor;
  varying float vAlpha;
  varying float vFlash;
  varying float vVoltage;
  varying float vNeuro;

  void main() {
    if (vAlpha <= 0.005) discard;
    vec2 uv = gl_PointCoord - vec2(0.5);
    float d = length(uv);
    if (d > 0.5) discard;

    float core = exp(-d * d * 24.0);
    float halo = exp(-d * d * 6.5) * 0.55;
    vec3 hotWhite = vec3(1.0, 0.98, 0.92);
    vec3 col = mix(vColor, hotWhite, clamp(vFlash * 0.82 + vNeuro * 0.35, 0.0, 0.95));
    col *= (1.0 + 1.35 * vFlash + 0.25 * vVoltage);
    float alpha = clamp((core + halo) * vAlpha, 0.0, 1.0);
    gl_FragColor = vec4(col, alpha);
  }
`;

const SYNAPSE_VERT = `
  attribute vec3 aColor;
  attribute float aSide;
  attribute float aWeight;
  attribute float aPulse;
  attribute float aRegPre;
  attribute float aRegPost;

  uniform float uRegionMask[11];

  varying vec3 vColor;
  varying float vSide;
  varying float vWeight;
  varying float vPulse;
  varying float vVis;

  float getMask(float idx) {
    int id = int(clamp(idx + 0.5, 0.0, 10.0));
    for (int i = 0; i < 11; i++) {
      if (i == id) return uRegionMask[i];
    }
    return 1.0;
  }

  void main() {
    vColor = aColor;
    vSide = aSide;
    vWeight = aWeight;
    vPulse = aPulse;
    vVis = min(getMask(aRegPre), getMask(aRegPost));
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const SYNAPSE_FRAG = `
  uniform float uSynOpacity;

  varying vec3 vColor;
  varying float vSide;
  varying float vWeight;
  varying float vPulse;
  varying float vVis;

  void main() {
    if (vVis < 0.5 || uSynOpacity <= 0.005) discard;
    float head = clamp(1.15 - vPulse * 1.15, 0.0, 1.0);
    float packet = vPulse > 0.02 ? exp(-pow((vSide - head) * 5.2, 2.0)) * vPulse : 0.0;
    float baseAlpha = (0.04 + 0.11 * vWeight) * uSynOpacity;
    float alpha = clamp(baseAlpha + packet * (0.65 * uSynOpacity + 0.25), 0.0, 0.92);
    vec3 col = mix(vColor * 0.75, vec3(1.0, 0.96, 0.80), clamp(packet * 0.9, 0.0, 1.0));
    gl_FragColor = vec4(col, alpha);
  }
`;

const MOTOR_TRACT_VERT = `
  attribute float aProgress;
  varying float vProgress;
  void main() {
    vProgress = aProgress;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const MOTOR_TRACT_FRAG = `
  uniform float uPhase;
  uniform float uActive;
  varying float vProgress;
  void main() {
    // Strictly descending Broca (0.0) -> M1 Mouth (1.0) traveling light wave
    float dist = fract(vProgress - uPhase);
    float tail = exp(-dist * 7.5);
    float baseA = 0.14 + 0.18 * uActive;
    float pulseA = uActive * tail * 0.86;
    vec3 baseCol = mix(vec3(0.85, 0.22, 0.06), vec3(1.0, 0.45, 0.12), uActive);
    vec3 hotCol = mix(baseCol, vec3(1.0, 0.92, 0.65), uActive * tail * 0.85);
    gl_FragColor = vec4(hotCol, clamp(baseA + pulseA, 0.0, 0.98));
  }
`;

// State containers
let regionDefs = [];
const regionMask = new Float32Array(11).fill(1.0);
let numNeurons = 0;
let brainGroupA = null;
let brainGroupB = null;
let neuronPoints = null;
let neuronGeom = null;
let neuronMat = null;
let aVoltage = null;
let aRate = null;
let aFlash = null;

let synapseLines = null;
let synapseGeom = null;
let synapseMat = null;
let aPulse = null;
let synPreToEdgeIndices = [];

let neuronPointsB = null;
let neuronGeomB = null;
let aVoltageB = null;
let aRateB = null;
let aFlashB = null;
let synapseLinesB = null;
let synapseGeomB = null;
let aPulseB = null;
let synPreToEdgeIndicesB = [];
let callosumBridge = null;
let motorBridge = null;
let motorBridgeMat = null;
let motorTractEdges = [];
let motorTractEdgeSet = new Set();
let m1GateOpen = false;
let callosumTitleSprite = null;
let earLeftIdx = [];
let earRightIdx = [];
let auditoryTractEdges = [];
let baseSizesOrig = null;
let earLeftLabelSprite = null;
let earRightLabelSprite = null;
let earBrainHaloL = null;
let earBrainHaloR = null;
let opticTractBridge = null;
let foveaRingL = null;
let foveaRingR = null;
let periphRingL = null;
let periphRingR = null;
let visualTractEdges = [];
let foveaOnVal = 0.0;
let foveaOffVal = 0.0;
let periphMotionVal = 0.0;
let fixXVal = 0.0;
let fixYVal = 0.0;
let saccadeDxVal = 0.0;
let saccadeDyVal = 0.0;
let saccadeActiveVal = false;
const retinaFoveaBadge = document.getElementById('retina-fovea-badge');
let lastEarLabelMs = 0;
let lastEarTextL = '';
let lastEarTextR = '';
let bicameralMode = true;
let callosumPulseLevel = 0.4;

let peerSpeakingAgent = '';
let peerSpeakingUntilMs = 0;
let llmSpeakingUntilMs = 0;
let classroomMode = 'class'; // 'class' (seated at desk) | 'free' (open room walking)
let llmIntent = 'teach_board'; // 'teach_board' | 'listen_student' | 'praise'
let binauralAzimuthRad = 0.0;
let binauralPan = 0.0;
let attentionRetention = 0.0;
let visualFieldBias = 0.0;
const earBinauralLbl = document.getElementById('ear-binaural-lbl');
const btnGrowCortex = document.getElementById('btn-grow-cortex');

const dlgSnnEl = document.getElementById('dlg-snn-text');
const dlgLlmEl = document.getElementById('dlg-llm-text');

function ensureAudioContext() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) audioCtx = new AC();
  }
  if (audioCtx && audioCtx.state === 'suspended') {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}
['pointerdown', 'keydown'].forEach((evt) => {
  window.addEventListener(evt, () => ensureAudioContext(), { once: true, passive: true });
});

function playJuvenileFormantSpeech(phonemes, formants, durationSec = 0.55) {
  const ctx = ensureAudioContext();
  if (!ctx || !audioEnabled) return;
  const phs = (Array.isArray(phonemes) && phonemes.length) ? phonemes.filter((p) => p && p !== '_') : ['a'];
  const dur = Math.max(0.28, Math.min(1.6, Number(durationSec) || phs.length * 0.14));
  const f1Base = Number(formants?.f1_hz || 580);
  const f2Base = Number(formants?.f2_hz || 1680);
  const f0Base = Math.max(210, Math.min(285, Number(formants?.f0_hz || 235) * 1.45));

  const nowT = ctx.currentTime;
  const t0 = Math.max(nowT + 0.02, lastAudioEndAt + 0.04);
  const osc = ctx.createOscillator();
  osc.type = 'sawtooth';
  osc.frequency.setValueAtTime(f0Base, t0);
  osc.frequency.linearRampToValueAtTime(f0Base * 0.92, t0 + dur);

  const f1 = ctx.createBiquadFilter();
  f1.type = 'bandpass';
  f1.Q.value = 5.5;
  const f2 = ctx.createBiquadFilter();
  f2.type = 'bandpass';
  f2.Q.value = 6.5;

  const vowelMap = {
    a: [760, 1320], e: [520, 1950], i: [340, 2380], o: [500, 920], u: [360, 780],
    m: [290, 1080], p: [350, 1200], l: [420, 1650], s: [480, 2200], t: [420, 1750], k: [400, 1550],
  };
  const step = dur / Math.max(1, phs.length);
  phs.forEach((p, idx) => {
    const pair = vowelMap[p[0]] || [f1Base, f2Base];
    f1.frequency.setTargetAtTime(pair[0], t0 + idx * step, 0.025);
    f2.frequency.setTargetAtTime(pair[1], t0 + idx * step, 0.025);
  });

  const gain = ctx.createGain();
  gain.gain.setValueAtTime(0.0001, t0);
  gain.gain.linearRampToValueAtTime(0.24, t0 + 0.04);
  gain.gain.setValueAtTime(0.20, Math.max(t0 + 0.05, t0 + dur - 0.06));
  gain.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);

  osc.connect(f1);
  osc.connect(f2);
  f1.connect(gain);
  f2.connect(gain);
  gain.connect(ctx.destination);
  osc.start(t0);
  osc.stop(t0 + dur + 0.02);
  lastAudioEndAt = t0 + dur;
}

function speakSpanishLLM(text) {
  if (!audioEnabled || !text || typeof window.speechSynthesis === 'undefined') return;
  try {
    window.speechSynthesis.cancel();
    const utt = new SpeechSynthesisUtterance(String(text));
    utt.lang = 'es-ES';
    utt.rate = 0.96;
    utt.pitch = 1.08;
    const voices = window.speechSynthesis.getVoices();
    const esVoice = voices.find((v) => String(v.lang || '').toLowerCase().startsWith('es'));
    if (esVoice) utt.voice = esVoice;
    window.speechSynthesis.speak(utt);
  } catch (e) {
    // Web Speech API optional
  }
}

const walkA = { x: -1.8, z: 2.2, yaw: 2.6, wpX: 2.4, wpZ: -1.2, pauseUntil: 0, speed: 0, walkPhase: 0 };
const walkB = { x: 2.2, z: 2.0, yaw: -2.6, wpX: -2.8, wpZ: 3.4, pauseUntil: 0, speed: 0, walkPhase: 1.4 };

let visualPaused = false;
let glowBoost = 1.3;
let synapsesEnabled = true;
let synOpacity = 0.55;
let shockwaveLevel = 0.0;
let activeWs = null;
let cmdSeq = 0;

// UI DOM refs
const wsDot = document.getElementById('ws-dot');
const wsStatus = document.getElementById('ws-status');
const btnSleepToggle = document.getElementById('btn-sleep-toggle');
const statNeurons = document.getElementById('stat-neurons');
const statSynapses = document.getElementById('stat-synapses');
const statActive = document.getElementById('stat-active');
const statSimTime = document.getElementById('stat-sim-time');
const statRtf = document.getElementById('stat-rtf');
const statFps = document.getElementById('stat-fps');
const statSimScore = document.getElementById('stat-sim-score');
const cmdStatus = document.getElementById('cmd-status');
const qaQuestion = document.getElementById('qa-question');
const qaAnswer = document.getElementById('qa-answer');
const regionFiltersEl = document.getElementById('region-filters');
const eventToast = document.getElementById('event-toast');
const phonationPill = document.getElementById('phonation-pill');
const classroomInput = document.getElementById('classroom-input');
const classroomModeSel = document.getElementById('classroom-mode');
const btnSendLesson = document.getElementById('btn-send-lesson');
const btnMicDictate = document.getElementById('btn-mic-dictate');
const btnAudioToggle = document.getElementById('btn-audio-toggle');
const classroomPhaseLbl = document.getElementById('classroom-phase-lbl');
const classroomPhonemesEl = document.getElementById('classroom-phonemes');
const retinaCanvas = document.getElementById('retina-canvas');
const retinaCtx = retinaCanvas ? retinaCanvas.getContext('2d') : null;

let audioEnabled = true;
let audioCtx = null;
let lastAudioEndAt = 0;
let classroomState = {
  phase: 'idle',
  phonationGate: false,
  activePhoneme: '_',
  boardText: 'Listo en el aula virtual',
  question: '',
  answer: '',
  phonemes: [],
  f1: 550,
  f2: 1575,
  voicing: 0,
  cochleaHz: 0,
  brocaHz: 0,
  wernickeHz: 0,
  retinaSalience: 0,
  dopamine: 0,
  similarity: 0,
};

// ---------------------------------------------------------------------------
// 3D Virtual Classroom Scene (Interactive Blackboard + Teacher + Student Avatar)
// ---------------------------------------------------------------------------
const classroomScene = new THREE.Scene();
classroomScene.background = new THREE.Color(0x0c1424);
classroomScene.fog = new THREE.FogExp2(0x0c1424, 0.022);

const classroomCamera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 120);
classroomCamera.position.set(1.8, 3.1, 7.6);
const classroomControls = new OrbitControls(classroomCamera, canvas);
classroomControls.enableDamping = true;
classroomControls.dampingFactor = 0.08;
classroomControls.target.set(0.1, 1.55, -1.2);
classroomControls.minDistance = 3.2;
classroomControls.maxDistance = 16.0;
classroomControls.maxPolarAngle = Math.PI * 0.49;

// Classroom Lighting
classroomScene.add(new THREE.AmbientLight(0xcbd5e1, 0.85));
classroomScene.add(new THREE.HemisphereLight(0xe0f2fe, 0x334155, 0.95));
const ceilingLight = new THREE.PointLight(0xfffbeb, 1.25, 18);
ceilingLight.position.set(0, 4.6, 0.5);
classroomScene.add(ceilingLight);
const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.45);
keyLight.position.set(4.5, 7.5, 5.5);
classroomScene.add(keyLight);
const boardFill = new THREE.PointLight(0x38bdf8, 1.1, 14);
boardFill.position.set(0, 3.6, -2.5);
classroomScene.add(boardFill);
const deskGlow = new THREE.PointLight(0x34d399, 0.85, 6);
deskGlow.position.set(-1.3, 2.3, 1.1);
classroomScene.add(deskGlow);

// Warm Wood Floor + Classroom Walls
const floorGeo = new THREE.PlaneGeometry(18, 16);
const floorMat = new THREE.MeshStandardMaterial({ color: 0x3b2a1c, roughness: 0.78, metalness: 0.08 });
const floorMesh = new THREE.Mesh(floorGeo, floorMat);
floorMesh.rotation.x = -Math.PI * 0.5;
classroomScene.add(floorMesh);

const gridHelper = new THREE.GridHelper(16, 16, 0x475569, 0x1e293b);
gridHelper.position.y = 0.005;
classroomScene.add(gridHelper);

const backWallMat = new THREE.MeshStandardMaterial({ color: 0x162238, roughness: 0.9 });
const backWall = new THREE.Mesh(new THREE.BoxGeometry(16, 6.2, 0.2), backWallMat);
backWall.position.set(0, 3.1, -5.6);
classroomScene.add(backWall);

const sideWallMat = new THREE.MeshStandardMaterial({ color: 0x131d31, roughness: 0.92, transparent: true, opacity: 0.55 });
const leftWall = new THREE.Mesh(new THREE.BoxGeometry(0.18, 6.2, 13.0), sideWallMat);
leftWall.position.set(-7.2, 3.1, 0.2);
classroomScene.add(leftWall);
const rightWall = new THREE.Mesh(new THREE.BoxGeometry(0.18, 6.2, 13.0), sideWallMat);
rightWall.position.set(7.2, 3.1, 0.2);
classroomScene.add(rightWall);

// Dynamic CanvasTexture Blackboard
const boardTexCanvas = document.createElement('canvas');
boardTexCanvas.width = 1024;
boardTexCanvas.height = 512;
const boardTexCtx = boardTexCanvas.getContext('2d');
const boardTexture = new THREE.CanvasTexture(boardTexCanvas);
boardTexture.colorSpace = THREE.SRGBColorSpace;

const boardFrame = new THREE.Mesh(
  new THREE.BoxGeometry(6.5, 3.3, 0.14),
  new THREE.MeshStandardMaterial({ color: 0x6b4423, roughness: 0.65 })
);
boardFrame.position.set(0, 2.45, -5.42);
classroomScene.add(boardFrame);

const boardSurface = new THREE.Mesh(
  new THREE.PlaneGeometry(6.15, 2.95),
  new THREE.MeshStandardMaterial({ map: boardTexture, roughness: 0.82 })
);
boardSurface.position.set(0, 2.45, -5.34);
classroomScene.add(boardSurface);

const videoEl = document.getElementById('blackboard-video');
const videoTexture = videoEl ? new THREE.VideoTexture(videoEl) : null;
if (videoTexture) {
  videoTexture.colorSpace = THREE.SRGBColorSpace;
  videoTexture.minFilter = THREE.LinearFilter;
  videoTexture.magFilter = THREE.LinearFilter;
}
let videoPlayMode = 'none'; // 'none' | 'builtin' | 'file'
let activeSlideInfo = null; // { title, word, category, color, emoji, idx }
let activeVideoSegments = [];
let activeVideoTarget = '';
const rewardBadgeEl = document.getElementById('reward-badge');
let rewardBadgeTimer = null;
let rewardBoardText = '';
let rewardBoardUntilMs = 0;

function triggerRewardBadge(text) {
  const msg = String(text || '+DA RECOMPENSA').trim();
  rewardBoardText = msg;
  rewardBoardUntilMs = performance.now() + 4200;
  if (rewardBadgeEl) {
    rewardBadgeEl.textContent = msg;
    rewardBadgeEl.classList.remove('hidden');
    if (rewardBadgeTimer) clearTimeout(rewardBadgeTimer);
    rewardBadgeTimer = setTimeout(() => rewardBadgeEl.classList.add('hidden'), 4200);
  }
  showToast(msg);
  redrawBlackboard();
}

function clearRewardBadge() {
  rewardBoardText = '';
  rewardBoardUntilMs = 0;
  if (rewardBadgeTimer) {
    clearTimeout(rewardBadgeTimer);
    rewardBadgeTimer = null;
  }
  if (rewardBadgeEl) {
    rewardBadgeEl.classList.add('hidden');
    rewardBadgeEl.textContent = '';
  }
  redrawBlackboard();
}

function getActiveVideoTargetText(tSec, fallbackLabel, kwList, kwIdx) {
  if (Array.isArray(activeVideoSegments) && activeVideoSegments.length > 0) {
    for (const seg of activeVideoSegments) {
      if (tSec >= Number(seg.start || 0) && tSec <= Number(seg.end || 0) + 0.35 && seg.text) {
        return String(seg.text);
      }
    }
    const segFallback = activeVideoSegments[kwIdx % activeVideoSegments.length];
    if (segFallback && segFallback.text) return String(segFallback.text);
  }
  if (Array.isArray(kwList) && kwList.length > 0) {
    return String(kwList[kwIdx % kwList.length]);
  }
  return String(fallbackLabel || 'hola');
}

function redrawBlackboard() {
  if (!boardTexCtx) return;
  if (videoPlayMode === 'builtin' && activeSlideInfo) {
    drawKidsLessonFrame(activeSlideInfo);
    return;
  }
  const ctx = boardTexCtx;
  ctx.fillStyle = '#0f3828';
  ctx.fillRect(0, 0, 1024, 512);
  ctx.strokeStyle = 'rgba(110, 231, 183, 0.25)';
  ctx.lineWidth = 4;
  ctx.strokeRect(18, 18, 988, 476);

  ctx.fillStyle = '#a7f3d0';
  ctx.font = 'bold 28px Segoe UI, sans-serif';
  ctx.fillText('NEURO-VOCAL CLASSROOM · SNN v6 AUTÓNOMO', 44, 68);

  const phaseMap = {
    idle: 'REPOSO (COMPUERTA LARÍNGEA 0.0)',
    listening: 'ESCUCHANDO ESTÍMULO (CÓCLEA + RETINA)',
    thinking: 'RAZONAMIENTO WERNICKE -> DROSOPHILA',
    speaking: `VOCALIZANDO /${classroomState.activePhoneme}/ (BROCA -> M1)`,
  };
  ctx.fillStyle = classroomState.phonationGate ? '#fde047' : '#7dd3fc';
  ctx.font = 'bold 22px Consolas, monospace';
  ctx.fillText(phaseMap[classroomState.phase] || 'AULA ACTIVA', 44, 110);

  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 46px Segoe UI, sans-serif';
  const qLine = classroomState.question ? `Maestro: ${classroomState.question}` : 'Maestro: Escribe o dicta una lección';
  ctx.fillText(qLine.slice(0, 44), 44, 210);

  ctx.fillStyle = '#4ade80';
  ctx.font = 'bold 64px Segoe UI, sans-serif';
  const aLine = classroomState.answer ? `Alumno: "${classroomState.answer}"` : 'Alumno: ...';
  ctx.fillText(aLine.slice(0, 32), 44, 305);

  const phStr = classroomState.phonemes.length ? classroomState.phonemes.map((p) => `/${p}/`).join(' ') : 'Sin fonación activa';
  ctx.fillStyle = '#fde68a';
  ctx.font = '26px Consolas, monospace';
  ctx.fillText(`Secuencia Broca: ${phStr}`, 44, 385);

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '24px Consolas, monospace';
  const simPct = (Number(classroomState.similarity || 0) * 100).toFixed(1);
  const daStr = `${classroomState.dopamine >= 0 ? '+' : ''}${Number(classroomState.dopamine || 0).toFixed(3)}`;
  ctx.fillText(`DA: ${daStr}   |   Inteligibilidad: ${simPct}%`, 44, 445);

  if (rewardBoardText && performance.now() < rewardBoardUntilMs) {
    ctx.fillStyle = '#059669';
    ctx.fillRect(44, 462, 936, 36);
    ctx.fillStyle = '#fef08a';
    ctx.font = 'bold 22px Consolas, monospace';
    ctx.fillText(rewardBoardText.slice(0, 64), 60, 488);
  }

  boardTexture.needsUpdate = true;
}
redrawBlackboard();

const woodMat = new THREE.MeshStandardMaterial({ color: 0x7c4d2b, roughness: 0.72 });

// Centered Student Desk + Chair in front of Blackboard (Class Mode seated posture)
const studentDeskGroup = new THREE.Group();
studentDeskGroup.position.set(0.0, 0, 1.0);
classroomScene.add(studentDeskGroup);

const deskTop = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.08, 0.85), woodMat);
deskTop.position.set(0, 0.78, -0.35);
studentDeskGroup.add(deskTop);
for (const lx of [-0.62, 0.62]) {
  for (const lz of [-0.7, 0.0]) {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.78, 8), woodMat);
    leg.position.set(lx, 0.39, lz);
    studentDeskGroup.add(leg);
  }
}

// Wooden Student Chair behind desk + Floor Spatial Dopamine Beacon Ring
const studentChairGroup = new THREE.Group();
studentChairGroup.position.set(0.0, 0, 1.50);
classroomScene.add(studentChairGroup);
const chairSeat = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.06, 0.52), woodMat);
chairSeat.position.set(0, 0.46, 0);
studentChairGroup.add(chairSeat);
const chairBack = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.46, 0.06), woodMat);
chairBack.position.set(0, 0.72, 0.23);
studentChairGroup.add(chairBack);
for (const cx of [-0.23, 0.23]) {
  for (const cz of [-0.21, 0.21]) {
    const cleg = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.46, 8), woodMat);
    cleg.position.set(cx, 0.23, cz);
    studentChairGroup.add(cleg);
  }
}

const seatHaloMat = new THREE.MeshBasicMaterial({
  color: 0x38bdf8,
  transparent: true,
  opacity: 0.42,
  side: THREE.DoubleSide,
});
const seatHaloRing = new THREE.Mesh(new THREE.RingGeometry(0.56, 0.68, 36), seatHaloMat);
seatHaloRing.rotation.x = -Math.PI * 0.5;
seatHaloRing.position.set(0.0, 0.015, 1.50);
classroomScene.add(seatHaloRing);

const studentAvatar = new THREE.Group();
studentAvatar.position.set(-0.35, 0, 2.45);
studentAvatar.rotation.y = 2.85;
classroomScene.add(studentAvatar);

const studentTorso = new THREE.Mesh(
  new THREE.CapsuleGeometry(0.28, 0.52, 8, 16),
  new THREE.MeshStandardMaterial({ color: 0x059669, roughness: 0.55 })
);
studentTorso.position.set(0, 0.96, 0);
studentAvatar.add(studentTorso);

const limbMat = new THREE.MeshStandardMaterial({ color: 0x0f766e, roughness: 0.6 });
const pantMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.7 });
function makeLegPivot(xPos) {
  const pivot = new THREE.Group();
  pivot.position.set(xPos, 0.62, 0);
  const leg = new THREE.Mesh(new THREE.CapsuleGeometry(0.085, 0.40, 6, 12), pantMat);
  leg.position.set(0, -0.30, 0);
  pivot.add(leg);
  studentAvatar.add(pivot);
  return pivot;
}
function makeArmPivot(xPos) {
  const pivot = new THREE.Group();
  pivot.position.set(xPos, 1.22, 0);
  const arm = new THREE.Mesh(new THREE.CapsuleGeometry(0.07, 0.36, 6, 12), limbMat);
  arm.position.set(0, -0.22, 0);
  pivot.add(arm);
  studentAvatar.add(pivot);
  return pivot;
}
const leftLegPivot = makeLegPivot(-0.12);
const rightLegPivot = makeLegPivot(0.12);
const leftArmPivot = makeArmPivot(-0.34);
const rightArmPivot = makeArmPivot(0.34);

const studentHeadGroup = new THREE.Group();
studentHeadGroup.position.set(0, 1.56, 0);
studentAvatar.add(studentHeadGroup);

const locoState = {
  x: -0.35,
  z: 2.45,
  yaw: 2.85,
  targetX: -0.35,
  targetZ: 2.45,
  targetYaw: 2.85,
  mode: 'autonomous',
  isSeated: false,
  distToDesk: 1.6,
  spatialDa: 0.0,
};

const skinMat = new THREE.MeshStandardMaterial({ color: 0xf4c794, roughness: 0.58 });
const studentHead = new THREE.Mesh(new THREE.SphereGeometry(0.31, 32, 32), skinMat);
studentHeadGroup.add(studentHead);

// Translucent cortical dome + inner cortical halo linked to Wernicke/Broca activity
const corticalHaloMat = new THREE.MeshBasicMaterial({
  color: 0x00e676,
  transparent: true,
  opacity: 0.18,
  wireframe: true,
});
const corticalHalo = new THREE.Mesh(new THREE.SphereGeometry(0.27, 16, 14), corticalHaloMat);
corticalHalo.position.set(0, 0.09, -0.02);
studentHeadGroup.add(corticalHalo);

// Tracking Eyes (Retina focus)
const scleraMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.2 });
const pupilMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.15 });
function makeEye(xPos) {
  const g = new THREE.Group();
  g.position.set(xPos, 0.06, 0.27);
  const sclera = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 16), scleraMat);
  const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.026, 12, 12), pupilMat);
  pupil.position.z = 0.044;
  g.add(sclera);
  g.add(pupil);
  studentHeadGroup.add(g);
  return g;
}
const leftEyeGroup = makeEye(-0.105);
const rightEyeGroup = makeEye(0.105);

// First-Person Eye Camera (POV) + Crisp 220x110 Local HUD Target + 64x32 5-6 FPS WS Downsampler
const POV_HUD_W = 220;
const POV_HUD_H = 110;
const POV_NET_W = 64;
const POV_NET_H = 32;
const povAnchor = new THREE.Object3D();
povAnchor.position.set(0, 0.08, 0.38); // Clear in front of eyes (head radius 0.31)
povAnchor.rotation.order = 'YXZ';
povAnchor.rotation.set(0.09, Math.PI, 0); // Slight upward tilt (+5 deg) toward blackboard & room
studentHeadGroup.add(povAnchor);

const povCamera = new THREE.PerspectiveCamera(70, POV_HUD_W / POV_HUD_H, 0.12, 38);
const povRenderTarget = new THREE.WebGLRenderTarget(POV_HUD_W, POV_HUD_H, {
  minFilter: THREE.LinearFilter,
  magFilter: THREE.LinearFilter,
  format: THREE.RGBAFormat,
});
const povRgbaBuf = new Uint8Array(POV_HUD_W * POV_HUD_H * 4);
const povNetGrayBuf = new Uint8Array(POV_NET_W * POV_NET_H);
const povImgData = retinaCtx ? retinaCtx.createImageData(POV_HUD_W, POV_HUD_H) : null;
const povWorldPos = new THREE.Vector3();
const povWorldQuat = new THREE.Quaternion();
const povForwardVec = new THREE.Vector3();
const boardWorldPos = new THREE.Vector3();
const toBoardVec = new THREE.Vector3();
const gazeBadgeEl = document.getElementById('gaze-board-badge');
let lastPovHudMs = 0;
let lastPovNetMs = 0;
let povLiveActive = false;
let gazeScore = 0.0;
let lookingAtBoard = false;
let gazeSearchYaw = 0.0;
let headSearchYaw = 0.0;
let gazeSearchDir = 1.0;

function encodeBytesBase64(u8) {
  let bin = '';
  for (let i = 0; i < u8.length; i++) bin += String.fromCharCode(u8[i]);
  return btoa(bin);
}

// Lateral Ears + Cochlear Wave Toruses
const earMat = new THREE.MeshStandardMaterial({ color: 0xe6b482, roughness: 0.65 });
const earWaveMatL = new THREE.MeshBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: 0.0 });
const earWaveMatR = new THREE.MeshBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: 0.0 });
const leftEar = new THREE.Mesh(new THREE.SphereGeometry(0.065, 12, 12), earMat);
leftEar.scale.set(0.55, 1.0, 0.75);
leftEar.position.set(-0.31, 0.0, 0.0);
studentHeadGroup.add(leftEar);
const rightEar = leftEar.clone();
rightEar.position.set(0.31, 0.0, 0.0);
studentHeadGroup.add(rightEar);

const earRingL = new THREE.Mesh(new THREE.TorusGeometry(0.13, 0.012, 8, 24), earWaveMatL);
earRingL.rotation.y = Math.PI * 0.5;
earRingL.position.set(-0.36, 0.0, 0.0);
studentHeadGroup.add(earRingL);
const earRingR = new THREE.Mesh(new THREE.TorusGeometry(0.13, 0.012, 8, 24), earWaveMatR);
earRingR.rotation.y = Math.PI * 0.5;
earRingR.position.set(0.36, 0.0, 0.0);
studentHeadGroup.add(earRingR);

// Articulated Mouth (Strictly closed at 0.0 when phonationGate == false)
const mouthInterior = new THREE.Mesh(
  new THREE.BoxGeometry(0.13, 0.09, 0.04),
  new THREE.MeshBasicMaterial({ color: 0x2b0909 })
);
mouthInterior.position.set(0, -0.115, 0.275);
mouthInterior.scale.set(1.0, 0.02, 1.0);
studentHeadGroup.add(mouthInterior);

const lipMat = new THREE.MeshStandardMaterial({ color: 0xb45353, roughness: 0.5 });
const upperLip = new THREE.Mesh(new THREE.BoxGeometry(0.145, 0.022, 0.03), lipMat);
upperLip.position.set(0, -0.105, 0.296);
studentHeadGroup.add(upperLip);

const lowerLip = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.022, 0.03), lipMat);
lowerLip.position.set(0, -0.125, 0.296);
studentHeadGroup.add(lowerLip);

const vocalWaveMat = new THREE.MeshBasicMaterial({
  color: 0x34d399,
  transparent: true,
  opacity: 0.0,
  side: THREE.DoubleSide,
});
const studentVocalRing = new THREE.Mesh(new THREE.RingGeometry(0.12, 0.16, 24), vocalWaveMat);
studentVocalRing.position.set(0, -0.115, 0.34);
studentHeadGroup.add(studentVocalRing);

// Independent Peer Avatar: Alumno B (Cerebro B, port 8767)
const studentAvatarB = new THREE.Group();
studentAvatarB.position.set(1.25, 0, 2.35);
studentAvatarB.rotation.y = -2.85;
classroomScene.add(studentAvatarB);

const studentTorsoB = new THREE.Mesh(
  new THREE.CapsuleGeometry(0.28, 0.52, 8, 16),
  new THREE.MeshStandardMaterial({ color: 0x6366f1, roughness: 0.55 })
);
studentTorsoB.position.set(0, 0.96, 0);
studentAvatarB.add(studentTorsoB);

const limbMatB = new THREE.MeshStandardMaterial({ color: 0x4f46e5, roughness: 0.6 });
function makeLegPivotB(xPos) {
  const pivot = new THREE.Group();
  pivot.position.set(xPos, 0.62, 0);
  const leg = new THREE.Mesh(new THREE.CapsuleGeometry(0.085, 0.40, 6, 12), pantMat);
  leg.position.set(0, -0.30, 0);
  pivot.add(leg);
  studentAvatarB.add(pivot);
  return pivot;
}
function makeArmPivotB(xPos) {
  const pivot = new THREE.Group();
  pivot.position.set(xPos, 1.22, 0);
  const arm = new THREE.Mesh(new THREE.CapsuleGeometry(0.07, 0.36, 6, 12), limbMatB);
  arm.position.set(0, -0.22, 0);
  pivot.add(arm);
  studentAvatarB.add(pivot);
  return pivot;
}
const leftLegPivotB = makeLegPivotB(-0.12);
const rightLegPivotB = makeLegPivotB(0.12);
const leftArmPivotB = makeArmPivotB(-0.34);
const rightArmPivotB = makeArmPivotB(0.34);

const studentHeadGroupB = new THREE.Group();
studentHeadGroupB.position.set(0, 1.56, 0);
studentAvatarB.add(studentHeadGroupB);

const studentHeadB = new THREE.Mesh(new THREE.SphereGeometry(0.31, 32, 32), skinMat);
studentHeadGroupB.add(studentHeadB);

const corticalHaloMatB = new THREE.MeshBasicMaterial({
  color: 0xa78bfa,
  transparent: true,
  opacity: 0.20,
  wireframe: true,
});
const corticalHaloB = new THREE.Mesh(new THREE.SphereGeometry(0.27, 16, 14), corticalHaloMatB);
corticalHaloB.position.set(0, 0.09, -0.02);
studentHeadGroupB.add(corticalHaloB);

function makeEyeB(xPos) {
  const g = new THREE.Group();
  g.position.set(xPos, 0.06, 0.27);
  const sclera = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 16), scleraMat);
  const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.026, 12, 12), pupilMat);
  pupil.position.z = 0.044;
  g.add(sclera);
  g.add(pupil);
  studentHeadGroupB.add(g);
  return g;
}
const leftEyeGroupB = makeEyeB(-0.105);
const rightEyeGroupB = makeEyeB(0.105);

const povAnchorB = new THREE.Object3D();
povAnchorB.position.set(0, 0.08, 0.38);
povAnchorB.rotation.order = 'YXZ';
povAnchorB.rotation.set(0.09, Math.PI, 0);
studentHeadGroupB.add(povAnchorB);

const mouthInteriorB = new THREE.Mesh(
  new THREE.BoxGeometry(0.13, 0.09, 0.04),
  new THREE.MeshBasicMaterial({ color: 0x2b0909 })
);
mouthInteriorB.position.set(0, -0.115, 0.275);
mouthInteriorB.scale.set(1.0, 0.02, 1.0);
studentHeadGroupB.add(mouthInteriorB);

const upperLipB = new THREE.Mesh(new THREE.BoxGeometry(0.145, 0.022, 0.03), lipMat);
upperLipB.position.set(0, -0.105, 0.296);
studentHeadGroupB.add(upperLipB);

const lowerLipB = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.022, 0.03), lipMat);
lowerLipB.position.set(0, -0.125, 0.296);
studentHeadGroupB.add(lowerLipB);

const vocalWaveMatB = new THREE.MeshBasicMaterial({
  color: 0xa78bfa,
  transparent: true,
  opacity: 0.0,
  side: THREE.DoubleSide,
});
const studentVocalRingB = new THREE.Mesh(new THREE.RingGeometry(0.12, 0.16, 24), vocalWaveMatB);
studentVocalRingB.position.set(0, -0.115, 0.34);
studentHeadGroupB.add(studentVocalRingB);

let activeAgent = 'A';
const peerBState = {
  x: 1.25,
  z: 2.35,
  yaw: -2.85,
  targetX: 1.25,
  targetZ: 2.35,
  targetYaw: -2.85,
  isSeated: false,
  phonationGate: false,
  activePhoneme: '_',
  phase: 'idle',
  f1: 500,
  f2: 1400,
  brocaHz: 4.0,
  wernickeHz: 4.0,
  cochleaHz: 0.0,
  dopamine: 0.1,
  gazeScore: 0.0,
  lookingAtBoard: false,
  gazeSearchYaw: 0.0,
  headSearchYaw: 0.0,
  gazeSearchDir: -1.0,
};
const povWorldPosB = new THREE.Vector3();
const povWorldQuatB = new THREE.Quaternion();
const povForwardVecB = new THREE.Vector3();
const toBoardVecB = new THREE.Vector3();

// Build 32 Cochlea spectrum bars
const cochleaSpecEl = document.getElementById('cochlea-spectrum');
const specBars = [];
for (let i = 0; i < 32; i++) {
  const bar = document.createElement('div');
  bar.className = 'spec-bar';
  cochleaSpecEl.appendChild(bar);
  specBars.push(bar);
}

function decodeB64Bytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function hexToRgbArray(hex) {
  const c = new THREE.Color(hex);
  return [c.r, c.g, c.b];
}

function buildRegionChips() {
  regionFiltersEl.innerHTML = '';
  for (const r of regionDefs) {
    const chip = document.createElement('button');
    chip.className = regionMask[r.id] > 0.5 ? 'region-chip' : 'region-chip off';
    chip.innerHTML = `<span class="dot" style="background:${r.color}"></span><span>${r.label}</span>`;
    chip.addEventListener('click', () => {
      regionMask[r.id] = regionMask[r.id] > 0.5 ? 0.0 : 1.0;
      chip.classList.toggle('off', regionMask[r.id] < 0.5);
    });
    regionFiltersEl.appendChild(chip);
  }
}

let toastTimer = null;
function showToast(msg) {
  eventToast.textContent = msg;
  eventToast.classList.remove('hidden');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => eventToast.classList.add('hidden'), 2400);
}

function applyDaemonStateBadge(st) {
  const s = (st || 'WAKE').toUpperCase();
  btnSleepToggle.textContent = s;
  btnSleepToggle.classList.toggle('sleep', s === 'SLEEP');
}

function handleCommandResult(msg) {
  const c = String(msg.cmd || '').toLowerCase();
  if (c === 'pov_frame') return;
  if (c === 'grow_cortex' && btnGrowCortex) {
    btnGrowCortex.disabled = false;
    btnGrowCortex.textContent = '+ Neurogénesis';
  }
  if (msg.ok === false) {
    cmdStatus.textContent = `Error (${c}): ${msg.error || 'fallo RPC'}`;
    return;
  }
  if (msg.queued === true) {
    cmdStatus.textContent = `Lección en cola (#${msg.queue_depth || 1})...`;
    return;
  }
  if (c === 'inject_reward') {
    const da = Number(msg.dopamine || 0);
    document.getElementById('val-da').textContent = `${da >= 0 ? '+' : ''}${da.toFixed(3)}`;
    cmdStatus.textContent = `DA actualizada -> ${da >= 0 ? '+' : ''}${da.toFixed(3)}`;
    showToast(da >= 0 ? `DOPAMINA + (${da.toFixed(2)})` : `DOPAMINA - (${da.toFixed(2)})`);
  } else if (c === 'motor_probe') {
    const da = Number(msg.dopamine || 0);
    cmdStatus.textContent = `Broca Motor Probe disparado (DA=${da >= 0 ? '+' : ''}${da.toFixed(3)})`;
    showToast('BROCA MOTOR PROBE -> M1');
  } else if (c === 'prune') {
    cmdStatus.textContent = `Poda completada: -${msg.pruned || 0} sinapsis (${Number(msg.num_synapses || 0).toLocaleString()} restantes)`;
    showToast(`PODA: -${msg.pruned || 0} SINAPSIS`);
  } else if (c === 'grow_cortex') {
    const nAdd = Number(msg.neurons_added || 0);
    const sAdd = Number(msg.synapses_added || 0);
    if (msg.total_neurons && statNeurons) statNeurons.textContent = Number(msg.total_neurons).toLocaleString();
    if (msg.total_synapses && statSynapses) statSynapses.textContent = Number(msg.total_synapses).toLocaleString();
    cmdStatus.textContent = `Neurogénesis: +${nAdd.toLocaleString()} neuronas, +${sAdd.toLocaleString()} sinapsis`;
    showToast(`+${nAdd.toLocaleString()} NEURONAS (+${sAdd.toLocaleString()} SINAPSIS)`);
  } else if (c === 'save_now') {
    cmdStatus.textContent = `Guardado en vivo (#${msg.save_count || 1}) -> ${msg.path || 'brain_live.safetensors'}`;
    showToast('CHECKPOINT GUARDADO');
  } else if (c === 'toggle_sleep' || c === 'wake' || c === 'sleep') {
    applyDaemonStateBadge(msg.state);
    cmdStatus.textContent = `Estado del cerebro -> ${msg.state}`;
    showToast(`MODO ${msg.state}`);
  } else if (c === 'classroom_lesson' || c === 'classroom_audio_lesson') {
    const phTxt = Array.isArray(msg.phonemes) ? msg.phonemes.map((p) => `/${p}/`).join(' ') : '';
    if (classroomPhonemesEl && phTxt) classroomPhonemesEl.textContent = `Fonemas: ${phTxt}`;
    const isExact = msg.exact_match === true && Number(msg.da_reward || 0) > 0;
    if (isExact) {
      cmdStatus.textContent = `Aula: "${msg.question}" -> "${msg.answer}" (${((msg.similarity || 0) * 100).toFixed(1)}%)`;
      triggerRewardBadge(msg.reward_badge || `+DA RECOMPENSA (+${Number(msg.da_reward || 0.75).toFixed(2)}) · "${msg.answer || ''}"`);
    } else {
      clearRewardBadge();
      cmdStatus.textContent = `Aula: Objetivo "${msg.target_text || msg.question || '—'}" vs Alumno "${msg.answer || '—'}" (${Number(msg.da_reward || -0.15).toFixed(2)} DA)`;
      showToast(`CORRECCIÓN: "${msg.answer || '—'}"`);
    }
  } else if (c === 'audiovisual_step' || c === 'kids_video_lesson') {
    const phTxt = Array.isArray(msg.phonemes) ? msg.phonemes.map((p) => `/${p}/`).join(' ') : '';
    if (classroomPhonemesEl && phTxt) classroomPhonemesEl.textContent = `Fonemas: ${phTxt}`;
    const avOpt = document.getElementById('val-av-optic');
    const avDw = document.getElementById('val-av-dw');
    const avWord = document.getElementById('val-av-word');
    if (avOpt) avOpt.textContent = `${Number(msg.optic_hz || 0).toFixed(1)} Hz`;
    if (avDw) avDw.textContent = `+${Number(msg.audiovisual_dw || 0).toFixed(4)}`;
    if (avWord) avWord.textContent = String(msg.label || '—');
    const isExact = msg.exact_match === true && Number(msg.da_reward || 0) > 0;
    if (isExact) {
      cmdStatus.textContent = `AV [${msg.label}]: Optic=${Number(msg.optic_hz || 0).toFixed(1)}Hz · ΔW=+${Number(msg.audiovisual_dw || 0).toFixed(4)} · Repite="${msg.answer || '—'}"`;
      triggerRewardBadge(msg.reward_badge || `+DA RECOMPENSA (+${Number(msg.da_reward || 0.75).toFixed(2)}) · "${msg.answer || ''}"`);
    } else {
      clearRewardBadge();
      cmdStatus.textContent = `AV [${msg.label}]: Objetivo "${msg.target_text || msg.label || '—'}" vs Alumno "${msg.answer || '—'}" (${Number(msg.da_reward || -0.15).toFixed(2)} DA)`;
      if (msg.answer) showToast(`REPITE: "${msg.answer}"`);
    }
  } else if (c === 'locomotion_cmd') {
    applyLocomotionUpdate(msg);
    cmdStatus.textContent = `Locomoción [${msg.mode}]: d=${Number(msg.dist_to_desk || 0).toFixed(2)}m · DA=${Number(msg.spatial_da || 0).toFixed(2)}${msg.is_seated ? ' (SENTADO)' : ''}`;
  } else if (c === 'select_agent') {
    activeAgent = String(msg.agent_id || 'A').toUpperCase();
    document.querySelectorAll('.agent-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.agent === activeAgent);
    });
    const who = activeAgent === 'LLM' ? 'Compañero LLM' : 'Alumno SNN (45k)';
    cmdStatus.textContent = `Cámara POV e inspección -> ${who}`;
    showToast(`VISTA ACTIVA: ${who.toUpperCase()}`);
  } else if (c === 'llm_peer_prompt') {
    cmdStatus.textContent = `Compañero LLM: "${msg.reply || ''}" (${msg.backend || 'llm'})`;
  } else if (c === 'set_bicameral_mode') {
    applyBicameralState(Boolean(msg.enabled));
  }
}

function applyBicameralState(enabled) {
  bicameralMode = Boolean(enabled);
  if (callosumBridge) callosumBridge.visible = true;
  studentAvatarB.visible = true;
  if (numNeurons > 0 && statNeurons) {
    statNeurons.textContent = `${numNeurons.toLocaleString()} (Estéreo)`;
  }
}

function applyLocomotionUpdate(loco) {
  if (!loco || typeof loco !== 'object') return;
  if (loco.x !== undefined) locoState.targetX = Number(loco.x);
  if (loco.z !== undefined) locoState.targetZ = Number(loco.z);
  if (loco.yaw !== undefined) locoState.targetYaw = Number(loco.yaw);
  if (loco.mode) locoState.mode = String(loco.mode);
  if (loco.is_seated !== undefined) locoState.isSeated = Boolean(loco.is_seated);
  if (loco.dist_to_desk !== undefined) locoState.distToDesk = Number(loco.dist_to_desk);
  if (loco.spatial_da !== undefined) locoState.spatialDa = Number(loco.spatial_da);

  const pill = document.getElementById('loco-state-pill');
  const distEl = document.getElementById('val-loco-dist');
  const daEl = document.getElementById('val-loco-da');
  const autoBtn = document.getElementById('btn-loco-auto');
  if (pill) {
    pill.textContent = locoState.isSeated ? 'Sentado (+DA)' : (locoState.mode === 'autonomous' ? 'Autónomo' : 'Manual');
    pill.classList.toggle('seated', locoState.isSeated);
  }
  if (distEl) distEl.textContent = `${locoState.distToDesk.toFixed(2)}m`;
  if (daEl) daEl.textContent = `${locoState.spatialDa >= 0 ? '+' : ''}${locoState.spatialDa.toFixed(2)}`;
  if (autoBtn) autoBtn.classList.toggle('active', locoState.mode === 'autonomous');
}

const _ASYNC_LESSON_CMDS = new Set([
  'classroom_lesson',
  'classroom_audio_lesson',
  'audiovisual_step',
  'kids_video_lesson',
]);

async function sendBrainCommand(payload) {
  cmdSeq += 1;
  const cmdName = String(payload.cmd || '').toLowerCase();
  const useNonblocking = Boolean(
    activeWs && activeWs.readyState === WebSocket.OPEN && _ASYNC_LESSON_CMDS.has(cmdName)
  );
  const enriched = useNonblocking
    ? { nonblocking: true, ...payload, req_id: cmdSeq }
    : { ...payload, req_id: cmdSeq };
  if (activeWs && activeWs.readyState === WebSocket.OPEN) {
    activeWs.send(JSON.stringify(enriched));
    return;
  }
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const resp = await fetch('/cmd', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(enriched),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const res = await resp.json();
      handleCommandResult({ cmd: payload.cmd, ...res });
      return;
    } catch (err) {
      if (attempt === 0) {
        await new Promise((r) => setTimeout(r, 250));
        continue;
      }
      cmdStatus.textContent = `Sin conexión RPC: ${err.message || err}`;
    }
  }
}

function _drawBrainLabelCanvas(text, hexColor) {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  const fontSpec = 'bold 42px Segoe UI, sans-serif';
  ctx.font = fontSpec;
  const textW = Math.ceil(ctx.measureText(String(text || '')).width);
  c.width = Math.max(256, textW + 88);
  c.height = 100;
  ctx.font = fontSpec;
  ctx.fillStyle = 'rgba(8, 13, 28, 0.88)';
  ctx.strokeStyle = hexColor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.roundRect(8, 8, c.width - 16, c.height - 16, 20);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = hexColor;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(String(text || ''), c.width / 2, c.height / 2 + 2);
  return c;
}

function makeBrainLabelSprite(text, hexColor, heightWorld = 1.65) {
  const c = _drawBrainLabelCanvas(text, hexColor);
  const tex = new THREE.CanvasTexture(c);
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
  const sp = new THREE.Sprite(mat);
  const h = Number(heightWorld) || 1.65;
  sp.scale.set((c.width / c.height) * h, h, 1);
  sp.position.set(0, 12.2, 0);
  return sp;
}

function updateBrainLabelSpriteText(sp, text, hexColor, heightWorld = 1.35) {
  if (!sp || !sp.material) return;
  const c = _drawBrainLabelCanvas(text, hexColor);
  const nextTex = new THREE.CanvasTexture(c);
  if (sp.material.map) sp.material.map.dispose();
  sp.material.map = nextTex;
  sp.material.needsUpdate = true;
  const h = Number(heightWorld) || 1.35;
  sp.scale.set((c.width / c.height) * h, h, 1);
}

function applyTopology(msg) {
  regionDefs = msg.regions || [];
  numNeurons = msg.num_neurons;

  const posBytes = decodeB64Bytes(msg.positions_b64);
  const posArr = new Float32Array(posBytes.buffer, posBytes.byteOffset, numNeurons * 3);
  const regArr = decodeB64Bytes(msg.region_ids_b64);
  const inhibArr = decodeB64Bytes(msg.is_inhib_b64);

  const colorMap = new Map();
  for (const r of regionDefs) colorMap.set(r.id, hexToRgbArray(r.color));

  const colors = new Float32Array(numNeurons * 3);
  const regFloat = new Float32Array(numNeurons);
  const baseSizes = new Float32Array(numNeurons);
  const neuroArr = new Float32Array(numNeurons);
  aVoltage = new Float32Array(numNeurons);
  aRate = new Float32Array(numNeurons);
  aFlash = new Float32Array(numNeurons);
  aVoltageB = new Float32Array(numNeurons);
  aRateB = new Float32Array(numNeurons);
  aFlashB = new Float32Array(numNeurons);

  earLeftIdx = [];
  earRightIdx = [];
  auditoryTractEdges = [];
  visualTractEdges = [];
  motorTractEdges = [];
  motorTractEdgeSet = new Set();
  for (let i = 0; i < numNeurons; i++) {
    const rid = regArr[i];
    regFloat[i] = rid;
    const rgb = colorMap.get(rid) || [0.6, 0.7, 1.0];
    const dim = inhibArr[i] ? 0.78 : 1.0;
    colors[i * 3] = rgb[0] * dim;
    colors[i * 3 + 1] = rgb[1] * dim;
    colors[i * 3 + 2] = rgb[2] * dim;

    const isSpeech = rid >= 2 && rid <= 6;
    const isEar = rid === 1;
    const isNeuro = rid === 10;
    neuroArr[i] = isNeuro ? 1.0 : 0.0;
    baseSizes[i] = isEar ? 5.6 : isNeuro ? 4.4 : isSpeech ? 3.5 : rid === 0 || rid === 7 ? 2.5 : 1.6;
    if (isEar) {
      if (posArr[i * 3] < 0) earLeftIdx.push(i);
      else earRightIdx.push(i);
    }
  }
  baseSizesOrig = baseSizes.slice();

  if (brainGroupA) {
    brainGroupA.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (obj.material.map) obj.material.map.dispose();
        obj.material.dispose();
      }
    });
    scene.remove(brainGroupA);
    if (neuronGeom) neuronGeom.dispose();
    if (synapseGeom) synapseGeom.dispose();
    callosumBridge = null;
    motorBridge = null;
    motorBridgeMat = null;
    earLeftLabelSprite = null;
    earRightLabelSprite = null;
    earBrainHaloL = null;
    earBrainHaloR = null;
    opticTractBridge = null;
    foveaRingL = null;
    foveaRingR = null;
    periphRingL = null;
    periphRingR = null;
    lastEarTextL = '';
    lastEarTextR = '';
  }
  if (brainGroupB) {
    scene.remove(brainGroupB);
    if (neuronGeomB) neuronGeomB.dispose();
    if (synapseGeomB) synapseGeomB.dispose();
  }
  if (callosumTitleSprite) {
    if (callosumTitleSprite.material?.map) callosumTitleSprite.material.map.dispose();
    callosumTitleSprite.material?.dispose();
    scene.remove(callosumTitleSprite);
    callosumTitleSprite = null;
  }
  if (neuronMat) neuronMat.dispose();
  if (synapseMat) synapseMat.dispose();

  // Single Unified Bicameral Stereo Connectome centered at (0, 0, 0)
  brainGroupA = new THREE.Group();
  brainGroupA.position.set(0, 0, 0);
  scene.add(brainGroupA);

  callosumTitleSprite = makeBrainLabelSprite('CEREBRO BICAMERAL ESTÉREO · QUIASMA + CONVERGENCIA + CALLOSO', '#67e8f9', 2.05);
  callosumTitleSprite.position.set(0, 18.2, 0);
  scene.add(callosumTitleSprite);

  const blockLabels = [
    ['OJO IZQ (FÓVEA/PERIF)', '#fde047', [-6.8, 5.2, -17.8], 1.3],
    ['OJO DER (FÓVEA/PERIF)', '#fde047', [6.8, 5.2, -17.8], 1.3],
    ['QUIASMA ÓPTICO', '#facc15', [0.0, 2.8, -6.5], 1.35],
    ['LGN (TÁLAMO)', '#fbbf24', [0.0, 3.0, 2.5], 1.35],
    ['OÍDO IZQ', '#38bdf8', [-19.0, -7.8, -1.5], 1.35],
    ['OÍDO DER', '#38bdf8', [19.0, -7.8, -1.5], 1.35],
    ['CONVERGENCIA AUDITIVA', '#22d3ee', [0.0, -7.6, -1.5], 1.4],
    ['HEMISFERIO IZQ · LENGUAJE', '#34d399', [-11.5, 11.4, 0.0], 1.65],
    ['HEMISFERIO DER · ESPACIO/PROSODIA', '#a78bfa', [11.5, 11.4, 0.0], 1.65],
    ['CUERPO CALLOSO', '#67e8f9', [0.0, 8.8, 0.0], 1.5],
    ['CORTEZA VISUAL (V1)', '#f59e0b', [0.0, 7.0, 16.0], 1.55],
    ['BOCA MOTORA (M1)', '#fb7185', [0.0, -12.4, -12.5], 1.5],
  ];
  for (const [txt, hex, pos, hWorld] of blockLabels) {
    const sp = makeBrainLabelSprite(txt, hex, hWorld);
    sp.position.set(pos[0], pos[1], pos[2]);
    brainGroupA.add(sp);
    if (txt.startsWith('OÍDO IZQ')) earLeftLabelSprite = sp;
    else if (txt.startsWith('OÍDO DER')) earRightLabelSprite = sp;
  }

  // Curved 3D Retinal Eyeball Cups + Fovea Core Rings + Periphery Rings (OJO IZQ / OJO DER)
  const makeCurvedRetinaCup = (cx) => {
    const cupGeo = new THREE.SphereGeometry(2.75, 24, 16, 0, Math.PI * 2, 0.0, Math.PI * 0.56);
    const cupMat = new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      wireframe: true,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
    const cup = new THREE.Mesh(cupGeo, cupMat);
    cup.position.set(cx, 1.2, -17.8);
    cup.rotation.x = -Math.PI * 0.5;
    brainGroupA.add(cup);

    const fovGeo = new THREE.RingGeometry(0.45, 1.15, 28);
    const fovMat = new THREE.MeshBasicMaterial({
      color: 0xfef08a,
      transparent: true,
      opacity: 0.45,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const fovRing = new THREE.Mesh(fovGeo, fovMat);
    fovRing.position.set(cx, 1.2, -20.55);
    brainGroupA.add(fovRing);

    const perGeo = new THREE.RingGeometry(1.75, 2.55, 32);
    const perMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.24,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const perRing = new THREE.Mesh(perGeo, perMat);
    perRing.position.set(cx, 1.2, -19.25);
    brainGroupA.add(perRing);
    return [fovRing, perRing];
  };
  [foveaRingL, periphRingL] = makeCurvedRetinaCup(-6.8);
  [foveaRingR, periphRingR] = makeCurvedRetinaCup(6.8);

  const makeEarHalo = (xPos) => {
    const hg = new THREE.RingGeometry(2.6, 3.3, 36);
    const hm = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const m = new THREE.Mesh(hg, hm);
    m.position.set(xPos, -4.5, -1.5);
    m.rotation.y = Math.PI * 0.5;
    brainGroupA.add(m);
    return m;
  };
  earBrainHaloL = makeEarHalo(-19.0);
  earBrainHaloR = makeEarHalo(19.0);

  // Dense Curved Optic Nerve -> Optic Chiasm (X-decussation) -> LGN -> Optic Radiations -> V1
  const optPos = [];
  const chiasmPt = new THREE.Vector3(0.0, 0.8, -6.5);
  const addOpticBundle = (pStart, pMid, pEnd, spread = 0.7) => {
    for (let k = 0; k < 6; k++) {
      const ang = (k / 6) * Math.PI * 2;
      const ox = Math.cos(ang) * spread;
      const oy = Math.sin(ang) * spread * 0.7;
      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(pStart[0] + ox * 0.5, pStart[1] + oy * 0.5, pStart[2]),
        new THREE.Vector3(pMid[0] + ox * 0.35, pMid[1] + oy * 0.35, pMid[2]),
        new THREE.Vector3(pEnd[0] + ox, pEnd[1] + oy, pEnd[2])
      );
      const pts = curve.getPoints(10);
      for (let s = 0; s < pts.length - 1; s++) {
        optPos.push(pts[s].x, pts[s].y, pts[s].z, pts[s + 1].x, pts[s + 1].y, pts[s + 1].z);
      }
    }
  };
  // Optic nerves -> Chiasm -> LGN (ipsilateral temporal + contralateral nasal X-crossing)
  addOpticBundle([-6.8, 1.2, -15.4], [-4.2, 0.9, -6.5], [-5.2, 0.5, 2.5], 0.55); // L temporal -> LGN_L
  addOpticBundle([-6.8, 1.2, -15.4], [chiasmPt.x, chiasmPt.y, chiasmPt.z], [5.2, 0.5, 2.5], 0.55); // L nasal -> LGN_R
  addOpticBundle([6.8, 1.2, -15.4], [4.2, 0.9, -6.5], [5.2, 0.5, 2.5], 0.55); // R temporal -> LGN_R
  addOpticBundle([6.8, 1.2, -15.4], [chiasmPt.x, chiasmPt.y, chiasmPt.z], [-5.2, 0.5, 2.5], 0.55); // R nasal -> LGN_L
  // LGN -> V1 Optic Radiations (fanning out toward occipital lobes)
  addOpticBundle([-5.2, 0.5, 2.5], [-8.8, 1.4, 9.2], [-7.2, 1.8, 16.0], 1.45);
  addOpticBundle([5.2, 0.5, 2.5], [8.8, 1.4, 9.2], [7.2, 1.8, 16.0], 1.45);
  const optGeo = new THREE.BufferGeometry();
  optGeo.setAttribute('position', new THREE.Float32BufferAttribute(optPos, 3));
  const optMat = new THREE.LineBasicMaterial({
    color: 0xfacc15,
    transparent: true,
    opacity: 0.42,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  opticTractBridge = new THREE.LineSegments(optGeo, optMat);
  brainGroupA.add(opticTractBridge);

  // Auditory Convergence guide fibers (Cochlea L/R -> Central IC -> Wernicke + Right Prefrontal Attention)
  const tractPos = [
    -19.0, -4.5, -1.5, 0.0, -4.5, -1.5,
    19.0, -4.5, -1.5, 0.0, -4.5, -1.5,
    0.0, -4.5, -1.5, -11.5, 4.0, 7.5,
    0.0, -4.5, -1.5, 10.5, 3.5, -7.0,
  ];
  const tractGeo = new THREE.BufferGeometry();
  tractGeo.setAttribute('position', new THREE.Float32BufferAttribute(tractPos, 3));
  const tractMat = new THREE.LineBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.34,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  brainGroupA.add(new THREE.LineSegments(tractGeo, tractMat));

  // Subtle midline commissural guide arches reinforcing the real Corpus Callosum R-STDP synapses
  const calPos = [];
  for (let i = 0; i < 36; i++) {
    const frac = i / 35;
    const zSpan = -6.5 + frac * 13.0;
    const archY = 3.2 + Math.sin(frac * Math.PI) * 4.2 + ((i % 3) - 1) * 0.7;
    const curve = new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(-8.5, 2.5 + ((i % 4) - 1.5) * 0.7, zSpan),
      new THREE.Vector3(0, archY, zSpan * 0.85),
      new THREE.Vector3(8.5, 2.5 + ((i % 4) - 1.5) * 0.7, zSpan)
    );
    const pts = curve.getPoints(8);
    for (let s = 0; s < pts.length - 1; s++) {
      calPos.push(pts[s].x, pts[s].y, pts[s].z, pts[s + 1].x, pts[s + 1].y, pts[s + 1].z);
    }
  }
  const calGeo = new THREE.BufferGeometry();
  calGeo.setAttribute('position', new THREE.Float32BufferAttribute(calPos, 3));
  const calMat = new THREE.LineBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.45,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  callosumBridge = new THREE.LineSegments(calGeo, calMat);
  callosumBridge.visible = true;
  brainGroupA.add(callosumBridge);

  // Unidirectional Descending Broca (0.0) -> Vocal Motor Mouth M1 (1.0) corticobulbar tracts
  const motorPos = [];
  const motorProg = [];
  const motorSteps = 10;
  for (let i = 0; i < 18; i++) {
    const frac = (i / 17) - 0.5;
    const curveM = new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(-10.5 + frac * 3.6, 3.2 + (i % 3) * 0.7, -9.0 + frac * 2.4),
      new THREE.Vector3(-6.2 + frac * 2.0, -3.5, -11.4),
      new THREE.Vector3(frac * 4.2, -9.4, -12.5 + (i % 2) * 0.6)
    );
    const ptsM = curveM.getPoints(motorSteps);
    for (let s = 0; s < ptsM.length - 1; s++) {
      motorPos.push(ptsM[s].x, ptsM[s].y, ptsM[s].z, ptsM[s + 1].x, ptsM[s + 1].y, ptsM[s + 1].z);
      motorProg.push(s / motorSteps, (s + 1) / motorSteps);
    }
  }
  const motorGeo = new THREE.BufferGeometry();
  motorGeo.setAttribute('position', new THREE.Float32BufferAttribute(motorPos, 3));
  motorGeo.setAttribute('aProgress', new THREE.Float32BufferAttribute(motorProg, 1));
  motorBridgeMat = new THREE.ShaderMaterial({
    vertexShader: MOTOR_TRACT_VERT,
    fragmentShader: MOTOR_TRACT_FRAG,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    uniforms: {
      uPhase: { value: 0.0 },
      uActive: { value: 0.0 },
    },
  });
  motorBridge = new THREE.LineSegments(motorGeo, motorBridgeMat);
  brainGroupA.add(motorBridge);

  neuronMat = new THREE.ShaderMaterial({
    vertexShader: NEURON_VERT,
    fragmentShader: NEURON_FRAG,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uRegionMask: { value: regionMask },
      uTime: { value: 0.0 },
      uGlowBoost: { value: glowBoost },
      uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
    },
  });

  function makeNeuronPoints(vBuf, rBuf, fBuf) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(posArr.slice(), 3));
    g.setAttribute('aColor', new THREE.BufferAttribute(colors.slice(), 3));
    g.setAttribute('aRegion', new THREE.BufferAttribute(regFloat.slice(), 1));
    g.setAttribute('aBaseSize', new THREE.BufferAttribute(baseSizes.slice(), 1));
    g.setAttribute('aNeuro', new THREE.BufferAttribute(neuroArr.slice(), 1));
    g.setAttribute('aVoltage', new THREE.BufferAttribute(vBuf, 1));
    g.setAttribute('aRate', new THREE.BufferAttribute(rBuf, 1));
    g.setAttribute('aFlash', new THREE.BufferAttribute(fBuf, 1));
    const pts = new THREE.Points(g, neuronMat);
    pts.frustumCulled = false;
    return [g, pts];
  }

  [neuronGeom, neuronPoints] = makeNeuronPoints(aVoltage, aRate, aFlash);
  brainGroupA.add(neuronPoints);
  neuronGeomB = null;
  neuronPointsB = null;

  // Build Top-K + Cochlea->A1 Excitatory Synapses LineSegments for both A & B
  const synEdgesBytes = decodeB64Bytes(msg.synapse_edges_b64);
  const synEdges = new Uint32Array(synEdgesBytes.buffer, synEdgesBytes.byteOffset, msg.displayed_synapses * 2);
  const synWBytes = decodeB64Bytes(msg.synapse_weights_b64);
  const synW = new Float32Array(synWBytes.buffer, synWBytes.byteOffset, msg.displayed_synapses);
  const kSyn = msg.displayed_synapses;

  const synPos = new Float32Array(kSyn * 6);
  const synCol = new Float32Array(kSyn * 6);
  const synSide = new Float32Array(kSyn * 2);
  const synWeightAttr = new Float32Array(kSyn * 2);
  const synRegPre = new Float32Array(kSyn * 2);
  const synRegPost = new Float32Array(kSyn * 2);
  aPulse = new Float32Array(kSyn * 2);
  aPulseB = new Float32Array(kSyn * 2);

  synPreToEdgeIndices = Array.from({ length: numNeurons }, () => []);
  synPreToEdgeIndicesB = Array.from({ length: numNeurons }, () => []);

  for (let e = 0; e < kSyn; e++) {
    const pre = synEdges[e * 2];
    const post = synEdges[e * 2 + 1];
    synPreToEdgeIndices[pre].push(e);
    synPreToEdgeIndicesB[pre].push(e);

    const v0 = e * 2;
    const v1 = v0 + 1;
    synPos[v0 * 3] = posArr[pre * 3];
    synPos[v0 * 3 + 1] = posArr[pre * 3 + 1];
    synPos[v0 * 3 + 2] = posArr[pre * 3 + 2];

    synPos[v1 * 3] = posArr[post * 3];
    synPos[v1 * 3 + 1] = posArr[post * 3 + 1];
    synPos[v1 * 3 + 2] = posArr[post * 3 + 2];

    const isMotorTract = (regArr[pre] === 5 || regArr[pre] === 10) && regArr[post] === 6;
    const isAudTract = regArr[pre] === 1 || (regArr[pre] === 2 && (regArr[post] === 3 || regArr[post] === 0));
    const isVisTract = regArr[pre] === 8;
    if (isMotorTract) {
      motorTractEdges.push(e);
      motorTractEdgeSet.add(e);
    }
    if (isAudTract) auditoryTractEdges.push(e);
    if (isVisTract) visualTractEdges.push(e);
    const cPre = isMotorTract ? [1.0, 0.42, 0.14] : isAudTract ? [0.22, 0.85, 1.0] : isVisTract ? [1.0, 0.82, 0.22] : (colorMap.get(regArr[pre]) || [0.5, 0.8, 1.0]);
    const cPost = isMotorTract ? [1.0, 0.16, 0.08] : isAudTract ? [0.40, 0.92, 1.0] : isVisTract ? [0.98, 0.62, 0.08] : (colorMap.get(regArr[post]) || [0.5, 0.8, 1.0]);
    synCol[v0 * 3] = cPre[0];
    synCol[v0 * 3 + 1] = cPre[1];
    synCol[v0 * 3 + 2] = cPre[2];
    synCol[v1 * 3] = cPost[0];
    synCol[v1 * 3 + 1] = cPost[1];
    synCol[v1 * 3 + 2] = cPost[2];

    synSide[v0] = 0.0;
    synSide[v1] = 1.0;
    const effW = isMotorTract ? Math.max(0.88, synW[e]) : (isAudTract || isVisTract) ? Math.max(0.75, synW[e]) : synW[e];
    synWeightAttr[v0] = effW;
    synWeightAttr[v1] = effW;
    synRegPre[v0] = regArr[pre];
    synRegPre[v1] = regArr[pre];
    synRegPost[v0] = regArr[post];
    synRegPost[v1] = regArr[post];
  }

  synapseMat = new THREE.ShaderMaterial({
    vertexShader: SYNAPSE_VERT,
    fragmentShader: SYNAPSE_FRAG,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uRegionMask: { value: regionMask },
      uSynOpacity: { value: synapsesEnabled ? synOpacity : 0.0 },
    },
  });

  function makeSynapseLines(pulseBuf) {
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', new THREE.BufferAttribute(synPos.slice(), 3));
    sg.setAttribute('aColor', new THREE.BufferAttribute(synCol.slice(), 3));
    sg.setAttribute('aSide', new THREE.BufferAttribute(synSide.slice(), 1));
    sg.setAttribute('aWeight', new THREE.BufferAttribute(synWeightAttr.slice(), 1));
    sg.setAttribute('aRegPre', new THREE.BufferAttribute(synRegPre.slice(), 1));
    sg.setAttribute('aRegPost', new THREE.BufferAttribute(synRegPost.slice(), 1));
    sg.setAttribute('aPulse', new THREE.BufferAttribute(pulseBuf, 1));
    const lines = new THREE.LineSegments(sg, synapseMat);
    lines.frustumCulled = false;
    return [sg, lines];
  }

  [synapseGeom, synapseLines] = makeSynapseLines(aPulse);
  brainGroupA.add(synapseLines);
  synapseGeomB = null;
  synapseLinesB = null;

  statNeurons.textContent = `${numNeurons.toLocaleString()}${msg.neuro_count ? ` (+${msg.neuro_count} NG)` : ''}`;
  statSynapses.textContent = `${msg.num_synapses.toLocaleString()} (${kSyn.toLocaleString()})`;
  if (btnGrowCortex) {
    btnGrowCortex.disabled = false;
    btnGrowCortex.textContent = '+ Neurogénesis';
  }
  buildRegionChips();

  if (msg.event === 'neurogenesis') {
    shockwaveLevel = 1.0;
    showToast('NEUROGÉNESIS ESTRUCTURAL ACTIVADA');
  }
}

function updateRegionRow(key, hz, dw) {
  const fill = document.getElementById(`bar-${key}`);
  const val = document.getElementById(`hz-${key}`);
  const dwEl = document.getElementById(`dw-${key}`);
  if (fill && val) {
    const pct = Math.min(100, (hz / 45.0) * 100.0);
    fill.style.width = `${pct.toFixed(1)}%`;
    val.textContent = `${hz.toFixed(1)} Hz`;
  }
  if (dwEl && dw !== undefined && dw !== null) {
    dwEl.textContent = `${dw >= 0 ? '+' : ''}${dw.toFixed(4)}`;
    dwEl.classList.toggle('pos', dw > 1e-5);
    dwEl.classList.toggle('neg', dw < -1e-5);
  }
}

const textDecoder = new TextDecoder();

function handleBinaryFrame(buf) {
  if (visualPaused || !neuronGeom || buf.byteLength < 20) return;
  const view = new DataView(buf);
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== 'NVC1') return;

  const metaLen = view.getUint32(4, true);
  const frameNeurons = view.getUint32(8, true);
  const simTimeMs = view.getFloat32(12, true);
  const activeCount = view.getUint32(16, true);
  if (frameNeurons !== numNeurons) return;

  const metaOffset = 20;
  const metaJson = textDecoder.decode(new Uint8Array(buf, metaOffset, metaLen));
  const meta = JSON.parse(metaJson);

  const actOffset = metaOffset + metaLen;
  const activeIdx = new Uint32Array(buf, actOffset, activeCount);
  const vOffset = actOffset + activeCount * 4;
  const vU8 = new Uint8Array(buf, vOffset, frameNeurons);
  const rateU8 = new Uint8Array(buf, vOffset + frameNeurons, frameNeurons);

  const aid = String(meta.agent_id || 'A').toUpperCase();
  const isB = aid === 'B' && Boolean(neuronGeomB);
  const tVolt = isB ? aVoltageB : aVoltage;
  const tRate = isB ? aRateB : aRate;
  const tFlash = isB ? aFlashB : aFlash;
  const tPulse = isB ? aPulseB : aPulse;
  const tNGeom = isB ? neuronGeomB : neuronGeom;
  const tSGeom = isB ? synapseGeomB : synapseGeom;
  const tPreEdges = isB ? synPreToEdgeIndicesB : synPreToEdgeIndices;

  const inv255 = 1.0 / 255.0;
  for (let i = 0; i < frameNeurons; i++) {
    tVolt[i] = vU8[i] * inv255;
    tRate[i] = rateU8[i] * inv255;
  }

  m1GateOpen = Boolean(meta.m1_gate_open || meta.phonation_gate);
  for (let j = 0; j < activeIdx.length; j++) {
    const nid = activeIdx[j];
    if (nid < numNeurons) {
      tFlash[nid] = 1.0;
      const edges = tPreEdges[nid];
      if (edges && edges.length > 0 && tPulse) {
        for (let e = 0; e < edges.length; e++) {
          const edgeId = edges[e];
          if (!m1GateOpen && motorTractEdgeSet.has(edgeId)) continue;
          tPulse[edgeId * 2] = 1.0;
          tPulse[edgeId * 2 + 1] = 1.0;
        }
      }
    }
  }
  if (m1GateOpen && tPulse && motorTractEdges.length > 0) {
    for (let k = 0; k < motorTractEdges.length; k++) {
      const eId = motorTractEdges[k];
      tPulse[eId * 2] = Math.max(tPulse[eId * 2], 0.95);
      tPulse[eId * 2 + 1] = Math.max(tPulse[eId * 2 + 1], 0.95);
    }
  }

  if (tNGeom) {
    tNGeom.attributes.aVoltage.needsUpdate = true;
    tNGeom.attributes.aRate.needsUpdate = true;
    tNGeom.attributes.aFlash.needsUpdate = true;
  }
  if (tSGeom) tSGeom.attributes.aPulse.needsUpdate = true;

  // Binaural stereo cues (Left Ear vs Right Ear ILD/ITD + pan + attention retention + ear point/tract illumination)
  if (meta.binaural && typeof meta.binaural === 'object') {
    const lRms = Number(meta.binaural.left_rms || 0);
    const rRms = Number(meta.binaural.right_rms || 0);
    const lHz = Number(meta.binaural.cochlea_left_hz || 0);
    const rHz = Number(meta.binaural.cochlea_right_hz || 0);
    binauralAzimuthRad = Number(meta.binaural.azimuth_rad || 0);
    binauralPan = Number(meta.binaural.pan || 0);
    attentionRetention = Number(meta.binaural.attention_retention || 0);

    const lAct = Math.max(0, Math.min(1, lRms * 2.5 + lHz / 65.0));
    const rAct = Math.max(0, Math.min(1, rRms * 2.5 + rHz / 65.0));
    if (tNGeom && baseSizesOrig && tNGeom.attributes.aBaseSize) {
      const szArr = tNGeom.attributes.aBaseSize.array;
      for (let k = 0; k < earLeftIdx.length; k++) {
        const idx = earLeftIdx[k];
        szArr[idx] = baseSizesOrig[idx] * (1.0 + 1.45 * lAct);
        if (lAct > 0.08) {
          tFlash[idx] = Math.max(tFlash[idx], lAct);
          tRate[idx] = Math.max(tRate[idx], lAct);
        }
      }
      for (let k = 0; k < earRightIdx.length; k++) {
        const idx = earRightIdx[k];
        szArr[idx] = baseSizesOrig[idx] * (1.0 + 1.45 * rAct);
        if (rAct > 0.08) {
          tFlash[idx] = Math.max(tFlash[idx], rAct);
          tRate[idx] = Math.max(tRate[idx], rAct);
        }
      }
      tNGeom.attributes.aBaseSize.needsUpdate = true;
      tNGeom.attributes.aFlash.needsUpdate = true;
      tNGeom.attributes.aRate.needsUpdate = true;
    }
    const maxEarAct = Math.max(lAct, rAct);
    if (tSGeom && tPulse && maxEarAct > 0.08 && auditoryTractEdges.length > 0) {
      for (let k = 0; k < auditoryTractEdges.length; k++) {
        const eId = auditoryTractEdges[k];
        tPulse[eId * 2] = Math.max(tPulse[eId * 2], maxEarAct);
        tPulse[eId * 2 + 1] = Math.max(tPulse[eId * 2 + 1], maxEarAct);
      }
      tSGeom.attributes.aPulse.needsUpdate = true;
    }
    if (earBrainHaloL) {
      earBrainHaloL.scale.setScalar(1.0 + 0.65 * lAct);
      earBrainHaloL.material.opacity = 0.14 + 0.78 * lAct;
      earBrainHaloL.material.color.setHex(lAct > 0.45 ? 0x22d3ee : 0x38bdf8);
    }
    if (earBrainHaloR) {
      earBrainHaloR.scale.setScalar(1.0 + 0.65 * rAct);
      earBrainHaloR.material.opacity = 0.14 + 0.78 * rAct;
      earBrainHaloR.material.color.setHex(rAct > 0.45 ? 0x22d3ee : 0x38bdf8);
    }
    const nowEarMs = performance.now();
    if (nowEarMs - lastEarLabelMs >= 160) {
      lastEarLabelMs = nowEarMs;
      const fmtEar = (base, rmsV, actV) => {
        if (actV <= 0.06) return base;
        const pct = Math.min(100, Math.round(actV * 100));
        const db = Math.round(20 * Math.log10(Math.max(0.01, rmsV || actV * 0.35)));
        return `${base} · ${pct}% (${db} dB)`;
      };
      const txtL = fmtEar('OÍDO IZQ', lRms, lAct);
      const txtR = fmtEar('OÍDO DER', rRms, rAct);
      if (earLeftLabelSprite && txtL !== lastEarTextL) {
        lastEarTextL = txtL;
        updateBrainLabelSpriteText(earLeftLabelSprite, txtL, lAct > 0.25 ? '#67e8f9' : '#38bdf8', 1.35);
      }
      if (earRightLabelSprite && txtR !== lastEarTextR) {
        lastEarTextR = txtR;
        updateBrainLabelSpriteText(earRightLabelSprite, txtR, rAct > 0.25 ? '#67e8f9' : '#38bdf8', 1.35);
      }
    }
    if (earBinauralLbl) {
      const panPct = Math.round(Math.abs(binauralPan) * 100);
      const dirTag = binauralPan < -0.05 ? `←I ${panPct}%` : (binauralPan > 0.05 ? `D→ ${panPct}%` : 'C');
      earBinauralLbl.textContent = `Izq/Der: ${lRms.toFixed(2)} / ${rRms.toFixed(2)} (${Math.round(lHz)}/${Math.round(rHz)}Hz) · At(${dirTag})`;
    }
  }
  if (meta.binocular && typeof meta.binocular === 'object') {
    visualFieldBias = Number(meta.binocular.field_bias || 0);
    foveaOnVal = Number(meta.binocular.fovea_on || 0);
    foveaOffVal = Number(meta.binocular.fovea_off || 0);
    periphMotionVal = Number(meta.binocular.periphery_motion || 0);
    fixXVal = Number(meta.binocular.fix_x || 0);
    fixYVal = Number(meta.binocular.fix_y || 0);
    saccadeDxVal = Number(meta.binocular.saccade_dx || 0);
    saccadeDyVal = Number(meta.binocular.saccade_dy || 0);
    saccadeActiveVal = Boolean(meta.binocular.saccade_active);

    const fovAct = Math.max(0, Math.min(1, foveaOnVal + foveaOffVal));
    const perAct = Math.max(0, Math.min(1, periphMotionVal));
    const visAct = Math.max(fovAct, perAct);
    if (tSGeom && tPulse && visAct > 0.08 && visualTractEdges.length > 0) {
      for (let k = 0; k < visualTractEdges.length; k++) {
        const eId = visualTractEdges[k];
        tPulse[eId * 2] = Math.max(tPulse[eId * 2], visAct);
        tPulse[eId * 2 + 1] = Math.max(tPulse[eId * 2 + 1], visAct);
      }
      tSGeom.attributes.aPulse.needsUpdate = true;
    }
    if (opticTractBridge) {
      opticTractBridge.material.opacity = 0.28 + 0.65 * visAct;
      opticTractBridge.material.color.setHex(saccadeActiveVal ? 0x22d3ee : (fovAct > 0.35 ? 0xfef08a : 0xfacc15));
    }
    if (foveaRingL && foveaRingR) {
      foveaRingL.material.opacity = 0.35 + 0.62 * fovAct;
      foveaRingR.material.opacity = 0.35 + 0.62 * fovAct;
      foveaRingL.scale.setScalar(1.0 + 0.35 * fovAct);
      foveaRingR.scale.setScalar(1.0 + 0.35 * fovAct);
    }
    if (periphRingL && periphRingR) {
      periphRingL.material.opacity = 0.18 + 0.72 * perAct;
      periphRingR.material.opacity = 0.18 + 0.72 * perAct;
      periphRingL.material.color.setHex(saccadeActiveVal ? 0x38bdf8 : 0xf59e0b);
      periphRingR.material.color.setHex(saccadeActiveVal ? 0x38bdf8 : 0xf59e0b);
    }
    if (retinaFoveaBadge) {
      const sacTag = saccadeActiveVal ? ' · SACADA!' : '';
      retinaFoveaBadge.textContent = `Fóvea ON:${foveaOnVal.toFixed(2)} OFF:${foveaOffVal.toFixed(2)} · Perif:${periphMotionVal.toFixed(2)}${sacTag}`;
    }
  }
  if (meta.callosum_rx !== undefined) {
    callosumPulseLevel = Math.max(callosumPulseLevel, 0.72);
  }
  if (meta.locomotion) {
    applyLocomotionUpdate(meta.locomotion);
  }

  // Only drive the shared HUD telemetry from Hemisferio Izquierdo (A) in unified mode
  if (aid !== 'A') return;

  // Update Top-Left HUD
  if (meta.num_neurons !== undefined && statNeurons) {
    statNeurons.textContent = Number(meta.num_neurons).toLocaleString();
  }
  if (meta.num_synapses !== undefined && statSynapses) {
    statSynapses.textContent = Number(meta.num_synapses).toLocaleString();
  }
  statActive.textContent = String(activeCount);
  statSimTime.textContent = `${(simTimeMs / 1000.0).toFixed(2)} s`;
  if (meta.rtf !== undefined) {
    statRtf.textContent = `${Number(meta.rtf).toFixed(2)}x`;
  }
  applyDaemonStateBadge(meta.state);
  if (meta.similarity !== null && meta.similarity !== undefined && meta.similarity > 0) {
    const epStr = meta.epoch ? `Ep ${meta.epoch} · ` : '';
    statSimScore.textContent = `${epStr}${(meta.similarity * 100).toFixed(1)}%`;
  } else if (meta.epoch) {
    statSimScore.textContent = `Ep ${meta.epoch}`;
  }
  qaQuestion.textContent = meta.question || 'Escucha libre / reposo';
  qaAnswer.textContent = meta.answer || '—';

  // Update all 8 regions + neurogenesis (Hz & ΔW)
  const dw = meta.region_dw || {};
  updateRegionRow('drosophila', meta.drosophila_hz || 0, dw.drosophila_core || 0);
  updateRegionRow('cochlea', meta.cochlea_hz || 0, dw.cochlea_input || 0);
  updateRegionRow('a1', meta.a1_hz || 0, dw.auditory_cortex_a1 || 0);
  updateRegionRow('wernicke', meta.wernicke_hz || 0, dw.wernicke_area || 0);
  updateRegionRow('arcuate', meta.arcuate_hz || 0, dw.arcuate_fasciculus || 0);
  updateRegionRow('broca', meta.broca_hz || 0, dw.broca_area || 0);
  updateRegionRow('m1', meta.m1_hz || 0, dw.motor_cortex_m1 || 0);
  updateRegionRow('gaba', meta.gaba_hz || 0, dw.gaba_safety || 0);
  updateRegionRow('optic', meta.optic_hz || 0, dw.optic_lobe || 0);
  updateRegionRow('neuro', meta.neuro_hz || 0, null);
  const avOpticEl = document.getElementById('val-av-optic');
  const avDwEl = document.getElementById('val-av-dw');
  const avWordEl = document.getElementById('val-av-word');
  if (avOpticEl) avOpticEl.textContent = `${Number(meta.optic_hz || 0).toFixed(1)} Hz`;
  if (avDwEl && meta.audiovisual_dw !== undefined) {
    avDwEl.textContent = `+${Number(meta.audiovisual_dw || 0).toFixed(4)}`;
  }
  if (avWordEl && meta.video_label) avWordEl.textContent = String(meta.video_label);

  // Neuromodulators & GABA safety
  const da = meta.dopamine || 0;
  document.getElementById('val-da').textContent = `${da >= 0 ? '+' : ''}${da.toFixed(3)}`;
  document.getElementById('val-ach').textContent = (meta.acetylcholine || 1).toFixed(3);
  document.getElementById('val-shunt').textContent = (meta.gaba_shunt || 0).toFixed(2);
  document.getElementById('val-risk').textContent = `${((meta.seizure_risk || 0) * 100).toFixed(1)}%`;

  // Acoustic monitor: Mic RMS, Cochlea 32-band spectrum, Vocal tract F0..F3
  const rms = Number(meta.mic_rms || 0);
  document.getElementById('val-mic-rms').textContent = rms.toFixed(4);
  document.getElementById('bar-mic-rms').style.width = `${Math.min(100, rms * 800.0).toFixed(1)}%`;
  if (meta.mic_device) {
    document.getElementById('mic-device').textContent = meta.mic_device;
  }
  if (Array.isArray(meta.cochlea_bands) && meta.cochlea_bands.length > 0) {
    for (let i = 0; i < 32; i++) {
      const v = Number(meta.cochlea_bands[i] || 0);
      const pct = Math.max(4, Math.min(100, v * 100));
      specBars[i].style.height = `${pct.toFixed(1)}%`;
    }
  }
  document.getElementById('val-voicing').textContent = (meta.voicing || 0).toFixed(3);
  document.getElementById('val-asp').textContent = (meta.aspiration || 0).toFixed(3);
  document.getElementById('val-f0').textContent = (meta.f0_hz || 150).toFixed(1);
  document.getElementById('val-f1').textContent = String(Math.round(meta.f1_hz || 550));
  document.getElementById('val-f2').textContent = String(Math.round(meta.f2_hz || 1575));
  document.getElementById('val-f3').textContent = String(Math.round(meta.f3_hz || 2550));

  // Sync Classroom Avatar + Laryngeal Gate + Retina Preview
  const gateOpen = Boolean(meta.phonation_gate);
  const ph = String(meta.active_phoneme || '_');
  const prevBoardKey = `${classroomState.phase}|${classroomState.question}|${classroomState.answer}|${classroomState.activePhoneme}|${classroomState.phonationGate}`;
  classroomState.phase = String(meta.classroom_phase || 'idle');
  classroomState.phonationGate = gateOpen;
  classroomState.activePhoneme = ph;
  if (meta.question !== undefined) classroomState.question = meta.question;
  if (meta.answer !== undefined && meta.answer !== '') classroomState.answer = meta.answer;
  classroomState.f1 = Number(meta.f1_hz || 550);
  classroomState.f2 = Number(meta.f2_hz || 1575);
  classroomState.voicing = Number(meta.voicing || 0);
  classroomState.cochleaHz = Number(meta.cochlea_hz || 0);
  classroomState.brocaHz = Number(meta.broca_hz || 0);
  classroomState.wernickeHz = Number(meta.wernicke_hz || 0);
  classroomState.retinaSalience = Number(meta.retina_salience || 0);
  classroomState.dopamine = Number(meta.dopamine || 0);
  classroomState.similarity = Number(meta.similarity || 0);

  if (phonationPill) {
    phonationPill.classList.toggle('active', gateOpen);
    phonationPill.textContent = gateOpen ? `Vocalizando /${ph}/` : 'Reposo · 0.0';
  }
  if (classroomPhaseLbl) {
    classroomPhaseLbl.textContent = `Fase: ${classroomState.phase}`;
  }
  if (meta.retina_preview && retinaCtx && typeof meta.retina_preview === 'string' && meta.retina_preview.length > 0) {
    drawRetinaAscii(meta.retina_preview);
  }
  if (meta.locomotion) {
    applyLocomotionUpdate(meta.locomotion);
  }
  const nextBoardKey = `${classroomState.phase}|${classroomState.question}|${classroomState.answer}|${classroomState.activePhoneme}|${classroomState.phonationGate}`;
  if (nextBoardKey !== prevBoardKey) redrawBlackboard();

  if (meta.event === 'exact_match_reward' && da > 0) {
    triggerRewardBadge(meta.reward_badge || `+DA RECOMPENSA (${da >= 0 ? '+' : ''}${da.toFixed(2)})`);
  } else if (meta.event === 'dopamine_burst') {
    showToast(`REFUERZO DOPAMINA (${da >= 0 ? '+' : ''}${da.toFixed(2)})`);
  } else if (meta.event === 'dopamine_dip') {
    clearRewardBadge();
    showToast(`CORRECCIÓN DOPAMINA (${da.toFixed(2)})`);
  } else if (meta.event === 'motor_probe') {
    showToast('BROCA MOTOR PROBE -> M1');
  } else if (meta.event === 'prune') {
    showToast('PODA SINÁPTICA COMPLETADA');
  }
}

// WebSocket connection loop with automatic reconnect
function connectWebSocket() {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  activeWs = ws;

  ws.onopen = () => {
    wsDot.classList.add('online');
    wsStatus.textContent = 'En vivo (WS)';
  };

  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'topology') applyTopology(msg);
      else if (msg.type === 'cmd_result') handleCommandResult(msg);
      else if (msg.type === 'classroom_audio') handleClassroomAudio(msg);
      else if (msg.type === 'student_speech') handleStudentSpeech(msg);
      else if (msg.type === 'peer_state') applyPeerStateUpdate(msg);
      else if (msg.type === 'bicameral_state') applyBicameralState(Boolean(msg.enabled));
      else if (msg.type === 'callosum_pulse') {
        callosumPulseLevel = Math.max(callosumPulseLevel, Number(msg.intensity || 0.85));
      } else if (msg.type === 'llm_peer_speech') {
        const llmTxt = String(msg.text || '');
        const bWord = String(msg.board_word || msg.target_word || '');
        llmIntent = String(msg.intent || 'teach_board');
        if (dlgLlmEl) dlgLlmEl.textContent = llmTxt || '—';
        if (bWord) {
          classroomState.question = `Tutor LLM: "${bWord}"`;
          classroomState.answer = classroomState.answer || '—';
          redrawBlackboard();
        }
        llmSpeakingUntilMs = performance.now() + 2600;
        peerSpeakingAgent = 'LLM';
        peerSpeakingUntilMs = performance.now() + 2600;
        showToast(`TUTOR LLM: "${llmTxt}"`);
        if (cmdStatus) cmdStatus.textContent = `Tutor LLM [${msg.backend || 'llm'}]: "${llmTxt}" -> Pizarra: "${bWord}"`;
        speakSpanishLLM(llmTxt);
      } else if (msg.type === 'social_exchange') {
        const txt = msg.text || (Array.isArray(msg.phonemes) ? msg.phonemes.join('') : '');
        showToast(`DIÁLOGO ${msg.from_agent} → ${msg.to_agent}: "${txt}"`);
        if (cmdStatus) cmdStatus.textContent = `Turno social #${msg.turn_depth || 1}: Cerebro ${msg.from_agent} -> Cerebro ${msg.to_agent} ("${txt}")`;
      }
    } else if (ev.data instanceof ArrayBuffer) {
      handleBinaryFrame(ev.data);
    }
  };

  ws.onclose = () => {
    if (activeWs === ws) activeWs = null;
    wsDot.classList.remove('online');
    wsStatus.textContent = 'Reconectando...';
    setTimeout(connectWebSocket, 1200);
  };
}
connectWebSocket();

// Interactive Brain Daemon Button Handlers + Keyboard Shortcuts
document.getElementById('btn-da-pos').addEventListener('click', () => {
  sendBrainCommand({ cmd: 'inject_reward', delta: 0.85 });
});
document.getElementById('btn-da-neg').addEventListener('click', () => {
  sendBrainCommand({ cmd: 'inject_reward', delta: -0.85 });
});
document.getElementById('btn-motor-probe').addEventListener('click', () => {
  sendBrainCommand({ cmd: 'motor_probe', duration_ms: 250.0 });
});
document.getElementById('btn-prune').addEventListener('click', () => {
  sendBrainCommand({ cmd: 'prune', min_weight: 0.01 });
});
if (btnGrowCortex) {
  btnGrowCortex.addEventListener('click', () => {
    btnGrowCortex.disabled = true;
    btnGrowCortex.textContent = 'Creciendo...';
    cmdStatus.textContent = 'Expandiendo corteza (+2,048 neuronas + Calloso)...';
    sendBrainCommand({ cmd: 'grow_cortex', add_neurons: 2048 });
  });
}
document.getElementById('btn-save').addEventListener('click', () => {
  sendBrainCommand({ cmd: 'save_now' });
});
btnSleepToggle.addEventListener('click', () => {
  sendBrainCommand({ cmd: 'toggle_sleep' });
});

function applyPeerStateUpdate(msg) {
  if (!msg || typeof msg !== 'object') return;
  const aid = String(msg.agent_id || 'B').toUpperCase();
  if (aid !== 'B') return;
  if (msg.locomotion) {
    // Keep Alumno B offset on the right side of the classroom so both avatars stay clearly separated
    peerBState.targetX = Math.max(0.55, Math.min(2.6, Number(msg.locomotion.x || 0) + 1.55));
    peerBState.targetZ = Math.max(0.95, Math.min(3.2, Number(msg.locomotion.z || 2.35)));
    peerBState.targetYaw = Number(msg.locomotion.yaw || -2.85);
    peerBState.isSeated = Boolean(msg.locomotion.is_seated);
  }
  peerBState.phonationGate = Boolean(msg.phonation_gate);
  peerBState.activePhoneme = String(msg.active_phoneme || '_');
  peerBState.phase = String(msg.classroom_phase || 'idle');
  if (msg.vocal) {
    peerBState.f1 = Number(msg.vocal.f1_hz || 500);
    peerBState.f2 = Number(msg.vocal.f2_hz || 1400);
  }
  if (msg.region_rates_hz) {
    peerBState.brocaHz = Number(msg.region_rates_hz.broca_area || 0);
    peerBState.wernickeHz = Number(msg.region_rates_hz.wernicke_area || 0);
    peerBState.cochleaHz = Number(msg.region_rates_hz.cochlea_input || 0);
  }
  if (msg.dopamine !== undefined) peerBState.dopamine = Number(msg.dopamine);
}

document.querySelectorAll('.agent-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const aid = String(btn.dataset.agent || 'A').toUpperCase();
    sendBrainCommand({ cmd: 'select_agent', agent_id: aid });
  });
});

const btnLlmTalk = document.getElementById('btn-llm-talk');
if (btnLlmTalk) {
  btnLlmTalk.addEventListener('click', () => {
    sendBrainCommand({
      cmd: 'llm_peer_prompt',
      text: classroomState.answer || '',
      source_dx: Number((walkB.x - walkA.x).toFixed(3)),
      source_dz: Number((walkB.z - walkA.z).toFixed(3)),
    });
  });
}

const btnClassMode = document.getElementById('btn-class-mode');
if (btnClassMode) {
  btnClassMode.addEventListener('click', () => {
    classroomMode = classroomMode === 'class' ? 'free' : 'class';
    btnClassMode.classList.toggle('active', classroomMode === 'class');
    btnClassMode.textContent = classroomMode === 'class' ? 'Modo Clase' : 'Modo Libre';
    showToast(classroomMode === 'class' ? 'MODO CLASE: ALUMNO SENTADO' : 'MODO LIBRE: EXPLORACIÓN');
  });
}

// UI 3D Controls
const btnPause = document.getElementById('btn-pause');
function togglePause() {
  visualPaused = !visualPaused;
  btnPause.textContent = visualPaused ? 'Reanudar (Espacio)' : 'Pausar (Espacio)';
  btnPause.classList.toggle('primary', !visualPaused);
}
btnPause.addEventListener('click', togglePause);

window.addEventListener('keydown', (e) => {
  const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
  if (tag === 'INPUT' || tag === 'TEXTAREA') return;
  if (e.code === 'Space' && tag !== 'BUTTON') {
    e.preventDefault();
    togglePause();
    return;
  }
  const k = e.key.toLowerCase();
  if (k === '+' || k === '=') {
    sendBrainCommand({ cmd: 'inject_reward', delta: 0.85 });
  } else if (k === '-' || k === '_') {
    sendBrainCommand({ cmd: 'inject_reward', delta: -0.85 });
  } else if (k === 'm') {
    sendBrainCommand({ cmd: 'motor_probe', duration_ms: 250.0 });
  } else if (k === 'x') {
    sendBrainCommand({ cmd: 'prune', min_weight: 0.01 });
  } else if (k === 's') {
    sendBrainCommand({ cmd: 'save_now' });
  } else if (k === 'h') {
    toggleHudVisibility();
  }
});

const btnToggleHud = document.getElementById('btn-toggle-hud');
let hudHidden = false;
function toggleHudVisibility() {
  hudHidden = !hudHidden;
  document.body.classList.toggle('hud-hidden', hudHidden);
  if (btnToggleHud) {
    btnToggleHud.classList.toggle('active', hudHidden);
    btnToggleHud.textContent = hudHidden ? 'Mostrar HUD (H)' : 'Ocultar HUD (H)';
  }
}
if (btnToggleHud) {
  btnToggleHud.addEventListener('click', toggleHudVisibility);
}
document.querySelectorAll('.collapse-btn').forEach((btn) => {
  btn.addEventListener('click', (ev) => {
    ev.stopPropagation();
    const card = btn.closest('.hud-card');
    if (!card) return;
    const collapsed = card.classList.toggle('collapsed');
    btn.textContent = collapsed ? '+' : '−';
  });
});

const btnAutoRotate = document.getElementById('btn-autorotate');
btnAutoRotate.addEventListener('click', () => {
  controls.autoRotate = !controls.autoRotate;
  btnAutoRotate.classList.toggle('active', controls.autoRotate);
});

document.querySelectorAll('.preset-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (viewMode === 'classroom') setViewMode('brain');
    const view = btn.dataset.view;
    if (view === 'speech') {
      camera.position.set(-30, 8, 2);
      controls.target.set(-12, 4, -1);
    } else if (view === 'dorsal') {
      camera.position.set(-4, 38, 12);
      controls.target.set(-3, 2, 0);
    } else {
      camera.position.set(-34, 14, 28);
      controls.target.set(-3, 2, 0);
    }
    controls.update();
  });
});

document.getElementById('btn-only-speech').addEventListener('click', () => {
  for (const r of regionDefs) regionMask[r.id] = r.speech ? 1.0 : 0.0;
  buildRegionChips();
});
document.getElementById('btn-all-regions').addEventListener('click', () => {
  regionMask.fill(1.0);
  buildRegionChips();
});

document.getElementById('chk-synapses').addEventListener('change', (e) => {
  synapsesEnabled = e.target.checked;
  if (synapseMat) synapseMat.uniforms.uSynOpacity.value = synapsesEnabled ? synOpacity : 0.0;
});
document.getElementById('rng-syn-opacity').addEventListener('input', (e) => {
  synOpacity = parseFloat(e.target.value);
  if (synapseMat && synapsesEnabled) synapseMat.uniforms.uSynOpacity.value = synOpacity;
});
document.getElementById('rng-glow').addEventListener('input', (e) => {
  glowBoost = parseFloat(e.target.value);
  if (neuronMat) neuronMat.uniforms.uGlowBoost.value = glowBoost;
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  if (neuronMat) neuronMat.uniforms.uPixelRatio.value = Math.min(window.devicePixelRatio || 1, 2);
});

// 60 FPS Render & Exponential Thought-Decay Loop
let lastWall = performance.now();
let fpsAcc = 0;
let fpsFrames = 0;

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, Math.max(0.001, (now - lastWall) / 1000.0));
  lastWall = now;

  fpsAcc += dt;
  fpsFrames += 1;
  if (fpsAcc >= 0.5) {
    statFps.textContent = `${Math.round(fpsFrames / fpsAcc)} FPS`;
    fpsAcc = 0;
    fpsFrames = 0;
  }

  if (!visualPaused) {
    const decayN = Math.exp(-dt * 4.5);
    const decayS = Math.exp(-dt * 5.2);
    for (const [fArr, ng] of [[aFlash, neuronGeom], [aFlashB, neuronGeomB]]) {
      if (fArr && ng) {
        for (let i = 0; i < fArr.length; i++) {
          if (fArr[i] > 0.004) fArr[i] *= decayN;
          else fArr[i] = 0.0;
        }
        ng.attributes.aFlash.needsUpdate = true;
      }
    }
    for (const [pArr, sg] of [[aPulse, synapseGeom], [aPulseB, synapseGeomB]]) {
      if (pArr && sg) {
        for (let i = 0; i < pArr.length; i++) {
          if (pArr[i] > 0.004) pArr[i] *= decayS;
          else pArr[i] = 0.0;
        }
        sg.attributes.aPulse.needsUpdate = true;
      }
    }
    if (neuronMat) {
      neuronMat.uniforms.uTime.value = now * 0.001;
    }
    if (callosumBridge) {
      callosumPulseLevel = Math.max(0.28, callosumPulseLevel * Math.exp(-dt * 2.6));
      callosumBridge.material.opacity = 0.22 + 0.72 * callosumPulseLevel;
      callosumBridge.material.color.setHex(callosumPulseLevel > 0.65 ? 0x67e8f9 : 0x38bdf8);
    }
    if (motorBridgeMat) {
      const mActive = Boolean(classroomState.phonationGate || m1GateOpen);
      const targetAct = mActive ? Math.min(1.0, 0.70 + classroomState.brocaHz / 35.0) : 0.0;
      motorBridgeMat.uniforms.uActive.value += (targetAct - motorBridgeMat.uniforms.uActive.value) * Math.min(1.0, dt * 10.0);
      if (mActive || motorBridgeMat.uniforms.uActive.value > 0.03) {
        // Strictly descending 0 -> 1 wave from Broca down to Boca Motora M1
        motorBridgeMat.uniforms.uPhase.value = (motorBridgeMat.uniforms.uPhase.value + dt * 2.4) % 1.0;
      }
    }
    if (shockwaveLevel > 0.005) {
      shockwaveLevel *= Math.exp(-dt * 2.4);
      ringMat.color.setHex(0xfff8e1);
      ringMat.opacity = 0.35 + 0.65 * shockwaveLevel;
    } else {
      ringMat.color.setHex(0x1e335c);
      ringMat.opacity = 0.35;
    }
  }

  controls.update();
  classroomControls.update();

  // Real Autonomous Waypoint Locomotion (full walkable classroom x∈[-6.5,6.5], z∈[-5.0,5.5]) + Walking Gait
  const tNow = now * 0.001;
  const smoothT = Math.min(1.0, dt * 8.0);
  const socialNow = performance.now();
  const peerTalkActive = Boolean(peerSpeakingAgent && socialNow < peerSpeakingUntilMs);
  const isListening = classroomState.phase === 'listening' || classroomState.cochleaHz > 6.0;
  const isSpeaking = Boolean(classroomState.phonationGate);
  const isAutonomous = locoState.mode === 'autonomous';

  function pickRoomWaypoint(ws, otherWs, agentTag) {
    const r = Math.random();
    if (videoPlayMode !== 'none' && r < 0.55) {
      ws.wpX = (agentTag === 'A' ? -1.4 : 1.4) + (Math.random() - 0.5) * 1.4;
      ws.wpZ = -2.4 + (Math.random() - 0.5) * 1.0;
    } else if (peerTalkActive && peerSpeakingAgent === 'LLM') {
      ws.wpX = Math.max(-5.8, Math.min(5.8, walkB.x + (Math.random() - 0.5) * 1.5));
      ws.wpZ = Math.max(-4.2, Math.min(4.8, walkB.z + (Math.random() - 0.5) * 1.5));
    } else if (otherWs && r < 0.72) {
      const ang = Math.random() * Math.PI * 2;
      ws.wpX = Math.max(-5.8, Math.min(5.8, otherWs.x + Math.cos(ang) * 1.75));
      ws.wpZ = Math.max(-4.2, Math.min(4.8, otherWs.z + Math.sin(ang) * 1.75));
    } else {
      ws.wpX = -5.8 + Math.random() * 11.6;
      ws.wpZ = -4.2 + Math.random() * 9.0;
    }
    // Keep clear of the desk/chair obstacle around (-1.3, 0.9)
    if (Math.hypot(ws.wpX - (-1.3), ws.wpZ - 0.9) < 1.3) {
      ws.wpX = ws.wpX >= -1.3 ? 0.5 : -3.1;
    }
  }

  function stepAvatarWalk(ws, otherWs, activeWalk, focusTarget, dtSec, tSec, agentTag, curDrive) {
    if (activeWalk) {
      const dx = ws.wpX - ws.x;
      const dz = ws.wpZ - ws.z;
      const dist = Math.hypot(dx, dz);
      if (tSec < ws.pauseUntil) {
        ws.speed *= Math.max(0.0, 1.0 - dtSec * 6.0);
        if (focusTarget) {
          const gy = Math.atan2(focusTarget.x - ws.x, focusTarget.z - ws.z);
          const dy = Math.atan2(Math.sin(gy - ws.yaw), Math.cos(gy - ws.yaw));
          ws.yaw += dy * Math.min(1.0, dtSec * 3.5);
        }
      } else if (dist < 0.30) {
        ws.speed *= Math.max(0.0, 1.0 - dtSec * 6.0);
        ws.pauseUntil = tSec + 1.4 + Math.random() * 2.2;
        pickRoomWaypoint(ws, otherWs, agentTag);
      } else {
        const targetSpeed = Math.min(1.35, 0.75 + 0.55 * curDrive) * Math.min(1.0, dist / 0.85);
        ws.speed += (targetSpeed - ws.speed) * Math.min(1.0, dtSec * 4.2);
        const dirX = dx / dist;
        const dirZ = dz / dist;
        // Turn whole body toward direction of travel
        const travelYaw = Math.atan2(dirX, dirZ);
        const dYawW = Math.atan2(Math.sin(travelYaw - ws.yaw), Math.cos(travelYaw - ws.yaw));
        ws.yaw = Math.atan2(Math.sin(ws.yaw + dYawW * Math.min(1.0, dtSec * 4.8)), Math.cos(ws.yaw + dYawW * Math.min(1.0, dtSec * 4.8)));

        let nx = ws.x + dirX * ws.speed * dtSec;
        let nz = ws.z + dirZ * ws.speed * dtSec;
        // Soft repulsion from desk/chair (-1.3, 0.9) and peer avatar
        const dDesk = Math.hypot(nx - (-1.3), nz - 0.9);
        if (dDesk > 1e-4 && dDesk < 1.25) {
          nx = -1.3 + ((nx + 1.3) / dDesk) * 1.25;
          nz = 0.9 + ((nz - 0.9) / dDesk) * 1.25;
        }
        if (otherWs) {
          const dPeer = Math.hypot(nx - otherWs.x, nz - otherWs.z);
          if (dPeer > 1e-4 && dPeer < 1.15) {
            nx = otherWs.x + ((nx - otherWs.x) / dPeer) * 1.15;
            nz = otherWs.z + ((nz - otherWs.z) / dPeer) * 1.15;
          }
        }
        ws.x = Math.max(-6.5, Math.min(6.5, nx));
        ws.z = Math.max(-4.8, Math.min(5.2, nz));
        ws.walkPhase += dtSec * (4.5 + ws.speed * 5.2);
      }
    } else {
      ws.speed *= Math.max(0.0, 1.0 - dtSec * 6.0);
    }
  }

  const neuralCuriosity = Math.max(
    0.35,
    Math.min(1.0, (classroomState.brocaHz + classroomState.wernickeHz + classroomState.cochleaHz + 4.0) / 16.0)
  );
  const focusA = (peerTalkActive && peerSpeakingAgent === 'LLM')
    ? { x: walkB.x, z: walkB.z }
    : { x: 0, z: -5.34 };

  if (classroomMode === 'class') {
    // Student sits neatly on wooden chair at (0.0, 1.50) facing blackboard & Tutor LLM
    const tx = 0.0;
    const tz = 1.50;
    const tyaw = Math.PI;
    walkA.x += (tx - walkA.x) * Math.min(1.0, dt * 6.0);
    walkA.z += (tz - walkA.z) * Math.min(1.0, dt * 6.0);
    const dY = Math.atan2(Math.sin(tyaw - walkA.yaw), Math.cos(tyaw - walkA.yaw));
    walkA.yaw = Math.atan2(Math.sin(walkA.yaw + dY * Math.min(1.0, dt * 6.0)), Math.cos(walkA.yaw + dY * Math.min(1.0, dt * 6.0)));
    walkA.speed = 0.0;
    locoState.x = walkA.x;
    locoState.z = walkA.z;
    locoState.yaw = walkA.yaw;
    locoState.isSeated = Math.hypot(walkA.x - tx, walkA.z - tz) < 0.35;
  } else if (isAutonomous) {
    stepAvatarWalk(walkA, walkB, true, focusA, dt, tNow, 'A', neuralCuriosity);
    locoState.x = walkA.x;
    locoState.z = walkA.z;
    locoState.yaw = walkA.yaw;
    locoState.isSeated = false;
  } else {
    const dxPos = locoState.targetX - locoState.x;
    const dzPos = locoState.targetZ - locoState.z;
    locoState.x += dxPos * smoothT;
    locoState.z += dzPos * smoothT;
    const dYaw = Math.atan2(Math.sin(locoState.targetYaw - locoState.yaw), Math.cos(locoState.targetYaw - locoState.yaw));
    locoState.yaw += dYaw * smoothT;
    walkA.x = locoState.x;
    walkA.z = locoState.z;
    walkA.yaw = locoState.yaw;
    walkA.speed = Math.min(1.5, Math.hypot(dxPos, dzPos) / Math.max(0.01, dt));
    walkA.walkPhase += dt * (walkA.speed * 7.5);
  }

  // Head localization: follow binaural lateralization/attention retention, visual field bias, or speaking Tutor
  const attnBoost = 1.0 + 0.55 * attentionRetention;
  const stereoTurn = Math.max(-0.52, Math.min(0.52, (-binauralAzimuthRad * 0.45 - binauralPan * 0.25) * attnBoost - visualFieldBias * 0.14));
  if (focusA && (peerTalkActive || classroomMode === 'class' || attentionRetention > 0.05)) {
    const dyFocus = Math.atan2(focusA.x - walkA.x, focusA.z - walkA.z) - walkA.yaw;
    const targetHead = (peerTalkActive && attentionRetention < 0.15)
      ? Math.max(-0.42, Math.min(0.42, Math.atan2(Math.sin(dyFocus), Math.cos(dyFocus))))
      : stereoTurn;
    headSearchYaw += (targetHead - headSearchYaw) * Math.min(1.0, dt * 4.5);
  } else {
    headSearchYaw += (0.08 * Math.sin(tNow * 0.75) - headSearchYaw) * Math.min(1.0, dt * 3.0);
  }

  const walkBobA = !locoState.isSeated && walkA.speed > 0.06 ? Math.abs(Math.sin(walkA.walkPhase)) * 0.032 * Math.min(1.0, walkA.speed) : 0.0;
  studentAvatar.position.set(locoState.x, (locoState.isSeated ? -0.06 : 0.0) + walkBobA, locoState.z);
  studentAvatar.rotation.y = locoState.yaw;
  studentTorso.rotation.x = !locoState.isSeated ? 0.09 * Math.min(1.0, walkA.speed) : 0.0;

  if (locoState.isSeated) {
    leftLegPivot.rotation.x = -Math.PI * 0.42;
    rightLegPivot.rotation.x = -Math.PI * 0.42;
    leftArmPivot.rotation.x = -0.35;
    rightArmPivot.rotation.x = -0.35;
    seatHaloMat.color.setHex(0x10b981);
    seatHaloMat.opacity = 0.58 + 0.16 * Math.sin(tNow * 3.0);
  } else {
    const stride = walkA.speed > 0.05 ? Math.sin(walkA.walkPhase) * Math.min(0.72, walkA.speed * 0.56) : 0.0;
    leftLegPivot.rotation.x = stride;
    rightLegPivot.rotation.x = -stride;
    leftArmPivot.rotation.x = -stride * 0.72;
    rightArmPivot.rotation.x = stride * 0.72;
    seatHaloMat.color.setHex(bicameralMode ? 0x22d3ee : (locoState.spatialDa >= 0 ? 0x38bdf8 : 0xf59e0b));
    seatHaloMat.opacity = 0.28 + 0.12 * Math.sin(tNow * 2.2);
  }

  // Subtle breathing + gentle head nod
  studentHeadGroup.rotation.x = isSpeaking
    ? -0.05 + 0.04 * Math.sin(tNow * 14.0)
    : (isListening ? -0.04 : 0.02 * Math.sin(tNow * 1.4));
  studentHeadGroup.rotation.y = headSearchYaw;

  // Tracking Eyes aiming cleanly forward/blackboard + biomimetic micro-saccades
  const eyeYaw = (classroomState.phase === 'listening' ? 0.08 : 0.02 * Math.sin(tNow * 0.7)) - fixXVal * 0.45;
  const eyePitch = -fixYVal * 0.35;
  leftEyeGroup.rotation.y = eyeYaw;
  rightEyeGroup.rotation.y = eyeYaw;
  leftEyeGroup.rotation.x = eyePitch;
  rightEyeGroup.rotation.x = eyePitch;

  // Cortical Brain Glow inside cranial dome
  const brainAct = Math.min(1.0, (classroomState.brocaHz + classroomState.wernickeHz) / 45.0);
  corticalHaloMat.opacity = 0.14 + 0.55 * brainAct;
  corticalHaloMat.color.setHex(bicameralMode ? 0x22d3ee : (isSpeaking ? 0x00e676 : (isListening ? 0x00e5ff : 0x38bdf8)));

  // Student Cochlea Ear Waves (own hearing / peer dialogue)
  const earAct = Math.min(1.0, classroomState.cochleaHz / 30.0);
  if (earAct > 0.08) {
    const ep = (tNow * 3.0) % 1.0;
    earRingL.scale.setScalar(0.85 + 0.9 * ep);
    earRingR.scale.setScalar(0.85 + 0.9 * ep);
    earWaveMatL.opacity = earAct * (1.0 - ep);
    earWaveMatR.opacity = earAct * (1.0 - ep);
  } else {
    earWaveMatL.opacity = 0.0;
    earWaveMatR.opacity = 0.0;
  }

  // Strictly Laryngeal-Gated Mouth Articulation (0.0 closed when phonationGate == false)
  if (isSpeaking) {
    const jawNorm = Math.max(0.18, Math.min(1.0, (classroomState.f1 - 240.0) / 560.0));
    const spreadNorm = Math.max(0.75, Math.min(1.35, 0.75 + 0.60 * ((classroomState.f2 - 700.0) / 1850.0)));
    const osc = 0.72 + 0.28 * Math.sin(tNow * 26.0);
    const openAmt = jawNorm * osc;
    mouthInterior.scale.set(spreadNorm, Math.max(0.08, openAmt * 1.15), 1.0);
    upperLip.position.y = -0.105 + 0.014 * openAmt;
    lowerLip.position.y = -0.125 - 0.048 * openAmt;
    upperLip.scale.x = spreadNorm;
    lowerLip.scale.x = spreadNorm;
    const vw = (tNow * 4.5) % 1.0;
    studentVocalRing.scale.setScalar(1.0 + 1.8 * vw);
    vocalWaveMat.opacity = 0.78 * (1.0 - vw);
  } else {
    mouthInterior.scale.set(1.0, 0.015, 1.0);
    upperLip.position.y = -0.112;
    lowerLip.position.y = -0.122;
    upperLip.scale.x = 1.0;
    lowerLip.scale.x = 1.0;
    vocalWaveMat.opacity = 0.0;
  }

  if (videoPlayMode === 'file' && videoEl && videoEl.readyState >= 2 && boardTexCtx) {
    boardTexCtx.fillStyle = '#020617';
    boardTexCtx.fillRect(0, 0, 1024, 512);
    boardTexCtx.drawImage(videoEl, 0, 0, 1024, 446);
    boardTexCtx.fillStyle = 'rgba(2, 6, 23, 0.90)';
    boardTexCtx.fillRect(0, 446, 1024, 66);
    const liveSeg = getActiveVideoTargetText(videoEl.currentTime || 0, activeVideoTarget || 'video', [], 0);
    boardTexCtx.fillStyle = '#7dd3fc';
    boardTexCtx.font = 'bold 26px Segoe UI, sans-serif';
    boardTexCtx.fillText(`PIZARRA VIDEO: "${liveSeg.slice(0, 46)}"`, 24, 488);
    if (rewardBoardText && performance.now() < rewardBoardUntilMs) {
      boardTexCtx.fillStyle = '#34d399';
      boardTexCtx.fillRect(670, 454, 336, 46);
      boardTexCtx.fillStyle = '#042f2e';
      boardTexCtx.font = 'bold 20px Consolas, monospace';
      boardTexCtx.fillText(rewardBoardText.slice(0, 28), 682, 484);
    }
    boardTexture.needsUpdate = true;
  }

  // Animate Purposeful Tutor LLM Avatar (stands beside blackboard in Class Mode, only steps intentionally)
  studentAvatarB.visible = true;
  {
    const isSpeakingLLM = socialNow < llmSpeakingUntilMs;
    if (classroomMode === 'class') {
      // Intentional targets: near blackboard when teaching word, closer to desk when praising/listening
      if (isSpeakingLLM && llmIntent === 'teach_board') {
        walkB.wpX = 1.65;
        walkB.wpZ = -3.35;
      } else if (isSpeakingLLM && llmIntent === 'praise') {
        walkB.wpX = 1.15;
        walkB.wpZ = -1.65;
      } else {
        walkB.wpX = 1.55;
        walkB.wpZ = -2.65;
      }
      const dxL = walkB.wpX - walkB.x;
      const dzL = walkB.wpZ - walkB.z;
      const distL = Math.hypot(dxL, dzL);
      if (distL > 0.12) {
        walkB.speed = Math.min(1.05, distL * 1.4);
        walkB.x += (dxL / distL) * walkB.speed * dt;
        walkB.z += (dzL / distL) * walkB.speed * dt;
        walkB.walkPhase += dt * (4.0 + walkB.speed * 5.0);
      } else {
        walkB.speed *= Math.max(0.0, 1.0 - dt * 6.0);
      }
      // Face blackboard briefly if teaching board while quiet, otherwise face seated Student
      const lookObj = (isSpeakingLLM && llmIntent === 'teach_board' && distL < 0.35)
        ? { x: 0.4, z: -5.34 }
        : { x: walkA.x, z: walkA.z };
      const gyL = Math.atan2(lookObj.x - walkB.x, lookObj.z - walkB.z);
      const dyL = Math.atan2(Math.sin(gyL - walkB.yaw), Math.cos(gyL - walkB.yaw));
      walkB.yaw = Math.atan2(Math.sin(walkB.yaw + dyL * Math.min(1.0, dt * 4.2)), Math.cos(walkB.yaw + dyL * Math.min(1.0, dt * 4.2)));
      peerBState.x = walkB.x;
      peerBState.z = walkB.z;
      peerBState.yaw = walkB.yaw;
      peerBState.headSearchYaw += (0.04 * Math.sin(tNow * 0.7) - peerBState.headSearchYaw) * Math.min(1.0, dt * 4.0);
    } else {
      const curB = isSpeakingLLM ? 0.85 : 0.45;
      const focusB = (peerTalkActive && peerSpeakingAgent === 'A')
        ? { x: walkA.x, z: walkA.z }
        : (isSpeakingLLM ? { x: walkA.x, z: walkA.z } : { x: 0, z: -5.34 });
      stepAvatarWalk(walkB, walkA, true, focusB, dt, tNow, 'B', curB);
      peerBState.x = walkB.x;
      peerBState.z = walkB.z;
      peerBState.yaw = walkB.yaw;
      if (focusB && walkB.speed < 0.08) {
        const dyB = Math.atan2(focusB.x - walkB.x, focusB.z - walkB.z) - walkB.yaw;
        peerBState.headSearchYaw += (Math.max(-0.35, Math.min(0.35, Math.atan2(Math.sin(dyB), Math.cos(dyB)))) - peerBState.headSearchYaw) * Math.min(1.0, dt * 4.0);
      } else {
        peerBState.headSearchYaw += (0.08 * Math.sin(tNow * 0.72 + 1.3) - peerBState.headSearchYaw) * Math.min(1.0, dt * 3.0);
      }
    }
    const walkBobB = walkB.speed > 0.06 ? Math.abs(Math.sin(walkB.walkPhase)) * 0.032 * Math.min(1.0, walkB.speed) : 0.0;
    studentAvatarB.position.set(peerBState.x, walkBobB, peerBState.z);
    studentAvatarB.rotation.y = peerBState.yaw;
    studentTorsoB.rotation.x = 0.09 * Math.min(1.0, walkB.speed);
    const strideB = walkB.speed > 0.05 ? Math.sin(walkB.walkPhase) * Math.min(0.72, walkB.speed * 0.56) : 0.0;
    leftLegPivotB.rotation.x = strideB;
    rightLegPivotB.rotation.x = -strideB;
    leftArmPivotB.rotation.x = -strideB * 0.72;
    rightArmPivotB.rotation.x = strideB * 0.72;

    const isSpeakingB = isSpeakingLLM;
    const isListeningB = peerTalkActive && peerSpeakingAgent === 'A';
    studentHeadGroupB.rotation.x = isSpeakingB ? -0.05 + 0.04 * Math.sin(tNow * 14.0) : 0.02 * Math.sin(tNow * 1.3 + 0.8);
    studentHeadGroupB.rotation.y = peerBState.headSearchYaw;
    const eyeYawB = isListeningB ? -0.10 : 0.03 * Math.sin(tNow * 0.8 + 0.5);
    leftEyeGroupB.rotation.y = eyeYawB;
    rightEyeGroupB.rotation.y = eyeYawB;
    corticalHaloMatB.opacity = isSpeakingB ? 0.72 : (isListeningB ? 0.45 : 0.24);
    corticalHaloMatB.color.setHex(isSpeakingB ? 0xc084fc : (isListeningB ? 0x38bdf8 : 0x818cf8));

    if (isSpeakingB) {
      const openB = 0.55 * (0.65 + 0.35 * Math.sin(tNow * 24.0));
      mouthInteriorB.scale.set(1.05, Math.max(0.08, openB * 1.15), 1.0);
      upperLipB.position.y = -0.105 + 0.014 * openB;
      lowerLipB.position.y = -0.125 - 0.048 * openB;
      const vwB = (tNow * 4.5 + 0.3) % 1.0;
      studentVocalRingB.scale.setScalar(1.0 + 1.8 * vwB);
      vocalWaveMatB.opacity = 0.78 * (1.0 - vwB);
    } else {
      mouthInteriorB.scale.set(1.0, 0.015, 1.0);
      upperLipB.position.y = -0.112;
      lowerLipB.position.y = -0.122;
      vocalWaveMatB.opacity = 0.0;
    }
    studentAvatarB.updateWorldMatrix(true, true);
    povAnchorB.getWorldPosition(povWorldPosB);
    povAnchorB.getWorldQuaternion(povWorldQuatB);
    povForwardVecB.set(0, 0, -1).applyQuaternion(povWorldQuatB).normalize();
    boardSurface.getWorldPosition(boardWorldPos);
    toBoardVecB.copy(boardWorldPos).sub(povWorldPosB);
    const distB = toBoardVecB.length();
    const dotB = distB > 1e-4 ? povForwardVecB.dot(toBoardVecB.divideScalar(distB)) : 0.0;
    peerBState.gazeScore = Math.max(0.0, Math.min(1.0, dotB));
    peerBState.lookingAtBoard = dotB >= 0.82 && distB < 8.5;
  }

  // Sync First-Person (POV) Eye Camera pose + Gaze-to-Board Alignment + Local HUD + WS Stream
  studentAvatar.updateWorldMatrix(true, true);
  povAnchor.getWorldPosition(povWorldPos);
  povAnchor.getWorldQuaternion(povWorldQuat);

  povForwardVec.set(0, 0, -1).applyQuaternion(povWorldQuat).normalize();
  boardSurface.getWorldPosition(boardWorldPos);
  toBoardVec.copy(boardWorldPos).sub(povWorldPos);
  const distToBoard = toBoardVec.length();
  const dotBoard = distToBoard > 1e-4 ? povForwardVec.dot(toBoardVec.divideScalar(distToBoard)) : 0.0;
  gazeScore = Math.max(0.0, Math.min(1.0, dotBoard));
  lookingAtBoard = dotBoard >= 0.82 && distToBoard < 8.5;

  const useLlmView = activeAgent === 'LLM';
  const activePovPos = useLlmView ? povWorldPosB : povWorldPos;
  const activePovQuat = useLlmView ? povWorldQuatB : povWorldQuat;
  const activeGazeScore = useLlmView ? peerBState.gazeScore : gazeScore;
  const activeLooking = useLlmView ? peerBState.lookingAtBoard : lookingAtBoard;
  const activeAvatarObj = useLlmView ? studentAvatarB : studentAvatar;
  povCamera.position.copy(activePovPos);
  povCamera.quaternion.copy(activePovQuat);

  const needHudPov = (now - lastPovHudMs) >= 66;
  const needNetPov =
    (now - lastPovNetMs) >= 180 &&
    Boolean(activeWs && activeWs.readyState === WebSocket.OPEN && activeWs.bufferedAmount < 16384 && !visualPaused);

  if (needHudPov || needNetPov) {
    lastPovHudMs = now;
    if (retinaCanvas) retinaCanvas.classList.toggle('gaze-on', activeLooking);
    if (gazeBadgeEl) {
      gazeBadgeEl.classList.toggle('on', activeLooking);
      const pct = Math.round(activeGazeScore * 100);
      const povTag = useLlmView ? 'LLM' : 'SNN';
      gazeBadgeEl.textContent = activeLooking
        ? `Mirada Pizarra [${povTag}]: ON (${pct}%)`
        : `Mirada Pizarra [${povTag}]: OFF (${pct}%)`;
    }
    povCamera.aspect = POV_HUD_W / POV_HUD_H;
    povCamera.updateProjectionMatrix();
    const prevVis = activeAvatarObj.visible;
    activeAvatarObj.visible = false;
    try {
      renderer.setScissorTest(false);
      renderer.setRenderTarget(povRenderTarget);
      renderer.setViewport(0, 0, POV_HUD_W, POV_HUD_H);
      renderer.clear();
      renderer.render(classroomScene, povCamera);
      renderer.readRenderTargetPixels(povRenderTarget, 0, 0, POV_HUD_W, POV_HUD_H, povRgbaBuf);
    } finally {
      renderer.setRenderTarget(null);
      activeAvatarObj.visible = prevVis;
    }

    if (retinaCtx && povImgData) {
      const dst = povImgData.data;
      for (let y = 0; y < POV_HUD_H; y++) {
        const srcRow = (POV_HUD_H - 1 - y) * POV_HUD_W;
        const dstRow = y * POV_HUD_W;
        for (let x = 0; x < POV_HUD_W; x++) {
          const sOff = (srcRow + x) * 4;
          const dOff = (dstRow + x) * 4;
          dst[dOff] = povRgbaBuf[sOff];
          dst[dOff + 1] = povRgbaBuf[sOff + 1];
          dst[dOff + 2] = povRgbaBuf[sOff + 2];
          dst[dOff + 3] = 255;
        }
      }
      retinaCtx.putImageData(povImgData, 0, 0);
      // Fovea vs. Periphery HUD indicator overlay
      const fxPx = Math.round(POV_HUD_W * (0.5 + fixXVal * 0.65));
      const fyPx = Math.round(POV_HUD_H * (0.5 + fixYVal * 0.65));
      const fovR = 26;
      retinaCtx.save();
      // Outer periphery motion tint
      retinaCtx.strokeStyle = saccadeActiveVal ? '#22d3ee' : 'rgba(245, 158, 11, 0.55)';
      retinaCtx.lineWidth = saccadeActiveVal ? 2.5 : 1.5;
      retinaCtx.strokeRect(2, 2, POV_HUD_W - 4, POV_HUD_H - 4);
      // Crisp central Fovea focus ring
      retinaCtx.strokeStyle = '#fde047';
      retinaCtx.lineWidth = 2;
      retinaCtx.beginPath();
      retinaCtx.arc(fxPx, fyPx, fovR, 0, Math.PI * 2);
      retinaCtx.stroke();
      // Saccadic eye movement vector
      if (saccadeActiveVal) {
        const txPx = Math.round(fxPx + saccadeDxVal * 95);
        const tyPx = Math.round(fyPx + saccadeDyVal * 95);
        retinaCtx.strokeStyle = '#22d3ee';
        retinaCtx.beginPath();
        retinaCtx.moveTo(fxPx, fyPx);
        retinaCtx.lineTo(txPx, tyPx);
        retinaCtx.stroke();
      }
      retinaCtx.fillStyle = 'rgba(2, 6, 23, 0.78)';
      retinaCtx.fillRect(4, 4, 108, 15);
      retinaCtx.fillStyle = '#fde047';
      retinaCtx.font = 'bold 10px Consolas, monospace';
      retinaCtx.fillText(`FÓVEA ${(foveaOnVal + foveaOffVal).toFixed(2)}`, 8, 15);
      retinaCtx.restore();
      povLiveActive = true;
    }

    if (needNetPov) {
      lastPovNetMs = now;
      for (let ny = 0; ny < POV_NET_H; ny++) {
        const sy = Math.min(POV_HUD_H - 1, Math.floor(((POV_NET_H - 1 - ny) + 0.5) * (POV_HUD_H / POV_NET_H)));
        const srcRow = sy * POV_HUD_W;
        const netRow = ny * POV_NET_W;
        for (let nx = 0; nx < POV_NET_W; nx++) {
          const sx = Math.min(POV_HUD_W - 1, Math.floor((nx + 0.5) * (POV_HUD_W / POV_NET_W)));
          const sOff = (srcRow + sx) * 4;
          povNetGrayBuf[netRow + nx] = Math.round(
            0.299 * povRgbaBuf[sOff] + 0.587 * povRgbaBuf[sOff + 1] + 0.114 * povRgbaBuf[sOff + 2]
          );
        }
      }
      // Strictly unidireccional fire-and-forget WS frame (never enters pending RPC queue / cmdSeq)
      activeWs.send(
        JSON.stringify({
          cmd: 'pov_frame',
          agent_id: activeAgent,
          width: POV_NET_W,
          height: POV_NET_H,
          gray_b64: encodeBytesBase64(povNetGrayBuf),
          gaze_score: Number(activeGazeScore.toFixed(4)),
          looking_at_board: Boolean(activeLooking),
          lesson_active: Boolean(videoPlayMode !== 'none' || classroomState.phase !== 'idle'),
        })
      );
    }
  }

  // Render View Mode: Classroom 3D, Fullscreen POV Eyes, Brain 3D, or Split Scissor View
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setScissorTest(false);
  renderer.clear();

  if (viewMode === 'classroom') {
    classroomControls.enabled = true;
    controls.enabled = false;
    classroomCamera.aspect = w / h;
    classroomCamera.updateProjectionMatrix();
    renderer.setViewport(0, 0, w, h);
    renderer.render(classroomScene, classroomCamera);
  } else if (viewMode === 'pov') {
    classroomControls.enabled = false;
    controls.enabled = false;
    const prevVisMain = activeAvatarObj.visible;
    activeAvatarObj.visible = false;
    try {
      povCamera.aspect = w / h;
      povCamera.updateProjectionMatrix();
      renderer.setViewport(0, 0, w, h);
      renderer.render(classroomScene, povCamera);
    } finally {
      activeAvatarObj.visible = prevVisMain;
      povCamera.aspect = POV_HUD_W / POV_HUD_H;
      povCamera.updateProjectionMatrix();
    }
  } else if (viewMode === 'brain') {
    controls.enabled = true;
    classroomControls.enabled = false;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setViewport(0, 0, w, h);
    renderer.render(scene, camera);
  } else {
    // Side-by-side Split: Left = Classroom 3D, Right = Brain 3D
    const half = Math.floor(w / 2);
    renderer.setScissorTest(true);
    classroomControls.enabled = true;
    controls.enabled = true;

    classroomCamera.aspect = half / h;
    classroomCamera.updateProjectionMatrix();
    renderer.setViewport(0, 0, half, h);
    renderer.setScissor(0, 0, half, h);
    renderer.render(classroomScene, classroomCamera);

    camera.aspect = (w - half) / h;
    camera.updateProjectionMatrix();
    renderer.setViewport(half, 0, w - half, h);
    renderer.setScissor(half, 0, w - half, h);
    renderer.render(scene, camera);
    renderer.setScissorTest(false);
  }
}

// Classroom Helpers: View Switcher, Retina Canvas, Web Audio, Mic Dictation
function drawRetinaAscii(ascii) {
  if (povLiveActive) return;
  if (!retinaCtx || !retinaCanvas) return;
  const rows = ascii.split('\n').filter(Boolean);
  if (!rows.length) return;
  const chMap = { ' ': 10, '.': 55, ':': 105, '*': 165, '#': 215, '@': 255 };
  const cw = retinaCanvas.width;
  const ch = retinaCanvas.height;
  const cellW = cw / rows[0].length;
  const cellH = ch / rows.length;
  retinaCtx.fillStyle = '#020617';
  retinaCtx.fillRect(0, 0, cw, ch);
  for (let y = 0; y < rows.length; y++) {
    for (let x = 0; x < rows[y].length; x++) {
      const v = chMap[rows[y][x]] || 20;
      retinaCtx.fillStyle = `rgb(${Math.round(v * 0.35)}, ${Math.round(v * 0.92)}, ${v})`;
      retinaCtx.fillRect(x * cellW, y * cellH, Math.ceil(cellW), Math.ceil(cellH));
    }
  }
}

async function handleClassroomAudio(msg) {
  if (msg.role === 'student' && Number(msg.student_rms || 0) > 0.008) {
    peerSpeakingAgent = 'A';
    peerSpeakingUntilMs = performance.now() + 2600;
    if (dlgSnnEl) {
      const phStr = Array.isArray(msg.phonemes) && msg.phonemes.length ? ` (${msg.phonemes.join('')})` : '';
      dlgSnnEl.textContent = `"${msg.answer || phStr || '...'}"`;
    }
  }
  if (Array.isArray(msg.phonemes)) {
    classroomState.phonemes = msg.phonemes;
    if (classroomPhonemesEl) {
      classroomPhonemesEl.textContent = msg.phonemes.length
        ? `Fonemas: ${msg.phonemes.map((p) => `/${p}/`).join(' ')}`
        : 'Fonemas: —';
    }
  }
  if (msg.question) classroomState.question = msg.question;
  if (msg.answer) classroomState.answer = msg.answer;
  if (msg.dopamine !== undefined) classroomState.dopamine = Number(msg.dopamine);
  if (msg.similarity !== undefined) classroomState.similarity = Number(msg.similarity);
  if (msg.exact_match === true && Number(msg.da_reward || 0) > 0) {
    triggerRewardBadge(msg.reward_badge || `+DA RECOMPENSA (+${Number(msg.da_reward || 0.75).toFixed(2)}) · "${msg.answer || ''}"`);
  } else if (msg.role === 'student') {
    clearRewardBadge();
  }
  if (msg.retina_preview) drawRetinaAscii(msg.retina_preview);
  redrawBlackboard();

  if (!audioEnabled || !msg.wav_b64 || msg.role === 'student') return;
  try {
    const ctx = ensureAudioContext();
    if (!ctx) return;
    const bytes = decodeB64Bytes(msg.wav_b64);
    const decoded = await ctx.decodeAudioData(bytes.buffer.slice(0));
    const src = ctx.createBufferSource();
    src.buffer = decoded;
    src.connect(ctx.destination);
    const nowT = ctx.currentTime;
    const startAt = Math.max(nowT + 0.02, lastAudioEndAt + 0.06);
    src.start(startAt);
    lastAudioEndAt = startAt + decoded.duration;
  } catch (err) {
    // Ignore autoplay errors until first gesture
  }
}

async function handleStudentSpeech(msg) {
  const rms = Number(msg.student_rms || 0);
  if (rms <= 0.008) return;
  peerSpeakingAgent = 'A';
  peerSpeakingUntilMs = performance.now() + 2600;
  m1GateOpen = true;
  if (dlgSnnEl) {
    const phStr = Array.isArray(msg.phonemes) && msg.phonemes.length ? ` (${msg.phonemes.join('')})` : '';
    dlgSnnEl.textContent = `"${msg.answer || msg.text || phStr || '...'}"`;
  }
  if (Array.isArray(msg.phonemes) && classroomPhonemesEl) {
    classroomState.phonemes = msg.phonemes;
    classroomPhonemesEl.textContent = msg.phonemes.length
      ? `Fonemas: ${msg.phonemes.map((p) => `/${p}/`).join(' ')}`
      : 'Fonemas: —';
  }
  if (!audioEnabled) return;
  const ctx = ensureAudioContext();
  if (!ctx) {
    playJuvenileFormantSpeech(msg.phonemes, msg.formants, 0.55);
    return;
  }
  const extraDelay = (typeof window.speechSynthesis !== 'undefined' && window.speechSynthesis.speaking) ? 0.45 : 0.03;
  try {
    let audioBuf = null;
    if (msg.pcm_f32_b64) {
      const fBytes = decodeB64Bytes(msg.pcm_f32_b64);
      const samples = new Float32Array(fBytes.buffer, fBytes.byteOffset, Math.floor(fBytes.byteLength / 4));
      if (samples.length >= 64) {
        const sr = Number(msg.sample_rate || 16000);
        audioBuf = ctx.createBuffer(1, samples.length, sr);
        audioBuf.getChannelData(0).set(samples);
      }
    } else if (msg.wav_b64) {
      const wBytes = decodeB64Bytes(msg.wav_b64);
      audioBuf = await ctx.decodeAudioData(wBytes.buffer.slice(0));
    }
    if (audioBuf) {
      const src = ctx.createBufferSource();
      src.buffer = audioBuf;
      src.playbackRate.value = 1.12; // distinct juvenile SNN vocal timbre vs adult Tutor LLM
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.value = 3600;
      const g = ctx.createGain();
      g.gain.value = 0.90;
      src.connect(lp);
      lp.connect(g);
      g.connect(ctx.destination);
      const nowT = ctx.currentTime;
      const startAt = Math.max(nowT + extraDelay, lastAudioEndAt + 0.08);
      src.start(startAt);
      lastAudioEndAt = startAt + audioBuf.duration / src.playbackRate.value;
      return;
    }
  } catch (err) {
    // Fallback below to Web Audio formant synthesizer
  }
  playJuvenileFormantSpeech(msg.phonemes, msg.formants, 0.55);
}

function setViewMode(mode) {
  if (!mode) return;
  viewMode = mode;
  document.querySelectorAll('.view-btn[data-mode]').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === viewMode);
  });
}
setViewMode(viewMode);

document.querySelectorAll('.view-btn[data-mode]').forEach((btn) => {
  btn.addEventListener('click', () => setViewMode(btn.dataset.mode));
});

function submitClassroomLesson() {
  const txt = (classroomInput?.value || '').trim();
  if (!txt) return;
  const mode = classroomModeSel?.value || 'qa';
  cmdStatus.textContent = `Enviando al aula (${mode}): "${txt}" ...`;
  sendBrainCommand({ cmd: 'classroom_lesson', text: txt, mode });
}

if (btnSendLesson) {
  btnSendLesson.addEventListener('click', submitClassroomLesson);
}
if (classroomInput) {
  classroomInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') submitClassroomLesson();
  });
}
document.querySelectorAll('.prompt-chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    if (classroomInput) classroomInput.value = chip.dataset.q || '';
    submitClassroomLesson();
  });
});

if (btnAudioToggle) {
  btnAudioToggle.addEventListener('click', () => {
    audioEnabled = !audioEnabled;
    btnAudioToggle.textContent = `Audio Aula: ${audioEnabled ? 'ON' : 'OFF'}`;
    btnAudioToggle.classList.toggle('active', audioEnabled);
  });
}

// Browser Web Audio Microphone Dictation -> classroom_audio_lesson
let micRecorder = null;
let micChunks = [];
let micStream = null;
if (btnMicDictate) {
  btnMicDictate.addEventListener('click', async () => {
    if (micRecorder && micRecorder.state === 'recording') {
      micRecorder.stop();
      btnMicDictate.textContent = 'Dictar Voz';
      btnMicDictate.classList.remove('active');
      return;
    }
    try {
      if (!audioCtx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        audioCtx = new AC();
      }
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const source = audioCtx.createMediaStreamSource(micStream);
      const proc = audioCtx.createScriptProcessor(2048, 1, 1);
      micChunks = [];
      proc.onaudioprocess = (ev) => {
        const ch = ev.inputBuffer.getChannelData(0);
        micChunks.push(new Float32Array(ch));
      };
      source.connect(proc);
      proc.connect(audioCtx.destination);
      btnMicDictate.textContent = 'Detener Mic';
      btnMicDictate.classList.add('active');
      micRecorder = {
        state: 'recording',
        stop: () => {
          micRecorder.state = 'inactive';
          proc.disconnect();
          source.disconnect();
          micStream.getTracks().forEach((t) => t.stop());
          let total = 0;
          for (const c of micChunks) total += c.length;
          const merged = new Float32Array(total);
          let off = 0;
          for (const c of micChunks) {
            merged.set(c, off);
            off += c.length;
          }
          const rawBytes = new Uint8Array(merged.buffer);
          let bin = '';
          for (let i = 0; i < rawBytes.length; i++) bin += String.fromCharCode(rawBytes[i]);
          const b64 = btoa(bin);
          const mode = classroomModeSel?.value || 'qa';
          cmdStatus.textContent = 'Procesando dictado en Cóclea -> SNN...';
          sendBrainCommand({
            cmd: 'classroom_audio_lesson',
            audio_b64: b64,
            sample_rate: audioCtx.sampleRate || 48000,
            mode,
            text: classroomInput?.value || '',
          });
        },
      };
    } catch (err) {
      cmdStatus.textContent = `Micrófono no disponible: ${err.message || err}`;
    }
  });
}

// ---------------------------------------------------------------------------
// Kids Educational Video Player (Built-in Animated Lessons + MP4 THREE.VideoTexture)
// ---------------------------------------------------------------------------
const BUILTIN_KIDS_LESSONS = {
  numeros: [
    { word: 'uno', big: '1', color: '#38bdf8', sub: 'Cuenta: una estrella' },
    { word: 'dos', big: '2', color: '#4ade80', sub: 'Cuenta: dos bloques' },
    { word: 'tres', big: '3', color: '#facc15', sub: 'Cuenta: tres estrellas' },
    { word: 'cuatro', big: '4', color: '#fb7185', sub: 'Cuenta: cuatro círculos' },
    { word: 'cinco', big: '5', color: '#c084fc', sub: 'Cuenta: cinco manzanas' },
  ],
  colores: [
    { word: 'rojo', big: 'ROJO', color: '#ef4444', sub: 'Color primario rojo' },
    { word: 'azul', big: 'AZUL', color: '#3b82f6', sub: 'Color primario azul' },
    { word: 'verde', big: 'VERDE', color: '#22c55e', sub: 'Color naturaleza verde' },
    { word: 'amarillo', big: 'AMARILLO', color: '#eab308', sub: 'Color del sol amarillo' },
  ],
  animales: [
    { word: 'perro', big: 'PERRO', color: '#f59e0b', sub: 'Guau guau · Amigo fiel' },
    { word: 'gato', big: 'GATO', color: '#a855f7', sub: 'Miau miau · Gatito suave' },
    { word: 'pato', big: 'PATO', color: '#facc15', sub: 'Cuac cuac · En el lago' },
    { word: 'vaca', big: 'VACA', color: '#34d399', sub: 'Muuu · Da leche fresca' },
  ],
  silabas: [
    { word: 'ma', big: 'MA', color: '#f43f5e', sub: 'M + A -> Mamá' },
    { word: 'me', big: 'ME', color: '#38bdf8', sub: 'M + E -> Mesa' },
    { word: 'mi', big: 'MI', color: '#4ade80', sub: 'M + I -> Mimo' },
    { word: 'mo', big: 'MO', color: '#facc15', sub: 'M + O -> Mono' },
    { word: 'mu', big: 'MU', color: '#c084fc', sub: 'M + U -> Música' },
  ],
  silabas_p: [
    { word: 'pa', big: 'PA', color: '#f97316', sub: 'P + A -> Papá' },
    { word: 'pe', big: 'PE', color: '#38bdf8', sub: 'P + E -> Pelota' },
    { word: 'pi', big: 'PI', color: '#22c55e', sub: 'P + I -> Pino' },
    { word: 'po', big: 'PO', color: '#eab308', sub: 'P + O -> Pollo' },
    { word: 'pu', big: 'PU', color: '#a855f7', sub: 'P + U -> Puerta' },
  ],
  silabas_s: [
    { word: 'sa', big: 'SA', color: '#ec4899', sub: 'S + A -> Sapo' },
    { word: 'se', big: 'SE', color: '#06b6d4', sub: 'S + E -> Sello' },
    { word: 'si', big: 'SI', color: '#4ade80', sub: 'S + I -> Silla' },
    { word: 'so', big: 'SO', color: '#facc15', sub: 'S + O -> Sol' },
    { word: 'su', big: 'SU', color: '#818cf8', sub: 'S + U -> Suma' },
  ],
  silabas_l: [
    { word: 'la', big: 'LA', color: '#fb7185', sub: 'L + A -> Lápiz' },
    { word: 'le', big: 'LE', color: '#38bdf8', sub: 'L + E -> León' },
    { word: 'li', big: 'LI', color: '#34d399', sub: 'L + I -> Libro' },
    { word: 'lo', big: 'LO', color: '#fbbf24', sub: 'L + O -> Lobo' },
    { word: 'lu', big: 'LU', color: '#c084fc', sub: 'L + U -> Luna' },
  ],
  silabas_t: [
    { word: 'ta', big: 'TA', color: '#f43f5e', sub: 'T + A -> Taza' },
    { word: 'te', big: 'TE', color: '#0ea5e9', sub: 'T + E -> Techo' },
    { word: 'ti', big: 'TI', color: '#10b981', sub: 'T + I -> Tigre' },
    { word: 'to', big: 'TO', color: '#f59e0b', sub: 'T + O -> Topo' },
    { word: 'tu', big: 'TU', color: '#8b5cf6', sub: 'T + U -> Tubo' },
  ],
  silabas_c: [
    { word: 'ca', big: 'CA', color: '#ef4444', sub: 'C + A -> Casa' },
    { word: 'co', big: 'CO', color: '#3b82f6', sub: 'C + O -> Coco' },
    { word: 'cu', big: 'CU', color: '#22c55e', sub: 'C + U -> Cuna' },
    { word: 'que', big: 'QUE', color: '#eab308', sub: 'QU + E -> Queso' },
    { word: 'qui', big: 'QUI', color: '#a855f7', sub: 'QU + I -> Quince' },
  ],
  silabas_r: [
    { word: 'ra', big: 'RA', color: '#f97316', sub: 'R + A -> Rana' },
    { word: 're', big: 'RE', color: '#38bdf8', sub: 'R + E -> Reloj' },
    { word: 'ri', big: 'RI', color: '#4ade80', sub: 'R + I -> Río' },
    { word: 'ro', big: 'RO', color: '#facc15', sub: 'R + O -> Rosa' },
    { word: 'ru', big: 'RU', color: '#c084fc', sub: 'R + U -> Rueda' },
  ],
  palabras: [
    { word: 'casa', big: 'CASA', color: '#38bdf8', sub: 'Palabra cotidiana: ca-sa' },
    { word: 'agua', big: 'AGUA', color: '#06b6d4', sub: 'Palabra cotidiana: a-gua' },
    { word: 'sol', big: 'SOL', color: '#facc15', sub: 'Palabra cotidiana: sol' },
    { word: 'luna', big: 'LUNA', color: '#c084fc', sub: 'Palabra cotidiana: lu-na' },
    { word: 'perro', big: 'PERRO', color: '#f59e0b', sub: 'Palabra cotidiana: pe-rro' },
    { word: 'gato', big: 'GATO', color: '#a855f7', sub: 'Palabra cotidiana: ga-to' },
    { word: 'libro', big: 'LIBRO', color: '#4ade80', sub: 'Palabra cotidiana: li-bro' },
    { word: 'mano', big: 'MANO', color: '#fb7185', sub: 'Palabra cotidiana: ma-no' },
  ],
  frases: [
    { word: 'hola mundo', big: 'HOLA MUNDO', color: '#38bdf8', sub: 'Frase corta: saludo inicial' },
    { word: 'dame agua', big: 'DAME AGUA', color: '#22c55e', sub: 'Frase corta: petición básica' },
    { word: 'quiero jugar', big: 'QUIERO JUGAR', color: '#facc15', sub: 'Frase corta: interacción' },
    { word: 'uno dos tres', big: '1 · 2 · 3', color: '#fb7185', sub: 'Frase corta: conteo' },
  ],
};

function drawWordPictogram(ctx, word, color, cx, cy) {
  const w = String(word || '').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').trim();
  const accent = color || '#38bdf8';
  ctx.save();
  ctx.translate(cx, cy);

  if (w === 'casa') {
    ctx.fillStyle = '#e2e8f0';
    ctx.fillRect(-52, -8, 104, 70);
    ctx.fillStyle = '#ef4444';
    ctx.beginPath();
    ctx.moveTo(-66, -8);
    ctx.lineTo(0, -66);
    ctx.lineTo(66, -8);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#92400e';
    ctx.fillRect(-16, 22, 32, 40);
    ctx.fillStyle = '#38bdf8';
    ctx.fillRect(-42, 8, 20, 20);
    ctx.fillRect(22, 8, 20, 20);
  } else if (w === 'sol') {
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 8;
    for (let i = 0; i < 8; i++) {
      const a = (i * Math.PI) / 4;
      ctx.beginPath();
      ctx.moveTo(Math.cos(a) * 44, Math.sin(a) * 44);
      ctx.lineTo(Math.cos(a) * 66, Math.sin(a) * 66);
      ctx.stroke();
    }
    ctx.fillStyle = '#fde047';
    ctx.beginPath();
    ctx.arc(0, 0, 36, 0, Math.PI * 2);
    ctx.fill();
  } else if (w === 'luna') {
    ctx.fillStyle = '#fef08a';
    ctx.beginPath();
    ctx.arc(0, 0, 48, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0c2340';
    ctx.beginPath();
    ctx.arc(18, -10, 40, 0, Math.PI * 2);
    ctx.fill();
  } else if (w === 'agua' || w === 'dame agua') {
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath();
    ctx.moveTo(0, -56);
    ctx.bezierCurveTo(46, -4, 46, 54, 0, 54);
    ctx.bezierCurveTo(-46, 54, -46, -4, 0, -56);
    ctx.fill();
    ctx.strokeStyle = '#bae6fd';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(-10, 14, 18, 0.4, 2.2);
    ctx.stroke();
  } else if (w === 'gato') {
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.moveTo(-42, -16);
    ctx.lineTo(-46, -60);
    ctx.lineTo(-14, -36);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(42, -16);
    ctx.lineTo(46, -60);
    ctx.lineTo(14, -36);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.arc(0, 2, 46, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.beginPath();
    ctx.arc(-16, -6, 6, 0, Math.PI * 2);
    ctx.arc(16, -6, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#fda4af';
    ctx.beginPath();
    ctx.moveTo(-7, 6);
    ctx.lineTo(7, 6);
    ctx.lineTo(0, 14);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(-22, 10);
    ctx.lineTo(-60, 4);
    ctx.moveTo(-22, 18);
    ctx.lineTo(-60, 22);
    ctx.moveTo(22, 10);
    ctx.lineTo(60, 4);
    ctx.moveTo(22, 18);
    ctx.lineTo(60, 22);
    ctx.stroke();
  } else if (w === 'perro') {
    ctx.fillStyle = '#92400e';
    ctx.beginPath();
    ctx.ellipse(-44, 4, 16, 36, 0.25, 0, Math.PI * 2);
    ctx.ellipse(44, 4, 16, 36, -0.25, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(0, 0, 44, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.beginPath();
    ctx.arc(-15, -10, 6, 0, Math.PI * 2);
    ctx.arc(15, -10, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(0, 10, 12, 8, 0, 0, Math.PI * 2);
    ctx.fill();
  } else if (w === 'pato') {
    ctx.fillStyle = '#facc15';
    ctx.beginPath();
    ctx.ellipse(-6, 16, 46, 30, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(24, -20, 26, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#f97316';
    ctx.beginPath();
    ctx.moveTo(46, -24);
    ctx.lineTo(74, -14);
    ctx.lineTo(46, -6);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.beginPath();
    ctx.arc(30, -26, 4.5, 0, Math.PI * 2);
    ctx.fill();
  } else if (w === 'vaca') {
    ctx.fillStyle = '#f8fafc';
    ctx.beginPath();
    ctx.arc(0, 0, 44, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#1e293b';
    ctx.beginPath();
    ctx.arc(-22, -16, 14, 0, Math.PI * 2);
    ctx.arc(24, -10, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#f9a8d4';
    ctx.beginPath();
    ctx.ellipse(0, 22, 30, 18, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#cbd5e1';
    ctx.beginPath();
    ctx.moveTo(-30, -34);
    ctx.lineTo(-48, -56);
    ctx.lineTo(-16, -42);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(30, -34);
    ctx.lineTo(48, -56);
    ctx.lineTo(16, -42);
    ctx.fill();
  } else if (w === 'libro') {
    ctx.fillStyle = '#38bdf8';
    ctx.fillRect(-58, -38, 116, 78);
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(-50, -30, 46, 62);
    ctx.fillRect(4, -30, 46, 62);
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 3;
    for (let y = -16; y <= 16; y += 14) {
      ctx.beginPath();
      ctx.moveTo(-42, y);
      ctx.lineTo(-12, y);
      ctx.moveTo(12, y);
      ctx.lineTo(42, y);
      ctx.stroke();
    }
  } else if (w === 'mano') {
    ctx.fillStyle = '#fbbf24';
    ctx.beginPath();
    ctx.roundRect(-24, -4, 48, 52, 16);
    ctx.fill();
    const xs = [-22, -9, 4, 17, 30];
    const hs = [36, 46, 48, 42, 30];
    const ys = [-36, -46, -48, -42, -12];
    for (let i = 0; i < 5; i++) {
      ctx.beginPath();
      ctx.roundRect(xs[i] - 5, ys[i], 10, hs[i], 5);
      ctx.fill();
    }
  } else if (['rojo', 'azul', 'verde', 'amarillo'].includes(w)) {
    const swatchMap = { rojo: '#ef4444', azul: '#3b82f6', verde: '#22c55e', amarillo: '#eab308' };
    ctx.fillStyle = swatchMap[w] || accent;
    ctx.beginPath();
    ctx.arc(0, 0, 52, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 6;
    ctx.stroke();
    ctx.fillStyle = 'rgba(255,255,255,0.28)';
    ctx.beginPath();
    ctx.arc(-16, -16, 16, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.fillStyle = accent;
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const r = i % 2 === 0 ? 52 : 24;
      const a = (i * Math.PI) / 5 - Math.PI / 2;
      if (i === 0) ctx.moveTo(Math.cos(a) * r, Math.sin(a) * r);
      else ctx.lineTo(Math.cos(a) * r, Math.sin(a) * r);
    }
    ctx.closePath();
    ctx.fill();
  }

  ctx.restore();
}

function drawKidsLessonFrame(slide) {
  if (!boardTexCtx) return;
  const ctx = boardTexCtx;
  ctx.fillStyle = '#0c2340';
  ctx.fillRect(0, 0, 1024, 512);
  ctx.strokeStyle = slide.color || '#38bdf8';
  ctx.lineWidth = 10;
  ctx.strokeRect(20, 20, 984, 472);

  const cat = String(slide.category || '').toLowerCase();
  ctx.textAlign = 'center';

  if (cat === 'numeros') {
    ctx.fillStyle = slide.color || '#38bdf8';
    const countNum = ['uno', 'dos', 'tres', 'cuatro', 'cinco'].indexOf(slide.word) + 1;
    const shapesN = countNum > 0 ? countNum : 3;
    for (let i = 0; i < shapesN; i++) {
      const cx = 512 + (i - (shapesN - 1) * 0.5) * 145;
      ctx.beginPath();
      ctx.arc(cx, 136, 42, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 132px Segoe UI, sans-serif';
    ctx.fillText(slide.big || slide.word.toUpperCase(), 512, 326);
    ctx.fillStyle = '#fde68a';
    ctx.font = 'bold 42px Segoe UI, sans-serif';
    ctx.fillText(`${slide.sub} ("${slide.word}")`, 512, 425);
  } else if (cat.startsWith('silabas')) {
    ctx.fillStyle = slide.color || '#38bdf8';
    ctx.font = 'bold 34px Segoe UI, sans-serif';
    ctx.fillText('FONÉTICA · SÍLABAS', 512, 96);

    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 176px Segoe UI, sans-serif';
    ctx.fillText(slide.big || slide.word.toUpperCase(), 512, 286);

    ctx.fillStyle = '#fde68a';
    ctx.font = 'bold 42px Segoe UI, sans-serif';
    ctx.fillText(`${slide.sub} · ("${slide.word}")`, 512, 422);
  } else {
    drawWordPictogram(ctx, slide.word, slide.color, 512, 134);
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 104px Segoe UI, sans-serif';
    ctx.fillText(slide.big || slide.word.toUpperCase(), 512, 336);
    ctx.fillStyle = '#fde68a';
    ctx.font = 'bold 38px Segoe UI, sans-serif';
    ctx.fillText(`${slide.sub} ("${slide.word}")`, 512, 426);
  }

  ctx.textAlign = 'left';
  boardTexture.needsUpdate = true;
}

const offscreen64 = document.createElement('canvas');
offscreen64.width = 64;
offscreen64.height = 64;
const ctx64 = offscreen64.getContext('2d', { willReadFrequently: true });

function captureGray64B64(sourceCanvasOrVideo) {
  if (!ctx64 || !sourceCanvasOrVideo) return '';
  ctx64.drawImage(sourceCanvasOrVideo, 0, 0, 64, 64);
  const rgba = ctx64.getImageData(0, 0, 64, 64).data;
  const gray = new Uint8Array(4096);
  for (let i = 0; i < 4096; i++) {
    const off = i * 4;
    gray[i] = Math.round(0.299 * rgba[off] + 0.587 * rgba[off + 1] + 0.114 * rgba[off + 2]);
  }
  let bin = '';
  for (let i = 0; i < gray.length; i++) bin += String.fromCharCode(gray[i]);
  return btoa(bin);
}

const videoLessonSelect = document.getElementById('video-lesson-select');
const btnVideoPlay = document.getElementById('btn-video-play');
const btnVideoStop = document.getElementById('btn-video-stop');
const videoFileInput = document.getElementById('video-file-input');
const chkVideoRepeat = document.getElementById('chk-video-repeat');
const youtubeUrlInput = document.getElementById('youtube-url-input');
const btnYoutubeLoad = document.getElementById('btn-youtube-load');
const ytStatusEl = document.getElementById('yt-status');
const btnLocoAuto = document.getElementById('btn-loco-auto');

function setYtStatus(msg, kind = '') {
  if (!ytStatusEl) return;
  ytStatusEl.textContent = String(msg || '');
  ytStatusEl.classList.remove('err', 'ok');
  if (kind) ytStatusEl.classList.add(kind);
}

function extractYoutubeIdJs(url) {
  const m = String(url || '').match(/(?:v=|youtu\.be\/|\/embed\/|\/shorts\/|\/live\/)([A-Za-z0-9_-]{11})/);
  return m ? m[1] : '';
}

if (btnLocoAuto) {
  btnLocoAuto.addEventListener('click', () => {
    const nextMode = locoState.mode === 'autonomous' ? 'manual' : 'autonomous';
    sendBrainCommand({ cmd: 'locomotion_cmd', action: 'set_mode', mode: nextMode });
  });
}
document.querySelectorAll('[data-loco]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const action = btn.dataset.loco;
    if (action) sendBrainCommand({ cmd: 'locomotion_cmd', action });
  });
});

document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const t = btn.dataset.tab;
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === t));
    document.getElementById('tab-qa')?.classList.toggle('hidden', t !== 'qa');
    document.getElementById('tab-video')?.classList.toggle('hidden', t !== 'video');
  });
});

async function refreshKidsVideoList() {
  if (!videoLessonSelect) return;
  try {
    const resp = await fetch('/api/kids_videos');
    const data = await resp.json();
    const locals = Array.isArray(data.videos) ? data.videos : [];
    for (const v of locals) {
      if (!Array.from(videoLessonSelect.options).some((o) => o.value === `url:${v.url}`)) {
        const opt = document.createElement('option');
        opt.value = `url:${v.url}`;
        opt.textContent = v.title || v.name;
        if (Array.isArray(v.keywords)) opt.dataset.keywords = JSON.stringify(v.keywords);
        if (Array.isArray(v.segments)) opt.dataset.segments = JSON.stringify(v.segments);
        videoLessonSelect.appendChild(opt);
      }
    }
  } catch (err) {
    // Offline/headless ignored
  }
}
refreshKidsVideoList();

let builtinLessonTimer = null;
let videoFrameTimer = null;
let videoAudioProc = null;
let videoAudioSrc = null;
let videoAudioBufs = [];

function stopKidsVideo() {
  if (builtinLessonTimer) {
    clearTimeout(builtinLessonTimer);
    builtinLessonTimer = null;
  }
  if (videoFrameTimer) {
    clearInterval(videoFrameTimer);
    videoFrameTimer = null;
  }
  if (videoAudioProc) {
    try {
      videoAudioProc.disconnect();
    } catch (e) {}
    videoAudioProc = null;
  }
  if (videoEl && !videoEl.paused) {
    try {
      videoEl.pause();
    } catch (e) {}
  }
  videoPlayMode = 'none';
  activeSlideInfo = null;
  activeVideoSegments = [];
  activeVideoTarget = '';
  boardSurface.material.map = boardTexture;
  boardSurface.material.needsUpdate = true;
  redrawBlackboard();
}

function playBuiltinKidsLesson(catKey) {
  stopKidsVideo();
  const slides = BUILTIN_KIDS_LESSONS[catKey] || BUILTIN_KIDS_LESSONS.numeros;
  videoPlayMode = 'builtin';
  boardSurface.material.map = boardTexture;
  boardSurface.material.needsUpdate = true;
  let idx = 0;

  function stepNextSlide() {
    if (videoPlayMode !== 'builtin') return;
    const s = slides[idx % slides.length];
    activeSlideInfo = { ...s, category: catKey };
    drawKidsLessonFrame(activeSlideInfo);
    const frameB64 = captureGray64B64(boardTexCanvas);
    sendBrainCommand({
      cmd: 'audiovisual_step',
      frame_64_b64: frameB64,
      label: s.word,
      target_text: s.word,
      category: catKey,
      repeat_aloud: chkVideoRepeat ? chkVideoRepeat.checked : true,
      speak_teacher: true,
    });
    idx += 1;
    builtinLessonTimer = setTimeout(stepNextSlide, 3600);
  }
  stepNextSlide();
}

function playVideoElementUrl(url, displayLabel, keywords = [], segments = []) {
  if (!videoEl) return;
  stopKidsVideo();
  videoPlayMode = 'file';
  activeVideoSegments = Array.isArray(segments) ? segments : [];
  activeVideoTarget = String(displayLabel || 'hola');
  videoEl.crossOrigin = 'anonymous';
  videoEl.src = url;
  videoEl.loop = false;
  boardSurface.material.map = boardTexture;
  boardSurface.material.needsUpdate = true;
  const kwList = Array.isArray(keywords) && keywords.length ? keywords : [];
  let kwIdx = 0;

  try {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
    }
    if (!videoAudioSrc) {
      videoAudioSrc = audioCtx.createMediaElementSource(videoEl);
      videoAudioSrc.connect(audioCtx.destination);
    }
    videoAudioBufs = [];
    videoAudioProc = audioCtx.createScriptProcessor(2048, 1, 1);
    videoAudioProc.onaudioprocess = (ev) => {
      if (videoPlayMode === 'file' && !videoEl.paused) {
        videoAudioBufs.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      }
    };
    videoAudioSrc.connect(videoAudioProc);
    videoAudioProc.connect(audioCtx.destination);
  } catch (err) {
    // Fallback gracefully without MediaElementAudio tap
  }

  videoEl.onerror = () => {
    setYtStatus('Error cargando stream MP4 en la pizarra 3D.', 'err');
    cmdStatus.textContent = 'Error reproduciendo stream de video en la pizarra 3D.';
  };
  videoEl.muted = false;
  videoEl.play().catch(() => {
    videoEl.muted = true;
    videoEl.play().catch((err2) => {
      setYtStatus(`No se pudo iniciar reproducción automática: ${err2?.message || err2}`, 'err');
    });
  });
  videoFrameTimer = setInterval(() => {
    if (videoPlayMode !== 'file' || videoEl.paused || videoEl.ended) {
      if (videoEl.ended) stopKidsVideo();
      return;
    }
    const frameB64 = captureGray64B64(videoEl);
    let audioB64 = '';
    if (videoAudioBufs.length > 0) {
      let total = 0;
      for (const c of videoAudioBufs) total += c.length;
      const merged = new Float32Array(total);
      let off = 0;
      for (const c of videoAudioBufs) {
        merged.set(c, off);
        off += c.length;
      }
      videoAudioBufs = [];
      const u8 = new Uint8Array(merged.buffer);
      let bin = '';
      for (let i = 0; i < u8.length; i++) bin += String.fromCharCode(u8[i]);
      audioB64 = btoa(bin);
    }
    const curTarget = getActiveVideoTargetText(videoEl.currentTime || 0, displayLabel || 'hola', kwList, kwIdx);
    activeVideoTarget = curTarget;
    kwIdx += 1;
    sendBrainCommand({
      cmd: 'audiovisual_step',
      frame_64_b64: frameB64,
      audio_b64: audioB64,
      sample_rate: audioCtx ? audioCtx.sampleRate : 48000,
      label: curTarget,
      target_text: curTarget,
      keywords: kwList,
      category: (url.includes('/youtube_cache/') || url.includes('/yt_video_stream')) ? 'youtube' : 'video',
      repeat_aloud: chkVideoRepeat ? chkVideoRepeat.checked : true,
      speak_teacher: !audioB64,
    });
  }, 1500);
}

async function loadYouTubeKidsVideo() {
  const ytUrl = (youtubeUrlInput?.value || '').trim();
  if (!ytUrl) {
    setYtStatus('Pega una URL válida de YouTube primero.', 'err');
    return;
  }
  const vidId = extractYoutubeIdJs(ytUrl);
  setYtStatus('Iniciando descarga local de YouTube (<=360p MP4)...');
  cmdStatus.textContent = 'Descargando/preparando video de YouTube para la pizarra 3D...';
  if (btnYoutubeLoad) {
    btnYoutubeLoad.disabled = true;
    btnYoutubeLoad.textContent = 'Descargando YT...';
  }
  let pollTimer = null;
  if (vidId) {
    pollTimer = setInterval(async () => {
      try {
        const stResp = await fetch(`/api/youtube_status?id=${encodeURIComponent(vidId)}`);
        if (stResp.ok) {
          const st = await stResp.json();
          if (st.status === 'downloading') {
            setYtStatus(`Descargando YouTube... ${Number(st.percent || 0).toFixed(0)}% ${st.detail || ''}`);
          } else if (st.status === 'processing') {
            setYtStatus('Procesando MP4 para proyectar en pizarra 3D...');
          }
        }
      } catch (e) {}
    }, 400);
  }
  try {
    const resp = await fetch('/api/youtube_load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: ytUrl }),
    });
    const data = await resp.json();
    const playUrl = data.stream_url || data.url;
    if (!resp.ok || !data.ok || !playUrl) {
      const errMsg = data.error || `HTTP ${resp.status}`;
      setYtStatus(`Error YT: ${errMsg}`, 'err');
      cmdStatus.textContent = `Error YouTube: ${errMsg}`;
      return;
    }
    if (videoLessonSelect) {
      const optVal = `url:${playUrl}`;
      let opt = Array.from(videoLessonSelect.options).find((o) => o.value === optVal);
      if (!opt) {
        opt = document.createElement('option');
        opt.value = optVal;
        opt.textContent = `YT: ${data.title || data.video_id}`;
        opt.dataset.keywords = JSON.stringify(data.keywords || []);
        opt.dataset.segments = JSON.stringify(data.segments || []);
        videoLessonSelect.appendChild(opt);
      }
      videoLessonSelect.value = optVal;
    }
    setYtStatus(`Proyectando en pizarra 3D: ${data.title || data.video_id}`, 'ok');
    showToast(`YOUTUBE EN PIZARRA: ${String(data.title || '').slice(0, 28)}`);
    playVideoElementUrl(playUrl, data.title || 'hola', data.keywords || [], data.segments || []);
  } catch (err) {
    const errMsg = err.message || String(err);
    setYtStatus(`Error de red YouTube: ${errMsg}`, 'err');
    cmdStatus.textContent = `Error cargando YouTube: ${errMsg}`;
  } finally {
    if (pollTimer) clearInterval(pollTimer);
    if (btnYoutubeLoad) {
      btnYoutubeLoad.disabled = false;
      btnYoutubeLoad.textContent = 'Cargar YT';
    }
  }
}

if (btnYoutubeLoad) {
  btnYoutubeLoad.addEventListener('click', loadYouTubeKidsVideo);
}
if (youtubeUrlInput) {
  youtubeUrlInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') loadYouTubeKidsVideo();
  });
}

if (btnVideoPlay) {
  btnVideoPlay.addEventListener('click', () => {
    const val = videoLessonSelect ? videoLessonSelect.value : 'builtin:numeros';
    if (val.startsWith('builtin:')) {
      playBuiltinKidsLesson(val.slice('builtin:'.length));
    } else if (val.startsWith('url:')) {
      const selOpt = videoLessonSelect.options[videoLessonSelect.selectedIndex];
      let kws = [];
      let segs = [];
      try {
        kws = JSON.parse(selOpt?.dataset?.keywords || '[]');
        segs = JSON.parse(selOpt?.dataset?.segments || '[]');
      } catch (e) {
        kws = [];
        segs = [];
      }
      const label = val.split('/').pop().replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ');
      playVideoElementUrl(val.slice('url:'.length), label, kws, segs);
    }
  });
}
if (btnVideoStop) {
  btnVideoStop.addEventListener('click', stopKidsVideo);
}
if (videoFileInput) {
  videoFileInput.addEventListener('change', (ev) => {
    const f = ev.target.files && ev.target.files[0];
    if (!f) return;
    const objUrl = URL.createObjectURL(f);
    if (videoLessonSelect) {
      const opt = document.createElement('option');
      opt.value = `url:${objUrl}`;
      opt.textContent = `Archivo: ${f.name}`;
      videoLessonSelect.appendChild(opt);
      videoLessonSelect.value = opt.value;
    }
    const cleanWord = f.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ');
    playVideoElementUrl(objUrl, cleanWord);
  });
}

requestAnimationFrame(animate);

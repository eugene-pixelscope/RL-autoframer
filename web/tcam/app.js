import * as THREE from './vendor/three.module.min.js';

const $ = id => document.getElementById(id);
const state = {
  meta: null, current: null, frame: 0, fps: 30, playing: false, lastTick: 0,
  heat: {width: 105, height: 68}, heatValues: null, heatConfidence: 0,
  heatMaximum: null, hypothesisDebug: null, loading: false, probabilityFilter: null,
  probabilityLoading: false,
  missingBallFrames: [],
  sparseBallGaps: [],
  annotations: [],
  annotation: {enabled:false,target:null,hfov:null,currentTarget:null,currentHfov:null,dirty:false},
  preference: {startFrame:0,endFrame:0,playing:false,lastTick:0,watched:false,saving:false,candidateA:null,candidateB:null,count:0,target:100},
  playback: {frames:new Map(),loading:false,nextFetch:0,generation:0},
};

let renderer, scene, camera, world, dynamicGroup, playerGroup, debugGroup, heatMesh;
const playerPool=[];
let cameraPreviewRenderer, cameraPreviewCamera;
let preferenceRendererA,preferenceRendererB,preferenceCameraA,preferenceCameraB;
const orbit = {yaw: -0.72, pitch: 0.72, distance: 128, target: new THREE.Vector3(0, 0, 0), drag: false, button: 0, x: 0, y: 0};
const clock = new THREE.Clock();
const BALL_FRESH_MS = 120;
const cameraPickables=[];
const cameraViews=new Map();
let viewMode='perspective';
let activeCameraName=null;
const POLICY_LABELS={
  static:'CALIBRATION VIEW · NO CONTROL',rule:'RULE AUTOFRAMER · REFERENCE',
  recurrent_best:'V1-BEST',recurrent_final:'V1-FINAL',
  rl_coverage_v2:'SAFETY PPO · BASELINE',rl_preference_v1:'USER PREFERENCE PPO · EXPERIMENT',
  rl_coverage_v1:'SAFETY PPO V1 · LEGACY',rl_imitation_v13:'IMITATION V13 · LEGACY',
  rl_imitation_v11:'IMITATION V11 · LEGACY',rl_ppo_v9:'PPO V9 · LEGACY',
};
function configurePolicyOptions(){
  const select=$('cameraPolicy'),available=state.meta.framing_policies||['static','rule'];select.replaceChildren();
  for(const policy of available){const option=document.createElement('option');option.value=policy;option.textContent=POLICY_LABELS[policy]||policy.toUpperCase();select.appendChild(option);}
  select.value=available.includes('rl_preference_v1')?'rl_preference_v1':available.at(-1);
}

async function refreshModelRegistry(){
  const response=await fetch('/api/training/trajectories',{cache:'no-store'}),payload=await response.json();
  const registry=$('modelRegistry'),jobs=payload.jobs||{},runLabel=payload.active_run?.label||'LATEST',models=[
    {variant:'best',name:`${runLabel}-BEST`},
    {variant:'final',name:`${runLabel}-FINAL`},
  ];
  registry.replaceChildren();
  for(const model of models){
    const job=jobs[model.variant]||{status:'idle'},button=document.createElement('button');
    const ready=job.status==='completed',running=job.status==='running';
    const progress=/trajectory\s+(\d+)\/(\d+)/.exec(job.message||''),completed=progress?Number(progress[1]):0,total=progress?Number(progress[2]):0;
    button.className=`model-card ${ready?'ready':running?`running ${progress?'':'indeterminate'}`:job.status==='failed'?'failed':''}`;
    button.style.setProperty('--progress',`${total?completed/total*100:0}%`);
    const detail=progress?`${completed.toLocaleString()} / ${total.toLocaleString()}`:ready?'AVAILABLE IN CAMERA VIEW':running?'PREPARING':job.status==='failed'?(job.message||'FAILED'):'';
    button.innerHTML=`<b>${model.name}</b>${detail?`<small>${detail}</small>`:''}<i>${ready?'READY':running?'BUILDING':job.status==='failed'?'FAILED':'GENERATE'}</i>`;
    button.disabled=running;
    button.onclick=async()=>{
      if(ready){
        state.meta=await(await fetch('/api/meta',{cache:'no-store'})).json();configurePolicyOptions();
        $('cameraPolicy').value=job.policy;localStorage.setItem('pxPreferredPolicy',job.policy);
        $('modelRegistryStatus').textContent=`${model.name} SELECTED · CLICK A CAMERA TO PREVIEW`;
        if(activeCameraName){updatePolicyCamera();rebuildDynamicScene();}
        return;
      }
      $('modelRegistryStatus').textContent=`${model.name} TRAJECTORY GENERATION STARTED`;
      const started=await fetch('/api/training/trajectories',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({variant:model.variant})});
      if(!started.ok){const error=await started.json();$('modelRegistryStatus').textContent=error.error||'GENERATION FAILED';}
      refreshModelRegistry();
    };
    registry.appendChild(button);
  }
  const available=payload.available||[];
  if(JSON.stringify(available)!==JSON.stringify(state.meta?.framing_policies||[])){
    state.meta=await(await fetch('/api/meta',{cache:'no-store'})).json();configurePolicyOptions();
    const preferred=localStorage.getItem('pxPreferredPolicy');if(preferred&&available.includes(preferred))$('cameraPolicy').value=preferred;
  }
}

function fmt(sec) {
  const m = Math.floor(sec / 60), s = sec - m * 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(3).padStart(6, '0')}`;
}
function entities(event, key) { return event?.m?.[key] || []; }
function fieldSize() {
  const f = state.meta.field;
  return {width: (f.max_x - f.min_x) / 1000, height: (f.max_y - f.min_y) / 1000};
}
function toWorld(root, lift = 0) {
  const f = state.meta.field;
  return new THREE.Vector3(
    (root[0] - (f.min_x + f.max_x) / 2) / 1000,
    Math.max(0, root[2] || 0) / 1000 + lift,
    -(root[1] - (f.min_y + f.max_y) / 2) / 1000,
  );
}
function fromWorld(point) {
  const f=state.meta.field;
  return [point.x*1000+(f.min_x+f.max_x)/2,-point.z*1000+(f.min_y+f.max_y)/2];
}

function setupRenderer() {
  const host = $('scene');
  renderer = new THREE.WebGLRenderer({antialias: true, alpha: false, powerPreference: 'high-performance'});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(host.clientWidth, host.clientHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  host.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x080b0f);
  scene.fog = new THREE.FogExp2(0x080b0f, 0.0075);
  camera = new THREE.PerspectiveCamera(42, host.clientWidth / host.clientHeight, 0.1, 500);
  world = new THREE.Group();
  dynamicGroup = new THREE.Group();
  playerGroup = new THREE.Group();
  debugGroup = new THREE.Group();
  scene.add(world, playerGroup, dynamicGroup, debugGroup);

  scene.add(new THREE.HemisphereLight(0xd7e8ee, 0x26342f, 1.7));
  scene.add(new THREE.AmbientLight(0x8da3aa,.55));
  const key = new THREE.DirectionalLight(0xf0f8ff, 3.2);
  key.position.set(-35, 70, 28); key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048); key.shadow.camera.left = -80; key.shadow.camera.right = 80;
  key.shadow.camera.top = 65; key.shadow.camera.bottom = -65; key.shadow.bias = -0.0004;
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x78ddeb, 1.3); rim.position.set(60, 22, -50); scene.add(rim);

  bindViewportControls(renderer.domElement);
  setupCameraPreview();
  window.addEventListener('resize', resizeRenderer);
}

function setupCameraPreview(){
  const host=$('cameraPreviewScene');
  cameraPreviewRenderer=new THREE.WebGLRenderer({antialias:true,powerPreference:'high-performance'});cameraPreviewRenderer.setPixelRatio(Math.min(devicePixelRatio,2));cameraPreviewRenderer.outputColorSpace=THREE.SRGBColorSpace;cameraPreviewRenderer.toneMapping=THREE.ACESFilmicToneMapping;cameraPreviewRenderer.toneMappingExposure=1.1;host.appendChild(cameraPreviewRenderer.domElement);
  cameraPreviewCamera=new THREE.PerspectiveCamera(48,16/9,.1,500);
  host.addEventListener('wheel',event=>{event.preventDefault();if(state.annotation.enabled){const next=Math.max(18,Math.min(75,state.annotation.hfov+event.deltaY*.025));setAnnotationHfov(next);}else{cameraPreviewCamera.fov=Math.max(20,Math.min(75,cameraPreviewCamera.fov+event.deltaY*.025));cameraPreviewCamera.updateProjectionMatrix();}},{passive:false});
  const chooseTarget=event=>{if(!state.annotation.enabled||!activeCameraName)return;const rect=host.getBoundingClientRect(),pointer=new THREE.Vector2((event.clientX-rect.left)/rect.width*2-1,-(event.clientY-rect.top)/rect.height*2+1),raycaster=new THREE.Raycaster();raycaster.setFromCamera(pointer,cameraPreviewCamera);const point=new THREE.Vector3();if(raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0,1,0),0),point)){state.annotation.target=fromWorld(point);state.annotation.dirty=true;$('annotationStatus').textContent=`TARGET ${(state.annotation.target[0]/1000).toFixed(1)}, ${(state.annotation.target[1]/1000).toFixed(1)}`;}};
  let annotationPointer=false;host.addEventListener('pointerdown',event=>{if(!state.annotation.enabled)return;annotationPointer=true;host.setPointerCapture(event.pointerId);chooseTarget(event);});host.addEventListener('pointermove',event=>{if(annotationPointer)chooseTarget(event);});host.addEventListener('pointerup',()=>{annotationPointer=false;});
  new ResizeObserver(resizeCameraPreview).observe(host);
  const dialog=$('cameraPreview'),header=dialog.querySelector('header');let drag=null;
  header.addEventListener('pointerdown',event=>{if(!dialog.classList.contains('pip')||event.target.closest('button'))return;const rect=dialog.getBoundingClientRect();drag={x:event.clientX-rect.left,y:event.clientY-rect.top};header.setPointerCapture(event.pointerId);});
  header.addEventListener('pointermove',event=>{if(!drag)return;const left=Math.max(0,Math.min(innerWidth-dialog.offsetWidth,event.clientX-drag.x)),top=Math.max(0,Math.min(innerHeight-dialog.offsetHeight,event.clientY-drag.y));dialog.style.left=`${left}px`;dialog.style.top=`${top}px`;});
  header.addEventListener('pointerup',()=>{drag=null;});
}

function setupPreferenceReview(){
  const create=(id)=>{const host=$(id),renderer=new THREE.WebGLRenderer({antialias:true,powerPreference:'high-performance'});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.1;host.appendChild(renderer.domElement);const camera=new THREE.PerspectiveCamera(48,16/9,.1,500);new ResizeObserver(()=>{if(!host.clientWidth||!host.clientHeight)return;renderer.setSize(host.clientWidth,host.clientHeight);camera.aspect=host.clientWidth/host.clientHeight;camera.updateProjectionMatrix();}).observe(host);return [renderer,camera];};
  [preferenceRendererA,preferenceCameraA]=create('preferenceSceneA');[preferenceRendererB,preferenceCameraB]=create('preferenceSceneB');
}

function framingForPolicy(policy,cameraName){
  if(policy==='static')return null;
  return state.current?.framing?.[policy]?.[cameraName]||null;
}
function setPreviewCameraFromPolicy(targetCamera,policy,cameraName){
  const view=cameraViews.get(cameraName),config=state.meta.cameras?.[cameraName];if(!view)return null;
  const framing=framingForPolicy(policy,cameraName),target=framing?toWorld(framing.target):view.target,hfov=framing?.hfov??config?.effective_hfov_angle??48;
  targetCamera.position.copy(view.position);targetCamera.lookAt(target);targetCamera.fov=THREE.MathUtils.radToDeg(2*Math.atan(Math.tan(THREE.MathUtils.degToRad(hfov)/2)*1080/1920));targetCamera.updateProjectionMatrix();return framing;
}
function preferenceTelemetry(id,framing){
  $(id).textContent=framing?`VIEW ${framing.hfov.toFixed(1)}° · COVERAGE ${framing.coverage?.toFixed(1)??'—'}m · OUT ${((framing.outside_fraction||0)*100).toFixed(0)}%`:'STATIC CALIBRATION';
}
function updatePreferenceQuota(count=state.preference.count){
  const p=state.preference;p.count=count;const remaining=Math.max(0,p.target-count),percent=Math.min(100,count/p.target*100),container=document.querySelector('.preference-quota');$('preferenceQuotaText').textContent=`${count} / ${p.target} · ${remaining} LEFT`;$('preferenceQuotaBar').style.width=`${percent}%`;container.classList.toggle('complete',remaining===0);container.title=remaining?`첫 reward model까지 ${remaining}개 남음`:'첫 reward model 학습 권장량 달성';
}
async function loadPreferenceQuota(){
  try{const response=await fetch('/api/framing-preferences'),payload=await response.json();if(response.ok)updatePreferenceQuota(payload.usable_count??payload.count??0);}catch(error){console.warn('preference count unavailable',error);}
}
function newPreferencePair(randomStart=false){
  if(!activeCameraName)return;const policies=(state.meta.framing_policies||[]).filter(item=>item!=='static').slice(-2);if(policies.length<2){$('preferenceStatus').textContent='TWO POLICIES ARE REQUIRED';return;}
  let first=policies[0],second=policies[1];if(Math.random()<.5)[first,second]=[second,first];const duration=+$('preferenceDuration').value,clipFrames=Math.round(duration*state.fps),maxStart=Math.max(0,+$('seek').max-clipFrames),startFrame=randomStart?Math.floor(Math.random()*(maxStart+1)):Math.min(state.frame,maxStart);
  Object.assign(state.preference,{startFrame,endFrame:startFrame+clipFrames,playing:false,lastTick:0,watched:false,saving:false,candidateA:first,candidateB:second});
  $('preferenceCamera').textContent=activeCameraName.toUpperCase();$('preferenceStatus').textContent='WATCH THE FULL CLIP';$('preferenceNote').value='';for(const input of document.querySelectorAll('.preference-reasons input[type=checkbox]'))input.checked=false;replayPreference();
}
async function replayPreference(){
  const p=state.preference;if(!p.candidateA)return;p.playing=false;await loadFrame(p.startFrame,true);resetPlaybackBuffer(p.startFrame+1);fillPlaybackBuffer();p.playing=true;p.lastTick=0;p.watched=false;$('preferenceStatus').textContent='PLAYING';
}
function openPreferenceReview(){
  if(!activeCameraName)return;state.playing=false;$('play').textContent='▶ PLAY';if(!$('preferenceDialog').open)$('preferenceDialog').showModal();newPreferencePair();
}
async function savePreference(choice){
  const p=state.preference;if(!p.candidateA||p.saving)return;if(p.playing){if(choice!=='skip')return;p.playing=false;}p.saving=true;const reasons=[...document.querySelectorAll('.preference-reasons input:checked')].map(input=>input.value),payload={camera:activeCameraName,start_frame:p.startFrame,end_frame:p.endFrame,fps:state.fps,candidate_a:p.candidateA,candidate_b:p.candidateB,choice,reasons,note:$('preferenceNote').value};$('preferenceStatus').textContent='SAVING';
  try{const response=await fetch('/api/framing-preferences',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}),result=await response.json();if(!response.ok)throw new Error(result.error||`HTTP ${response.status}`);if(choice!=='skip')updatePreferenceQuota(state.preference.count+1);const remaining=Math.max(0,state.preference.target-state.preference.count);$('preferenceStatus').textContent=choice==='skip'?'SKIPPED · LOADING NEXT':remaining?`SAVED · ${remaining} LEFT · LOADING NEXT`:'TARGET REACHED · LOADING NEXT';setTimeout(()=>{if($('preferenceDialog').open)newPreferencePair(true);},450);}
  catch(error){p.saving=false;$('preferenceStatus').textContent=`ERROR · ${error.message}`;}
}

function createFieldTexture() {
  const c = document.createElement('canvas'); c.width = 1680; c.height = 1088;
  const x = c.getContext('2d'), sx = c.width / 105, sy = c.height / 68;
  x.fillStyle = '#183b31'; x.fillRect(0, 0, c.width, c.height);
  for (let i = 0; i < 15; i++) { x.fillStyle = i % 2 ? '#1a4437' : '#173d32'; x.fillRect(i * c.width / 15, 0, c.width / 15, c.height); }
  x.strokeStyle = '#d8e6df'; x.lineWidth = 4; x.globalAlpha = .9;
  x.strokeRect(3, 3, c.width - 6, c.height - 6);
  x.beginPath(); x.moveTo(c.width / 2, 0); x.lineTo(c.width / 2, c.height); x.stroke();
  x.beginPath(); x.arc(c.width / 2, c.height / 2, 9.15 * sx, 0, Math.PI * 2); x.stroke();
  x.fillStyle = '#d8e6df'; x.beginPath(); x.arc(c.width / 2, c.height / 2, 5, 0, Math.PI * 2); x.fill();
  for (const side of [-1, 1]) {
    const edge = side < 0 ? 0 : c.width, dir = side < 0 ? 1 : -1;
    x.strokeRect(Math.min(edge, edge + dir * 16.5 * sx), c.height / 2 - 20.16 * sy, 16.5 * sx, 40.32 * sy);
    x.strokeRect(Math.min(edge, edge + dir * 5.5 * sx), c.height / 2 - 9.16 * sy, 5.5 * sx, 18.32 * sy);
  }
  const texture = new THREE.CanvasTexture(c); texture.colorSpace = THREE.SRGBColorSpace; texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return texture;
}

function buildWorld() {
  const {width, height} = fieldSize();
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(220, 160), new THREE.MeshStandardMaterial({color: 0x26312f, roughness: .94, metalness: .02}));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -.14; floor.receiveShadow = true; world.add(floor);
  const grid = new THREE.GridHelper(220, 44, 0x33414b, 0x1c252c); grid.position.y = -.12; grid.material.transparent = true; grid.material.opacity = .32; world.add(grid);

  const pitch = new THREE.Mesh(new THREE.PlaneGeometry(width, height), new THREE.MeshStandardMaterial({map: createFieldTexture(), roughness: .93, metalness: 0}));
  pitch.rotation.x = -Math.PI / 2; pitch.receiveShadow = true; world.add(pitch);
  const border = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(width + .5, .2, height + .5)), new THREE.LineBasicMaterial({color: 0x7d9ba1, transparent: true, opacity: .35}));
  border.position.y = -.06; world.add(border);
  buildGoals(width, height);
  buildAdBoards(width, height);
  buildStadiumLights(width,height);
  buildHeatSurface(width, height);
  buildConfiguredCameras();
}

function buildAdBoards(width,height){
  const colors=[0x31a9c4,0xf0f3ee,0xe0653f,0x315b91,0xe1ad3d],heightM=.58,depth=.10,gap=.12;
  const addSide=(length,alongX,side)=>{
    const segments=Math.max(12,Math.round(length/5)),segmentLength=(length-(segments-1)*gap)/segments;
    for(let i=0;i<segments;i++){
      const material=new THREE.MeshStandardMaterial({color:colors[i%colors.length],emissive:colors[i%colors.length],emissiveIntensity:.10,roughness:.65,metalness:.05});
      const board=new THREE.Mesh(new THREE.BoxGeometry(alongX?segmentLength:depth,heightM,alongX?depth:segmentLength),material);
      const offset=-length/2+segmentLength/2+i*(segmentLength+gap);
      board.position.set(alongX?offset:side*(width/2+1.8),heightM/2,alongX?side*(height/2+1.8):offset);
      board.castShadow=false;board.receiveShadow=true;world.add(board);
    }
  };
  addSide(width,true,-1);addSide(width,true,1);addSide(height,false,-1);addSide(height,false,1);
}

function buildGoals(width, height) {
  const material = new THREE.MeshStandardMaterial({color: 0xc9d5d7, metalness: .75, roughness: .25});
  for (const side of [-1, 1]) {
    const group = new THREE.Group(), post = new THREE.CylinderGeometry(.055, .055, 2.44, 10);
    for (const z of [-3.66, 3.66]) { const p = new THREE.Mesh(post, material); p.position.set(side * width / 2, 1.22, z); group.add(p); }
    const bar = new THREE.Mesh(new THREE.CylinderGeometry(.055, .055, 7.32, 10), material); bar.rotation.x = Math.PI / 2; bar.position.set(side * width / 2, 2.44, 0); group.add(bar);
    world.add(group);
  }
}

function buildStadiumLights(width,height){
  const poleMat=new THREE.MeshStandardMaterial({color:0x3b454c,metalness:.85,roughness:.28}),lampMat=new THREE.MeshBasicMaterial({color:0xfff6d5,toneMapped:false});
  const glowCanvas=document.createElement('canvas');glowCanvas.width=128;glowCanvas.height=128;const glowContext=glowCanvas.getContext('2d'),glowGradient=glowContext.createRadialGradient(64,64,2,64,64,64);glowGradient.addColorStop(0,'rgba(255,255,238,1)');glowGradient.addColorStop(.18,'rgba(225,249,255,.9)');glowGradient.addColorStop(.48,'rgba(120,220,255,.28)');glowGradient.addColorStop(1,'rgba(80,190,255,0)');glowContext.fillStyle=glowGradient;glowContext.fillRect(0,0,128,128);const glowTexture=new THREE.CanvasTexture(glowCanvas);
  const positions=[[-width*.62,-height*.68],[-width*.62,height*.68],[width*.62,-height*.68],[width*.62,height*.68]];
  positions.forEach(([x,z],index)=>{
    const pole=new THREE.Mesh(new THREE.CylinderGeometry(.16,.28,22,12),poleMat);pole.position.set(x,11,z);pole.castShadow=true;world.add(pole);
    const rack=new THREE.Group();rack.position.set(x,22,z);rack.lookAt(0,2,0);
    for(let row=0;row<2;row++)for(let col=0;col<4;col++){const panel=new THREE.Mesh(new THREE.BoxGeometry(1.15,.72,.18),lampMat);panel.position.set((col-1.5)*1.25,(row-.5)*.82,0);rack.add(panel);}world.add(rack);
    const glow=new THREE.Sprite(new THREE.SpriteMaterial({map:glowTexture,color:0xdffaff,transparent:true,opacity:.9,blending:THREE.AdditiveBlending,depthWrite:false,toneMapped:false}));glow.position.set(x,22,z);glow.scale.set(13,8,1);world.add(glow);
    const towerGlow=new THREE.PointLight(0xe8fbff,18,45,1.8);towerGlow.position.set(x,21,z);scene.add(towerGlow);
  });
  const lanes=[-width*.42,-width*.21,0,width*.21,width*.42];
  for(const x of lanes)for(const z of [-height*.38,height*.38]){
    const light=new THREE.SpotLight(0xf4fbff,260,85,Math.PI*.28,.82,1.3);light.position.set(x,29,z);light.target.position.set(x,0,z*.72);light.castShadow=Math.abs(x)<1;light.shadow.mapSize.set(1024,1024);light.shadow.bias=-.00035;scene.add(light,light.target);
  }
  const verticalFill=new THREE.DirectionalLight(0xe9f6f7,2.1);verticalFill.position.set(0,55,0);verticalFill.target.position.set(0,0,0);scene.add(verticalFill,verticalFill.target);
}

function makeLabel(text, color = '#d7eef1') {
  const c = document.createElement('canvas'); c.width = 512; c.height = 96; const x = c.getContext('2d');
  x.fillStyle = '#0a0e12dd'; x.fillRect(0, 0, c.width, c.height); x.strokeStyle = color; x.lineWidth = 3; x.strokeRect(2, 2, c.width - 4, c.height - 4);
  x.fillStyle = color; x.font = '600 34px monospace'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(text, c.width / 2, c.height / 2);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({map: new THREE.CanvasTexture(c), transparent: true, depthTest: false})); s.scale.set(10.5, 1.95, 1); return s;
}

function buildConfiguredCameras() {
  for (const [name, item] of Object.entries(state.meta.cameras || {})) {
    const p = toWorld([item.world_position.x, item.world_position.y, item.world_position.z]);
    const group = new THREE.Group(); group.position.copy(p);
    const body = new THREE.Mesh(new THREE.BoxGeometry(1.4, .8, .85), new THREE.MeshStandardMaterial({color: 0x2c3439, metalness: .82, roughness: .25})); body.castShadow = true;body.userData.cameraName=name;group.add(body);cameraPickables.push(body);
    const lens = new THREE.Mesh(new THREE.CylinderGeometry(.22, .32, .55, 20), new THREE.MeshStandardMaterial({color: 0x101418, metalness: .9, roughness: .12, emissive: 0x3a2100})); lens.rotation.x = Math.PI / 2; lens.position.z = -.65; group.add(lens);
    const beacon = new THREE.PointLight(0xf5b94c, 4, 15); beacon.position.set(0, .55, 0); group.add(beacon);
    const yaw=THREE.MathUtils.degToRad(item.world_pose.yaw||0),pitch=THREE.MathUtils.degToRad(item.world_pose.pitch||0),direction=new THREE.Vector3(Math.cos(pitch)*Math.cos(yaw),Math.sin(pitch),-Math.cos(pitch)*Math.sin(yaw)).normalize(),target=p.clone().add(direction.clone().multiplyScalar(60));
    group.lookAt(target);world.add(group);cameraViews.set(name,{position:p.clone(),target,direction,group});
    const label = makeLabel(name, '#f5c66d'); label.position.copy(p).add(new THREE.Vector3(0, 2, 0));label.userData.cameraName=name;world.add(label);cameraPickables.push(label);
    const points = [p, new THREE.Vector3(-8, 0, -8), p, new THREE.Vector3(-8, 0, 8), p, new THREE.Vector3(8, 0, -8), p, new THREE.Vector3(8, 0, 8)];
    const frustum = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({color: 0xf5b94c, transparent: true, opacity: .23})); world.add(frustum);
  }
}

function buildHeatSurface(width, height) {
  const w = state.heat.width, h = state.heat.height;
  const geometry = new THREE.PlaneGeometry(width, height, w - 1, h - 1); geometry.rotateX(-Math.PI / 2);
  geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(w * h * 3), 3));
  const material = new THREE.MeshPhysicalMaterial({vertexColors: true, transparent: true, opacity: .65, side: THREE.DoubleSide, roughness: .35, metalness: .05, emissive: 0x10212a, emissiveIntensity: .45, depthWrite: false, blending: THREE.AdditiveBlending});
  heatMesh = new THREE.Mesh(geometry, material); heatMesh.position.y = .04; heatMesh.visible = false; world.add(heatMesh);
}

function clearGroup(group) {
  while (group.children.length) { const item = group.children.pop(); item.traverse(o => { o.geometry?.dispose(); if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m.dispose()); }); }
}

function currentBallRoot(maxAgeMs = 500) {
  if (!state.current?.ball || state.current.ball.age_ms > maxAgeMs) return null;
  return entities(state.current.ball, 'object').find(b => b.role === 'ball' && b.pose?.root)?.pose.root || null;
}
function gaussianAtRoot(width, height, sigmaMeters, root) {
  const data = new Float32Array(width * height); if (!root || !state.meta) return data;
  const f = state.meta.field, cx = (root[0] - f.min_x) / (f.max_x - f.min_x) * (width - 1), cy = (root[1] - f.min_y) / (f.max_y - f.min_y) * (height - 1);
  const sx = sigmaMeters / ((f.max_x - f.min_x) / 1000) * width, sy = sigmaMeters / ((f.max_y - f.min_y) / 1000) * height, rx = Math.ceil(sx * 4), ry = Math.ceil(sy * 4);
  for (let y = Math.max(0, Math.floor(cy - ry)); y <= Math.min(height - 1, Math.ceil(cy + ry)); y++) for (let x = Math.max(0, Math.floor(cx - rx)); x <= Math.min(width - 1, Math.ceil(cx + rx)); x++) { const dx = (x - cx) / sx, dy = (y - cy) / sy; data[y * width + x] = Math.exp(-.5 * (dx * dx + dy * dy)); }
  return data;
}
function covarianceGaussian(width,height,root,covariance){
  const data=new Float32Array(width*height);if(!root||!covariance)return data;
  const f=state.meta.field,spanX=(f.max_x-f.min_x)/1000,spanY=(f.max_y-f.min_y)/1000,cx=(root[0]-f.min_x)/(f.max_x-f.min_x)*(width-1),cy=(root[1]-f.min_y)/(f.max_y-f.min_y)*(height-1),a=Math.max(.0625,covariance[0][0]),b=covariance[0][1],d=Math.max(.0625,covariance[1][1]),det=Math.max(.0039,a*d-b*b),inv00=d/det,inv01=-b/det,inv11=a/det;
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){const dx=(x-cx)/width*spanX,dy=(y-cy)/height*spanY,q=inv00*dx*dx+2*inv01*dx*dy+inv11*dy*dy;if(q<=32)data[y*width+x]=Math.exp(-.5*q);}
  return data;
}
function directionalGaussian(width, height, sigmaPerp, sigmaAlong, root, direction) {
  const data = new Float32Array(width * height); if (!root || !direction) return data;
  const f = state.meta.field, spanX = (f.max_x - f.min_x) / 1000, spanY = (f.max_y - f.min_y) / 1000, cx = (root[0] - f.min_x) / (f.max_x - f.min_x) * (width - 1), cy = (root[1] - f.min_y) / (f.max_y - f.min_y) * (height - 1);
  const radius = Math.ceil(Math.max(sigmaAlong / spanX * width, sigmaAlong / spanY * height) * 4), len = Math.hypot(...direction) || 1, ux = direction[0] / len, uy = direction[1] / len;
  for (let y = Math.max(0, Math.floor(cy - radius)); y <= Math.min(height - 1, Math.ceil(cy + radius)); y++) for (let x = Math.max(0, Math.floor(cx - radius)); x <= Math.min(width - 1, Math.ceil(cx + radius)); x++) { const dx = (x - cx) / width * spanX, dy = (y - cy) / height * spanY, along = dx * ux + dy * uy, perp = -dx * uy + dy * ux; data[y * width + x] = Math.exp(-.5 * ((along / sigmaAlong) ** 2 + (perp / sigmaPerp) ** 2)); }
  return data;
}
function addWeighted(target, source, weight) { for (let i = 0; i < target.length; i++) target[i] += source[i] * weight; }
function personsAlongRay(origin, direction, lengthMm, corridorMm) {
  const len = Math.hypot(direction[0], direction[1]); if (!len) return [];
  const ux = direction[0] / len, uy = direction[1] / len, found = [];
  for (const person of entities(state.current?.person, 'person')) { const root = person.pose?.root; if (!root) continue; const dx = root[0] - origin[0], dy = root[1] - origin[1], forward = dx * ux + dy * uy, perp = Math.abs(-uy * dx + ux * dy); if (forward > 0 && forward <= lengthMm && perp <= corridorMm) found.push({root, entityId: person.entity_id, distance: perp, forward}); }
  return found.sort((a, b) => a.forward - b.forward);
}
function trajectoryLinearity() {
  const raw = state.current?.ball_history || [], tolerance = +$('lineTolerance').value * 1000;
  if (raw.length < 4) return {score: .5, line: null, direction: null, samples: raw.length};
  // The history endpoint already limits this to one second. Keep observations
  // across detector gaps so a newly reacquired ball can be tested against the
  // trajectory that existed before it disappeared.
  const c = raw.slice(-24);
  if (c.length < 4) return {score: .5, line: null, direction: null, samples: c.length};
  const candidate = c.at(-1), fit = c.length >= 6 ? c.slice(0, -1) : c, n = fit.length, mx = fit.reduce((s, p) => s + p.root[0], 0) / n, my = fit.reduce((s, p) => s + p.root[1], 0) / n;
  let xx = 0, yy = 0, xy = 0; for (const p of fit) { const x = p.root[0] - mx, y = p.root[1] - my; xx += x*x; yy += y*y; xy += x*y; }
  let angle = .5 * Math.atan2(2 * xy, xx - yy), dx = Math.cos(angle), dy = Math.sin(angle); const overall = [fit.at(-1).root[0] - fit[0].root[0], fit.at(-1).root[1] - fit[0].root[1]]; if (overall[0] * dx + overall[1] * dy < 0) { dx = -dx; dy = -dy; }
  let error2 = 0, directionSum = 0; const speeds = [];
  for (let i = 0; i < n; i++) { const x = fit[i].root[0] - mx, y = fit[i].root[1] - my; error2 += (-dy*x + dx*y) ** 2; if (i) { const dt = fit[i].t - fit[i-1].t, vx = fit[i].root[0] - fit[i-1].root[0], vy = fit[i].root[1] - fit[i-1].root[1], dist = Math.hypot(vx, vy); if (dt > 0 && dist > 0) { directionSum += Math.max(0, (vx*dx + vy*dy) / dist); speeds.push(dist / dt); } } }
  const rmse = Math.sqrt(error2 / n), cross = Math.abs(-dy*(candidate.root[0]-mx)+dx*(candidate.root[1]-my));
  // Sampling gaps make the apparent segment speed uneven, so velocity variance
  // is deliberately not a linearity penalty. Geometry and forward direction are
  // the evidence that matters for straight-line reacquisition.
  const score = Math.exp(-.5*(rmse/tolerance)**2) * Math.exp(-.5*(cross/tolerance)**2) * (directionSum/Math.max(1,speeds.length)) * Math.min(1,n/8), span = 30000;
  return {score, rmse: rmse/1000, line:[[mx-dx*span,my-dy*span,0],[mx+dx*span,my+dy*span,0]], direction:[dx,dy], samples:c.length};
}
function temporalStrength() {
  const e = state.current?.ball_evidence, rise = +$('riseTau').value * 1000, fall = +$('fallTau').value * 1000, fresh = 120;
  if (!e) return {confidence:0, fresh, fall}; if (!$('enableTemporal').checked) return {confidence:e.age_ms<=fresh?1:0, fresh, fall};
  return {confidence:(1-Math.exp(-(e.streak_ms+1000/state.fps)/rise))*Math.exp(-Math.max(0,e.age_ms-fresh)/fall), fresh, fall};
}
function inertialFlightEvidence(){return{score:0,airborne:0,clearPath:1,candidates:0};}
function predictGround(sample,duration){const velocity=sample.velocity_mps||[0,0,0],damping=2,travel=(1-Math.exp(-damping*duration))/damping,field=state.meta.field,x=Math.max(field.min_x,Math.min(field.max_x,sample.root[0]+velocity[0]*travel*1000)),y=Math.max(field.min_y,Math.min(field.max_y,sample.root[1]+velocity[1]*travel*1000));return[x,y,0];}
function interpolationState(motion,e,fresh,predicted){
  if(isMissingBallFrame(state.frame))return{kind:'missing',root:predicted,duration:Math.max(0,state.current.t-motion.latest.t)};
  const history=state.current?.ball_history||[],latest=motion.latest;
  for(let i=history.length-1;i>0;i--){const gap=history[i].t-history[i-1].t;if(gap>.15&&latest.t-history[i].t<=.15){const before=history[i-1],duration=latest.t-before.t;if(duration<=2){const expected=predictGround(before,duration,inertialFlightEvidence(before,duration,true)),actual=[latest.root[0],latest.root[1],0],error=Math.hypot(expected[0]-actual[0],expected[1]-actual[1])/1000;return{kind:'validation',root:expected,actual,error,duration};}break;}}
  return null;
}
function calculateProbability() {
  const {width, height} = state.heat, values = new Float32Array(width * height), motion = state.current?.ball_motion, e = state.current?.ball_evidence, t = temporalStrength();
  if (!motion || !e) { state.hypothesisDebug = null; return {values, confidence:0}; }
  if($('enablePhysicsModel').checked){
    const prediction=state.current?.physics_ball_prediction;
    if(!prediction){state.hypothesisDebug={algorithm:true,physics:true,unavailable:true};return{values,confidence:0};}
    const age=prediction.duration,confidence=Math.exp(-age/+$('physicsDecay').value);
    addWeighted(values,covarianceGaussian(width,height,prediction.root,prediction.covariance),confidence);
    const measurement=state.current?.ball_measurement,interpolation=measurement?{kind:'prior',root:prediction.root,actual:measurement.root,error:prediction.measurement_error_m,duration:age}:isMissingBallFrame(state.frame)?{kind:'missing',root:prediction.root,duration:age}:null;
    state.hypothesisDebug={from:prediction.from,predicted:prediction.root,interpolation,measurement,algorithm:true,physics:true,touchCandidate:prediction.touch_candidate,modes:prediction.modes,covariance:prediction.covariance};
    return{values,confidence};
  }
  const observed = motion.observed_speed_mps || 0, maxSpeed = +$('maxSpeed').value, noise = $('enableNoiseGate').checked && observed > maxSpeed ? Math.max(.03, Math.exp(-(((observed-maxSpeed)/8)**2))) : 1;
  const base = noise < .25 && motion.previous ? motion.previous : motion.latest, age = Math.max(0, state.current.t - base.t), velocity = base.velocity_mps || [0,0,0], predicted=predictGround(base,age);
  const linearity = trajectoryLinearity(), linearEnabled = $('enableLinearity').checked, measurement = $('enableMeasurement').checked ? t.confidence * noise : 0;
  // A clean trajectory is evidence in its own right.  It must not disappear just
  // because the temporal detector streak is short, but it still expires when the
  // last observation gets old.
  const staleDecay = Math.exp(-Math.max(0, e.age_ms - t.fresh) / t.fall);
  const linearEvidence = linearEnabled && linearity.direction
    ? Math.min(.9, linearity.score * .9) * staleDecay * noise
    : 0;
  const baseSigma=+$('sigma').value,reacquireFactor=1+(1-t.confidence)*+$('reacquireSpread').value,measurementSigma=baseSigma*reacquireFactor;
  addWeighted(values, gaussianAtRoot(width,height,measurementSigma,motion.latest.root), measurement);
  let motionWeight = 0; if ($('enableMotion').checked) { const temporalMotion = t.confidence * (e.age_ms > t.fresh ? .85 : .2); motionWeight = Math.max(temporalMotion, linearEvidence); const distribution = linearEnabled && linearity.direction ? directionalGaussian(width,height,baseSigma*reacquireFactor,baseSigma*reacquireFactor*+$('lineAspect').value*(1+age*.35),predicted,linearity.direction) : gaussianAtRoot(width,height,baseSigma*reacquireFactor*(1+age*.6),predicted); addWeighted(values,distribution,motionWeight); }
  let occlusion = null, occlusionWeight = 0, ray = null, candidates = [];
  if ($('enableOcclusion').checked && e.age_ms > t.fresh) { const dir = linearEnabled && linearity.direction ? linearity.direction : velocity, len = Math.hypot(dir[0],dir[1]), look = +$('occlusionLookahead').value*1000, radius=+$('occlusionRadius').value*1000; if (len) { ray=[base.root,[base.root[0]+dir[0]/len*look,base.root[1]+dir[1]/len*look,0]]; candidates=personsAlongRay(base.root,dir,look,radius); if(candidates.length===1){occlusion=candidates[0];const alignment=Math.max(0,1-occlusion.distance/radius),occlusionEvidence=(.35+.5*alignment)*staleDecay*noise;occlusionWeight=Math.max(t.confidence*alignment*1.15,occlusionEvidence);addWeighted(values,gaussianAtRoot(width,height,+$('sigma').value*.7,occlusion.root),occlusionWeight);} } }
  const interpolation=interpolationState(motion,e,t.fresh,predicted);
  state.hypothesisDebug={from:base.root,predicted,linearity,occlusion,ray,noise,observed,interpolation}; return {values,confidence:Math.min(1,Math.max(measurement,motionWeight,occlusionWeight))};
}

function heatColor(v) { const stops=[new THREE.Color(0x142341),new THREE.Color(0x12aec5),new THREE.Color(0x7e54ff),new THREE.Color(0xff4896),new THREE.Color(0xfff270)], p=Math.max(0,Math.min(.999,v))*(stops.length-1), i=Math.floor(p); return stops[i].clone().lerp(stops[i+1],p-i); }
function sampleHeatAtRoot(values,root){if(!values||!root)return 0;const f=state.meta.field,w=state.heat.width,h=state.heat.height,x=Math.max(0,Math.min(w-1,Math.round((root[0]-f.min_x)/(f.max_x-f.min_x)*(w-1)))),y=Math.max(0,Math.min(h-1,Math.round((root[1]-f.min_y)/(f.max_y-f.min_y)*(h-1))));return values[y*w+x]||0;}
function updateHeatSurface(advance=false) {
  const result=calculateProbability(),modelMax=Math.max(...result.values,1e-12),modelValues=Float32Array.from(result.values,v=>v/modelMax*Math.max(0,Math.min(1,result.confidence)));
  let confidence=Math.max(0,Math.min(1,result.confidence)),values=modelValues;
  const previous=state.probabilityFilter,frameDelta=previous?state.frame-previous.frame:0,sequential=!$('enablePhysicsModel').checked&&advance&&previous&&frameDelta>0&&frameDelta<=15;
  if(sequential){
    const dt=Math.max(0,state.current.t-previous.t),decay=Math.exp(-dt/+$('fallTau').value),priorConfidence=previous.confidence*decay,prior=Float32Array.from(previous.values,v=>v*decay),latestT=state.current.ball_evidence?.latest_t??null,newObservation=latestT!==null&&latestT>previous.latestBallT+1e-6;
    if(newObservation){
      const root=state.current.ball_motion?.latest?.root,overlap=priorConfidence>1e-6?Math.min(1,sampleHeatAtRoot(prior,root)/priorConfidence):0,gain=+$('reacquireGain').value*(.2+.8*overlap);
      confidence=1-(1-priorConfidence)*(1-gain);
      values=new Float32Array(prior.length);for(let i=0;i<values.length;i++)values[i]=prior[i]+modelValues[i]*gain;
    }else{
      confidence=Math.max(confidence,priorConfidence);
      values=new Float32Array(prior.length);for(let i=0;i<values.length;i++)values[i]=prior[i]*.82+modelValues[i]*.18;
    }
    const peak=Math.max(...values,1e-12);values=Float32Array.from(values,v=>v/peak*confidence);
  }
  state.heatConfidence=confidence;state.heatValues=values;
  let maximumIndex=0,maximumValue=values[0]||0;for(let i=1;i<values.length;i++){if(values[i]>maximumValue){maximumValue=values[i];maximumIndex=i;}}
  const maximumX=maximumIndex%state.heat.width,maximumY=Math.floor(maximumIndex/state.heat.width),field=state.meta.field;
  state.heatMaximum=maximumValue>.002?{value:maximumValue,root:[field.min_x+maximumX/(state.heat.width-1)*(field.max_x-field.min_x),field.min_y+maximumY/(state.heat.height-1)*(field.max_y-field.min_y),0]}:null;
  if(advance)state.probabilityFilter={frame:state.frame,t:state.current.t,latestBallT:state.current.ball_evidence?.latest_t??-Infinity,confidence,values:Float32Array.from(values)};
  const pos=heatMesh.geometry.attributes.position, colors=heatMesh.geometry.attributes.color, scale=+$('heightScale').value*14;
  const w=state.heat.width,h=state.heat.height;
  for(let i=0;i<state.heatValues.length;i++){const row=Math.floor(i/w),source=(h-1-row)*w+(i%w),v=state.heatValues[source],c=heatColor(v);pos.setY(i,v*scale);colors.setXYZ(i,c.r,c.g,c.b);} pos.needsUpdate=true;colors.needsUpdate=true;heatMesh.geometry.computeVertexNormals();
  heatMesh.material.opacity=+$('heatOpacity').value;heatMesh.visible=$('showHeatmap').checked&&state.heatConfidence>.002;
  $('confidenceValue').textContent=state.heatConfidence.toFixed(3);$('confidenceBar').style.width=`${state.heatConfidence*100}%`;
}

function addLine(points,color,width=1,group=debugGroup){const g=new THREE.BufferGeometry().setFromPoints(points.map(p=>Array.isArray(p)?toWorld(p,.12):p));const l=new THREE.Line(g,new THREE.LineBasicMaterial({color,transparent:true,opacity:.9,linewidth:width}));group.add(l);return l;}
function addMaximumMarker(){
  const maximum=state.heatMaximum;if(!maximum)return;
  const group=new THREE.Group(),color=0xfff270;
  const outer=new THREE.Mesh(new THREE.TorusGeometry(.82,.055,8,48),new THREE.MeshBasicMaterial({color,transparent:true,opacity:.95,depthTest:false}));outer.rotation.x=Math.PI/2;group.add(outer);
  const inner=new THREE.Mesh(new THREE.RingGeometry(.12,.28,24),new THREE.MeshBasicMaterial({color,transparent:true,opacity:.95,side:THREE.DoubleSide,depthTest:false}));inner.rotation.x=-Math.PI/2;inner.position.y=.018;group.add(inner);
  const beam=new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0,.08,0),new THREE.Vector3(0,2.25,0)]),new THREE.LineBasicMaterial({color,transparent:true,opacity:.72,depthTest:false}));group.add(beam);
  const tip=new THREE.Mesh(new THREE.OctahedronGeometry(.18),new THREE.MeshBasicMaterial({color,depthTest:false}));tip.position.y=2.25;group.add(tip);
  const label=makeLabel(`ARGMAX  ${maximum.value.toFixed(3)}`,'#fff270');label.scale.set(5.8,1.08,1);label.position.y=2.9;group.add(label);
  group.position.copy(toWorld(maximum.root,.09));group.renderOrder=20;debugGroup.add(group);
}
function addInterpolationMarker(interpolation){
  const color=0x58d6e7,group=new THREE.Group();
  const marker=new THREE.Mesh(new THREE.OctahedronGeometry(.34),new THREE.MeshBasicMaterial({color,wireframe:true,transparent:true,opacity:.95,depthTest:false}));marker.position.y=.35;group.add(marker);
  const ring=new THREE.Mesh(new THREE.TorusGeometry(.6,.045,8,40),new THREE.MeshBasicMaterial({color,transparent:true,opacity:.8,depthTest:false}));ring.rotation.x=Math.PI/2;group.add(ring);
  const text=interpolation.kind==='prior'?`MODEL PRIOR  Δ ${interpolation.error.toFixed(2)}m`:interpolation.kind==='validation'?`PREDICTED  Δ ${interpolation.error.toFixed(2)}m`:`MODEL PRIOR  ${interpolation.duration.toFixed(2)}s`;
  const label=makeLabel(text,'#58d6e7');label.scale.set(7.2,1.15,1);label.position.y=1.55;group.add(label);group.position.copy(toWorld(interpolation.root,.1));group.renderOrder=19;debugGroup.add(group);
  if(interpolation.actual)addLine([interpolation.root,interpolation.actual],color,1,debugGroup);
}
function addMeasurementMarker(measurement){
  if(!measurement)return;const group=new THREE.Group(),color=0x55d59a;
  const ring=new THREE.Mesh(new THREE.TorusGeometry(.72,.065,8,48),new THREE.MeshBasicMaterial({color,transparent:true,opacity:.95,depthTest:false}));ring.rotation.x=Math.PI/2;group.add(ring);
  const cross=new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-.45,.04,0),new THREE.Vector3(.45,.04,0),new THREE.Vector3(0,.04,-.45),new THREE.Vector3(0,.04,.45)]),new THREE.LineBasicMaterial({color,depthTest:false}));group.add(cross);
  const confidence=measurement.confidence==null?'—':measurement.confidence.toFixed(3),label=makeLabel(`MEASURED  ${confidence}`,'#55d59a');label.scale.set(6.2,1.08,1);label.position.y=1.25;group.add(label);group.position.copy(toWorld(measurement.root,.08));group.renderOrder=21;debugGroup.add(group);
}
function baseSelectedFraming(){
  const mode=$('cameraPolicy').value;if(mode==='static')return null;return state.current?.framing?.[mode]?.[activeCameraName]||null;
}
function smoothstep(value){value=Math.max(0,Math.min(1,value));return value*value*(3-2*value);}
function annotationWeight(annotation,frame){
  const timing=annotation.timing||{},transition=timing.transition_sec??1,hold=timing.hold_sec??2,release=timing.release_sec??1.5,delta=(frame-annotation.frame)/(annotation.fps||state.fps);
  if(delta < -transition || delta > hold+release)return 0;if(delta<0)return smoothstep((delta+transition)/transition);if(delta<=hold)return 1;return 1-smoothstep((delta-hold)/release);
}
function correctedFraming(base){
  if(!base||!$('previewCorrected')?.checked)return base;let pan=0,hfovDelta=0;
  for(const item of state.annotations){if(item.camera!==activeCameraName||!item.correction)continue;const weight=annotationWeight(item,state.frame);pan+=item.correction.pan_delta_deg*weight;hfovDelta+=item.correction.hfov_delta_deg*weight;}
  if(Math.abs(pan)<1e-5&&Math.abs(hfovDelta)<1e-5)return base;
  const camera=state.meta.cameras[activeCameraName].world_position,dx=base.target[0]-camera.x,dy=base.target[1]-camera.y,angle=THREE.MathUtils.degToRad(pan),cos=Math.cos(angle),sin=Math.sin(angle);
  return {...base,target:[camera.x+dx*cos-dy*sin,camera.y+dx*sin+dy*cos,base.target[2]||0],hfov:Math.max(18,Math.min(75,base.hfov+hfovDelta)),corrected:true};
}
function selectedFraming(){
  return correctedFraming(baseSelectedFraming());
}
function setAnnotationHfov(value){state.annotation.hfov=+value;state.annotation.dirty=true;$('annotationHfov').value=value;$('annotationHfovValue').value=`${(+value).toFixed(1)}°`;}
function resetAnnotation(){
  const framing=selectedFraming();if(!framing)return;
  state.annotation.target=[framing.target[0],framing.target[1]];state.annotation.hfov=framing.hfov;
  state.annotation.currentTarget=[framing.target[0],framing.target[1]];state.annotation.currentHfov=framing.hfov;state.annotation.dirty=false;
  $('annotationHfov').value=framing.hfov;$('annotationHfovValue').value=`${framing.hfov.toFixed(1)}°`;$('annotationStatus').textContent=`FRAME ${state.frame}`;
}
function rotateAnnotationTarget(degrees){
  if(!state.annotation.enabled||!state.annotation.target)return;const camera=state.meta.cameras[activeCameraName].world_position,dx=state.annotation.target[0]-camera.x,dy=state.annotation.target[1]-camera.y,angle=THREE.MathUtils.degToRad(degrees),cos=Math.cos(angle),sin=Math.sin(angle);state.annotation.target=[camera.x+dx*cos-dy*sin,camera.y+dx*sin+dy*cos];state.annotation.dirty=true;$('annotationStatus').textContent=`${degrees>0?'LEFT':'RIGHT'} ${Math.abs(degrees).toFixed(0)}°`;
}
function toggleAnnotation(){
  const framing=selectedFraming();if(!state.annotation.enabled&&!framing){$('annotationStatus').textContent='SELECT RULE OR RL';return;}
  state.annotation.enabled=!state.annotation.enabled;$('cameraPreview').classList.toggle('annotation-editing',state.annotation.enabled);$('toggleAnnotation').textContent=state.annotation.enabled?'DONE':'EDIT';
  if(state.annotation.enabled){state.playing=false;$('play').textContent='▶ PLAY';resetAnnotation();}else $('annotationStatus').textContent='OFF';
}
async function saveAnnotation(){
  if(!state.annotation.enabled||!state.annotation.currentTarget||!state.annotation.target)return;
  const camera=state.meta.cameras[activeCameraName].world_position,currentAngle=Math.atan2(state.annotation.currentTarget[1]-camera.y,state.annotation.currentTarget[0]-camera.x),desiredAngle=Math.atan2(state.annotation.target[1]-camera.y,state.annotation.target[0]-camera.x),panDelta=THREE.MathUtils.radToDeg(Math.atan2(Math.sin(desiredAngle-currentAngle),Math.cos(desiredAngle-currentAngle))),hfovDelta=state.annotation.hfov-state.annotation.currentHfov;
  const payload={frame:state.frame,fps:state.fps,camera:activeCameraName,policy:$('cameraPolicy').value,current:{target_xy:state.annotation.currentTarget,hfov:state.annotation.currentHfov},desired:{target_xy:state.annotation.target,hfov:state.annotation.hfov},correction:{pan_delta_deg:panDelta,hfov_delta_deg:hfovDelta,screen_x:panDelta/Math.max(state.annotation.currentHfov,1)},timing:{transition_sec:+$('annotationTransition').value,hold_sec:+$('annotationHold').value,release_sec:1.5},reason:$('annotationReason').value,note:$('annotationNote').value};
  $('annotationStatus').textContent='SAVING';
  try{const response=await fetch('/api/framing-annotations',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}),result=await response.json();if(!response.ok)throw new Error(result.error||`HTTP ${response.status}`);state.annotations.push(result.record);state.annotations.sort((a,b)=>a.frame-b.frame);state.annotation.dirty=false;$('annotationStatus').textContent='SAVED · APPLIED';}
  catch(error){$('annotationStatus').textContent=`ERROR · ${error.message}`;}
}
async function undoAnnotation(){
  if(!activeCameraName)return;$('annotationStatus').textContent='UNDOING';
  try{const response=await fetch(`/api/framing-annotations?camera=${encodeURIComponent(activeCameraName)}`,{method:'DELETE'}),result=await response.json();if(!response.ok)throw new Error(result.error||`HTTP ${response.status}`);const index=state.annotations.findLastIndex(item=>item.camera===activeCameraName&&item.correction);if(index>=0)state.annotations.splice(index,1);resetAnnotation();$('annotationStatus').textContent='LAST CORRECTION REMOVED';}
  catch(error){$('annotationStatus').textContent=`ERROR · ${error.message}`;}
}
function addFramingTarget(){
  const framing=selectedFraming(),view=cameraViews.get(activeCameraName);if(!framing||!view)return;
  const target=toWorld(framing.target,.08),group=new THREE.Group(),color=$('cameraPolicy').value!=='rule'?0xff5fa2:0x58d6e7;
  const ring=new THREE.Mesh(new THREE.TorusGeometry(.9,.07,8,48),new THREE.MeshBasicMaterial({color,depthTest:false}));ring.rotation.x=Math.PI/2;group.add(ring);
  const label=makeLabel(`${$('cameraPolicy').value!=='rule'?'ACTUAL':'RULE'} TARGET · ${framing.hfov.toFixed(1)}°`,color===0xff5fa2?'#ff5fa2':'#58d6e7');label.scale.set(7.4,1.1,1);label.position.y=1.4;group.add(label);group.position.copy(target);debugGroup.add(group);addLine([view.position,target],color,1,debugGroup);
  if(framing.command_target){const command=toWorld(framing.command_target,.08);addLine([target,command],0xf5c66d,1,debugGroup);}
}
function rebuildDynamicScene(){
  clearGroup(dynamicGroup);clearGroup(debugGroup);if(!state.current)return;
  const people=$('showPerson').checked?entities(state.current.person,'person').filter(p=>p.pose?.root):[];
  while(playerPool.length<people.length){const mesh=new THREE.Mesh(new THREE.CylinderGeometry(.28,.34,1.78,14),new THREE.MeshStandardMaterial({color:0x39bed1,emissive:0x063c49,emissiveIntensity:1.2,metalness:.35,roughness:.3,transparent:true,opacity:.92}));mesh.castShadow=true;playerPool.push(mesh);playerGroup.add(mesh);}
  for(let index=0;index<playerPool.length;index++){const mesh=playerPool[index],person=people[index];mesh.visible=Boolean(person);if(person)mesh.position.copy(toWorld(person.pose.root,.89));}
  if($('showBall').checked){
    const detected=!isMissingBallFrame(state.frame)&&state.current.ball?.age_ms<=BALL_FRESH_MS;
    for(const b of entities(state.current.ball,'object')){
      if(b.role!=='ball'||!b.pose?.root)continue;
      const g=new THREE.Group();
      const ball=new THREE.Mesh(
        new THREE.IcosahedronGeometry(.32,3),
        new THREE.MeshStandardMaterial(detected
          ?{color:0xf2f0e8,roughness:.42,metalness:.05}
          :{color:0xf5a14c,wireframe:true,transparent:true,opacity:.28,depthWrite:false,emissive:0x5a2508,emissiveIntensity:.7})
      );
      ball.castShadow=detected;g.add(ball);
      if(detected){const patchMat=new THREE.MeshStandardMaterial({color:0x111519,roughness:.6});for(let i=0;i<7;i++){const patch=new THREE.Mesh(new THREE.IcosahedronGeometry(.075,0),patchMat),a=i*2.399,y=1-i/3,r=Math.sqrt(Math.max(0,1-y*y));patch.position.set(Math.cos(a)*r*.285,y*.285,Math.sin(a)*r*.285);g.add(patch);}}
      const ring=new THREE.Mesh(new THREE.TorusGeometry(detected?.48:.58,.035,8,40),new THREE.MeshBasicMaterial({color:detected?0x55d59a:0xf5a14c,transparent:true,opacity:detected?.9:.42}));ring.rotation.x=Math.PI/2;ring.position.y=-.29;g.add(ring);
      g.position.copy(toWorld([b.pose.root[0],b.pose.root[1],0],.32));dynamicGroup.add(g);
    }
  }
  const d=state.hypothesisDebug,algorithmActive=$('enablePhysicsModel').checked,showInterpolation=algorithmActive;if(d){if(algorithmActive&&d.from&&d.predicted)addLine([d.from,d.predicted],0x58d6e7);else if(!algorithmActive){if($('enableMotion').checked)addLine([d.from,d.predicted],0xa876ff);if($('enableLinearity').checked&&d.linearity?.line)addLine(d.linearity.line,d.linearity.score>.65?0x55d59a:0xb37cff);if(d.ray)addLine(d.ray,0xf5a14c);if(d.occlusion){const ring=new THREE.Mesh(new THREE.TorusGeometry(.75,.06,8,32),new THREE.MeshBasicMaterial({color:0xf5a14c}));ring.rotation.x=Math.PI/2;ring.position.copy(toWorld(d.occlusion.root,.08));debugGroup.add(ring);}}if(showInterpolation&&d.interpolation)addInterpolationMarker(d.interpolation);}
  $('interpolationInfo').textContent=showInterpolation&&d?.interpolation?(['validation','prior'].includes(d.interpolation.kind)?`Δ ${d.interpolation.error.toFixed(2)} m`:`${d.interpolation.duration.toFixed(2)} s`):'—';
  const modes=d?.modes;$('modeInfo').textContent=modes?[modes.stationary,modes.ground,modes.inertial,modes.interaction].map(value=>value.toFixed(2)).join('/'):'—';
  const touch=d?.touchCandidate;$('touchCandidateInfo').textContent=touch?`#${touch.entity_id} · ${touch.score.toFixed(2)}`:'—';
  if(algorithmActive&&d?.measurement)addMeasurementMarker(d.measurement);
  addFramingTarget();
  addMaximumMarker();
}

function updateCamera(){const cp=Math.cos(orbit.pitch),sp=Math.sin(orbit.pitch);camera.position.set(orbit.target.x+Math.sin(orbit.yaw)*cp*orbit.distance,orbit.target.y+sp*orbit.distance,orbit.target.z+Math.cos(orbit.yaw)*cp*orbit.distance);camera.lookAt(orbit.target);}
function setCamera(mode){viewMode=mode;camera.fov=42;camera.updateProjectionMatrix();if(mode==='top'){orbit.pitch=1.565;orbit.yaw=0;orbit.distance=112;}else{orbit.pitch=.72;orbit.yaw=-.72;orbit.distance=128;}orbit.target.set(0,0,0);$('cameraTop').classList.toggle('active',mode==='top');$('cameraPerspective').classList.toggle('active',mode!=='top');$('viewName').textContent=mode==='top'?'TOP':'PERSPECTIVE';updateCamera();}
function activateCameraView(name){const view=cameraViews.get(name),config=state.meta.cameras?.[name];if(!view)return;activeCameraName=name;$('cameraPreviewName').textContent=name.toUpperCase();const hfov=config?.effective_hfov_angle||48;cameraPreviewCamera.fov=THREE.MathUtils.radToDeg(2*Math.atan(Math.tan(THREE.MathUtils.degToRad(hfov)/2)*1080/1920));cameraPreviewCamera.position.copy(view.position);cameraPreviewCamera.lookAt(view.target);cameraPreviewCamera.updateProjectionMatrix();if(!$('cameraPreview').open)$('cameraPreview').show();if(state.annotation.enabled)resetAnnotation();document.body.classList.remove('preview-hidden');requestAnimationFrame(resizeCameraPreview);}
function updatePolicyCamera(){
  const view=cameraViews.get(activeCameraName);if(!view)return;const mode=$('cameraPolicy').value,framing=selectedFraming(),config=state.meta.cameras?.[activeCameraName];if(mode!=='static'&&!framing){cameraPreviewCamera.position.copy(view.position);cameraPreviewCamera.lookAt(view.target);view.group.lookAt(view.target);$('cameraPolicyInfo').textContent='TRAJECTORY NOT LOADED';return;}const target=framing?toWorld(framing.target):view.target,hfov=framing?.hfov??config?.effective_hfov_angle??48;
  const previewTarget=state.annotation.enabled&&state.annotation.target?toWorld([state.annotation.target[0],state.annotation.target[1],0]):target,previewHfov=state.annotation.enabled&&state.annotation.hfov!=null?state.annotation.hfov:hfov;
  cameraPreviewCamera.position.copy(view.position);cameraPreviewCamera.lookAt(previewTarget);cameraPreviewCamera.fov=THREE.MathUtils.radToDeg(2*Math.atan(Math.tan(THREE.MathUtils.degToRad(previewHfov)/2)*1080/1920));cameraPreviewCamera.updateProjectionMatrix();view.group.lookAt(previewTarget);
  const detection=framing?.detected_2d===undefined?'':` · 2D ${framing.detected_2d?'DETECTED':'MISS'}${framing.detected_2d?` ${(framing.confidence_2d*100).toFixed(0)}%`:''}`,coverage=framing?.coverage==null?'':` · COVERAGE ${framing.coverage.toFixed(1)}m`,command=framing?.command_coverage==null?'':` · CMD ${framing.command_coverage.toFixed(1)}m`,outside=framing?.outside_fraction==null?'':` · OUT ${(framing.outside_fraction*100).toFixed(0)}%`;$('cameraPolicyInfo').textContent=framing?`VIEW ${hfov.toFixed(1)}°${coverage}${command} · TARGET ${(framing.target[0]/1000).toFixed(1)}, ${(framing.target[1]/1000).toFixed(1)}${detection}${outside}`:`HFOV ${hfov.toFixed(1)}° · CALIBRATED`;
}
function setCameraPreviewPip(enabled){const dialog=$('cameraPreview'),rect=dialog.getBoundingClientRect();dialog.classList.toggle('pip',enabled);document.body.classList.toggle('preview-pip',enabled);$('toggleCameraPip').textContent=enabled?'DOCK':'PIP';for(const property of ['left','top','right','bottom','width','height'])dialog.style[property]='';if(enabled){dialog.style.left=`${Math.max(8,rect.left)}px`;dialog.style.top=`${Math.max(8,rect.top)}px`;dialog.style.width=`${rect.width}px`;dialog.style.height=`${rect.height}px`;}requestAnimationFrame(resizeCameraPreview);}

function drawMissingBallFrames(){const canvas=$('missingTrack'),width=Math.max(1,Math.floor(canvas.clientWidth*devicePixelRatio)),height=Math.max(1,Math.floor(canvas.clientHeight*devicePixelRatio)),maxFrame=+$('seek').max;if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}const context=canvas.getContext('2d');context.clearRect(0,0,width,height);context.fillStyle='#f05c68';for(const frame of state.missingBallFrames){const x=Math.min(width-1,Math.floor(frame/maxFrame*width));context.fillRect(x,height-Math.max(2,devicePixelRatio*2),1,Math.max(2,devicePixelRatio*2));}}
function drawSparseBallGaps(){const canvas=$('sparseTrack'),width=Math.max(1,Math.floor(canvas.clientWidth*devicePixelRatio)),height=Math.max(1,Math.floor(canvas.clientHeight*devicePixelRatio)),duration=state.meta?.duration||1;if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}const context=canvas.getContext('2d');context.clearRect(0,0,width,height);context.fillStyle='rgba(245,161,76,.78)';for(const gap of state.sparseBallGaps){const x=Math.floor(gap.start/duration*width),end=Math.ceil(gap.end/duration*width);context.fillRect(x,0,Math.max(1,end-x),Math.max(2,height*.55));}}
function missingLowerBound(frame){const values=state.missingBallFrames;let low=0,high=values.length;while(low<high){const middle=(low+high)>>1;if(values[middle]<frame)low=middle+1;else high=middle;}return low;}
function nearestMissingFrame(frame){const values=state.missingBallFrames;if(!values.length)return null;const index=missingLowerBound(frame);if(index===0)return values[0];if(index===values.length)return values.at(-1);return frame-values[index-1]<=values[index]-frame?values[index-1]:values[index];}
function isMissingBallFrame(frame){const index=missingLowerBound(frame);return index<state.missingBallFrames.length&&state.missingBallFrames[index]===frame;}
function jumpMissing(direction){const values=state.missingBallFrames;if(!values.length)return;const index=missingLowerBound(state.frame);let target;if(direction>0)target=values[index]===state.frame?values[index+1]:values[index];else target=values[index]===state.frame?values[index-1]:values[index-1];if(target!==undefined)loadFrame(target);}
async function loadMissingBallFrames(){
  const [missingResponse,sparseResponse]=await Promise.all([fetch(`/api/ball-missing-frames?fps=${state.fps}`),fetch('/api/ball-sparse-intervals?window=2&step=0.5&minimum_count=20')]),missingPayload=await missingResponse.json(),sparsePayload=await sparseResponse.json();state.missingBallFrames=missingPayload.missing_frames||[];state.sparseBallGaps=sparsePayload.intervals||[];drawMissingBallFrames();drawSparseBallGaps();$('missingTrack').title=`${state.missingBallFrames.length.toLocaleString()} frames without new ball data`;$('sparseTrack').title=`${state.sparseBallGaps.length.toLocaleString()} intervals below 10 ball samples/s in a 2s window`;
}
function pickCamera(event,element){const rect=element.getBoundingClientRect(),pointer=new THREE.Vector2((event.clientX-rect.left)/rect.width*2-1,-(event.clientY-rect.top)/rect.height*2+1),ray=new THREE.Raycaster();ray.setFromCamera(pointer,camera);const hit=ray.intersectObjects(cameraPickables,true)[0];if(hit){let object=hit.object;while(object&&!object.userData.cameraName)object=object.parent;if(object?.userData.cameraName)activateCameraView(object.userData.cameraName);}}
function resizeRenderer(){const host=$('scene');if(!renderer||!host.clientWidth)return;renderer.setSize(host.clientWidth,host.clientHeight);camera.aspect=host.clientWidth/host.clientHeight;camera.updateProjectionMatrix();}
function resizeCameraPreview(){const host=$('cameraPreviewScene');if(!cameraPreviewRenderer||!host.clientWidth||!host.clientHeight)return;cameraPreviewRenderer.setSize(host.clientWidth,host.clientHeight);cameraPreviewCamera.aspect=host.clientWidth/host.clientHeight;cameraPreviewCamera.updateProjectionMatrix();}
function bindViewportControls(el){let moved=0;el.addEventListener('contextmenu',e=>e.preventDefault());el.addEventListener('pointerdown',e=>{orbit.drag=true;orbit.button=e.button;orbit.x=e.clientX;orbit.y=e.clientY;moved=0;el.setPointerCapture(e.pointerId)});el.addEventListener('pointermove',e=>{if(!orbit.drag)return;const dx=e.clientX-orbit.x,dy=e.clientY-orbit.y;moved+=Math.hypot(dx,dy);orbit.x=e.clientX;orbit.y=e.clientY;if(orbit.button===2){const s=orbit.distance*.0015;orbit.target.x-=dx*s;orbit.target.z-=dy*s;}else{orbit.yaw-=dx*.006;orbit.pitch=Math.max(.08,Math.min(1.565,orbit.pitch+dy*.005));}viewMode='free';$('cameraTop').classList.remove('active');$('cameraPerspective').classList.remove('active');$('viewName').textContent='FREE';updateCamera()});el.addEventListener('pointerup',e=>{orbit.drag=false;if(moved<4&&e.button===0)pickCamera(e,el)});el.addEventListener('wheel',e=>{e.preventDefault();orbit.distance=Math.max(25,Math.min(260,orbit.distance*Math.exp(e.deltaY*.001)));updateCamera()},{passive:false});}

async function refreshPlaybackProbability(frame){
  if(state.probabilityLoading)return;
  state.probabilityLoading=true;
  try{
    const response=await fetch(`/api/state?frame=${frame}&fps=${state.fps}`),full=await response.json();
    // Playback may have advanced while the full state was being calculated.  Draw
    // the latest completed probability without rewinding the visible scene.
    if(state.frame<full.frame||state.frame-full.frame>15)return;
    const visibleFrame=state.frame,visibleCurrent=state.current;
    state.frame=full.frame;state.current=full;
    updateHeatSurface(true);
    state.frame=visibleFrame;state.current=visibleCurrent;
  }catch(error){console.warn('probability refresh failed',error);}
  finally{state.probabilityLoading=false;}
}

function applyFrameState(next,lite=false){state.frame=next.frame;state.current=next;$('seek').value=state.frame;$('time').textContent=fmt(next.elapsed);$('frameInfo').textContent=`FRAME ${state.frame} / ${next.max_frame}`;const missing=isMissingBallFrame(state.frame),detected=!missing&&next.ball?.age_ms<=BALL_FRESH_MS;$('ballState').textContent=missing?'BALL MISSING · INTERPOLATED':detected?'BALL DETECTED':'LAST OBSERVATION';$('ballState').className=`state ${detected?'detected':'stale'}`;$('missingFrameInfo').textContent=missing?'BALL INPUT · MISSING':'BALL INPUT · RECEIVED';$('missingFrameInfo').classList.toggle('missing',missing);$('ageInfo').textContent=`BALL ${next.ball?next.ball.age_ms.toFixed(0):'—'}ms · PERSON ${next.person?next.person.age_ms.toFixed(0):'—'}ms`;if(state.annotation.enabled&&activeCameraName)resetAnnotation();if(!lite)updateHeatSurface(true);if(!lite||next.frame%2===0)rebuildDynamicScene();}
async function loadFrame(frame,lite=false){if(state.loading)return;state.loading=true;try{frame=Math.max(0,Math.min(+$('seek').max,frame));const r=await fetch(`/api/state?frame=${frame}&fps=${state.fps}${lite?'&lite=1':''}`);applyFrameState(await r.json(),lite);}finally{state.loading=false;}}
function resetPlaybackBuffer(start=state.frame+1){state.playback.frames.clear();state.playback.nextFetch=start;state.playback.generation++;state.playback.loading=false;}
async function fillPlaybackBuffer(){const playback=state.playback;if(playback.loading||playback.frames.size>90)return;playback.loading=true;const generation=playback.generation,start=playback.nextFetch;playback.nextFetch+=120;try{const response=await fetch(`/api/playback-window?start=${start}&count=120&fps=${state.fps}`),payload=await response.json();if(generation!==playback.generation)return;for(const frame of payload.frames||[])playback.frames.set(frame.frame,frame);}catch(error){console.warn('playback prefetch failed',error);playback.nextFetch=start;}finally{if(generation===playback.generation)playback.loading=false;}}
function togglePlay(){state.playing=!state.playing;state.lastTick=0;$('play').textContent=state.playing?'Ⅱ PAUSE':'▶ PLAY';if(state.playing){resetPlaybackBuffer();fillPlaybackBuffer();}else{resetPlaybackBuffer();loadFrame(state.frame);}}
function toggleCheck(id){$(id).checked=!$(id).checked;$(id).dispatchEvent(new Event('change'));}
function tick(ts){
  if(state.playing&&!state.loading){
    if(!state.lastTick)state.lastTick=ts;
    const speed=+$('speed').value,interval=1000/(state.fps*speed);
    if(ts-state.lastTick>=interval){const next=state.frame+1,cached=state.playback.frames.get(next);if(cached){state.lastTick=ts;state.playback.frames.delete(next);applyFrameState(cached,true);if(next%3===0)refreshPlaybackProbability(next);fillPlaybackBuffer();}else{fillPlaybackBuffer();}}
  }
  const preference=state.preference;
  if(preference.playing&&!state.loading){
    if(!preference.lastTick)preference.lastTick=ts;
    if(ts-preference.lastTick>=1000/state.fps){
      const next=Math.min(preference.endFrame,state.frame+1),cached=state.playback.frames.get(next);
      if(cached){preference.lastTick=ts;state.playback.frames.delete(next);applyFrameState(cached,true);if(next%3===0)refreshPlaybackProbability(next);fillPlaybackBuffer();if(next>=preference.endFrame){preference.playing=false;preference.watched=true;$('preferenceStatus').textContent='CHOOSE THE BETTER CLIP';resetPlaybackBuffer();loadFrame(next);}}else{fillPlaybackBuffer();}
    }
  }
  renderer.render(scene,camera);
  if($('cameraPreview').open&&activeCameraName){const view=cameraViews.get(activeCameraName);if(view){updatePolicyCamera();const debugVisible=debugGroup.visible,heatVisible=heatMesh.visible;debugGroup.visible=false;heatMesh.visible=false;cameraPreviewRenderer.render(scene,cameraPreviewCamera);debugGroup.visible=debugVisible;heatMesh.visible=heatVisible;}}
  if($('preferenceDialog').open&&activeCameraName){const a=setPreviewCameraFromPolicy(preferenceCameraA,preference.candidateA,activeCameraName),b=setPreviewCameraFromPolicy(preferenceCameraB,preference.candidateB,activeCameraName),debugVisible=debugGroup.visible,heatVisible=heatMesh.visible;debugGroup.visible=false;heatMesh.visible=false;preferenceRendererA.render(scene,preferenceCameraA);preferenceRendererB.render(scene,preferenceCameraB);debugGroup.visible=debugVisible;heatMesh.visible=heatVisible;preferenceTelemetry('preferenceInfoA',a);preferenceTelemetry('preferenceInfoB',b);$('preferenceProgress').textContent=`${((state.frame-preference.startFrame)/state.fps).toFixed(1)} / ${((preference.endFrame-preference.startFrame)/state.fps).toFixed(1)} SEC`;}
  requestAnimationFrame(tick);
}

function bindUI(){
  $('play').onclick=togglePlay;$('prev').onclick=()=>loadFrame(state.frame-1);$('next').onclick=()=>loadFrame(state.frame+1);$('prevMissing').onclick=()=>jumpMissing(-1);$('nextMissing').onclick=()=>jumpMissing(1);$('seek').oninput=e=>loadFrame(+e.target.value);$('missingTrack').onclick=event=>{const rect=event.currentTarget.getBoundingClientRect(),frame=Math.round((event.clientX-rect.left)/rect.width*+$('seek').max),missing=nearestMissingFrame(frame);if(missing!==null)loadFrame(missing);};$('cameraPerspective').onclick=()=>setCamera('perspective');$('cameraTop').onclick=()=>setCamera('top');$('help').onclick=()=>$('shortcutDialog').showModal();$('toggleCameraPip').onclick=()=>setCameraPreviewPip(!$('cameraPreview').classList.contains('pip'));$('closeCameraPreview').onclick=()=>$('cameraPreview').close();$('cameraPreview').addEventListener('close',()=>{state.annotation.enabled=false;$('cameraPreview').classList.remove('annotation-editing');activeCameraName=null;document.body.classList.add('preview-hidden');});window.addEventListener('resize',()=>{drawMissingBallFrames();drawSparseBallGaps();});
  $('cameraPolicy').onchange=()=>{if(state.annotation.enabled)resetAnnotation();updatePolicyCamera();rebuildDynamicScene();};
  $('openPreference').onclick=openPreferenceReview;$('closePreference').onclick=()=>{$('preferenceDialog').close();state.preference.playing=false;};$('replayPreference').onclick=replayPreference;$('newPreference').onclick=()=>newPreferencePair(true);for(const button of document.querySelectorAll('.preference-decisions button'))button.onclick=()=>savePreference(button.dataset.choice);
  $('toggleAnnotation').onclick=toggleAnnotation;$('resetAnnotation').onclick=resetAnnotation;$('saveAnnotation').onclick=saveAnnotation;$('undoAnnotation').onclick=undoAnnotation;$('annotationHfov').oninput=event=>setAnnotationHfov(event.target.value);
  for(const button of document.querySelectorAll('.annotation-nudges button'))button.onclick=()=>{if(button.dataset.pan)rotateAnnotationTarget(+button.dataset.pan);if(button.dataset.hfov)setAnnotationHfov(Math.max(18,Math.min(75,state.annotation.hfov+(+button.dataset.hfov))));};
  $('annotationTransition').oninput=event=>$('annotationTransitionValue').value=`${(+event.target.value).toFixed(1)}s`;$('annotationHold').oninput=event=>$('annotationHoldValue').value=`${(+event.target.value).toFixed(1)}s`;$('previewCorrected').onchange=()=>{if(state.annotation.enabled)resetAnnotation();rebuildDynamicScene();};
  for(const id of ['showBall','showPerson'])$(id).onchange=rebuildDynamicScene;$('showHeatmap').onchange=()=>heatMesh.visible=$('showHeatmap').checked&&state.heatConfidence>.002;
  const controls={sigma:['sigmaValue',v=>v.toFixed(1)+' m'],riseTau:['riseValue',v=>v.toFixed(1)+' s'],fallTau:['fallValue',v=>v.toFixed(1)+' s'],reacquireSpread:['reacquireValue',v=>v.toFixed(1)+'×'],reacquireGain:['reacquireGainValue',v=>v.toFixed(2)],physicsDecay:['physicsDecayValue',v=>v.toFixed(1)+' s'],maxSpeed:['speedValue',v=>Math.round(v)+' m/s'],occlusionRadius:['occlusionValue',v=>v.toFixed(1)+' m'],occlusionLookahead:['lookaheadValue',v=>Math.round(v)+' m'],lineTolerance:['lineValue',v=>v.toFixed(2)+' m'],lineAspect:['aspectValue',v=>v.toFixed(1)+'×'],heatOpacity:['opacityValue',v=>v.toFixed(2)],heightScale:['heightValue',v=>v.toFixed(1)+'×']};
  for(const [id,[out,format]] of Object.entries(controls))$(id).oninput=e=>{$(out).value=format(+e.target.value);updateHeatSurface();rebuildDynamicScene();};
  for(const id of ['enableMeasurement','enableTemporal','enableMotion','enableLinearity','enableOcclusion','enableNoiseGate','enablePhysicsModel']){$(id).onclick=e=>e.stopPropagation();$(id).onchange=()=>{$('hypothesisPanel').classList.toggle('algorithm-active',$('enablePhysicsModel').checked);updateHeatSurface();rebuildDynamicScene();};}
  document.addEventListener('keydown',e=>{if($('preferenceDialog').open){if(e.target.matches('input,select,button'))return;const choice={a:'a',b:'b',t:'tie',x:'both_bad',s:'skip'}[e.key.toLowerCase()];if(choice){e.preventDefault();savePreference(choice);}else if(e.code==='Space'){e.preventDefault();replayPreference();}else if(e.key==='Escape'){$('preferenceDialog').close();state.preference.playing=false;}return;}if(e.target.matches('input,select,button')||$('shortcutDialog').open)return;if(e.key==='Escape'){if($('cameraPreview').open)$('cameraPreview').close();else setCamera('perspective');}else if(e.key==='ArrowLeft'){e.preventDefault();loadFrame(state.frame-1);}else if(e.key==='ArrowRight'){e.preventDefault();loadFrame(state.frame+1);}else if(e.code==='BracketLeft'){e.preventDefault();jumpMissing(-1);}else if(e.code==='BracketRight'){e.preventDefault();jumpMissing(1);}else if(e.code==='Space'){e.preventDefault();togglePlay();}else if(e.key==='1')setCamera('perspective');else if(e.key==='2')setCamera('top');else if(e.key.toLowerCase()==='b')toggleCheck('showBall');else if(e.key.toLowerCase()==='p')toggleCheck('showPerson');else if(e.key.toLowerCase()==='h')toggleCheck('showHeatmap');else if(e.key.toLowerCase()==='r')loadFrame(state.frame);else if(e.key==='?')$('shortcutDialog').showModal();});
}

async function init(){
  setupRenderer();setupPreferenceReview();bindUI();$('hypothesisPanel').classList.toggle('algorithm-active',$('enablePhysicsModel').checked);state.meta=await(await fetch('/api/meta')).json();configurePolicyOptions();const max=Math.floor(state.meta.duration*state.fps);$('seek').max=max;$('status').textContent=`${fmt(state.meta.duration)} / BALL ${state.meta.counts.ball.toLocaleString()} / PERSON ${state.meta.counts.person.toLocaleString()}`;const annotationResponse=await fetch('/api/framing-annotations');if(annotationResponse.ok){const payload=await annotationResponse.json();state.annotations=(payload.annotations||[]).filter(item=>item.correction).sort((a,b)=>a.frame-b.frame);}await Promise.all([loadMissingBallFrames(),loadPreferenceQuota()]);buildWorld();setCamera('perspective');const query=new URLSearchParams(location.search),requested=Number(query.get('frame')||0),step=Number(query.get('step')||0);await loadFrame(Number.isFinite(requested)?requested:0);if(Number.isFinite(step)&&step>0&&step<=15)await loadFrame(state.frame+step);const requestedCamera=query.get('camera'),defaultCamera=requestedCamera||Object.keys(state.meta.cameras||{})[0];if(defaultCamera)activateCameraView(defaultCamera);clock.start();requestAnimationFrame(tick);
}
init().then(()=>{
  $('refreshModels').onclick=refreshModelRegistry;
  refreshModelRegistry();setInterval(refreshModelRegistry,1500);
}).catch(error=>{$('status').textContent='SCENE ERROR';console.error(error);});

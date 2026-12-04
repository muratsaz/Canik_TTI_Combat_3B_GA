import * as T from "three";
import { GLTFLoader } from "./vendor/loaders/GLTFLoader.js";

/**
 * Canik TTI Combat 17 parçalı gerçek GLB 3B sahnesi ve harici GLB/glTF bağlayıcı.
 * Varsayılan olarak `./assets/CANiK_TTI_Combat.glb` modelini yükler; her parçayı
 * kendi vertex merkezinden (localCenter) yönetip montaj standında milimetrik birleştirir.
 */

const BUILTIN_SCALE = 1.95;

// ---------------------------------------------------------------------------
// Stüdyo Ortam Haritası (PMREMGenerator) ve Yardımcılar
// ---------------------------------------------------------------------------

function createStudioEnvironment(renderer) {
  const pmrem = new T.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new T.Scene();
  envScene.background = new T.Color(0x161d2b);

  const makePanel = (color, intensity, w, h, pos, lookAt) => {
    const mat = new T.MeshBasicMaterial({
      color: new T.Color(color).multiplyScalar(intensity),
      side: T.DoubleSide,
    });
    const geo = new T.PlaneGeometry(w, h);
    const mesh = new T.Mesh(geo, mat);
    mesh.position.set(...pos);
    mesh.lookAt(...lookAt);
    envScene.add(mesh);
    return { geo, mat };
  };

  const created = [
    // Üst ana softbox
    makePanel(0xfff7ea, 4.2, 13, 9, [0, 8, 2], [0, 0, 0]),
    // Ön sıcak dolgu softbox
    makePanel(0xffedd5, 2.6, 11, 6, [5, 2.5, 9], [0, 0, 0]),
    // Arka/sol serin kenar ışığı (rim)
    makePanel(0x93c5fd, 2.8, 11, 6, [-7, 4.5, -8], [0, 0, 0]),
    // Alt stüdyo yansıma tablası
    makePanel(0x3b4860, 1.4, 14, 10, [0, -7, 0], [0, 0, 0]),
  ];

  const envRT = pmrem.fromScene(envScene, 0.04);
  for (const item of created) {
    item.geo.dispose();
    item.mat.dispose();
  }
  pmrem.dispose();
  return envRT;
}

function disposeObjectResources(obj) {
  if (!obj) return;
  obj.traverse(child => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const m of mats) {
        for (const key of Object.keys(m)) {
          if (m[key] && m[key].isTexture) m[key].dispose();
        }
        m.dispose();
      }
    }
  });
}

function cloneNodeWithUniqueMaterials(node) {
  const cloned = node.clone(true);
  cloned.traverse(obj => {
    if (!obj.isMesh) return;
    obj.castShadow = true;
    obj.receiveShadow = true;
    obj.material = Array.isArray(obj.material)
      ? obj.material.map(m => m.clone())
      : obj.material.clone();
  });
  return cloned;
}

function extractSlideMaterials(root, enabled) {
  const mats = [];
  root.traverse(obj => {
    if (!obj.isMesh) return;
    const list = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const m of list) {
      mats.push({
        mat: m,
        origTransparent: m.transparent,
        origOpacity: m.opacity,
        origDepthWrite: m.depthWrite,
      });
      if (enabled) {
        m.transparent = true;
        m.opacity = 0.25;
        m.depthWrite = false;
        m.needsUpdate = true;
      }
    }
  });
  return mats;
}

// ---------------------------------------------------------------------------
// Harici GLB/glTF Düğüm Çıkarma & 17 Parçaya Otomatik Eşleştirme
// ---------------------------------------------------------------------------

const KEYWORD_RULES = {
  govde: ["body", "frame", "govde", "gövde", "lower", "chassis", "receiver"],
  sarjor_mandali: ["mag_rel", "magrel", "release", "mandal", "catch"],
  tetik_govdesi: ["trigger003", "trigger", "tetik"],
  tetik_dili: ["trigger004", "safety", "blade", "dil"],
  sokme_mandali: ["btn", "takedown", "sokme", "sökme", "disassembly"],
  surgu_salma: ["lever", "slide_stop", "slidestop", "salma"],
  sarjor_hunisi: ["mag_well", "magwell", "huni", "funnel", "flare"],
  namlu: ["barrel001", "barrel", "namlu", "fluted"],
  namlu_kilidi: ["barrel_stop", "barrelstop", "guide", "rod", "recoil", "kilavuz"],
  surgu: ["upper_rail", "upper", "slide", "surgu", "sürgü"],
  namlu_pimi: ["barrel_pin", "barrelpin", "indicator", "chamber", "pim"],
  tirnak: ["extractor", "tirnak", "tırnak"],
  optik_plaka: ["optic_plate", "plate", "plaka", "cover"],
  arka_gez: ["back_sight", "backsight", "rear_sight", "gez"],
  on_arpacik: ["front_sight", "frontsight", "arpacik", "arpacık", "fiber"],
  kompanzator: ["comp", "compensator", "kompanzator", "kompanzatör", "brake"],
  sarjor: ["bullet_mag", "mag", "magazine", "sarjor", "şarjör"],
};

function normalizeName(str) {
  return (str || "")
    .toLowerCase()
    .replace(/ğ/g, "g")
    .replace(/ü/g, "u")
    .replace(/ş/g, "s")
    .replace(/ı/g, "i")
    .replace(/ö/g, "o")
    .replace(/ç/g, "c")
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

function collectMeshNodes(root) {
  root.updateMatrixWorld(true);

  const hasMeshes = obj => {
    let found = false;
    obj.traverse(c => {
      if (c.isMesh) found = true;
    });
    return found;
  };

  let container = root;
  while (
    container.children.length === 1 &&
    !container.children[0].isMesh &&
    hasMeshes(container.children[0])
  ) {
    container = container.children[0];
  }

  let candidateNodes = container.children.filter(hasMeshes);
  if (candidateNodes.length <= 2) {
    const leafMeshes = [];
    root.traverse(obj => {
      if (obj.isMesh) leafMeshes.push(obj);
    });
    if (leafMeshes.length > candidateNodes.length) {
      candidateNodes = leafMeshes;
    }
  }

  const rawItems = candidateNodes.map((node, idx) => {
    const label = node.name && node.name.trim() ? node.name.trim() : `Parca_${idx + 1}`;
    const bakedGroup = new T.Group();
    bakedGroup.name = label;

    node.traverse(child => {
      if (!child.isMesh) return;
      const clonedGeo = child.geometry.clone();
      clonedGeo.applyMatrix4(child.matrixWorld);
      const clonedMat = Array.isArray(child.material)
        ? child.material.map(m => m.clone())
        : child.material.clone();
      const mesh = new T.Mesh(clonedGeo, clonedMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      bakedGroup.add(mesh);
    });

    return { index: idx, name: label, group: bakedGroup };
  });

  const fullBox = new T.Box3();
  for (const item of rawItems) fullBox.expandByObject(item.group);
  const fullCenter = fullBox.getCenter(new T.Vector3());
  const fullSize = fullBox.getSize(new T.Vector3());
  const maxDim = Math.max(fullSize.x, fullSize.y, fullSize.z, 1e-4);
  const normScale = 4.4 / maxDim;

  const centerMat = new T.Matrix4()
    .makeScale(normScale, normScale, normScale)
    .multiply(new T.Matrix4().makeTranslation(-fullCenter.x, -fullCenter.y, -fullCenter.z));

  for (const item of rawItems) {
    item.group.traverse(child => {
      if (!child.isMesh) return;
      child.geometry.applyMatrix4(centerMat);
      child.geometry.computeBoundingBox();
      child.geometry.computeBoundingSphere();
    });
    const nodeBox = new T.Box3().setFromObject(item.group);
    const nodeCenter = nodeBox.getCenter(new T.Vector3());
    const nodeSize = nodeBox.getSize(new T.Vector3());
    const recenterMat = new T.Matrix4().makeTranslation(-nodeCenter.x, -nodeCenter.y, -nodeCenter.z);
    item.group.traverse(child => {
      if (child.isMesh) child.geometry.applyMatrix4(recenterMat);
    });
    item.mountedRelPos = nodeCenter;
    item.boxSize = nodeSize;
  }

  return rawItems;
}

function suggestPartMapping(partsMeta, nodes) {
  const scores = [];
  for (let pIdx = 0; pIdx < partsMeta.length; pIdx++) {
    const part = partsMeta[pIdx];
    const keywords = KEYWORD_RULES[part.key] || [];
    const glbNorm = normalizeName(part.glbNode);
    for (const node of nodes) {
      const norm = normalizeName(node.name);
      let best = 0;
      if (glbNorm && norm === glbNorm) best = 120;
      else if (glbNorm && norm.includes(glbNorm)) best = 105;
      for (const kw of keywords) {
        if (norm === kw) best = Math.max(best, 100);
        else if (norm.includes(kw)) best = Math.max(best, 40 + kw.length);
      }
      if (norm.includes(normalizeName(part.key))) best = Math.max(best, 95);
      if (best > 0) scores.push({ pIdx, nIdx: node.index, score: best });
    }
  }

  scores.sort((a, b) => b.score - a.score);
  const mapping = Object.fromEntries(partsMeta.map((_, i) => [i, null]));
  const usedNodes = new Set();
  for (const item of scores) {
    if (mapping[item.pIdx] !== null || usedNodes.has(item.nIdx)) continue;
    mapping[item.pIdx] = item.nIdx;
    usedNodes.add(item.nIdx);
  }
  return mapping;
}

// ---------------------------------------------------------------------------
// Ana 3B Sahne Sınıfı
// ---------------------------------------------------------------------------

export class CanikScene {
  constructor(canvas, partsMeta, options = {}) {
    this.canvas = canvas;
    this.partsMeta = partsMeta;
    this.onPartClick = options.onPartClick || null;

    this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.toneMapping = T.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.22;
    this.renderer.outputColorSpace = T.SRGBColorSpace;

    this.scene = new T.Scene();
    this.envRenderTarget = createStudioEnvironment(this.renderer);
    this.scene.environment = this.envRenderTarget.texture;

    this.camera = new T.PerspectiveCamera(36, 1, 0.1, 120);
    this.target = new T.Vector3(-0.75, -0.32, 0);

    // 3 noktalı stüdyo aydınlatması (GLB dokuları ve metalik yüzeyler için parlak & keskin)
    this.scene.add(new T.HemisphereLight(0xf8fafc, 0x2a364d, 1.45));
    const key = new T.DirectionalLight(0xfff6e8, 2.5);
    key.position.set(6, 11, 10);
    this.scene.add(key);
    const frontFill = new T.DirectionalLight(0xdbeafe, 1.25);
    frontFill.position.set(-4, 5, 12);
    this.scene.add(frontFill);
    const rim = new T.DirectionalLight(0x93c5fd, 1.3);
    rim.position.set(-8, 7, -8);
    this.scene.add(rim);

    // Zemin ızgarası
    const floor = new T.GridHelper(34, 34, 0x384660, 0x20293b);
    floor.position.set(-0.6, -2.95, 0);
    floor.material.transparent = true;
    floor.material.opacity = 0.42;
    this.scene.add(floor);

    // Sol Parça Tezgâhı (4x5 = 20 düzenli bölme) ve Sağ Birleşim Standı
    this.trayCenter = new T.Vector3(-4.65, -2.55, 0);
    this.standCenter = new T.Vector3(2.35, -0.35, 0);
    this._buildPlatforms();

    // Montaj referans rig'i: namlu +X sağa, "CANIK TTI COMBAT" yazısı ön kameraya bakar
    this.assemblyRig = new T.Group();
    this.assemblyRig.position.copy(this.standCenter);
    this.assemblyRig.rotation.y = Math.PI / 2;
    this.assemblyRig.scale.setScalar(BUILTIN_SCALE);
    this.assemblyRig.updateMatrixWorld(true);

    // 17 parça girişi (built-in GLB yüklenene kadar konteynerler hazır)
    this.partEntries = partsMeta.map((meta, idx) => {
      const trayPos = this._computeTraySlot(idx, 0.25);
      const container = new T.Group();
      container.userData.partId = idx;
      this.scene.add(container);

      const localAxis = new T.Vector3(...meta.axisVec).normalize();
      const worldAxis = localAxis.clone().applyQuaternion(this.assemblyRig.quaternion).normalize();
      const mountedPos = this.standCenter.clone();
      const mountedQuat = this.assemblyRig.quaternion.clone();

      return {
        id: idx,
        meta,
        group: container,
        builtinVisual: null,
        builtinMountedPos: mountedPos.clone(),
        builtinMountedQuat: mountedQuat.clone(),
        builtinMountedScale: BUILTIN_SCALE,
        builtinTrayPos: trayPos.clone(),
        builtinTrayQuat: mountedQuat.clone(),
        builtinTrayScale: 1.0,
        mountedPos,
        mountedQuat,
        mountedScale: BUILTIN_SCALE,
        trayPos,
        trayQuat: mountedQuat.clone(),
        trayScale: 1.0,
        worldAxis,
        twist: Boolean(meta.twist),
        slideMaterials: [],
        activeExternalNode: null,
        hiddenByMapping: false,
      };
    });

    this.builtInUrl = null;
    this.externalGlb = null;
    this.selectedPartId = null;

    // Seçili/aktif parça vurgulayıcı (Box3Helper), engelleyici vurgulayıcılar ve kalıcı yanlış yuva işaretçileri
    this.highlightBox = new T.Box3();
    this.highlightHelper = new T.Box3Helper(this.highlightBox, 0xf6c675);
    this.highlightHelper.visible = false;
    this.scene.add(this.highlightHelper);
    this.blockerHelpers = [];
    this.misplacedMarkers = new Map();

    this.raycaster = new T.Raycaster();
    this.xray = false;
    this.reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

    this._initControls();
    this.resetView();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
  }

  _computeTraySlot(idx, liftY = 0.25) {
    const col = idx % 4;
    const row = Math.floor(idx / 4);
    return new T.Vector3(
      this.trayCenter.x + (col - 1.5) * 1.48,
      this.trayCenter.y + liftY,
      (row - 2.0) * 1.38
    );
  }

  _buildPlatforms() {
    // 4x5 = 20 bölmeli sol parça tezgâhı
    const trayMesh = new T.Mesh(
      new T.BoxGeometry(6.4, 0.24, 7.4),
      new T.MeshStandardMaterial({ color: 0x1b2333, roughness: 0.85, metalness: 0.15 })
    );
    trayMesh.position.set(this.trayCenter.x, this.trayCenter.y - 0.14, 0);
    this.scene.add(trayMesh);
    const trayRim = new T.LineSegments(
      new T.EdgesGeometry(trayMesh.geometry),
      new T.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.5 })
    );
    trayRim.position.copy(trayMesh.position);
    this.scene.add(trayRim);

    // Sağ birleşim standı
    const standBase = new T.Mesh(
      new T.BoxGeometry(5.8, 0.24, 3.4),
      new T.MeshStandardMaterial({ color: 0x1b2230, roughness: 0.82, metalness: 0.2 })
    );
    standBase.position.set(this.standCenter.x + 0.2, -2.72, 0);
    this.scene.add(standBase);
    const standRim = new T.LineSegments(
      new T.EdgesGeometry(standBase.geometry),
      new T.LineBasicMaterial({ color: 0xc59352, transparent: true, opacity: 0.65 })
    );
    standRim.position.copy(standBase.position);
    this.scene.add(standRim);
  }

  _initControls() {
    let drag = null;
    this.canvas.addEventListener("pointerdown", e => {
      if (drag || e.button !== 0) return;
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, startX: e.clientX, startY: e.clientY };
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", e => {
      if (drag?.id !== e.pointerId) return;
      this.azimuth -= (e.clientX - drag.x) * 0.008;
      this.elevation = T.MathUtils.clamp(this.elevation + (e.clientY - drag.y) * 0.007, 0.08, 1.38);
      drag.x = e.clientX;
      drag.y = e.clientY;
      this.render();
    });
    for (const ev of ["pointerup", "pointercancel", "lostpointercapture"]) {
      this.canvas.addEventListener(ev, e => {
        if (drag?.id !== e.pointerId) return;
        const moved = Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY);
        drag = null;
        if (ev === "pointerup" && moved < 5) {
          this._handleCanvasClick(e);
        }
      });
    }
    this.canvas.addEventListener("wheel", e => {
      e.preventDefault();
      this.distance = T.MathUtils.clamp(this.distance * Math.exp(e.deltaY * 0.0011), 5.8, 25.0);
      this.render();
    }, { passive: false });
  }

  _handleCanvasClick(event) {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const ndc = new T.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);

    const targets = [];
    for (const entry of this.partEntries) {
      if (!entry.group.visible) continue;
      entry.group.traverse(obj => {
        if (obj.isMesh && obj.visible) targets.push(obj);
      });
    }
    const hits = this.raycaster.intersectObjects(targets, false);
    if (!hits.length) {
      this.highlightPart(null);
      this.onPartClick?.(null);
      return;
    }

    let cur = hits[0].object;
    let foundId = null;
    while (cur) {
      if (typeof cur.userData?.partId === "number") {
        foundId = cur.userData.partId;
        break;
      }
      cur = cur.parent;
    }
    this.highlightPart(foundId);
    this.onPartClick?.(foundId);
  }

  async loadBuiltInGlb(url = "./assets/CANiK_TTI_Combat.glb") {
    this.builtInUrl = url;
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync(url);
    gltf.scene.updateMatrixWorld(true);
    this.assemblyRig.updateMatrixWorld(true);

    // GLB içindeki tüm düğümleri adıyla dizinle
    const nodeByName = new Map();
    gltf.scene.traverse(obj => {
      if (obj.name) nodeByName.set(obj.name.trim(), obj);
    });

    const missing = [];
    for (const entry of this.partEntries) {
      const targetName = entry.meta.glbNode;
      const srcNode = nodeByName.get(targetName);
      if (!srcNode) {
        missing.push(targetName);
        continue;
      }

      // Önceki yerleşik görsel varsa temizle
      if (entry.builtinVisual) {
        entry.group.remove(entry.builtinVisual);
        disposeObjectResources(entry.builtinVisual);
        entry.builtinVisual = null;
      }

      const cloned = cloneNodeWithUniqueMaterials(srcNode);
      const box = new T.Box3().setFromObject(cloned);
      const localCenter = box.getCenter(new T.Vector3());
      const boxSize = box.getSize(new T.Vector3());

      // Pivot sarmalayıcı: vertex merkezini yerel (0,0,0)'a taşır
      const meshWrapper = new T.Group();
      meshWrapper.position.copy(localCenter).negate();
      meshWrapper.add(cloned);

      // Montaj dünya pozu (assemblyRig matrisiyle mikron hassasiyetinde hizalı)
      const mountedWorldPos = localCenter.clone().applyMatrix4(this.assemblyRig.matrixWorld);
      const mountedWorldQuat = this.assemblyRig.quaternion.clone();

      // Tezgâh ölçeği: büyük parçalar hücreye sığsın (~0.75..1.0), küçükler kolay görülsün (~1.6..2.2)
      const maxDim = Math.max(boxSize.x, boxSize.y, boxSize.z, 1e-4);
      const trayScale = T.MathUtils.clamp(0.84 / maxDim, 0.78, 2.2);
      const liftY = boxSize.y * 0.5 * trayScale + 0.08;
      const trayWorldPos = this._computeTraySlot(entry.id, liftY);

      entry.builtinVisual = meshWrapper;
      entry.builtinMountedPos.copy(mountedWorldPos);
      entry.builtinMountedQuat.copy(mountedWorldQuat);
      entry.builtinMountedScale = BUILTIN_SCALE;
      entry.builtinTrayPos.copy(trayWorldPos);
      entry.builtinTrayQuat.copy(mountedWorldQuat);
      entry.builtinTrayScale = trayScale;

      if (!entry.activeExternalNode && !entry.hiddenByMapping) {
        entry.group.add(meshWrapper);
        entry.mountedPos.copy(mountedWorldPos);
        entry.mountedQuat.copy(mountedWorldQuat);
        entry.mountedScale = BUILTIN_SCALE;
        entry.trayPos.copy(trayWorldPos);
        entry.trayQuat.copy(mountedWorldQuat);
        entry.trayScale = trayScale;
        if (entry.meta.key === "surgu") {
          entry.slideMaterials = extractSlideMaterials(meshWrapper, this.xray);
        }
      }
    }

    if (missing.length) {
      throw new Error(`GLB içinde eksik parça düğümleri: ${missing.join(", ")}`);
    }
    this.render();
  }

  highlightPart(partId) {
    this.selectedPartId = partId;
    if (partId === null || partId === undefined) {
      this.highlightHelper.visible = false;
      this.render();
      return;
    }
    const entry = this.partEntries[partId];
    if (!entry || !entry.group.visible) {
      this.highlightHelper.visible = false;
      this.render();
      return;
    }
    this.highlightBox.setFromObject(entry.group);
    if (this.highlightBox.isEmpty()) {
      this.highlightHelper.visible = false;
    } else {
      this.highlightHelper.material.color.set(0xf6c675);
      this.highlightHelper.visible = true;
    }
    this.render();
  }

  setXray(enabled) {
    this.xray = enabled;
    for (const entry of this.partEntries) {
      for (const item of entry.slideMaterials) {
        item.mat.transparent = enabled ? true : item.origTransparent;
        item.mat.opacity = enabled ? 0.25 : item.origOpacity;
        item.mat.depthWrite = enabled ? false : item.origDepthWrite;
        item.mat.needsUpdate = true;
      }
    }
    this.render();
  }

  resize() {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  resetView() {
    this.azimuth = 0.38;
    this.elevation = 0.30;
    this.distance = 16.4;
    this.render();
  }

  render() {
    const c = Math.cos(this.elevation);
    this.camera.position.set(
      this.target.x + this.distance * c * Math.sin(this.azimuth),
      this.target.y + this.distance * Math.sin(this.elevation),
      this.target.z + this.distance * c * Math.cos(this.azimuth)
    );
    this.camera.lookAt(this.target);
    this.renderer.render(this.scene, this.camera);
  }

  _clearBlockerHelpers() {
    for (const item of this.blockerHelpers) {
      this.scene.remove(item.helper);
      item.helper.geometry.dispose();
      item.helper.material.dispose();
    }
    this.blockerHelpers = [];
  }

  _showBlockerHelpers(ids) {
    this._clearBlockerHelpers();
    if (!Array.isArray(ids)) return;
    for (const id of ids) {
      const entry = this.partEntries[id];
      if (!entry || !entry.group.visible) continue;
      const box = new T.Box3().setFromObject(entry.group);
      if (box.isEmpty()) continue;
      const helper = new T.Box3Helper(box, 0xf97316);
      this.scene.add(helper);
      this.blockerHelpers.push({ helper, box, entry });
    }
  }

  _clearMisplacedMarker(partId) {
    const marker = this.misplacedMarkers.get(partId);
    if (!marker) return;
    if (marker.boxHelper) {
      this.scene.remove(marker.boxHelper);
      marker.boxHelper.geometry.dispose();
      marker.boxHelper.material.dispose();
    }
    if (marker.dashedLine) {
      this.scene.remove(marker.dashedLine);
      marker.dashedLine.geometry.dispose();
      marker.dashedLine.material.dispose();
    }
    this.misplacedMarkers.delete(partId);
  }

  _clearAllMisplacedMarkers() {
    for (const partId of Array.from(this.misplacedMarkers.keys())) {
      this._clearMisplacedMarker(partId);
    }
  }

  _computeMisplacedPose(partId, targetSlotId, rotDeg) {
    const partEntry = this.partEntries[partId];
    const slotEntry = this.partEntries[targetSlotId] ?? partEntry;
    const offsetDist = targetSlotId === partId ? 0.22 : 0.44;
    const pos = slotEntry.mountedPos.clone().addScaledVector(slotEntry.worldAxis, offsetDist);
    const quat = partEntry.mountedQuat.clone();
    if (rotDeg !== 0) {
      const rotAxis = new T.Vector3(0.22, 0.28, 1.0).normalize();
      const qRot = new T.Quaternion().setFromAxisAngle(rotAxis, T.MathUtils.degToRad(rotDeg));
      quat.premultiply(qRot);
    }
    return { pos, quat };
  }

  _setMisplacedMarker(partId, targetSlotId) {
    this._clearMisplacedMarker(partId);
    const entry = this.partEntries[partId];
    if (!entry || !entry.group.visible) return;
    entry.group.updateMatrixWorld(true);
    const box = new T.Box3().setFromObject(entry.group);
    if (box.isEmpty()) return;

    const boxHelper = new T.Box3Helper(box, 0xef4444);
    this.scene.add(boxHelper);

    let dashedLine = null;
    if (targetSlotId !== partId) {
      const lineGeo = new T.BufferGeometry().setFromPoints([
        entry.group.position.clone(),
        entry.mountedPos.clone(),
      ]);
      const lineMat = new T.LineDashedMaterial({
        color: 0xf87171,
        dashSize: 0.22,
        gapSize: 0.14,
        transparent: true,
        opacity: 0.92,
      });
      dashedLine = new T.Line(lineGeo, lineMat);
      dashedLine.computeLineDistances();
      this.scene.add(dashedLine);
    }
    this.misplacedMarkers.set(partId, { boxHelper, box, dashedLine });
  }

  syncState(activeMask, mountedMask, slotAssignments = null) {
    this._clearBlockerHelpers();
    this._clearAllMisplacedMarkers();
    this.highlightHelper.visible = false;

    const misplacedToMark = [];
    this.partEntries.forEach((entry, idx) => {
      const isActive = Boolean(activeMask[idx]);
      const isMounted = Boolean(mountedMask[idx]);
      entry.group.visible = isActive && !entry.hiddenByMapping;
      if (isMounted) {
        const assignedSlot = Array.isArray(slotAssignments) ? slotAssignments[idx] : idx;
        if (assignedSlot !== null && assignedSlot !== undefined && assignedSlot !== idx) {
          const pose = this._computeMisplacedPose(idx, assignedSlot, 180);
          entry.group.position.copy(pose.pos);
          entry.group.quaternion.copy(pose.quat);
          entry.group.scale.setScalar(entry.mountedScale);
          if (entry.group.visible) misplacedToMark.push([idx, assignedSlot]);
        } else {
          entry.group.position.copy(entry.mountedPos);
          entry.group.quaternion.copy(entry.mountedQuat);
          entry.group.scale.setScalar(entry.mountedScale);
        }
      } else {
        entry.group.position.copy(entry.trayPos);
        entry.group.quaternion.copy(entry.trayQuat);
        entry.group.scale.setScalar(entry.trayScale);
      }
    });

    for (const [partId, targetSlotId] of misplacedToMark) {
      this._setMisplacedMarker(partId, targetSlotId);
    }

    if (this.selectedPartId !== null) {
      this.highlightPart(this.selectedPartId);
      return;
    }
    this.render();
  }

  async play(partId, toMounted, valid, options = {}) {
    const entry = this.partEntries[partId];
    if (!entry) return;

    const {
      blockerIds = [],
      stepDurationSec = 1.0,
      speedMultiplier = 1.0,
      targetSlotId = partId,
      rotDeg = 0,
      keepMisplaced = false,
    } = options;

    this.selectedPartId = partId;
    const startPos = entry.group.position.clone();
    const startQuat = entry.group.quaternion.clone();
    const startScale = entry.group.scale.x;

    const misplaceAssemble = keepMisplaced && toMounted && !valid;
    const misplaceDisassemble = keepMisplaced && !toMounted && !valid;

    let endPos;
    let endQuat;
    let endScale;
    let wrongApproach = null;
    let wrongPose = null;
    let slotEntry = null;
    let pullPos = null;

    if (misplaceAssemble) {
      slotEntry = this.partEntries[targetSlotId] ?? entry;
      wrongPose = this._computeMisplacedPose(partId, targetSlotId, rotDeg);
      wrongApproach = wrongPose.pos.clone().addScaledVector(slotEntry.worldAxis, 1.45);
      endPos = wrongPose.pos.clone();
      endQuat = wrongPose.quat.clone();
      endScale = entry.mountedScale;
    } else if (misplaceDisassemble) {
      this._clearMisplacedMarker(partId);
      pullPos = startPos.clone().addScaledVector(entry.worldAxis, 1.35);
      endPos = entry.trayPos.clone();
      endQuat = entry.trayQuat.clone();
      endScale = entry.trayScale;
    } else {
      if (valid && !toMounted) {
        this._clearMisplacedMarker(partId);
      }
      endPos = valid ? (toMounted ? entry.mountedPos : entry.trayPos) : startPos;
      endQuat = valid ? (toMounted ? entry.mountedQuat : entry.trayQuat) : startQuat;
      endScale = valid ? (toMounted ? entry.mountedScale : entry.trayScale) : startScale;
    }

    const approachPos = entry.mountedPos.clone().addScaledVector(entry.worldAxis, 1.9);
    const badApproachPos = entry.mountedPos.clone().addScaledVector(entry.worldAxis, 1.55);
    const collisionPos = badApproachPos.clone().lerp(entry.mountedPos, 0.42);
    const blockedPos = startPos.clone().addScaledVector(entry.worldAxis, 0.85);

    const duration = this.reducedMotion.matches
      ? 160
      : T.MathUtils.clamp((stepDurationSec * 700) / Math.max(0.25, speedMultiplier), 180, 4200);

    const smooth = t => t * t * (3 - 2 * t);
    const twistQuat = new T.Quaternion();
    const applyTwist = (baseQuat, angleRad) => {
      entry.group.quaternion.copy(baseQuat);
      if (entry.twist && Math.abs(angleRad) > 1e-4) {
        twistQuat.setFromAxisAngle(entry.worldAxis, angleRad);
        entry.group.quaternion.premultiply(twistQuat);
      }
    };

    if (!valid) {
      this._showBlockerHelpers(blockerIds);
    } else {
      this._clearBlockerHelpers();
    }

    const updateHighlight = () => {
      if (!entry.group.visible) {
        this.highlightHelper.visible = false;
        return;
      }
      this.highlightBox.setFromObject(entry.group);
      this.highlightHelper.visible = !this.highlightBox.isEmpty();
      this.highlightHelper.material.color.set(valid ? 0xf6c675 : 0xf87171);
    };
    updateHighlight();

    if (duration > 0) {
      const t0 = performance.now();
      await new Promise(resolve => {
        const tick = now => {
          const t = Math.min(1, (now - t0) / duration);
          if (misplaceAssemble) {
            // Yanlış yuvaya tak ve bırak: 0..0.55 yay çizerek yanlış yaklaşıma -> 0.55..0.84 yuvaya in -> 0.84..1.00 kısa sarsıntıyla orada kal
            if (t < 0.55) {
              const u = smooth(t / 0.55);
              entry.group.position.lerpVectors(startPos, wrongApproach, u);
              entry.group.position.y += Math.sin(u * Math.PI) * 1.25;
              entry.group.scale.setScalar(T.MathUtils.lerp(startScale, entry.mountedScale, u));
              entry.group.quaternion.slerpQuaternions(startQuat, wrongPose.quat, u);
            } else if (t < 0.84) {
              const u = smooth((t - 0.55) / 0.29);
              entry.group.position.lerpVectors(wrongApproach, wrongPose.pos, u);
              entry.group.scale.setScalar(entry.mountedScale);
              entry.group.quaternion.copy(wrongPose.quat);
            } else {
              const u = (t - 0.84) / 0.16;
              const shakeX = Math.sin(u * Math.PI * 4) * 0.10 * (1 - u);
              const shakeY = Math.cos(u * Math.PI * 3) * 0.06 * (1 - u);
              entry.group.position.copy(wrongPose.pos).add(new T.Vector3(shakeX, shakeY, 0));
              entry.group.scale.setScalar(entry.mountedScale);
              entry.group.quaternion.copy(wrongPose.quat);
            }
          } else if (misplaceDisassemble) {
            // Yanlış sırada zorla sökme: 0..0.30 engelleyiciye çarpıp zorlan -> 0.30..0.55 eksende çekil -> 0.55..1.00 tezgâha in
            if (t < 0.30) {
              const u = t / 0.30;
              const shakeX = Math.sin(u * Math.PI * 5) * 0.11 * (1 - 0.2 * u);
              const shakeY = Math.cos(u * Math.PI * 4) * 0.06 * (1 - 0.2 * u);
              entry.group.position.copy(startPos).add(new T.Vector3(shakeX, shakeY, 0));
              entry.group.scale.setScalar(startScale);
              entry.group.quaternion.copy(startQuat);
            } else if (t < 0.55) {
              const u = smooth((t - 0.30) / 0.25);
              entry.group.position.lerpVectors(startPos, pullPos, u);
              entry.group.scale.setScalar(startScale);
              entry.group.quaternion.copy(startQuat);
            } else {
              const u = smooth((t - 0.55) / 0.45);
              entry.group.position.lerpVectors(pullPos, endPos, u);
              entry.group.position.y += Math.sin(u * Math.PI) * 1.15;
              entry.group.scale.setScalar(T.MathUtils.lerp(startScale, endScale, u));
              entry.group.quaternion.slerpQuaternions(startQuat, endQuat, u);
            }
          } else if (!valid && toMounted) {
            // Yanlış Takma (stop/retry): tezgâhtan kavisle yaklaş -> %42 girip sarsılarak reddedil -> tezgâha dön
            if (t < 0.38) {
              const u = smooth(t / 0.38);
              entry.group.position.lerpVectors(startPos, badApproachPos, u);
              entry.group.position.y += Math.sin(u * Math.PI) * 1.25;
              entry.group.scale.setScalar(T.MathUtils.lerp(startScale, entry.mountedScale, u));
              entry.group.quaternion.slerpQuaternions(startQuat, entry.mountedQuat, u);
            } else if (t < 0.64) {
              const u = (t - 0.38) / 0.26;
              const reach = smooth(Math.min(1, u * 1.35));
              entry.group.position.lerpVectors(badApproachPos, collisionPos, reach);
              const shakeX = Math.sin(u * Math.PI * 5) * 0.14 * (1 - 0.25 * u);
              const shakeY = Math.cos(u * Math.PI * 4) * 0.08 * (1 - 0.25 * u);
              entry.group.position.x += shakeX;
              entry.group.position.y += shakeY;
              entry.group.scale.setScalar(entry.mountedScale);
              entry.group.quaternion.copy(entry.mountedQuat);
            } else {
              const u = smooth((t - 0.64) / 0.36);
              entry.group.position.lerpVectors(collisionPos, startPos, u);
              entry.group.position.y += Math.sin(u * Math.PI) * 1.15;
              entry.group.scale.setScalar(T.MathUtils.lerp(entry.mountedScale, startScale, u));
              entry.group.quaternion.slerpQuaternions(entry.mountedQuat, startQuat, u);
            }
          } else if (!valid && !toMounted) {
            // Yanlış Sökme (stop/retry): eksende çekilmeye çalış -> engelleyiciye çarpıp takıl -> yerine otur
            if (t < 0.32) {
              const u = smooth(t / 0.32);
              entry.group.position.lerpVectors(startPos, blockedPos, u);
              entry.group.scale.setScalar(startScale);
              applyTwist(startQuat, u * Math.PI * 0.25);
            } else if (t < 0.68) {
              const u = (t - 0.32) / 0.36;
              const shakeX = Math.sin(u * Math.PI * 6) * 0.13 * (1 - 0.2 * u);
              const shakeY = Math.cos(u * Math.PI * 5) * 0.07 * (1 - 0.2 * u);
              entry.group.position.copy(blockedPos).add(new T.Vector3(shakeX, shakeY, 0));
              entry.group.scale.setScalar(startScale);
              applyTwist(startQuat, Math.PI * 0.25);
            } else {
              const u = smooth((t - 0.68) / 0.32);
              entry.group.position.lerpVectors(blockedPos, startPos, u);
              entry.group.scale.setScalar(startScale);
              applyTwist(startQuat, (1 - u) * Math.PI * 0.25);
            }
          } else if (toMounted) {
            // Geçerli Montaj: 0..0.62 tezgâhtan kavisle yaklaşma noktasına, 0.62..1.0 eksenel yerine oturma
            if (t < 0.62) {
              const u = smooth(t / 0.62);
              entry.group.position.lerpVectors(startPos, approachPos, u);
              entry.group.position.y += Math.sin(u * Math.PI) * 1.15;
              entry.group.scale.setScalar(T.MathUtils.lerp(startScale, entry.mountedScale, u));
              entry.group.quaternion.slerpQuaternions(startQuat, entry.mountedQuat, u);
              if (entry.twist) applyTwist(entry.group.quaternion, u * Math.PI * 0.5);
            } else {
              const u = smooth((t - 0.62) / 0.38);
              entry.group.position.lerpVectors(approachPos, endPos, u);
              entry.group.scale.setScalar(entry.mountedScale);
              applyTwist(entry.mountedQuat, (1 - u) * Math.PI * 0.5);
            }
          } else {
            // Geçerli Demontaj: 0..0.38 eksenel dışa çekilme, 0.38..1.0 tezgâh yuvasına kavisli iniş
            if (t < 0.38) {
              const u = smooth(t / 0.38);
              entry.group.position.lerpVectors(startPos, approachPos, u);
              entry.group.scale.setScalar(entry.mountedScale);
              applyTwist(entry.mountedQuat, u * Math.PI * 0.5);
            } else {
              const u = smooth((t - 0.38) / 0.62);
              entry.group.position.lerpVectors(approachPos, endPos, u);
              entry.group.position.y += Math.sin(u * Math.PI) * 1.15;
              entry.group.scale.setScalar(T.MathUtils.lerp(entry.mountedScale, endScale, u));
              entry.group.quaternion.slerpQuaternions(entry.mountedQuat, endQuat, u);
              if (entry.twist) applyTwist(entry.group.quaternion, (1 - u) * Math.PI * 0.5);
            }
          }
          updateHighlight();
          this.render();
          if (t < 1) requestAnimationFrame(tick);
          else resolve();
        };
        requestAnimationFrame(tick);
      });
    }

    this._clearBlockerHelpers();
    entry.group.position.copy(endPos);
    entry.group.quaternion.copy(endQuat);
    entry.group.scale.setScalar(endScale);
    if (misplaceAssemble) {
      this._setMisplacedMarker(partId, targetSlotId);
    }
    updateHighlight();
    this.render();
  }

  // -------------------------------------------------------------------------
  // Harici .GLB / .glTF Yükleyici & GA Parça Eşleştirme
  // -------------------------------------------------------------------------

  async loadExternalGlb(file) {
    if (!file) throw new Error("Dosya seçilmedi.");
    const maxBytes = 80 * 1024 * 1024;
    if (file.size > maxBytes) {
      throw new Error("GLB/glTF dosyası 80 MB sınırını aşıyor.");
    }

    const buffer = await file.arrayBuffer();
    const loader = new GLTFLoader();
    const gltf = await loader.parseAsync(buffer, "");
    const nodes = collectMeshNodes(gltf.scene);
    if (!nodes.length) {
      throw new Error("Yüklenen dosyada kullanılabilir 3B mesh düğümü bulunamadı.");
    }

    this._disposeExternalGlb();
    this.externalGlb = { fileName: file.name, nodes };

    const suggestedMapping = suggestPartMapping(this.partsMeta, nodes);
    return {
      fileName: file.name,
      nodes: nodes.map(n => ({ index: n.index, name: n.name })),
      suggestedMapping,
    };
  }

  applyExternalMapping(mapping) {
    if (!this.externalGlb) return { mappedCount: 0, total: this.partEntries.length };

    const wasXray = this.xray;
    if (wasXray) this.setXray(false);

    for (const entry of this.partEntries) {
      if (entry.activeExternalNode) {
        entry.group.remove(entry.activeExternalNode);
        disposeObjectResources(entry.activeExternalNode);
        entry.activeExternalNode = null;
      }
      if (entry.builtinVisual) entry.group.remove(entry.builtinVisual);
      entry.hiddenByMapping = false;
    }

    let mappedCount = 0;
    const identityQuat = new T.Quaternion();

    for (const entry of this.partEntries) {
      const sel = mapping?.[entry.id] ?? mapping?.[entry.meta.key] ?? null;

      if (sel === "__default__") {
        if (entry.builtinVisual) entry.group.add(entry.builtinVisual);
        entry.mountedPos.copy(entry.builtinMountedPos);
        entry.mountedQuat.copy(entry.builtinMountedQuat);
        entry.mountedScale = entry.builtinMountedScale;
        entry.trayPos.copy(entry.builtinTrayPos);
        entry.trayQuat.copy(entry.builtinTrayQuat);
        entry.trayScale = entry.builtinTrayScale;
        entry.slideMaterials = (entry.meta.key === "surgu" && entry.builtinVisual)
          ? extractSlideMaterials(entry.builtinVisual, false)
          : [];
        mappedCount += 1;
        continue;
      }

      if (sel === null || sel === undefined || sel === "") {
        entry.hiddenByMapping = true;
        entry.slideMaterials = [];
        continue;
      }

      const node = this.externalGlb.nodes[Number(sel)];
      if (!node) {
        entry.hiddenByMapping = true;
        entry.slideMaterials = [];
        continue;
      }

      const clonedNode = cloneNodeWithUniqueMaterials(node.group);
      clonedNode.traverse(obj => {
        if (obj.isMesh) obj.geometry = obj.geometry.clone();
      });

      entry.activeExternalNode = clonedNode;
      entry.group.add(clonedNode);
      entry.mountedPos.copy(node.mountedRelPos).add(this.standCenter);
      entry.mountedQuat.copy(identityQuat);
      entry.mountedScale = 1.0;

      const maxDim = Math.max(node.boxSize.x, node.boxSize.y, node.boxSize.z, 1e-4);
      const extTrayScale = T.MathUtils.clamp(0.85 / maxDim, 0.45, 1.4);
      const liftY = node.boxSize.y * 0.5 * extTrayScale + 0.08;
      entry.trayPos.copy(this._computeTraySlot(entry.id, liftY));
      entry.trayQuat.copy(identityQuat);
      entry.trayScale = extTrayScale;

      entry.slideMaterials = entry.meta.key === "surgu"
        ? extractSlideMaterials(clonedNode, false)
        : [];
      mappedCount += 1;
    }

    if (wasXray) this.setXray(true);
    this.render();
    return { mappedCount, total: this.partEntries.length };
  }

  restoreDefaultModel() {
    const wasXray = this.xray;
    if (wasXray) this.setXray(false);

    for (const entry of this.partEntries) {
      if (entry.activeExternalNode) {
        entry.group.remove(entry.activeExternalNode);
        disposeObjectResources(entry.activeExternalNode);
        entry.activeExternalNode = null;
      }
      if (entry.builtinVisual && !entry.group.children.includes(entry.builtinVisual)) {
        entry.group.add(entry.builtinVisual);
      }
      entry.hiddenByMapping = false;
      entry.mountedPos.copy(entry.builtinMountedPos);
      entry.mountedQuat.copy(entry.builtinMountedQuat);
      entry.mountedScale = entry.builtinMountedScale;
      entry.trayPos.copy(entry.builtinTrayPos);
      entry.trayQuat.copy(entry.builtinTrayQuat);
      entry.trayScale = entry.builtinTrayScale;
      entry.slideMaterials = (entry.meta.key === "surgu" && entry.builtinVisual)
        ? extractSlideMaterials(entry.builtinVisual, false)
        : [];
    }

    this._disposeExternalGlb();
    if (wasXray) this.setXray(true);
    this.render();
  }

  _disposeExternalGlb() {
    if (!this.externalGlb) return;
    for (const node of this.externalGlb.nodes) {
      disposeObjectResources(node.group);
    }
    this.externalGlb = null;
  }
}

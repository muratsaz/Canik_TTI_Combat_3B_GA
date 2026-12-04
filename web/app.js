import { CanikScene } from "./scene.js";

const el = Object.fromEntries([...document.querySelectorAll("[id]")].map(n => [n.id, n]));
const fmt = new Intl.NumberFormat("tr-TR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const pct = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 1 });
const secFmt = new Intl.NumberFormat("tr-TR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const dec2 = new Intl.NumberFormat("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const intFmt = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 0 });

const PRESETS = {
  ideal: {
    label: "İdeal (Elitizmli)",
    population: 64,
    generations: 75,
    elitism: 2,
    mutationProb: 0.18,
    mutationStd: 0.35,
    crossoverProb: 0.50,
    tournamentSize: 3,
    progressWeight: 0.85,
    seed: 33,
  },
  noElite: {
    label: "Elitizmsiz",
    population: 64,
    generations: 50,
    elitism: 0,
    mutationProb: 0.18,
    mutationStd: 0.35,
    crossoverProb: 0.50,
    tournamentSize: 3,
    progressWeight: 0.85,
    seed: 33,
  },
  undertrained: {
    label: "Yetersiz Eğitim",
    population: 12,
    generations: 4,
    elitism: 0,
    mutationProb: 0.18,
    mutationStd: 0.35,
    crossoverProb: 0.50,
    tournamentSize: 3,
    progressWeight: 0.85,
    seed: 7,
  },
  highMut: {
    label: "Aşırı Mutasyon",
    population: 48,
    generations: 40,
    elitism: 0,
    mutationProb: 0.80,
    mutationStd: 1.20,
    crossoverProb: 0.50,
    tournamentSize: 3,
    progressWeight: 0.85,
    seed: 22,
  },
};

let parts = [];
let scenarios = [];
let currentScenario = null;
let activeMask = [];
let mountedMask = [];
let mode = "assemble";
let lastPart = null;
let stepCount = 0;
let requiredSteps = 0;
let continuityHits = 0;
let continuityDenom = 0;
let busy = false;
let stopped = false;
let auto = false;
let timer = null;
let scene = null;
let selectedPartId = null;

let activeModelInfo = null;
let failedCandidates = [];
let slotAssignments = [];
let errorCount = 0;
let simTimeSec = 0;
let runLogged = false;
let trainingBusy = false;
let activePresetLabel = "Kayıtlı Model (run1)";
let runsLog = [];

function setStatus(text, tone = "") {
  el.statusPill.textContent = text;
  el.statusPill.dataset.tone = tone;
}

function setGlbNotice(text, tone = "") {
  el.glbNotice.textContent = text;
  el.glbNotice.dataset.tone = tone;
}

function setTrainStatus(text, tone = "") {
  el.trainStatusText.textContent = text;
  el.trainStatusText.dataset.tone = tone;
}

function updateSliderLabels() {
  el.speedValue.textContent = `${dec2.format(Number(el.speedSlider.value))}x`;
  el.noiseValue.textContent = dec2.format(Number(el.noiseSlider.value));
  const pw = Math.max(0, Math.min(1, Number(el.paramProgressWeight.value || 0)));
  el.continuityWeightNote.textContent = `Süreklilik: ${dec2.format(1 - pw)}`;
}

function fillParamForm(cfg) {
  el.paramPopulation.value = String(cfg.population);
  el.paramGenerations.value = String(cfg.generations);
  el.paramElitism.value = String(cfg.elitism);
  el.paramMutProb.value = String(cfg.mutationProb);
  el.paramMutStd.value = String(cfg.mutationStd);
  el.paramCrossProb.value = String(cfg.crossoverProb);
  el.paramTournament.value = String(cfg.tournamentSize);
  el.paramProgressWeight.value = String(cfg.progressWeight);
  el.paramSeed.value = String(cfg.seed);
  updateSliderLabels();
}

function readParamForm() {
  const population = Number(el.paramPopulation.value);
  return {
    population,
    generations: Number(el.paramGenerations.value),
    elitism: Number(el.paramElitism.value),
    mutationProb: Number(el.paramMutProb.value),
    mutationStd: Number(el.paramMutStd.value),
    crossoverProb: Number(el.paramCrossProb.value),
    tournamentSize: Number(el.paramTournament.value),
    progressWeight: Number(el.paramProgressWeight.value),
    seed: Number(el.paramSeed.value),
    label: activePresetLabel ? `${activePresetLabel}` : undefined,
  };
}

function markPresetButton(activeId) {
  for (const btn of [el.presetIdeal, el.presetNoElite, el.presetUndertrained, el.presetHighMut, el.presetSaved]) {
    btn.dataset.active = String(btn.id === activeId);
  }
}

function updateControls() {
  const ready = Boolean(currentScenario);
  const locked = busy || trainingBusy;
  el.btnAssemble.disabled = el.btnDisassemble.disabled = el.scenarioSelect.disabled = el.btnRestart.disabled = !ready || locked;
  el.btnNext.disabled = !ready || locked || stopped || auto;
  el.btnAuto.disabled = !ready || trainingBusy || stopped || (busy && !auto);
  el.btnAuto.textContent = auto ? "Duraklat" : "Otomatik oynat";
  el.btnAssemble.setAttribute("aria-pressed", String(mode === "assemble"));
  el.btnDisassemble.setAttribute("aria-pressed", String(mode === "disassemble"));
  el.btnLoadGlb.disabled = !scene || locked;
  el.btnDefaultModel.disabled = !scene || locked;
  el.btnApplyGlb.disabled = !scene || locked;
  el.btnTrainLive.disabled = !ready || locked;
  el.errorModeSelect.disabled = trainingBusy;
  el.snapshotSelect.disabled = locked || !(activeModelInfo?.snapshots?.length);
  for (const btn of [el.presetIdeal, el.presetNoElite, el.presetUndertrained, el.presetHighMut, el.presetSaved]) {
    btn.disabled = locked;
  }

  el.progressLabel.textContent = `${stepCount} / ${requiredSteps} hamle`;
  el.simTimeLabel.textContent = `Süre: ${secFmt.format(simTimeSec)} sn`;
  el.errorCountLabel.textContent = `Hata: ${errorCount}`;
  el.progressBar.max = Math.max(1, requiredSteps);
  el.progressBar.value = stepCount;
  el.continuityLabel.textContent = continuityDenom > 0
    ? `Süreklilik: %${pct.format((continuityHits / continuityDenom) * 100)}`
    : "Süreklilik: —";
}

function renderPartTooltip(partId) {
  if (partId === null || partId === undefined || !parts[partId]) {
    el.partTooltip.hidden = true;
    el.partTooltip.replaceChildren();
    return;
  }
  const p = parts[partId];
  const isAct = Boolean(activeMask[partId]);
  const isMnt = Boolean(mountedMask[partId]);
  const assignedSlot = slotAssignments[partId];
  const isWrongSlot = isAct && isMnt && assignedSlot !== null && assignedSlot !== undefined && assignedSlot !== partId;
  const stateLabel = !isAct
    ? "Senaryo dışı"
    : isWrongSlot
      ? `Yanlış yuva: ${parts[assignedSlot]?.slotName ?? assignedSlot}`
      : isMnt
        ? "Standda takılı"
        : "Tezgâhta bekliyor";

  const head = document.createElement("div");
  head.className = "part-tooltip-head";
  const title = document.createElement("strong");
  title.textContent = p.name;
  const meta = document.createElement("span");
  meta.className = "part-tooltip-meta";
  meta.textContent = `${p.axis} · ${stateLabel}`;
  head.append(title, meta);

  const desc = document.createElement("p");
  desc.textContent = p.description;

  el.partTooltip.replaceChildren(head, desc);
  el.partTooltip.hidden = false;
}

function handlePartSelect(partId, fromList = false) {
  if (fromList && selectedPartId === partId) {
    selectedPartId = null;
  } else {
    selectedPartId = partId;
  }
  if (fromList) {
    scene?.highlightPart(selectedPartId);
  }
  renderPartTooltip(selectedPartId);
  for (const li of el.partsGrid.children) {
    li.dataset.selected = String(Number(li.dataset.partId) === selectedPartId);
  }
}

function renderPartsGrid() {
  let mountedCount = 0;
  let activeCount = 0;
  const items = parts.map((p, idx) => {
    const li = document.createElement("li");
    const isAct = activeMask[idx];
    const isMnt = mountedMask[idx];
    if (isAct) activeCount++;
    if (isAct && isMnt) mountedCount++;
    li.dataset.partId = String(idx);
    li.dataset.state = !isAct ? "inactive" : isMnt ? "mounted" : "tray";
    li.dataset.selected = String(selectedPartId === idx);
    const dot = document.createElement("span");
    dot.className = "part-dot";
    li.append(dot, document.createTextNode(p.name));
    li.title = p.description;
    li.addEventListener("click", () => handlePartSelect(idx, true));
    return li;
  });
  el.partsGrid.replaceChildren(...items);
  el.mountedRatio.textContent = `${mountedCount} / ${activeCount} takılı`;
  if (selectedPartId !== null) renderPartTooltip(selectedPartId);
}

function pauseAuto() {
  auto = false;
  window.clearTimeout(timer);
  updateControls();
}

function applyModelHeaderAndMetrics(modelInfo, summaryData) {
  activeModelInfo = modelInfo;
  el.checkpointBadge.textContent = `${modelInfo.label} · ${modelInfo.genomeSize} param`;
  renderSummary(summaryData);
  if (modelInfo.test) {
    el.statLiveTest.textContent = `${modelInfo.test.solved}/${modelInfo.test.count} (%${pct.format(modelInfo.test.completion_rate * 100)})`;
  }
}

function loadScenario(preserveDirection = false) {
  pauseAuto();
  const id = Number(el.scenarioSelect.value);
  currentScenario = scenarios.find(s => s.id === id) ?? scenarios[0];
  if (!preserveDirection) {
    mode = currentScenario.mode;
    activeMask = [...currentScenario.active];
    mountedMask = [...currentScenario.initial];
  } else {
    activeMask = [...currentScenario.active];
    // Kullanıcı görev yönünü elle değiştirdiğinde tam boş (montaj) veya tam dolu (demontaj) başlat
    mountedMask = activeMask.map(isAct => (mode === "disassemble" ? isAct : false));
  }
  lastPart = null;
  selectedPartId = null;
  failedCandidates = [];
  slotAssignments = mountedMask.map((m, i) => (m ? i : null));
  errorCount = 0;
  simTimeSec = 0;
  runLogged = false;
  stepCount = 0;
  continuityHits = 0;
  continuityDenom = 0;
  requiredSteps = activeMask.reduce(
    (sum, isAct, i) => sum + (isAct && (mode === "assemble" ? !mountedMask[i] : mountedMask[i]) ? 1 : 0),
    0
  );
  stopped = requiredSteps === 0;
  scene?.highlightPart(null);
  scene?.syncState(activeMask, mountedMask, slotAssignments);
  renderPartTooltip(null);
  renderPartsGrid();

  el.rankingList.replaceChildren();
  el.historyList.replaceChildren();
  el.rankingEmpty.hidden = false;
  el.historyEmpty.hidden = false;
  el.candidateInfo.textContent = "—";
  el.historyCount.textContent = "0";
  el.decisionPick.textContent = "İlk hamle bekleniyor";
  el.decisionDetail.textContent = "Modelin anlık puanlama kararını görmek için “Sonraki hamle”ye bas.";
  el.decisionTags.replaceChildren();
  setStatus(stopped ? "Tamamlandı" : "Hazır", stopped ? "success" : "");
  updateControls();
}

function renderSummary(summary) {
  if (!summary?.selectedTest) return;
  const st = summary.selectedTest;
  const chips = [
    ["Seçili Model Testi", `${st.solved}/${st.count} (%${pct.format(st.completion_rate * 100)})`],
    ["Test Sürekliliği", `%${pct.format(st.mean_continuity * 100)}`],
  ];
  if (summary.baselines) {
    chips.push(["Rastgele Seçim", `%${pct.format(summary.baselines.random_test_mean_completion * 100)}`]);
    chips.push(["Basit Yükseklik Kuralı", `${summary.baselines.height_rule_solved}/${summary.baselines.test_count}`]);
  }
  el.metricsStrip.replaceChildren(
    ...chips.map(([label, value]) => {
      const box = document.createElement("div");
      box.className = "metric-chip";
      const caption = document.createElement("span");
      caption.textContent = label;
      const metric = document.createElement("strong");
      metric.textContent = value;
      box.append(caption, metric);
      return box;
    })
  );
}

async function api(path, options) {
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Sunucu hatası.");
  return data;
}

function showDecision(result) {
  const dirVerb = mode === "assemble" ? "monte edilecek" : "sökülecek";
  el.decisionPick.textContent = `${result.chosenName} seçildi`;
  el.decisionDetail.textContent = result.valid
    ? `Geçerli karar — parça ${result.chosenAxis} ekseninde ${dirVerb}.`
    : `Geçersiz karar: ${result.reason}`;

  const durText = `+${secFmt.format(result.stepDurationSec ?? 1.0)} sn`;
  const tags = [
    [`Eksen: ${result.chosenAxis}`, ""],
    [`Yasal aday: ${result.legalCount}/${result.candidateCount}`, ""],
    [durText, result.valid ? "" : "tag-danger"],
  ];
  if (!result.valid && (result.slotCorrect === false || result.rotCorrect === false)) {
    tags.push([`Yuva: ${result.targetSlotName}`, "tag-danger"]);
    tags.push([`Gerçek: ${result.trueSlotName}`, "tag-danger"]);
    tags.push([`Açı: ${result.rotDeg}°`, "tag-danger"]);
  }
  if (!result.valid && result.blockerNames?.length) {
    tags.push([`Engelleyen: ${result.blockerNames.join(", ")}`, "tag-warn"]);
  }
  if (stepCount > 0 && result.valid) {
    if (result.sameGroup) tags.push(["Aynı alt-grup (+süreklilik)", "tag-good"]);
    if (result.sameAxis) tags.push(["Aynı eksen (+süreklilik)", "tag-good"]);
  }
  el.decisionTags.replaceChildren(
    ...tags.map(([txt, extraClass]) => {
      const span = document.createElement("span");
      span.className = extraClass ? `tag ${extraClass}` : "tag";
      span.textContent = txt;
      return span;
    })
  );

  el.candidateInfo.textContent = `${result.candidateCount} aday`;
  el.rankingList.replaceChildren(
    ...result.ranking.map(item => {
      const li = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = item.name;
      const score = document.createElement("span");
      score.className = "ranking-score";
      score.textContent = fmt.format(item.score);
      li.append(name, score);
      return li;
    })
  );
  el.rankingEmpty.hidden = true;
}

function appendHistory(result) {
  const li = document.createElement("li");
  li.dataset.valid = String(result.valid);
  li.title = result.reason || "";
  const left = document.createElement("span");
  left.textContent = `#${el.historyList.children.length + 1} · ${result.chosenName}`;
  const right = document.createElement("span");
  const stepSec = Number(result.stepDurationSec ?? 1.0);
  const dur = `+${secFmt.format(stepSec)} sn`;
  if (!result.valid && result.slotCorrect === false) {
    right.textContent = `YANLIŞ YUVA · ${result.targetSlotName} · ${result.rotDeg}° · ${dur}`;
  } else if (!result.valid && mode === "disassemble" && el.errorModeSelect.value === "misplace") {
    right.textContent = `ZORLA SÖKÜM · ${dur}`;
  } else {
    right.textContent = result.valid
      ? `${mode === "assemble" ? "Takıldı" : "Söküldü"} · ${dur}`
      : `YANLIŞ · ${dur}`;
  }
  li.append(left, right);
  el.historyList.prepend(li);
  el.historyCount.textContent = String(el.historyList.children.length);
  el.historyEmpty.hidden = true;
}

function recordRunRow(outcome) {
  if (runLogged || !currentScenario) return;
  runLogged = true;

  const modelText = activeModelInfo?.label || activePresetLabel;
  const scenarioText = `${currentScenario.title}`;
  const trainText = activeModelInfo?.elapsedMs !== null && activeModelInfo?.elapsedMs !== undefined
    ? `${secFmt.format(activeModelInfo.elapsedMs / 1000)} sn`
    : "Hazır (run1)";
  const testText = activeModelInfo?.test
    ? `${activeModelInfo.test.solved}/${activeModelInfo.test.count}`
    : "—";
  const errText = String(errorCount);
  const simText = `${secFmt.format(simTimeSec)} sn`;
  const contText = continuityDenom > 0
    ? `%${pct.format((continuityHits / continuityDenom) * 100)}`
    : "—";

  runsLog.unshift({
    modelText,
    scenarioText,
    trainText,
    testText,
    errText,
    simText,
    contText,
    outcome,
  });

  const tr = document.createElement("tr");
  const outcomeTone = outcome === "Tamamlandı" ? "ok" : "error";
  const cells = [
    [modelText, "", ""],
    [scenarioText, "", ""],
    [trainText, "", ""],
    [testText, "", ""],
    [errText, errorCount > 0 ? "error" : "success", ""],
    [simText, "", ""],
    [contText, "", ""],
    [outcome, "", outcomeTone],
  ];
  for (const [val, tone, outTone] of cells) {
    const td = document.createElement("td");
    td.textContent = val;
    if (tone) td.dataset.tone = tone;
    if (outTone) td.dataset.outcome = outTone;
    tr.append(td);
  }
  el.runsTableBody.prepend(tr);
  el.runsEmpty.hidden = true;
}

function renderLiveChart(history, archiveGen = null) {
  const svg = el.liveChartSvg;
  svg.replaceChildren();
  if (!Array.isArray(history) || !history.length) {
    el.liveChartEmpty.hidden = false;
    return;
  }
  el.liveChartEmpty.hidden = true;

  const NS = "http://www.w3.org/2000/svg";
  const W = 520;
  const H = 155;
  const padL = 34;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const maxGen = Math.max(1, history[history.length - 1].generation);

  const mapX = g => padL + (g / maxGen) * pw;
  const mapY = v => padT + (1 - Math.max(0, Math.min(1, v))) * ph;

  const mk = (tag, attrs) => {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    return node;
  };

  for (const yv of [0, 0.25, 0.5, 0.75, 1]) {
    const y = mapY(yv);
    svg.append(mk("line", {
      x1: padL, y1: y, x2: W - padR, y2: y,
      stroke: "rgba(255,255,255,0.08)", "stroke-width": 1,
    }));
    const lbl = mk("text", {
      x: padL - 5, y: y + 3,
      fill: "#98a4b8", "font-size": 9.5, "text-anchor": "end",
    });
    lbl.textContent = yv.toFixed(2).replace(".", ",");
    svg.append(lbl);
  }

  for (const frac of [0, 0.5, 1]) {
    const gx = Math.round(frac * maxGen);
    const x = mapX(gx);
    const lbl = mk("text", {
      x, y: H - 5,
      fill: "#98a4b8", "font-size": 9.5, "text-anchor": frac === 0 ? "start" : frac === 1 ? "end" : "middle",
    });
    lbl.textContent = `N${gx}`;
    svg.append(lbl);
  }

  const makePolyline = (key, color, width, dash = "") => {
    const pts = history.map(row => `${mapX(row.generation).toFixed(1)},${mapY(row[key]).toFixed(1)}`).join(" ");
    const attrs = {
      fill: "none",
      stroke: color,
      "stroke-width": width,
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
      points: pts,
    };
    if (dash) attrs["stroke-dasharray"] = dash;
    svg.append(mk("polyline", attrs));
  };

  makePolyline("bestSolved", "#34d399", 1.8, "4,3");
  makePolyline("meanFitness", "#60a5fa", 1.8);
  makePolyline("bestFitness", "#e5b772", 2.4);

  if (archiveGen !== null && archiveGen !== undefined) {
    const archRow = history.find(r => r.generation === archiveGen);
    if (archRow) {
      svg.append(mk("circle", {
        cx: mapX(archRow.generation).toFixed(1),
        cy: mapY(archRow.bestFitness).toFixed(1),
        r: 4.2,
        fill: "#f6c675",
        stroke: "#0f131b",
        "stroke-width": 1.5,
      }));
    }
  }
}

function populateSnapshots(snapshots, selectedGen) {
  if (!Array.isArray(snapshots) || !snapshots.length) {
    el.snapshotSelect.replaceChildren(new Option("Önce canlı eğitim çalıştır…", ""));
    el.snapshotSelect.disabled = true;
    return;
  }
  const opts = snapshots.map(snap => {
    const tag = snap.isArchive ? " · En İyi Arşiv" : "";
    const text = `Nesil ${snap.generation}${tag} (Uygunluk ${fmt.format(snap.trainFitness)} · Çözüm %${pct.format(snap.trainSolved * 100)})`;
    return new Option(text, String(snap.generation));
  });
  el.snapshotSelect.replaceChildren(...opts);
  if (selectedGen !== null && selectedGen !== undefined) {
    el.snapshotSelect.value = String(selectedGen);
  }
  el.snapshotSelect.disabled = false;
}

async function doStep() {
  if (busy || trainingBusy || stopped || !currentScenario) return;
  busy = true;
  updateControls();
  setStatus("Puanlanıyor…");
  try {
    const errorMode = el.errorModeSelect.value;
    const res = await api("/api/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        active: activeMask,
        mounted: mountedMask,
        mode,
        lastPart,
        errorMode,
        failedCandidates,
        slotAssignments,
        decisionNoise: Number(el.noiseSlider.value),
      }),
    });
    if (res.chosen === undefined) {
      stopped = true;
      pauseAuto();
      recordRunRow(errorCount === 0 ? "Tamamlandı" : `Hatalı (${errorCount} hata)`);
      setStatus(errorCount === 0 ? "Tamamlandı" : `Hatalı tamamlandı (${errorCount} hata)`, errorCount === 0 ? "success" : "error");
      return;
    }

    showDecision(res);
    setStatus(res.valid ? "Hareket ediyor" : "Geçersiz seçim (çakışma)", res.valid ? "" : "error");
    selectedPartId = res.chosen;
    renderPartTooltip(selectedPartId);
    await scene?.play(res.chosen, mode === "assemble", res.valid, {
      blockerIds: res.blockerIds ?? [],
      stepDurationSec: res.stepDurationSec ?? 1.0,
      speedMultiplier: Number(el.speedSlider.value),
      targetSlotId: res.targetSlotId ?? res.chosen,
      rotDeg: res.rotDeg ?? 0,
      keepMisplaced: errorMode === "misplace",
    });

    const stepSec = Number(res.stepDurationSec ?? 1.0);
    simTimeSec += stepSec;
    if (Array.isArray(res.slotAssignments)) {
      slotAssignments = res.slotAssignments;
    }

    if (res.valid) {
      failedCandidates = [];
      if (lastPart !== null) {
        continuityDenom += 1;
        continuityHits += (res.sameGroup ? 0.5 : 0) + (res.sameAxis ? 0.5 : 0);
      }
      mountedMask = res.mounted;
      lastPart = res.chosen;
      stepCount += 1;

      if (res.done) {
        stopped = true;
        pauseAuto();
        recordRunRow(errorCount === 0 ? "Tamamlandı" : `Hatalı (${errorCount} hata)`);
      }
      setStatus(
        res.done
          ? (errorCount === 0 ? "Tamamlandı" : `Hatalı tamamlandı (${errorCount} hata)`)
          : "Hamle uygulandı",
        res.done ? (errorCount === 0 ? "success" : "error") : ""
      );
    } else if (errorMode === "misplace") {
      errorCount += 1;
      failedCandidates = [];
      mountedMask = res.mounted;
      lastPart = res.chosen;
      stepCount += 1;

      if (res.done) {
        stopped = true;
        pauseAuto();
        recordRunRow(`Hatalı (${errorCount} hata)`);
      }
      setStatus(
        res.done
          ? `Hatalı tamamlandı (${errorCount} hata)`
          : (mode === "assemble" ? "Yanlış yuvaya takıldı" : "Zorla söküldü"),
        "error"
      );
    } else {
      errorCount += 1;
      if (!failedCandidates.includes(res.chosen)) {
        failedCandidates.push(res.chosen);
      }
      const stopNow =
        errorMode === "stop" ||
        failedCandidates.length >= res.candidateCount;
      if (stopNow) {
        stopped = true;
        pauseAuto();
        recordRunRow("Hatada durdu");
        setStatus("Hatada durdu", "error");
      } else {
        setStatus("Yanlış girişim — sıradaki aday deneniyor", "error");
      }
    }

    renderPartsGrid();
    appendHistory(res);
  } catch (err) {
    pauseAuto();
    setStatus("Bağlantı hatası", "error");
    el.decisionDetail.textContent = err.message;
  } finally {
    busy = false;
    updateControls();
    if (auto && !stopped && !trainingBusy) {
      const delay = Math.max(90, Math.round(220 / Math.max(0.25, Number(el.speedSlider.value))));
      timer = window.setTimeout(doStep, delay);
    }
  }
}

function buildGlbMapperUI(nodes, suggestedMapping) {
  const rows = parts.map((part, idx) => {
    const row = document.createElement("div");
    row.className = "glb-map-row";

    const label = document.createElement("label");
    const selectId = `glbMapSelect_${idx}`;
    label.htmlFor = selectId;
    label.textContent = `${idx + 1}. ${part.name}`;
    label.title = `${part.name} (${part.enName || part.key})`;

    const select = document.createElement("select");
    select.id = selectId;
    select.dataset.partId = String(idx);
    select.append(
      new Option("— Gizle (Eşlenmedi) —", ""),
      new Option("Varsayılan 3B Parça", "__default__")
    );
    for (const node of nodes) {
      select.append(new Option(node.name, String(node.index)));
    }

    const suggested = suggestedMapping?.[idx];
    select.value = suggested !== null && suggested !== undefined ? String(suggested) : "";

    row.append(label, select);
    return row;
  });
  el.glbMappingGrid.replaceChildren(...rows);
}

function collectGlbMapping() {
  const mapping = {};
  for (const select of el.glbMappingGrid.querySelectorAll("select[data-part-id]")) {
    const partId = Number(select.dataset.partId);
    const val = select.value;
    if (val === "") mapping[partId] = null;
    else if (val === "__default__") mapping[partId] = "__default__";
    else mapping[partId] = Number(val);
  }
  return mapping;
}

el.btnAssemble.addEventListener("click", () => {
  if (mode !== "assemble") {
    mode = "assemble";
    loadScenario(true);
  }
});
el.btnDisassemble.addEventListener("click", () => {
  if (mode !== "disassemble") {
    mode = "disassemble";
    loadScenario(true);
  }
});
el.scenarioSelect.addEventListener("change", () => loadScenario(false));
el.btnRestart.addEventListener("click", () => loadScenario(false));
el.btnNext.addEventListener("click", doStep);
el.btnAuto.addEventListener("click", () => {
  if (auto) pauseAuto();
  else {
    auto = true;
    doStep();
  }
});
el.btnViewReset.addEventListener("click", () => scene?.resetView());
el.btnXray.addEventListener("click", () => {
  const next = el.btnXray.getAttribute("aria-pressed") !== "true";
  el.btnXray.setAttribute("aria-pressed", String(next));
  scene?.setXray(next);
});

el.speedSlider.addEventListener("input", updateSliderLabels);
el.noiseSlider.addEventListener("input", updateSliderLabels);
el.paramProgressWeight.addEventListener("input", updateSliderLabels);

for (const [btnId, presetKey] of [
  ["presetIdeal", "ideal"],
  ["presetNoElite", "noElite"],
  ["presetUndertrained", "undertrained"],
  ["presetHighMut", "highMut"],
]) {
  el[btnId].addEventListener("click", () => {
    if (trainingBusy || busy) return;
    const cfg = PRESETS[presetKey];
    activePresetLabel = cfg.label;
    fillParamForm(cfg);
    markPresetButton(btnId);
    setTrainStatus(`"${cfg.label}" ön ayarı dolduruldu — eğitmek için düğmeye bas.`);
  });
}

el.presetSaved.addEventListener("click", async () => {
  if (trainingBusy || busy) return;
  pauseAuto();
  trainingBusy = true;
  updateControls();
  setTrainStatus("Kayıtlı model yükleniyor…");
  try {
    const data = await api("/api/select-model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: "checkpoint" }),
    });
    activePresetLabel = "Kayıtlı Model (run1)";
    markPresetButton("presetSaved");
    fillParamForm({ ...PRESETS.ideal, seed: data.model.seed });
    applyModelHeaderAndMetrics(data.model, data.summary);
    el.statTrainTime.textContent = "—";
    el.statTrainEvals.textContent = "—";
    el.statFirstPerfect.textContent = "—";
    populateSnapshots(data.model.snapshots, null);
    setTrainStatus("Kayıtlı model (run1) aktif", "success");
    loadScenario(false);
  } catch (err) {
    setTrainStatus(err.message || "Model seçilemedi.", "error");
  } finally {
    trainingBusy = false;
    updateControls();
  }
});

el.btnTrainLive.addEventListener("click", async () => {
  if (trainingBusy || busy) return;
  pauseAuto();
  trainingBusy = true;
  updateControls();
  setStatus("Canlı GA eğitiliyor…");
  setTrainStatus("Canlı GA eğitiliyor…");
  try {
    const payload = readParamForm();
    const data = await api("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    applyModelHeaderAndMetrics(data.model, data.summary);
    el.statTrainTime.textContent = `${secFmt.format((data.elapsedMs ?? 0) / 1000)} sn`;
    el.statTrainEvals.textContent = intFmt.format(data.totalEvals ?? 0);
    el.statFirstPerfect.textContent =
      data.firstPerfectGen !== null && data.firstPerfectGen !== undefined
        ? `Nesil ${data.firstPerfectGen}`
        : "Ulaşamadı";
    el.statLiveTest.textContent = `${data.test.solved}/${data.test.count} (%${pct.format(data.test.completion_rate * 100)})`;

    renderLiveChart(data.history, data.archiveGeneration);
    populateSnapshots(data.snapshots, data.archiveGeneration);
    setTrainStatus(`Canlı eğitim tamamlandı (Arşiv: N${data.archiveGeneration})`, "success");
    loadScenario(false);
  } catch (err) {
    setStatus("Eğitim hatası", "error");
    setTrainStatus(err.message || "Canlı eğitim başarısız.", "error");
  } finally {
    trainingBusy = false;
    updateControls();
  }
});

el.snapshotSelect.addEventListener("change", async () => {
  const val = el.snapshotSelect.value;
  if (!val || trainingBusy || busy) return;
  pauseAuto();
  trainingBusy = true;
  updateControls();
  setTrainStatus(`Nesil ${val} anlık görüntüsü yükleniyor…`);
  try {
    const data = await api("/api/select-model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: "snapshot", generation: Number(val) }),
    });
    applyModelHeaderAndMetrics(data.model, data.summary);
    setTrainStatus(`Nesil ${val} anlık görüntüsü aktif`, "success");
    loadScenario(false);
  } catch (err) {
    setTrainStatus(err.message || "Anlık görüntü yüklenemedi.", "error");
  } finally {
    trainingBusy = false;
    updateControls();
  }
});

el.btnClearRuns.addEventListener("click", () => {
  runsLog = [];
  el.runsTableBody.replaceChildren();
  el.runsEmpty.hidden = false;
});

el.btnLoadGlb.addEventListener("click", () => {
  if (busy || trainingBusy || !scene) return;
  el.glbInput.click();
});

el.glbInput.addEventListener("change", async () => {
  const file = el.glbInput.files?.[0];
  if (!file || !scene) return;
  pauseAuto();
  try {
    setGlbNotice(`"${file.name}" yükleniyor…`);
    el.glbMapperPanel.hidden = false;
    const res = await scene.loadExternalGlb(file);
    buildGlbMapperUI(res.nodes, res.suggestedMapping);
    el.btnDefaultModel.hidden = false;

    const autoCount = Object.values(res.suggestedMapping).filter(v => v !== null).length;
    if (autoCount > 0) {
      const applied = scene.applyExternalMapping(res.suggestedMapping);
      scene.syncState(activeMask, mountedMask, slotAssignments);
      setGlbNotice(
        `"${res.fileName}" yüklendi (${res.nodes.length} düğüm). ${applied.mappedCount}/${applied.total} parça otomatik eşlendi; istersen düzenleyip uygula.`,
        "success"
      );
    } else {
      setGlbNotice(
        `"${res.fileName}" yüklendi (${res.nodes.length} düğüm). Aşağıdan 17 GA parçasını eşleştirip “Eşleştirmeyi Uygula”ya bas.`
      );
    }
  } catch (err) {
    setGlbNotice(err.message || "GLB dosyası yüklenemedi.", "error");
    el.glbMapperPanel.hidden = false;
  } finally {
    el.glbInput.value = "";
  }
});

el.btnApplyGlb.addEventListener("click", () => {
  if (!scene || busy || trainingBusy) return;
  const mapping = collectGlbMapping();
  const applied = scene.applyExternalMapping(mapping);
  scene.syncState(activeMask, mountedMask, slotAssignments);
  setGlbNotice(
    `Eşleştirme uygulandı: ${applied.mappedCount}/${applied.total} parça aktif (eşlenmeyenler gizlendi).`,
    "success"
  );
});

el.btnCloseGlbMapper.addEventListener("click", () => {
  el.glbMapperPanel.hidden = true;
});

el.btnDefaultModel.addEventListener("click", () => {
  if (!scene || busy || trainingBusy) return;
  scene.restoreDefaultModel();
  scene.syncState(activeMask, mountedMask, slotAssignments);
  el.glbMapperPanel.hidden = true;
  el.btnDefaultModel.hidden = true;
  el.glbMappingGrid.replaceChildren();
  setGlbNotice("");
});

updateSliderLabels();
markPresetButton("presetSaved");

try {
  const initData = await api("/api/init");
  parts = initData.parts;
  scenarios = initData.scenarios;
  el.scenarioSelect.replaceChildren(
    ...scenarios.map(s => new Option(s.title, String(s.id)))
  );
  fillParamForm({ ...PRESETS.ideal, seed: initData.model.seed });
  applyModelHeaderAndMetrics(initData.model, initData.summary);
  el.liveBadge.textContent = "Canlı model bağlı";
  el.footerMeta.textContent = `Özellikler: ${initData.model.features.join(", ")}`;

  try {
    scene = new CanikScene(el.sceneCanvas, parts, {
      onPartClick: partId => handlePartSelect(partId, false),
    });
    setStatus("3B GLB yükleniyor…");
    await scene.loadBuiltInGlb("./assets/CANiK_TTI_Combat.glb");
  } catch (sceneErr) {
    el.sceneError.textContent = sceneErr?.message
      ? `3B sahne yüklenemedi: ${sceneErr.message} Canlı karar paneli çalışmaya devam eder.`
      : "3B sahne için WebGL 2 destekli bir tarayıcı gerekiyor. Canlı karar paneli çalışmaya devam eder.";
    el.sceneError.hidden = false;
  }

  loadScenario(false);
} catch (err) {
  el.liveBadge.textContent = "Bağlantı yok";
  setStatus("Model yüklenemedi", "error");
  el.decisionDetail.textContent = err.message;
}

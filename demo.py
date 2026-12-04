"""Canik TTI Combat 3B montaj/demontaj canlı model çıkarım ve eğitim sunucusu."""
from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from threading import Lock, Timer
from urllib.parse import urlsplit
import webbrowser

import numpy as np

from assembly import (
    AXIS_ID,
    FEATURE_NAMES,
    GROUP_ID,
    NUM_PARTS,
    PARTS,
    Scenario,
    blocker_ids,
    invalid_reason,
    make_splits,
    part_metadata,
    prepare,
)
from train import (
    GENOME_SIZE,
    HERE,
    evaluate_policy,
    policy_parameters,
    policy_scores,
    train_live_run,
)


def _clamp_int(payload: dict, key: str, lo: int, hi: int, default: int) -> int:
    if key not in payload or payload[key] is None:
        return default
    val = payload[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"'{key}' tam sayı olmalıdır.")
    return max(lo, min(hi, int(round(val))))


def _clamp_float(payload: dict, key: str, lo: float, hi: float, default: float) -> float:
    if key not in payload or payload[key] is None:
        return default
    val = payload[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"'{key}' sayı olmalıdır.")
    return max(lo, min(hi, float(val)))


def _check_float_range(val, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"'{name}' geçerli bir sayı olmalıdır.")
    fval = float(val)
    if not lo <= fval <= hi:
        raise ValueError(f"'{name}' [{lo}, {hi}] aralığında olmalıdır.")
    return fval


class LiveAssemblyModel:
    def __init__(self, checkpoint_path=None):
        self._lock = Lock()
        path = checkpoint_path or (HERE / "run1" / "canik_model.npz")
        with np.load(path, allow_pickle=False) as saved:
            weights = saved["weights"]
            if (
                list(saved["features"]) != list(FEATURE_NAMES)
                or weights.shape != (GENOME_SIZE,)
                or not np.isfinite(weights).all()
            ):
                raise ValueError("Model ağırlıkları ortam özellik şemasıyla uyuşmuyor.")
            self.seed = int(saved["seed"])
            self.generation = int(saved["archive_generation"])
            self.split_sizes = saved["split_sizes"].tolist()
            self.split_seed = int(saved["split_seed"])

        train_sc, val_sc, test_sc = make_splits(self.split_sizes, seed=self.split_seed)
        self.train_batch = prepare(train_sc)
        self.val_batch = prepare(val_sc)
        self.test_batch = prepare(test_sc)
        self.showcase_labels = [s.label for s in test_sc[:4]]
        self.scenarios = test_sc

        self.default_weights = weights.copy()
        self.default_seed = self.seed
        self.default_generation = self.generation
        self._set_weights(weights)

        results_file = HERE / "run1" / "results.json"
        self.summary = None
        if results_file.exists():
            raw = json.loads(results_file.read_text(encoding="utf-8"))
            self.summary = {
                "selectedTest": raw.get("selected_test"),
                "eliteVsNone": raw.get("summary"),
                "baselines": raw.get("baselines"),
            }

        self.default_test = (
            self.summary["selectedTest"]
            if self.summary and self.summary.get("selectedTest")
            else evaluate_policy(self.test_batch, weights, self.showcase_labels)
        )
        self.active_source = "checkpoint"
        self.active_label = f"Kayıtlı Model (run1 · T{self.seed}/N{self.generation})"
        self.active_params = {
            "population": 64,
            "generations": 75,
            "elitism": 2,
            "mutationProb": 0.18,
            "mutationStd": 0.35,
            "crossoverProb": 0.50,
            "tournamentSize": 3,
            "progressWeight": 0.85,
            "seed": self.seed,
        }
        self.active_train_ms = None
        self.active_test = self.default_test
        self.live_snapshots: dict[int, dict] = {}
        self.live_history: list[dict] = []
        self.live_meta: dict | None = None
        self._noise_rng = np.random.default_rng()

    def _set_weights(self, weights: np.ndarray) -> None:
        self.parameters = {
            mode: policy_parameters(weights[None], np.array([direction], dtype=np.int8))
            for mode, direction in (("assemble", 1), ("disassemble", -1))
        }

    def _snapshot_summaries(self) -> list[dict]:
        return [
            {
                "generation": int(s["generation"]),
                "trainFitness": float(s["trainFitness"]),
                "trainSolved": float(s["trainSolved"]),
                "isArchive": bool(s["isArchive"]),
            }
            for s in sorted(self.live_snapshots.values(), key=lambda x: x["generation"])
        ]

    def model_info(self) -> dict:
        return {
            "source": self.active_source,
            "label": self.active_label,
            "seed": self.seed,
            "generation": self.generation,
            "genomeSize": GENOME_SIZE,
            "features": list(FEATURE_NAMES),
            "params": dict(self.active_params),
            "elapsedMs": self.active_train_ms,
            "test": self.active_test,
            "snapshots": self._snapshot_summaries(),
        }

    def scenario_list(self) -> list[dict]:
        items = []
        for idx, sc in enumerate(self.scenarios[:24], start=1):
            n_active = int(sc.active.sum())
            n_init = int(sc.initial.sum())
            if sc.label:
                title = sc.label
            else:
                dir_tr = "Montaj" if sc.mode == "assemble" else "Demontaj"
                title = f"Test #{idx:02d} · {n_active} parça · Başlangıç {n_init}/{n_active} · {dir_tr}"
            items.append({
                "id": idx,
                "title": title,
                "mode": sc.mode,
                "active": [bool(v) for v in sc.active],
                "initial": [bool(v) for v in sc.initial],
                "activeCount": n_active,
                "initialMounted": n_init,
            })
        return items

    def train_live(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Eğitim parametreleri nesne olmalıdır.")

        population = _clamp_int(payload, "population", 8, 128, 64)
        generations = _clamp_int(payload, "generations", 1, 120, 75)
        elitism = _clamp_int(payload, "elitism", 0, min(10, population - 1), 2)
        mutation_prob = _clamp_float(payload, "mutationProb", 0.0, 1.0, 0.18)
        mutation_std = _clamp_float(payload, "mutationStd", 0.0, 1.5, 0.35)
        crossover_prob = _clamp_float(payload, "crossoverProb", 0.0, 1.0, 0.50)
        tournament_size = _clamp_int(payload, "tournamentSize", 2, min(8, population), 3)
        progress_weight = _clamp_float(payload, "progressWeight", 0.0, 1.0, 0.85)
        seed = _clamp_int(payload, "seed", 0, 999999, 33)

        custom_label = payload.get("label")
        if custom_label is not None:
            if not isinstance(custom_label, str):
                raise ValueError("'label' metin olmalıdır.")
            custom_label = custom_label.strip()[:80] or None

        params_dict = {
            "population": population,
            "generations": generations,
            "elitism": elitism,
            "mutationProb": mutation_prob,
            "mutationStd": mutation_std,
            "crossoverProb": crossover_prob,
            "tournamentSize": tournament_size,
            "progressWeight": progress_weight,
            "seed": seed,
        }

        res = train_live_run(
            self.train_batch,
            self.val_batch,
            self.test_batch,
            self.showcase_labels,
            population=population,
            generations=generations,
            elitism=elitism,
            mutation_prob=mutation_prob,
            mutation_std=mutation_std,
            crossover_prob=crossover_prob,
            tournament_size=tournament_size,
            progress_weight=progress_weight,
            seed=seed,
        )

        with self._lock:
            self._set_weights(res["weights"])
            self.seed = seed
            self.generation = int(res["archiveGeneration"])
            self.active_source = "live"
            self.active_label = custom_label or f"Canlı Eğitim (T{seed}/N{self.generation})"
            self.active_params = params_dict
            self.active_train_ms = res["elapsedMs"]
            self.active_test = res["test"]
            self.live_snapshots = res["snapshots"]
            self.live_history = res["history"]
            self.live_meta = {
                "params": dict(params_dict),
                "seed": seed,
                "elapsedMs": res["elapsedMs"],
                "totalEvals": res["totalEvals"],
                "archiveGeneration": res["archiveGeneration"],
                "firstPerfectGen": res["firstPerfectGen"],
                "firstPerfectEvals": res["firstPerfectEvals"],
            }
            info = self.model_info()

        return {
            "model": info,
            "params": params_dict,
            "elapsedMs": res["elapsedMs"],
            "totalEvals": res["totalEvals"],
            "archiveGeneration": res["archiveGeneration"],
            "firstPerfectGen": res["firstPerfectGen"],
            "firstPerfectEvals": res["firstPerfectEvals"],
            "history": res["history"],
            "snapshots": info["snapshots"],
            "validation": res["validation"],
            "test": res["test"],
            "summary": {
                "selectedTest": res["test"],
                "baselines": self.summary.get("baselines") if self.summary else None,
            },
        }

    def select_model(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Model seçim isteği geçersiz.")
        source = payload.get("source")
        with self._lock:
            if source == "checkpoint":
                self._set_weights(self.default_weights)
                self.seed = self.default_seed
                self.generation = self.default_generation
                self.active_source = "checkpoint"
                self.active_label = f"Kayıtlı Model (run1 · T{self.default_seed}/N{self.default_generation})"
                self.active_params = {
                    "population": 64,
                    "generations": 75,
                    "elitism": 2,
                    "mutationProb": 0.18,
                    "mutationStd": 0.35,
                    "crossoverProb": 0.50,
                    "tournamentSize": 3,
                    "progressWeight": 0.85,
                    "seed": self.default_seed,
                }
                self.active_train_ms = None
                self.active_test = self.default_test
            elif source == "snapshot":
                raw_gen = payload.get("generation")
                if isinstance(raw_gen, bool) or not isinstance(raw_gen, int):
                    raise ValueError("Geçerli bir nesil (generation) numarası gereklidir.")
                if raw_gen not in self.live_snapshots:
                    raise ValueError(f"{raw_gen}. nesil anlık görüntüsü bulunamadı.")
                snap = self.live_snapshots[raw_gen]
                pw = (
                    self.live_meta["params"]["progressWeight"]
                    if self.live_meta and "params" in self.live_meta
                    else 0.85
                )
                if "test" not in snap:
                    snap["test"] = evaluate_policy(
                        self.test_batch, snap["weights"], self.showcase_labels, progress_weight=pw
                    )
                self._set_weights(snap["weights"])
                if self.live_meta:
                    self.seed = int(self.live_meta["seed"])
                    self.active_params = dict(self.live_meta["params"])
                    self.active_train_ms = self.live_meta["elapsedMs"]
                self.generation = raw_gen
                self.active_source = "snapshot"
                self.active_label = f"Canlı Anlık Görüntü (T{self.seed}/N{raw_gen})"
                self.active_test = snap["test"]
            else:
                raise ValueError("Model kaynağı 'checkpoint' veya 'snapshot' olmalıdır.")

            info = self.model_info()
            selected_test = self.active_test

        return {
            "model": info,
            "summary": {
                "selectedTest": selected_test,
                "baselines": self.summary.get("baselines") if self.summary else None,
            },
        }

    def step(
        self,
        active: list[bool],
        mounted: list[bool],
        mode: str,
        last_part: int | None,
        *,
        error_mode: str = "stop",
        failed_candidates: list[int] | None = None,
        slot_assignments: list[int | None] | None = None,
        decision_noise: float = 0.0,
        base_step_sec: float = 1.0,
        axis_switch_penalty_sec: float = 0.8,
        error_penalty_sec: float = 2.2,
    ):
        if mode not in ("assemble", "disassemble"):
            raise ValueError("Görev yönü geçersiz.")
        if (
            not isinstance(active, list) or len(active) != NUM_PARTS or any(type(v) is not bool for v in active)
            or not isinstance(mounted, list) or len(mounted) != NUM_PARTS or any(type(v) is not bool for v in mounted)
        ):
            raise ValueError("Parça durum dizileri geçersiz.")
        if last_part is not None and (type(last_part) is not int or not 0 <= last_part < NUM_PARTS):
            raise ValueError("Önceki parça indeksi geçersiz.")
        if error_mode not in ("stop", "retry", "misplace"):
            raise ValueError("Hata modu 'stop', 'retry' veya 'misplace' olmalıdır.")

        if slot_assignments is None:
            next_slots: list[int | None] = [i if mounted[i] else None for i in range(NUM_PARTS)]
        else:
            if not isinstance(slot_assignments, list) or len(slot_assignments) != NUM_PARTS:
                raise ValueError("slotAssignments uzunluğu geçersiz.")
            for v in slot_assignments:
                if v is not None and (type(v) is not int or not 0 <= v < NUM_PARTS):
                    raise ValueError("slotAssignments geçersiz yuva indeksi içeriyor.")
            next_slots = list(slot_assignments)

        decision_noise = _check_float_range(decision_noise, "decisionNoise", 0.0, 1.5)
        base_step_sec = _check_float_range(base_step_sec, "baseStepSec", 0.1, 5.0)
        axis_switch_penalty_sec = _check_float_range(axis_switch_penalty_sec, "axisSwitchPenaltySec", 0.0, 5.0)
        error_penalty_sec = _check_float_range(error_penalty_sec, "errorPenaltySec", 0.0, 10.0)

        if failed_candidates is not None:
            if not isinstance(failed_candidates, list) or any(
                type(v) is not int or not 0 <= v < NUM_PARTS for v in failed_candidates
            ):
                raise ValueError("failedCandidates geçersiz parça indeksi içeriyor.")

        active_arr = np.array(active, dtype=bool)
        mounted_arr = np.array(mounted, dtype=bool)
        batch = prepare([Scenario(active_arr, mounted_arr, mode)])
        state = batch.initial[None, :, :]
        candidates = np.flatnonzero(batch.candidates(state)[0, 0])
        if not len(candidates):
            return {"done": True, "mounted": mounted, "slotAssignments": next_slots}

        lp = np.array([[-1 if last_part is None else last_part]], dtype=np.int16)
        feats = batch.features(state, lp)

        with self._lock:
            scores = policy_scores(feats, self.parameters[mode])[0, 0]
            if decision_noise > 0.0:
                scores = scores + self._noise_rng.normal(0.0, decision_noise, size=scores.shape)

        pool = candidates
        if error_mode == "retry" and failed_candidates:
            failed_set = set(failed_candidates)
            selectable = np.array(
                [c for c in candidates if int(c) not in failed_set],
                dtype=candidates.dtype,
            )
            if len(selectable):
                pool = selectable

        ranked = pool[np.argsort(-scores[pool], kind="stable")]
        picked = int(ranked[0])
        legal_mask = batch.legal(state)[0, 0]
        legal_ok = bool(legal_mask[picked])

        next_mounted = mounted.copy()
        same_group = bool(last_part is not None and GROUP_ID[picked] == GROUP_ID[last_part])
        same_axis = bool(last_part is not None and AXIS_ID[picked] == AXIS_ID[last_part])
        switch_sec = (
            0.0
            if last_part is None
            else (
                (0.0 if same_group else 0.5 * axis_switch_penalty_sec)
                + (0.0 if same_axis else 0.5 * axis_switch_penalty_sec)
            )
        )

        if error_mode == "misplace":
            if mode == "assemble":
                occupied_slots = {s for s in next_slots if s is not None}
                own_slot_free = picked not in occupied_slots
                if legal_ok and own_slot_free:
                    valid = True
                    target_slot_id = picked
                    rot_deg = 0
                    slot_correct = True
                    rot_correct = True
                    next_mounted[picked] = True
                    next_slots[picked] = picked
                    done = len(candidates) == 1
                    b_ids = []
                    b_names = []
                    reason = None
                    base = base_step_sec
                    twist_sec = 0.45 if PARTS[picked].twist else 0.0
                    error_sec = 0.0
                else:
                    free_slots = [i for i in range(NUM_PARTS) if active[i] and i not in occupied_slots]
                    wrong_free = [s for s in free_slots if s != picked]
                    if wrong_free:
                        target_slot_id = min(wrong_free, key=lambda s: (-float(scores[s]), s))
                    else:
                        target_slot_id = free_slots[0] if free_slots else picked

                    if not legal_ok:
                        best_legal = float(scores[legal_mask].max()) if np.any(legal_mask) else float(scores[picked])
                        gap = abs(float(scores[picked]) - best_legal)
                        if target_slot_id == picked:
                            rot_deg = 180
                        else:
                            rot_deg = 180 if (gap >= 0.15 or (picked + target_slot_id) % 2 == 0) else 90
                    else:
                        rot_deg = 90 if target_slot_id != picked else 0

                    b_ids = [] if legal_ok else blocker_ids(active_arr, mounted_arr, mode, picked)
                    b_names = [PARTS[j].name for j in b_ids]

                    rot_txt = f"{rot_deg}° ters" if rot_deg == 180 else (f"{rot_deg}° eğik" if rot_deg == 90 else "düz")
                    if not legal_ok:
                        detail = f"Eksik önkoşul: {', '.join(b_names)}" if b_names else "Öncelik sırası ihlali"
                    else:
                        occupant_idx = next((j for j, s in enumerate(next_slots) if s == picked), None)
                        occupant = PARTS[occupant_idx].name if occupant_idx is not None else "başka bir parça"
                        detail = f"Kendi yuvası ({PARTS[picked].slot_name}) zaten {occupant} ile dolu"
                    reason = f"YANLIŞ YUVA: {PARTS[picked].name} → {PARTS[target_slot_id].slot_name} üzerine {rot_txt} takıldı! ({detail})"

                    valid = False
                    slot_correct = target_slot_id == picked
                    rot_correct = rot_deg == 0
                    next_mounted[picked] = True
                    next_slots[picked] = target_slot_id
                    done = len(candidates) == 1
                    base = base_step_sec
                    twist_sec = 0.0
                    error_sec = error_penalty_sec
            else:
                # mode == "disassemble" and error_mode == "misplace"
                target_slot_id = next_slots[picked] if next_slots[picked] is not None else picked
                rot_deg = 0
                slot_correct = target_slot_id == picked
                rot_correct = legal_ok
                next_mounted[picked] = False
                next_slots[picked] = None
                done = len(candidates) == 1
                if legal_ok:
                    valid = True
                    b_ids = []
                    b_names = []
                    reason = None
                    base = base_step_sec
                    twist_sec = 0.45 if PARTS[picked].twist else 0.0
                    error_sec = 0.0
                else:
                    valid = False
                    b_ids = blocker_ids(active_arr, mounted_arr, mode, picked)
                    b_names = [PARTS[j].name for j in b_ids]
                    reason = f"ZORLA SÖKÜM: {PARTS[picked].name}, engelleyen parça(lar) ({', '.join(b_names)}) takılıyken zorla çıkarıldı!"
                    base = base_step_sec
                    twist_sec = 0.0
                    error_sec = error_penalty_sec
        else:
            valid = legal_ok
            target_slot_id = picked
            rot_deg = 0
            slot_correct = valid
            rot_correct = valid
            if valid:
                next_mounted[picked] = mode == "assemble"
                next_slots[picked] = picked if mode == "assemble" else None
            done = valid and len(candidates) == 1
            b_ids = [] if valid else blocker_ids(active_arr, mounted_arr, mode, picked)
            b_names = [PARTS[j].name for j in b_ids]
            reason = None if valid else invalid_reason(active_arr, mounted_arr, mode, picked)

            if valid:
                base = base_step_sec
                twist_sec = 0.45 if PARTS[picked].twist else 0.0
                error_sec = 0.0
            else:
                base = base_step_sec * 0.5
                twist_sec = 0.0
                switch_sec = 0.0
                error_sec = error_penalty_sec

        step_duration_sec = round(float(base + twist_sec + switch_sec + error_sec), 2)

        return {
            "chosen": picked,
            "chosenName": PARTS[picked].name,
            "chosenAxis": PARTS[picked].axis,
            "chosenGroup": PARTS[picked].group,
            "valid": valid,
            "done": done,
            "reason": reason,
            "blockerIds": b_ids,
            "blockerNames": b_names,
            "targetSlotId": int(target_slot_id),
            "targetSlotName": PARTS[target_slot_id].slot_name,
            "trueSlotName": PARTS[picked].slot_name,
            "rotDeg": int(rot_deg),
            "slotCorrect": bool(slot_correct),
            "rotCorrect": bool(rot_correct),
            "slotAssignments": next_slots,
            "sameGroup": same_group,
            "sameAxis": same_axis,
            "stepDurationSec": step_duration_sec,
            "durationBreakdown": {
                "base": round(float(base), 2),
                "twist": round(float(twist_sec), 2),
                "axisSwitch": round(float(switch_sec), 2),
                "error": round(float(error_sec), 2),
            },
            "candidateCount": int(len(candidates)),
            "legalCount": int(legal_mask.sum()),
            "ranking": [
                {
                    "id": int(pid),
                    "name": PARTS[int(pid)].name,
                    "score": float(scores[int(pid)]),
                    "legal": bool(legal_mask[int(pid)]),
                }
                for pid in ranked[:6]
            ],
            "mounted": next_mounted,
        }


class Handler(SimpleHTTPRequestHandler):
    timeout = 10

    def __init__(self, *args, model: LiveAssemblyModel, **kwargs):
        self.model = model
        super().__init__(*args, directory=str(HERE / "web"), **kwargs)

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".glb": "model/gltf-binary",
    }

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False

        hosts = self.headers.get_all("Host", [])
        port = self.server.server_port
        allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            allowed_hosts.update(("127.0.0.1", "localhost"))
        if len(hosts) != 1 or hosts[0].lower() not in allowed_hosts:
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid Host header")
            return False

        origins = self.headers.get_all("Origin", [])
        if origins and origins != [f"http://{hosts[0].lower()}"]:
            self.send_error(HTTPStatus.FORBIDDEN, "Origin not allowed")
            return False
        if not self.path.startswith("/"):
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid request target")
            return False
        return True

    def send_json(self, value, status=HTTPStatus.OK):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get_all("Transfer-Encoding") or len(lengths) != 1:
            raise ValueError("Geçersiz istek gövdesi.")
        raw_length = lengths[0]
        if not raw_length.isascii() or not raw_length.isdecimal():
            raise ValueError("İstek boyutu geçersiz.")
        length = int(raw_length)
        if not 0 < length <= 65536:
            raise ValueError("İstek boyutu geçersiz.")
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError("İstek gövdesi eksik.")
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise ValueError("İstek gövdesi bir JSON nesnesi olmalı.")
        return payload

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/init":
            with self.model._lock:
                model_data = self.model.model_info()
                summary_data = {
                    "selectedTest": self.model.active_test,
                    "eliteVsNone": self.model.summary.get("eliteVsNone") if self.model.summary else None,
                    "baselines": self.model.summary.get("baselines") if self.model.summary else None,
                }
            self.send_json({
                "model": model_data,
                "parts": part_metadata(),
                "scenarios": self.model.scenario_list(),
                "summary": summary_data,
            })
        elif path.startswith("/api/"):
            self.send_json({"error": "Uç nokta bulunamadı."}, HTTPStatus.NOT_FOUND)
        else:
            super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        content_types = self.headers.get_all("Content-Type", [])
        if len(content_types) != 1 or self.headers.get_content_type() != "application/json":
            self.send_json({"error": "Content-Type application/json olmalı."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            payload = self._read_json_body()
            if path == "/api/step":
                result = self.model.step(
                    payload["active"],
                    payload["mounted"],
                    payload["mode"],
                    payload.get("lastPart"),
                    error_mode=payload.get("errorMode", "stop"),
                    failed_candidates=payload.get("failedCandidates"),
                    slot_assignments=payload.get("slotAssignments"),
                    decision_noise=payload.get("decisionNoise", 0.0),
                    base_step_sec=payload.get("baseStepSec", 1.0),
                    axis_switch_penalty_sec=payload.get("axisSwitchPenaltySec", 0.8),
                    error_penalty_sec=payload.get("errorPenaltySec", 2.2),
                )
            elif path == "/api/train":
                result = self.model.train_live(payload)
            elif path == "/api/select-model":
                result = self.model.select_model(payload)
            else:
                self.send_json({"error": "Uç nokta bulunamadı."}, HTTPStatus.NOT_FOUND)
                return
        except (TypeError, KeyError, ValueError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        self.send_json(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--open", action="store_true", help="Arayüzü varsayılan tarayıcıda aç.")
    args = parser.parse_args()
    model = LiveAssemblyModel()
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, model=model)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Canik TTI Combat 3B GA Canlı Demo: {url}  (Çıkış: Ctrl+C)", flush=True)
        if args.open:
            Timer(0.25, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

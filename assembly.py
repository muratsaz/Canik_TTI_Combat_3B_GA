"""Canik TTI Combat yüksek seviyeli 17 parçalı 3B montaj/demontaj öncelik ortamı.

Bu modül, `web/assets/CANiK_TTI_Combat.glb` içindeki gerçek 17 görsel parça
düğümüne birebir karşılık gelen topolojik öncelik grafını (DAG) tanımlar.
Model parça kimliğini veya doğrudan geçerlilik bayrağını görmez; her adımda
yalnızca anlık geometrik/yapısal durum özelliklerinden puan üretir.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class PartSpec:
    key: str
    glb_node: str
    name: str
    en_name: str
    slot_name: str
    group: str  # "govde_grubu", "ust_grup", "sarjor_grubu"
    axis: str
    axis_vec: tuple[float, float, float]
    twist: bool
    pos: tuple[float, float, float]
    size_norm: float
    requires: tuple[str, ...]
    optional: bool
    description: str


# 17 gerçek GLB parçası (topolojik sıralı)
PARTS: tuple[PartSpec, ...] = (
    PartSpec(
        key="govde",
        glb_node="Body001",
        name="Polimer Gövde",
        en_name="Polymer Frame",
        slot_name="Ana Şasi Merkezi",
        group="govde_grubu",
        axis="-Y",
        axis_vec=(0.0, -1.0, 0.0),
        twist=False,
        pos=(0.417, 0.411, 0.000),
        size_norm=1.000,
        requires=(),
        optional=False,
        description="Temel şasi ve kabza gövdesi; montajın başlangıç referansıdır.",
    ),
    PartSpec(
        key="sarjor_mandali",
        glb_node="Mag-Rel-Btn001",
        name="Şarjör Bırakma Düğmesi",
        en_name="Magazine Release",
        slot_name="Kabza Yan (Şarjör Mandal Yuvası)",
        group="govde_grubu",
        axis="-X",
        axis_vec=(-1.0, 0.0, 0.0),
        twist=False,
        pos=(0.273, 0.542, 0.000),
        size_norm=0.155,
        requires=("govde",),
        optional=False,
        description="Kabza yan yuvasına oturur ve şarjörün kilitlenmesini sağlar.",
    ),
    PartSpec(
        key="tetik_govdesi",
        glb_node="Trigger003",
        name="Ana Tetik Gövdesi",
        en_name="Flat-Face Trigger",
        slot_name="Tetik Yuvası",
        group="govde_grubu",
        axis="+Y",
        axis_vec=(0.0, 1.0, 0.0),
        twist=False,
        pos=(0.397, 0.626, 0.000),
        size_norm=0.198,
        requires=("govde",),
        optional=False,
        description="TTI düz 90° bronz tetik gövdesi; gövde iç yuvasına yerleşir.",
    ),
    PartSpec(
        key="tetik_dili",
        glb_node="Trigger004",
        name="Tetik Emniyet Dili",
        en_name="Trigger Safety Blade",
        slot_name="Tetik Ön Emniyet Kanalı",
        group="govde_grubu",
        axis="+Z",
        axis_vec=(0.0, -0.25, 0.97),
        twist=False,
        pos=(0.397, 0.580, 0.000),
        size_norm=0.121,
        requires=("tetik_govdesi",),
        optional=True,
        description="Ana tetik gövdesi üzerindeki orta emniyet mandalıdır.",
    ),
    PartSpec(
        key="sokme_mandali",
        glb_node="Btn001",
        name="Sökme Mandalı",
        en_name="Takedown Catch",
        slot_name="Gövde Yan (Sökme Mandal Yuvası)",
        group="govde_grubu",
        axis="-X",
        axis_vec=(-1.0, 0.0, 0.0),
        twist=False,
        pos=(0.461, 0.777, 0.000),
        size_norm=0.155,
        requires=("govde",),
        optional=False,
        description="Gövde şasisinin iki yanındaki sökme kilidi mandalıdır.",
    ),
    PartSpec(
        key="surgu_salma",
        glb_node="Lever001",
        name="Sürgü Salma Mandalı",
        en_name="Extended Slide Stop",
        slot_name="Gövde Üst Yan (Sürgü Salma Yuvası)",
        group="govde_grubu",
        axis="+X",
        axis_vec=(1.0, 0.0, 0.0),
        twist=False,
        pos=(0.314, 0.767, 0.000),
        size_norm=0.262,
        requires=("govde", "sokme_mandali"),
        optional=False,
        description="Çift taraflı uzatılmış sürgü salma kolu; sürgü takılmadan önce gövdeye oturur.",
    ),
    PartSpec(
        key="sarjor_hunisi",
        glb_node="Mag-Well001",
        name="Şarjör Hunisi",
        en_name="Aluminum Magwell",
        slot_name="Kabza Tabanı (Huni Yuvası)",
        group="govde_grubu",
        axis="-Y",
        axis_vec=(0.0, -0.96, -0.28),
        twist=False,
        pos=(0.091, 0.000, 0.000),
        size_norm=0.323,
        requires=("govde",),
        optional=True,
        description="Kabza tabanını çevreleyen CNC alüminyum şarjör hunisidir.",
    ),
    PartSpec(
        key="namlu",
        glb_node="Barrel001",
        name="Yivli Namlu",
        en_name="Fluted Barrel",
        slot_name="Üst Namlu Yatağı",
        group="ust_grup",
        axis="+Z",
        axis_vec=(0.0, 0.22, 0.97),
        twist=False,
        pos=(0.688, 0.915, 0.000),
        size_norm=0.561,
        requires=("govde", "tetik_govdesi"),
        optional=False,
        description="Üst iç bileşen; sürgü ve icra kılavuz kapağından önce yerleşir.",
    ),
    PartSpec(
        key="namlu_kilidi",
        glb_node="Barrel-Stop001",
        name="İcra Kılavuz Kapağı",
        en_name="Guide Rod Cap",
        slot_name="Namlu Ön Kılavuz Yuvası",
        group="ust_grup",
        axis="+Z",
        axis_vec=(0.0, 0.0, 1.0),
        twist=False,
        pos=(1.000, 0.813, 0.000),
        size_norm=0.062,
        requires=("govde", "namlu"),
        optional=False,
        description="Namlu altında icra yayı kılavuzunu tutan ön kapak parçasıdır.",
    ),
    PartSpec(
        key="surgu",
        glb_node="upper-Rail001",
        name="TTI Bronze Sürgü",
        en_name="Slide Assembly",
        slot_name="Üst Sürgü Rayı",
        group="ust_grup",
        axis="+Z",
        axis_vec=(0.0, 0.0, 1.0),
        twist=False,
        pos=(0.424, 0.856, 0.000),
        size_norm=0.876,
        requires=("govde", "namlu", "namlu_kilidi", "surgu_salma"),
        optional=False,
        description="Gövde rayları boyunca kayarak namlu ve kılavuz kapağını kapatır.",
    ),
    PartSpec(
        key="namlu_pimi",
        glb_node="Barrel-Pin001",
        name="Fişek Yatağı Göstergesi",
        en_name="Chamber Indicator",
        slot_name="Sürgü Üst Fişek Gösterge Yuvası",
        group="ust_grup",
        axis="+Y",
        axis_vec=(0.0, 1.0, 0.0),
        twist=False,
        pos=(0.317, 0.981, 0.000),
        size_norm=0.081,
        requires=("surgu", "namlu"),
        optional=True,
        description="Sürgü üstündeki fişek yatağı görsel durum göstergesidir.",
    ),
    PartSpec(
        key="tirnak",
        glb_node="Extractor001",
        name="Çıkarıcı Tırnak",
        en_name="Extractor",
        slot_name="Sürgü Yan (Çıkarıcı Yuvası)",
        group="ust_grup",
        axis="-X",
        axis_vec=(-1.0, 0.0, 0.0),
        twist=False,
        pos=(0.262, 0.893, -0.170),
        size_norm=0.201,
        requires=("surgu",),
        optional=True,
        description="Sürgü sağ yan yuvasına oturan çıkarıcı tırnak parçasıdır.",
    ),
    PartSpec(
        key="optik_plaka",
        glb_node="Optic-Plate001",
        name="Optik Arayüz Plakası",
        en_name="Optic Cover Plate",
        slot_name="Sürgü Üstü (Optik Yuvası)",
        group="ust_grup",
        axis="+Y",
        axis_vec=(0.0, 1.0, 0.0),
        twist=False,
        pos=(0.137, 0.966, 0.000),
        size_norm=0.236,
        requires=("surgu",),
        optional=True,
        description="Sürgü arka üst kesimine oturur; arka gez ve optik modül tabanıdır.",
    ),
    PartSpec(
        key="arka_gez",
        glb_node="Back-sight001",
        name="Arka Gez",
        en_name="Rear Sight",
        slot_name="Sürgü Arka (Gez Yuvası)",
        group="ust_grup",
        axis="+Y",
        axis_vec=(0.0, 1.0, 0.0),
        twist=False,
        pos=(0.000, 1.000, 0.000),
        size_norm=0.083,
        requires=("surgu", "optik_plaka"),
        optional=True,
        description="Optik arayüz plakası üzerindeki arka nişangah gezidir.",
    ),
    PartSpec(
        key="on_arpacik",
        glb_node="Front-sight001",
        name="Ön Arpacık",
        en_name="Front Sight",
        slot_name="Sürgü Ön (Arpacık Yuvası)",
        group="ust_grup",
        axis="+Y",
        axis_vec=(0.0, 1.0, 0.0),
        twist=False,
        pos=(0.830, 0.995, 0.000),
        size_norm=0.099,
        requires=("surgu",),
        optional=True,
        description="Sürgü ön üst yuvasına oturan fiber optik arpacıktır.",
    ),
    PartSpec(
        key="kompanzator",
        glb_node="compensator001",
        name="Hızlı Kompanzatör",
        en_name="Compensator",
        slot_name="Namlu Ucu (Kompanzatör Yuvası)",
        group="ust_grup",
        axis="twist+Z",
        axis_vec=(0.0, 0.0, 1.0),
        twist=True,
        pos=(0.949, 0.855, 0.000),
        size_norm=0.234,
        requires=("namlu", "surgu"),
        optional=True,
        description="Namlu ucuna döner kilitle oturur; sökümde sürgü ve namludan önce çıkarılır.",
    ),
    PartSpec(
        key="sarjor",
        glb_node="Bullet-Mag001",
        name="Şarjör",
        en_name="Magazine",
        slot_name="Kabza İçi (Şarjör Yuvası)",
        group="sarjor_grubu",
        axis="-Y-Z",
        axis_vec=(0.0, -0.94, -0.34),
        twist=False,
        pos=(0.137, 0.357, -0.001),
        size_norm=0.644,
        requires=("govde", "sarjor_hunisi", "sarjor_mandali", "surgu"),
        optional=False,
        description="Emniyet kuralı gereği sökümde sürgüden önce çıkarılır, montajda sürgüden sonra takılır.",
    ),
)

NUM_PARTS = len(PARTS)
PART_INDEX = {part.key: idx for idx, part in enumerate(PARTS)}
GROUPS = ("govde_grubu", "ust_grup", "sarjor_grubu")
GROUP_ID = np.array([GROUPS.index(p.group) for p in PARTS], dtype=np.int8)
AXES = tuple(sorted({p.axis for p in PARTS}))
AXIS_ID = np.array([AXES.index(p.axis) for p in PARTS], dtype=np.int8)

# Yönlü öncelik matrisi: REQ_MATRIX[child, parent] == True => child için parent gerekir
REQ_MATRIX = np.zeros((NUM_PARTS, NUM_PARTS), dtype=bool)
for idx, part in enumerate(PARTS):
    for req_key in part.requires:
        REQ_MATRIX[idx, PART_INDEX[req_key]] = True

# Yönsüz komşuluk matrisi (önkoşul + bağımlı)
ADJ_MATRIX = REQ_MATRIX | REQ_MATRIX.T
MAX_DEGREE = float(max(ADJ_MATRIX.sum(axis=1).max(), 1))

# Normalize geometri tablosu
_POS = np.array([p.pos for p in PARTS], dtype=np.float32)
_CENTER = _POS.mean(axis=0)
_RADIAL = np.linalg.norm(_POS - _CENTER, axis=1)
_RADIAL = (_RADIAL / max(float(_RADIAL.max()), 1e-6)).astype(np.float32)
_SIZE = np.array([p.size_norm for p in PARTS], dtype=np.float32)

FEATURE_NAMES = (
    "pos_x",
    "pos_y",
    "radial",
    "size_norm",
    "in_deg_norm",
    "out_deg_norm",
    "mounted_neighbors_norm",
    "same_group",
    "same_axis",
)


@dataclass(frozen=True)
class Scenario:
    active: np.ndarray   # [NUM_PARTS] bool
    initial: np.ndarray  # [NUM_PARTS] bool (active alt kümesi, önkoşul-tutarlı)
    mode: str            # "assemble" or "disassemble"
    label: str = ""

    def key(self) -> tuple:
        return (
            tuple(bool(v) for v in self.active),
            tuple(bool(v) for v in self.initial),
            self.mode,
        )


def is_valid_lower_set(subset: np.ndarray, active: np.ndarray | None = None) -> bool:
    """Seçilen küme aktif parçalar içinde önkoşul-kapalı (lower set) mı?"""
    if active is not None and np.any(subset & ~active):
        return False
    req_mask = REQ_MATRIX if active is None else (REQ_MATRIX & active[:, None] & active[None, :])
    for i in np.flatnonzero(subset):
        if np.any(req_mask[i] & ~subset):
            return False
    return True


def _enumerate_configurations() -> list[np.ndarray]:
    """9 zorunlu parça daima aktif + 8 opsiyonel parçadan alt-küme tutarlı konfigürasyonlar."""
    mandatory_idx = [i for i, p in enumerate(PARTS) if not p.optional]
    optional_idx = [i for i, p in enumerate(PARTS) if p.optional]
    optional_mask = np.zeros(NUM_PARTS, dtype=bool)
    optional_mask[optional_idx] = True

    configs: list[np.ndarray] = []
    n_opt = len(optional_idx)
    for bits in range(1 << n_opt):
        cfg = np.zeros(NUM_PARTS, dtype=bool)
        cfg[mandatory_idx] = True
        for b, pid in enumerate(optional_idx):
            if (bits >> b) & 1:
                cfg[pid] = True
        if int(cfg.sum()) < 11:
            continue
        # Opsiyonel -> opsiyonel alt-küme tutarlılığı (ör. arka_gez aktifse optik_plaka da aktif)
        valid_opt = True
        for pid in optional_idx:
            if cfg[pid] and np.any(REQ_MATRIX[pid] & optional_mask & ~cfg):
                valid_opt = False
                break
        if valid_opt:
            configs.append(cfg)
    return configs


def _sample_valid_state(
    active_ids: list[int],
    req_lists: list[tuple[int, ...]],
    target_mounted: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Boş durumdan başlayarak target_mounted kez yasal aday ekleyip önkoşul-kapalı durum üretir."""
    state = [False] * NUM_PARTS
    remaining = list(active_ids)
    for _ in range(target_mounted):
        legal = [
            pid for pid in remaining
            if all(state[req] for req in req_lists[pid])
        ]
        if not legal:
            break
        picked = legal[int(rng.integers(len(legal)))]
        state[picked] = True
        remaining.remove(picked)
    return np.array(state, dtype=bool)


def make_splits(sizes: Iterable[int], seed: int = 202612) -> tuple[list[Scenario], list[Scenario], list[Scenario]]:
    """Tekrarlanabilir, birbirinden kesinlikle ayrık (eğitim, doğrulama, test) senaryoları üretir.

    Tam 17 parçalık sıfırdan montaj ve tam demontaj ile sade 14 parçalık varyantlar
    yalnızca TEST bölümüne ayrılır.
    """
    train_size, val_size, test_size = list(sizes)
    rng = np.random.default_rng(seed)
    full = np.ones(NUM_PARTS, dtype=bool)
    empty = np.zeros(NUM_PARTS, dtype=bool)

    sade_14 = full.copy()
    for k in ("kompanzator", "optik_plaka", "arka_gez"):
        sade_14[PART_INDEX[k]] = False

    held_out_showcase = [
        Scenario(full.copy(), empty.copy(), "assemble", "Tam TTI Combat (17 parça) · Sıfırdan Montaj"),
        Scenario(full.copy(), full.copy(), "disassemble", "Tam TTI Combat (17 parça) · Tam Demontaj"),
        Scenario(sade_14.copy(), empty.copy(), "assemble", "Sade TTI Combat (14 parça) · Montaj"),
        Scenario(sade_14.copy(), sade_14.copy(), "disassemble", "Sade TTI Combat (14 parça) · Demontaj"),
    ]

    reserved_keys = {s.key() for s in held_out_showcase}
    configs = _enumerate_configurations()

    assemble_pool: list[Scenario] = []
    disassemble_pool: list[Scenario] = []
    seen_keys = set(reserved_keys)

    for cfg in configs:
        n_active = int(cfg.sum())
        active_ids = [int(i) for i in np.flatnonzero(cfg)]
        req_lists = [
            tuple(int(j) for j in np.flatnonzero(REQ_MATRIX[i] & cfg))
            for i in range(NUM_PARTS)
        ]

        # Tam boş (montaj) ve tam dolu (demontaj) durumları
        sc_empty = Scenario(cfg.copy(), empty.copy(), "assemble")
        if sc_empty.key() not in seen_keys:
            seen_keys.add(sc_empty.key())
            assemble_pool.append(sc_empty)

        sc_full = Scenario(cfg.copy(), cfg.copy(), "disassemble")
        if sc_full.key() not in seen_keys:
            seen_keys.add(sc_full.key())
            disassemble_pool.append(sc_full)

        # Ara geçerli durumları hızlıca örnekle
        for n_mounted in range(1, n_active):
            st = _sample_valid_state(active_ids, req_lists, n_mounted, rng)
            if n_active - n_mounted >= 3:
                sc_a = Scenario(cfg.copy(), st.copy(), "assemble")
                if sc_a.key() not in seen_keys:
                    seen_keys.add(sc_a.key())
                    assemble_pool.append(sc_a)
            if n_mounted >= 3:
                sc_d = Scenario(cfg.copy(), st.copy(), "disassemble")
                if sc_d.key() not in seen_keys:
                    seen_keys.add(sc_d.key())
                    disassemble_pool.append(sc_d)

    rng.shuffle(assemble_pool)
    rng.shuffle(disassemble_pool)

    def draw_balanced(total: int, offset_a: int, offset_d: int) -> tuple[list[Scenario], int, int]:
        half_a = total // 2
        half_d = total - half_a
        picked = assemble_pool[offset_a : offset_a + half_a] + disassemble_pool[offset_d : offset_d + half_d]
        return picked, offset_a + half_a, offset_d + half_d

    need_each = (train_size + val_size + test_size) // 2 + 4
    if len(assemble_pool) < need_each or len(disassemble_pool) < need_each:
        raise ValueError("Yeterli benzersiz senaryo havuzu üretilemedi.")

    oa = od = 0
    train_scenarios, oa, od = draw_balanced(train_size, oa, od)
    val_scenarios, oa, od = draw_balanced(val_size, oa, od)
    remaining_test = test_size - len(held_out_showcase)
    extra_test, oa, od = draw_balanced(remaining_test, oa, od)
    test_scenarios = held_out_showcase + extra_test

    # Bölüm ayrıklığını doğrula
    s_train = {s.key() for s in train_scenarios}
    s_val = {s.key() for s in val_scenarios}
    s_test = {s.key() for s in test_scenarios}
    assert not (s_train & s_val) and not (s_train & s_test) and not (s_val & s_test)
    return train_scenarios, val_scenarios, test_scenarios


@dataclass
class Batch:
    active: np.ndarray        # [B, N] bool
    initial: np.ndarray       # [B, N] bool
    sign: np.ndarray          # [B] int8 (+1 assemble, -1 disassemble)
    req: np.ndarray           # [B, N, N] bool (aktif parçalara süzülmüş)
    dep: np.ndarray           # [B, N, N] bool
    adj: np.ndarray           # [B, N, N] float32 (yönsüz komşuluk)
    in_deg_norm: np.ndarray   # [B, N] float32
    out_deg_norm: np.ndarray  # [B, N] float32
    target_count: np.ndarray  # [B] int16
    static_geo: np.ndarray    # [B, N, 6] float32

    def candidates(self, state: np.ndarray) -> np.ndarray:
        """Görev yönüne göre henüz hedef durumuna geçmemiş tüm aktif parçalar."""
        return self.active & np.where(self.sign[:, None] > 0, ~state, state)

    def legal(self, state: np.ndarray) -> np.ndarray:
        """Öncelik kurallarına göre şu an yasal olan aday parçalar.

        state şekli: [P, B, N] bool.
        """
        unmet_req = np.einsum("pbn,bmn->pbm", (~state).astype(np.int16), self.req.astype(np.int16))
        can_assemble = unmet_req == 0
        blocking_dep = np.einsum("pbn,bmn->pbm", state.astype(np.int16), self.dep.astype(np.int16))
        can_disassemble = blocking_dep == 0
        rule_ok = np.where(self.sign[None, :, None] > 0, can_assemble, can_disassemble)
        return self.candidates(state) & rule_ok

    def features(self, state: np.ndarray, last_part: np.ndarray) -> np.ndarray:
        """Her aday parça için 9 gözlemlenebilir anlık durum özelliği üretir.

        state: [P, B, N] bool
        last_part: [P, B] int16 (-1 ilk adımda)
        """
        P, B, N = state.shape
        feats = np.empty((P, B, N, len(FEATURE_NAMES)), dtype=np.float32)
        feats[..., :6] = self.static_geo[None, :, :, :]
        mounted_neighbors = np.einsum("pbn,bmn->pbm", state.astype(np.float32), self.adj)
        feats[..., 6] = mounted_neighbors / MAX_DEGREE
        has_last = last_part >= 0
        safe_last = np.maximum(last_part, 0)
        last_group = GROUP_ID[safe_last]
        last_axis = AXIS_ID[safe_last]
        feats[..., 7] = np.where(has_last[:, :, None], (GROUP_ID[None, None, :] == last_group[:, :, None]).astype(np.float32), 0.0)
        feats[..., 8] = np.where(has_last[:, :, None], (AXIS_ID[None, None, :] == last_axis[:, :, None]).astype(np.float32), 0.0)
        return feats


def prepare(scenarios: list[Scenario]) -> Batch:
    if not scenarios:
        raise ValueError("En az bir senaryo gereklidir.")
    B = len(scenarios)
    active = np.zeros((B, NUM_PARTS), dtype=bool)
    initial = np.zeros((B, NUM_PARTS), dtype=bool)
    sign = np.empty(B, dtype=np.int8)
    for b, sc in enumerate(scenarios):
        active[b] = sc.active
        initial[b] = sc.initial
        sign[b] = 1 if sc.mode == "assemble" else -1

    pair_active = active[:, :, None] & active[:, None, :]
    req = REQ_MATRIX[None, :, :] & pair_active
    dep = REQ_MATRIX.T[None, :, :] & pair_active
    adj = (req | dep).astype(np.float32)
    in_deg_norm = (req.sum(axis=-1) / MAX_DEGREE).astype(np.float32)
    out_deg_norm = (dep.sum(axis=-1) / MAX_DEGREE).astype(np.float32)

    static_geo = np.empty((B, NUM_PARTS, 6), dtype=np.float32)
    static_geo[..., 0] = _POS[:, 0]
    static_geo[..., 1] = _POS[:, 1]
    static_geo[..., 2] = _RADIAL
    static_geo[..., 3] = _SIZE
    static_geo[..., 4] = in_deg_norm
    static_geo[..., 5] = out_deg_norm

    target_count = np.where(sign[:, None] > 0, active & ~initial, initial).sum(axis=1).astype(np.int16)
    return Batch(active, initial, sign, req, dep, adj, in_deg_norm, out_deg_norm, target_count, static_geo)


def part_metadata() -> list[dict]:
    """Web arayüzü ve API için parça meta verileri."""
    return [
        {
            "id": idx,
            "key": p.key,
            "glbNode": p.glb_node,
            "name": p.name,
            "enName": p.en_name,
            "slotName": p.slot_name,
            "group": p.group,
            "axis": p.axis,
            "axisVec": list(p.axis_vec),
            "twist": p.twist,
            "pos": list(p.pos),
            "sizeNorm": p.size_norm,
            "requires": [PART_INDEX[r] for r in p.requires],
            "requiresNames": [PARTS[PART_INDEX[r]].name for r in p.requires],
            "optional": p.optional,
            "description": p.description,
        }
        for idx, p in enumerate(PARTS)
    ]


def blocker_ids(active: np.ndarray, mounted: np.ndarray, mode: str, part_id: int) -> list[int]:
    """Bir parçanın montaj/demontajını engelleyen parça indekslerini döndürür."""
    if mode == "assemble":
        return [int(j) for j in np.flatnonzero(REQ_MATRIX[part_id] & active) if not mounted[j]]
    return [int(j) for j in np.flatnonzero(REQ_MATRIX[:, part_id] & active) if mounted[j]]


def invalid_reason(active: np.ndarray, mounted: np.ndarray, mode: str, part_id: int) -> str:
    """Geçersiz bir seçimin mekanik nedenini Türkçe açıklar."""
    b_ids = blocker_ids(active, mounted, mode, part_id)
    names = [PARTS[j].name for j in b_ids]
    if mode == "assemble":
        if names:
            return f"Önce takılması gereken parça(lar) eksik: {', '.join(names)}."
        return "Bu parça şu an takılamaz."
    if names:
        return f"Bu parçayı engelleyen takılı parça(lar) var: {', '.join(names)}."
    return "Bu parça şu an sökülemez."

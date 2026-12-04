"""Canik TTI Combat 3B montaj/demontaj karar politikasını genetik algoritma ile eğitir.

Elitizmli (en iyi 2 aday korunur) ve elitizmsiz iki kolu 8 eşleştirilmiş
başlangıç tohumu üzerinde karşılaştırır, sonuçları ve ağırlıkları kaydeder.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from assembly import (
    AXIS_ID,
    FEATURE_NAMES,
    GROUP_ID,
    NUM_PARTS,
    PARTS,
    make_splits,
    prepare,
)


HERE = Path(__file__).resolve().parent
SEEDS = [11, 22, 33, 44, 55, 66, 77, 88]
SPLIT_SEED = 202612
HIDDEN = 10
GENOME_SIZE = (len(FEATURE_NAMES) + 3) * HIDDEN
PROGRESS_WEIGHT = 0.85
CONTINUITY_WEIGHT = 0.15


def policy_parameters(population: np.ndarray, direction: np.ndarray):
    """Paylaşımlı tek gizli katmanlı tanh puanlama ağını çözer."""
    block = population.reshape(len(population), -1, HIDDEN)
    inputs = block[:, None, :-3, :]
    offset = (
        block[:, None, None, -3, :]
        + direction[None, :, None, None] * block[:, None, None, -2, :]
    )
    return inputs, offset, block[:, -1, :]


def policy_scores(features: np.ndarray, parameters) -> np.ndarray:
    """Her birey ve senaryo için tüm parçaların öncelik puanını hesaplar."""
    inputs, offset, output = parameters
    hidden = features @ inputs
    hidden += offset
    np.tanh(hidden, out=hidden)
    return np.einsum("pbnh,ph->pbn", hidden, output)


def rollout(
    batch,
    population: np.ndarray | None = None,
    *,
    reference: str | None = None,
    rng=None,
    progress_weight: float = PROGRESS_WEIGHT,
    continuity_weight: float | None = None,
):
    """Senaryoları adım adım oynatır; ilk geçersiz seçimde o senaryo durur."""
    if continuity_weight is None:
        continuity_weight = 1.0 - progress_weight
    count = len(population) if population is not None else 1
    B = len(batch.sign)
    state = np.broadcast_to(batch.initial, (count, B, NUM_PARTS)).copy()
    required = np.asarray(batch.target_count, dtype=np.int16)
    progress = np.zeros((count, B), dtype=np.int16)
    continuity_hits = np.zeros((count, B), dtype=np.float32)
    last_part = np.full((count, B), -1, dtype=np.int16)
    active = np.broadcast_to(required > 0, (count, B)).copy()
    assembling = np.asarray(batch.sign) > 0

    if population is not None:
        parameters = policy_parameters(population, batch.sign)

    p_idx, b_idx = np.indices((count, B))
    max_steps = int(required.max())
    for _ in range(max_steps):
        if not np.any(active):
            break
        available = batch.candidates(state)
        if reference == "uniform":
            scores = rng.random(state.shape, dtype=np.float32)
        elif reference == "radial_rule":
            radial = batch.static_geo[:, :, 2]
            scores = np.broadcast_to(-batch.sign[:, None] * radial, state.shape)
        elif reference == "height_rule":
            height = batch.static_geo[:, :, 1]
            scores = np.broadcast_to(-batch.sign[:, None] * height, state.shape)
        else:
            scores = policy_scores(batch.features(state, last_part), parameters)

        choices = np.where(available, scores, -np.inf).argmax(axis=-1)
        valid = batch.legal(state)[p_idx, b_idx, choices] & active

        # Süreklilik (aynı alt-grup veya aynı hareket ekseni) yalnızca 2. ve sonraki geçerli adımlarda
        has_prev = valid & (last_part >= 0)
        safe_prev = np.maximum(last_part, 0)
        same_g = (GROUP_ID[choices] == GROUP_ID[safe_prev]).astype(np.float32)
        same_a = (AXIS_ID[choices] == AXIS_ID[safe_prev]).astype(np.float32)
        continuity_hits += np.where(has_prev, 0.5 * same_g + 0.5 * same_a, 0.0)

        state[p_idx[valid], b_idx[valid], choices[valid]] = assembling[b_idx[valid]]
        last_part = np.where(valid, choices.astype(np.int16), last_part)
        progress += valid
        active = valid & (progress < required)

    progress_rate = progress / np.maximum(required, 1)
    continuity_rate = continuity_hits / np.maximum(required - 1, 1)
    fitness = progress_weight * progress_rate + continuity_weight * continuity_rate
    return fitness, progress_rate, continuity_rate, (progress == required)


def breed(
    rng: np.random.Generator,
    population: np.ndarray,
    fitness: np.ndarray,
    keep: int,
    *,
    crossover_prob: float = 0.50,
    mutation_prob: float = 0.18,
    mutation_std: float = 0.35,
    tournament_size: int = 3,
) -> np.ndarray:
    size = len(population)
    k_tourn = max(2, min(int(tournament_size), size))
    keep_n = max(0, min(int(keep), size))

    def select_parents():
        tournament = rng.integers(size, size=(size, k_tourn))
        winners = fitness[tournament].argmax(axis=1)
        return population[tournament[np.arange(size), winners]]

    left, right = select_parents(), select_parents()
    mask = rng.random(population.shape) < crossover_prob
    children = np.where(mask, left, right)
    mutate = rng.random(population.shape) < mutation_prob
    children += (mutate * rng.normal(0.0, mutation_std, size=population.shape)).astype(np.float32)
    if keep_n > 0:
        order = np.argsort(-fitness, kind="stable")
        children[:keep_n] = population[order[:keep_n]]
    return children


def evaluate_policy(
    batch,
    weights: np.ndarray,
    showcase_labels: list[str] | None = None,
    *,
    progress_weight: float = PROGRESS_WEIGHT,
) -> dict:
    fitness, progress, continuity, complete = rollout(
        batch, weights[None], progress_weight=progress_weight
    )
    by_direction = {}
    for mode, mask in (("assemble", batch.sign > 0), ("disassemble", batch.sign < 0)):
        by_direction[mode] = {
            "solved": int(complete[0, mask].sum()),
            "count": int(mask.sum()),
            "mean_continuity": float(continuity[0, mask].mean()) if np.any(mask) else 0.0,
        }
    out = {
        "solved": int(complete.sum()),
        "count": int(complete.size),
        "completion_rate": float(complete.mean()),
        "mean_progress": float(progress.mean()),
        "mean_continuity": float(continuity.mean()),
        "mean_fitness": float(fitness.mean()),
        "by_direction": by_direction,
    }
    if showcase_labels:
        out["showcase"] = [
            {
                "label": label,
                "solved": bool(complete[0, i]),
                "progress": float(progress[0, i]),
                "continuity": float(continuity[0, i]),
            }
            for i, label in enumerate(showcase_labels)
        ]
    return out


def evolve(
    train,
    seed: int,
    variant: str,
    size: int,
    generations: int,
    writer=None,
    *,
    keep: int | None = None,
    crossover_prob: float = 0.50,
    mutation_prob: float = 0.18,
    mutation_std: float = 0.35,
    tournament_size: int = 3,
    progress_weight: float = PROGRESS_WEIGHT,
):
    rng = np.random.default_rng(seed)
    population = rng.normal(0.0, 0.7, size=(size, GENOME_SIZE)).astype(np.float32)
    best_fitness = -1.0
    archive = None
    first_perfect_evals = None
    archived_generation = 0
    gen0_solved = 0.0
    keep_n = (2 if variant == "elite" else 0) if keep is None else keep

    for gen in range(generations):
        fitness_mat, _, continuity_mat, complete = rollout(
            train, population, progress_weight=progress_weight
        )
        fitness = fitness_mat.mean(axis=1)
        solved_frac = complete.mean(axis=1)
        best = int(fitness.argmax())
        if gen == 0:
            gen0_solved = float(solved_frac.max())
        if fitness[best] > best_fitness:
            best_fitness = float(fitness[best])
            archive = population[best].copy()
            archived_generation = gen
        evals = (gen + 1) * size
        if first_perfect_evals is None and np.any(complete.all(axis=1)):
            first_perfect_evals = evals
        if writer is not None:
            writer.writerow([
                seed,
                variant,
                gen,
                evals,
                float(fitness[best]),
                float(fitness.mean()),
                float(solved_frac[best]),
                float(solved_frac.mean()),
                float(continuity_mat[best].mean()),
            ])
        if gen + 1 < generations:
            population = breed(
                rng,
                population,
                fitness,
                keep_n,
                crossover_prob=crossover_prob,
                mutation_prob=mutation_prob,
                mutation_std=mutation_std,
                tournament_size=tournament_size,
            )

    return archive, first_perfect_evals, best_fitness, archived_generation, gen0_solved


def train_live_run(
    train_batch,
    val_batch,
    test_batch,
    showcase_labels: list[str],
    *,
    population: int = 64,
    generations: int = 75,
    elitism: int = 2,
    mutation_prob: float = 0.18,
    mutation_std: float = 0.35,
    crossover_prob: float = 0.50,
    tournament_size: int = 3,
    progress_weight: float = 0.85,
    seed: int = 33,
) -> dict:
    """Web laboratuvarı için canlı GA eğitimi çalıştırır ve nesil anlık görüntülerini döndürür."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    pop = rng.normal(0.0, 0.7, size=(population, GENOME_SIZE)).astype(np.float32)

    target_snaps = set(sorted({
        0,
        round(0.25 * (generations - 1)),
        round(0.50 * (generations - 1)),
        round(0.75 * (generations - 1)),
        generations - 1,
    }))

    best_fitness = -1.0
    archive = None
    archived_generation = 0
    first_perfect_gen = None
    first_perfect_evals = None
    history: list[dict] = []
    raw_snapshots: dict[int, dict] = {}

    for gen in range(generations):
        fitness_mat, _, continuity_mat, complete = rollout(
            train_batch, pop, progress_weight=progress_weight
        )
        fitness = fitness_mat.mean(axis=1)
        solved_frac = complete.mean(axis=1)
        best = int(fitness.argmax())

        history.append({
            "generation": gen,
            "evals": (gen + 1) * population,
            "bestFitness": float(fitness[best]),
            "meanFitness": float(fitness.mean()),
            "bestSolved": float(solved_frac[best]),
            "bestContinuity": float(continuity_mat[best].mean()),
        })

        if fitness[best] > best_fitness:
            archive = pop[best].copy()
            archived_generation = gen
            best_fitness = float(fitness[best])

        if first_perfect_gen is None and np.any(complete.all(axis=1)):
            first_perfect_gen = gen
            first_perfect_evals = (gen + 1) * population

        if gen in target_snaps:
            raw_snapshots[gen] = {
                "generation": gen,
                "weights": pop[best].copy(),
                "trainFitness": float(fitness[best]),
                "trainSolved": float(solved_frac[best]),
                "isArchive": False,
            }

        if gen + 1 < generations:
            pop = breed(
                rng,
                pop,
                fitness,
                elitism,
                crossover_prob=crossover_prob,
                mutation_prob=mutation_prob,
                mutation_std=mutation_std,
                tournament_size=tournament_size,
            )

    if archived_generation in raw_snapshots:
        raw_snapshots[archived_generation]["isArchive"] = True
        raw_snapshots[archived_generation]["weights"] = archive.copy()
        raw_snapshots[archived_generation]["trainFitness"] = best_fitness
    else:
        raw_snapshots[archived_generation] = {
            "generation": archived_generation,
            "weights": archive.copy(),
            "trainFitness": best_fitness,
            "trainSolved": history[archived_generation]["bestSolved"],
            "isArchive": True,
        }

    validation = evaluate_policy(val_batch, archive, progress_weight=progress_weight)
    test = evaluate_policy(test_batch, archive, showcase_labels, progress_weight=progress_weight)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "weights": archive,
        "elapsedMs": elapsed_ms,
        "totalEvals": population * generations,
        "archiveGeneration": archived_generation,
        "firstPerfectGen": first_perfect_gen,
        "firstPerfectEvals": first_perfect_evals,
        "bestTrainingFitness": best_fitness,
        "history": history,
        "snapshots": raw_snapshots,
        "validation": validation,
        "test": test,
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "run1")
    parser.add_argument("--evaluate", type=Path, help="Kayıtlı bir modeli ayrılmış test senaryolarında doğrula.")
    args = parser.parse_args()

    if args.evaluate:
        with np.load(args.evaluate, allow_pickle=False) as saved:
            if list(saved["features"]) != list(FEATURE_NAMES):
                raise ValueError("Model ve simülatör özellik şemaları uyuşmuyor.")
            _, _, test_sc = make_splits(saved["split_sizes"].tolist(), seed=int(saved["split_seed"]))
            test = prepare(test_sc)
            labels = [s.label for s in test_sc[:4]]
            print(json.dumps(evaluate_policy(test, saved["weights"], labels), ensure_ascii=False, indent=2))
        return

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    size, generations = 64, 75
    split_sizes = [60, 64, 160]
    train_sc, val_sc, test_sc = make_splits(split_sizes, seed=SPLIT_SEED)
    train, validation, test = prepare(train_sc), prepare(val_sc), prepare(test_sc)
    showcase_labels = [s.label for s in test_sc[:4]]

    config = {
        "project": "Canik TTI Combat 17 Parçalı 3B GLB Montaj/Demontaj Genetik Algoritma Karar Modeli",
        "parts_count": NUM_PARTS,
        "parts": [p.key for p in PARTS],
        "glb_nodes": [p.glb_node for p in PARTS],
        "population": size,
        "generations": generations,
        "retained_elites": 2,
        "paired_seeds": SEEDS,
        "policy": f"Paylaşımlı {HIDDEN} gizli birimli tanh sinir ağı ({GENOME_SIZE} parametre); 9 anlık durum/yapı özelliği + görev yönü",
        "hidden_units": HIDDEN,
        "genome_size": GENOME_SIZE,
        "fitness_weights": {"progress": PROGRESS_WEIGHT, "continuity": CONTINUITY_WEIGHT},
        "split_sizes": split_sizes,
        "split_seed": SPLIT_SEED,
        "features": list(FEATURE_NAMES),
        "tournament_size": 3,
        "crossover_probability": 0.50,
        "mutation_probability": 0.18,
        "mutation_std": 0.35,
        "held_out_showcase": showcase_labels,
    }
    write_json(out / "config.json", config)

    records, champions = [], []
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "seed", "variant", "generation", "evals",
            "best_fitness", "mean_fitness", "best_solved_fraction",
            "mean_solved_fraction", "best_continuity",
        ])
        for seed in SEEDS:
            for variant in ("elite", "none"):
                weights, first_evals, best_fit, arch_gen, gen0_solved = evolve(
                    train, seed, variant, size, generations, writer
                )
                stream.flush()
                val_res = evaluate_policy(validation, weights)
                records.append({
                    "seed": seed,
                    "variant": variant,
                    "gen0_max_train_solved": gen0_solved,
                    "first_perfect_evals": first_evals,
                    "best_training_fitness": best_fit,
                    "archive_generation": arch_gen,
                    "validation": val_res,
                })
                champions.append(weights)
                print(
                    f"seed={seed:2d} {variant:5s} gen0_solved={gen0_solved*100:5.1f}% "
                    f"first_100={str(first_evals):4s} arch_gen={arch_gen:2d} "
                    f"val={val_res['solved']:2d}/{val_res['count']} cont={val_res['mean_continuity']:.3f}",
                    flush=True,
                )

    # Model seçimi yalnızca doğrulama verisine göre yapılır (elitizmli koldan, evrimleşmiş adaylar)
    elite_ix = [i for i, r in enumerate(records) if r["variant"] == "elite"]
    evolved_elite = [i for i in elite_ix if records[i]["archive_generation"] > 0]
    pool_ix = evolved_elite if evolved_elite else elite_ix
    winner = max(
        pool_ix,
        key=lambda i: (
            records[i]["validation"]["completion_rate"],
            records[i]["validation"]["mean_fitness"],
        ),
    )
    chosen = records[winner]
    np.savez(
        out / "canik_model.npz",
        weights=champions[winner],
        features=np.array(FEATURE_NAMES),
        split_sizes=np.array(split_sizes, dtype=np.int32),
        split_seed=np.int32(SPLIT_SEED),
        seed=np.int32(chosen["seed"]),
        archive_generation=np.int32(chosen["archive_generation"]),
        hidden_units=np.int32(HIDDEN),
    )

    # Test değerlendirmesi yalnızca model seçimi tamamlandıktan sonra yapılır
    for rec, weights in zip(records, champions, strict=True):
        rec["test"] = evaluate_policy(test, weights, showcase_labels)

    # Referans (taban çizgi) karşılaştırmaları
    rng = np.random.default_rng(1009)
    random_rates = [float(rollout(test, reference="uniform", rng=rng)[3].mean()) for _ in range(32)]
    _, _, _, radial_ok = rollout(test, reference="radial_rule")
    _, _, _, height_ok = rollout(test, reference="height_rule")

    def summarize(variant_name: str) -> dict:
        subset = [r for r in records if r["variant"] == variant_name]
        perfects = [r["first_perfect_evals"] for r in subset if r["first_perfect_evals"] is not None]
        return {
            "runs_reaching_100_train": len(perfects),
            "total_runs": len(subset),
            "median_first_perfect_evals": float(np.median(perfects)) if perfects else None,
            "mean_test_completion": float(np.mean([r["test"]["completion_rate"] for r in subset])),
            "mean_test_continuity": float(np.mean([r["test"]["mean_continuity"] for r in subset])),
            "mean_test_fitness": float(np.mean([r["test"]["mean_fitness"] for r in subset])),
        }

    results = {
        "selected_seed": chosen["seed"],
        "selected_archive_generation": chosen["archive_generation"],
        "selected_gen0_max_train_solved": chosen["gen0_max_train_solved"],
        "selected_validation": chosen["validation"],
        "selected_test": chosen["test"],
        "summary": {
            "elite": summarize("elite"),
            "none": summarize("none"),
        },
        "baselines": {
            "random_test_mean_completion": float(np.mean(random_rates)),
            "random_repetitions": len(random_rates),
            "radial_rule_solved": int(radial_ok.sum()),
            "height_rule_solved": int(height_ok.sum()),
            "test_count": int(len(test.sign)),
        },
        "runs": records,
    }
    write_json(out / "results.json", results)
    print("\n--- ÖZET ---")
    print(json.dumps({k: v for k, v in results.items() if k != "runs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

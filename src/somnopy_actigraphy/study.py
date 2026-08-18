"""Planning, persistence and execution of repeated optimization studies."""

import csv
import hashlib
import json
import math
import sqlite3
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np

from . import __version__
from .dataset import ActigraphyDataset
from .evaluation import benchmark_scorers
from .optimization import (
    IIRSearchSpace,
    OptimizationConfig,
    optimize_iir_filter,
)
from .scoring import IIRScorer
from .validation import is_finite_real

ParticipantKey = tuple[str, str]
STUDY_SCHEMA_VERSION = 1


def _json_safe(value: object) -> object:
    """Convert numeric result values to strict JSON-compatible objects."""
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _canonical_json(value: object) -> str:
    return json.dumps(
        _json_safe(value),
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _recordings_fingerprint(recordings: Sequence[ActigraphyDataset]) -> str:
    """Fingerprint study inputs independently of their caller-provided order."""
    ordered = sorted(
        recordings,
        key=lambda item: (item.dataset_id, item.recording_id, item.participant_id),
    )
    identities = [(item.dataset_id, item.recording_id) for item in ordered]
    if len(identities) != len(set(identities)):
        raise ValueError("recording identifiers must be unique within each dataset")

    digest = hashlib.sha256()
    for recording in ordered:
        metadata = {
            "dataset_id": recording.dataset_id,
            "participant_id": recording.participant_id,
            "recording_id": recording.recording_id,
            "epoch_seconds": recording.epoch_seconds,
            "samples": len(recording.activity),
        }
        encoded = _canonical_json(metadata).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
        digest.update(np.asarray(recording.activity, dtype="<f8").tobytes(order="C"))
        digest.update(np.asarray(recording.labels, dtype="<i8").tobytes(order="C"))
    return f"sha256:{digest.hexdigest()}"


def _study_definition(
    recordings: Sequence[ActigraphyDataset],
    sample_rate_hz: float,
    config: "OptimizationStudyConfig",
    search_space: IIRSearchSpace,
) -> dict[str, object]:
    return {
        "schema_version": STUDY_SCHEMA_VERSION,
        "somnopy_actigraphy_version": __version__,
        "sample_rate_hz": float(sample_rate_hz),
        "inputs": {
            "recordings": len(recordings),
            "fingerprint": _recordings_fingerprint(recordings),
        },
        "resampling": {
            "subsets": config.subsets,
            "train_fraction": config.train_fraction,
            "seed": config.seed,
        },
        "optimization": {
            "family": config.optimization.family.value,
            "restarts": config.optimization.restarts,
            "max_iterations": config.optimization.max_iterations,
        },
        "search_space": asdict(search_space),
    }


@dataclass(frozen=True)
class SubsetPlan:
    """Participant groups assigned to one train/test subset."""

    subset_id: int
    seed: int
    train_participants: tuple[ParticipantKey, ...]
    test_participants: tuple[ParticipantKey, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "subset_id": self.subset_id,
            "seed": self.seed,
            "train_participants": [list(key) for key in self.train_participants],
            "test_participants": [list(key) for key in self.test_participants],
        }


@dataclass(frozen=True)
class OptimizationStudyConfig:
    """Settings shared by all subsets in an optimization study."""

    subsets: int = 3
    train_fraction: float = 0.7
    jobs: int = 1
    seed: int = 2025
    optimization: OptimizationConfig = field(
        default_factory=lambda: OptimizationConfig(restarts=5, max_iterations=50)
    )

    def __post_init__(self) -> None:
        if isinstance(self.subsets, bool) or not isinstance(self.subsets, int) or self.subsets < 1:
            raise ValueError("subsets must be at least 1")
        if not is_finite_real(self.train_fraction):
            raise ValueError("train_fraction must be finite")
        if not 0.5 <= self.train_fraction < 1:
            raise ValueError("train_fraction must be in [0.5, 1)")
        if isinstance(self.jobs, bool) or not isinstance(self.jobs, int) or self.jobs < 1:
            raise ValueError("jobs must be at least 1")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.optimization, OptimizationConfig):
            raise ValueError("optimization must be an OptimizationConfig")
        object.__setattr__(self, "train_fraction", float(self.train_fraction))

    @property
    def planned_restarts(self) -> int:
        return self.subsets * self.optimization.restarts


@dataclass(frozen=True)
class StudySummary:
    """Counts describing progress recorded in a study database."""

    database: str
    planned_subsets: int
    planned_restarts: int
    completed_subsets: int
    failed_subsets: int
    pending_subsets: int


def _database_has_matching_plan(
    rows: Sequence[tuple[object, ...]],
    plan_by_id: dict[int, SubsetPlan],
) -> bool:
    """Validate an existing plan and report whether rows were present."""
    if not rows:
        return False
    stored_ids = {int(row[0]) for row in rows}
    if stored_ids != set(plan_by_id):
        raise ValueError("study database contains a different subset plan")
    for subset_id, seed, plan_json in rows:
        expected = plan_by_id[int(subset_id)]
        if int(seed) != expected.seed or json.loads(str(plan_json)) != expected.to_dict():
            raise ValueError("study database contains a different subset plan")
    return True


def _validate_optimization_labels(recordings: Sequence[ActigraphyDataset]) -> None:
    one_class = sorted(item.recording_id for item in recordings if len(np.unique(item.labels)) != 2)
    if one_class:
        raise ValueError(
            "optimization recordings must contain both sleep and wake labels: "
            + ", ".join(one_class)
        )


def _result_sections(
    result_json: str, subset_id: int
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    try:
        payload = json.loads(result_json)
        if not isinstance(payload, dict):
            raise TypeError
        optimization = payload["optimization"]
        if not isinstance(optimization, dict):
            raise TypeError
        restarts = optimization["restarts"]
        test_scores = payload.get("test_scores", [])
        test_summaries = payload.get("test_summaries", [])
        if (
            not isinstance(restarts, list)
            or not all(isinstance(item, dict) for item in restarts)
            or not isinstance(test_scores, list)
            or not all(isinstance(item, dict) for item in test_scores)
            or not isinstance(test_summaries, list)
            or not all(isinstance(item, dict) for item in test_summaries)
        ):
            raise TypeError
        required = {"restart", "score", "evaluations", "converged", "parameters", "message"}
        if any(
            not required <= set(restart)
            or not isinstance(restart["parameters"], list)
            or len(restart["parameters"]) != 4
            for restart in restarts
        ):
            raise TypeError
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"invalid stored result for subset {subset_id}") from error
    return optimization, test_scores, test_summaries


def plan_grouped_subsets(
    recordings: Sequence[ActigraphyDataset], config: OptimizationStudyConfig
) -> tuple[SubsetPlan, ...]:
    """Create unique, dataset-stratified plans from complete participant groups."""
    _validate_optimization_labels(recordings)
    participants = sorted({(item.dataset_id, item.participant_id) for item in recordings})
    if len(participants) < 3:
        raise ValueError("at least three participants are required for grouped subsets")

    by_dataset: dict[str, list[ParticipantKey]] = {}
    for participant in participants:
        by_dataset.setdefault(participant[0], []).append(participant)
    too_small = sorted(name for name, members in by_dataset.items() if len(members) < 2)
    if too_small:
        raise ValueError("each dataset requires at least two participants: " + ", ".join(too_small))

    options_by_dataset: list[tuple[tuple[ParticipantKey, ...], ...]] = []
    for members in by_dataset.values():
        # Each dataset contributes participants to both sides of every split.
        train_count = min(
            len(members) - 1,
            max(1, int(len(members) * config.train_fraction)),
        )
        options_by_dataset.append(tuple(combinations(members, train_count)))
    possible_splits = math.prod(len(options) for options in options_by_dataset)
    if config.subsets > possible_splits:
        raise ValueError(
            f"requested {config.subsets} subsets, but only {possible_splits} unique "
            "dataset-stratified splits are available"
        )

    sequences = np.random.SeedSequence(config.seed).spawn(config.subsets + 1)
    split_rng = np.random.default_rng(sequences[0])
    selected_train_groups: list[tuple[ParticipantKey, ...]] = []
    if possible_splits <= 100_000:
        candidates = [
            tuple(sorted(participant for group in selection for participant in group))
            for selection in product(*options_by_dataset)
        ]
        order = split_rng.permutation(len(candidates))[: config.subsets]
        selected_train_groups = [candidates[index] for index in order]
    else:
        seen: set[tuple[ParticipantKey, ...]] = set()
        while len(selected_train_groups) < config.subsets:
            train = tuple(
                sorted(
                    participant
                    for options in options_by_dataset
                    for participant in options[int(split_rng.integers(len(options)))]
                )
            )
            if train not in seen:
                seen.add(train)
                selected_train_groups.append(train)

    all_participants = set(participants)
    plans = []
    for subset_id, (train, sequence) in enumerate(
        zip(selected_train_groups, sequences[1:], strict=True)
    ):
        seed = int(sequence.generate_state(1, dtype=np.uint32)[0])
        test = tuple(sorted(all_participants - set(train)))
        plans.append(SubsetPlan(subset_id, seed, train, test))
    return tuple(plans)


class StudyStore:
    """SQLite storage for study plans, progress and exported results."""

    def __init__(self, path: str | Path, *, create: bool = True) -> None:
        self.path = Path(path)
        self._read_only = not create
        if not create and not self.path.is_file():
            raise FileNotFoundError(f"study database not found: {self.path}")
        if not create:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS subsets (
                    subset_id INTEGER PRIMARY KEY,
                    seed INTEGER NOT NULL,
                    plan_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    duration_seconds REAL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

    @contextmanager
    def _connection(self):
        if self._read_only:
            database_uri = f"{self.path.resolve().as_uri()}?mode=ro"
            connection = sqlite3.connect(database_uri, uri=True, timeout=30)
        else:
            connection = sqlite3.connect(self.path, timeout=30)
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def register(
        self,
        plans: Sequence[SubsetPlan],
        *,
        definition: dict[str, object] | None = None,
        reset: bool = False,
    ) -> None:
        """Register one immutable study plan in the database.

        A database cannot be reused for a different plan or study definition. This
        prevents resume mode from silently accepting results produced from other
        data, optimizer settings or search bounds. ``reset`` clears results only
        after the identity checks succeed.
        """
        plan_by_id = {plan.subset_id: plan for plan in plans}
        if len(plan_by_id) != len(plans):
            raise ValueError("subset identifiers must be unique")
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing_rows = connection.execute(
                "SELECT subset_id, seed, plan_json FROM subsets ORDER BY subset_id"
            ).fetchall()
            database_had_plans = _database_has_matching_plan(existing_rows, plan_by_id)
            if not database_had_plans:
                connection.executemany(
                    """
                    INSERT INTO subsets
                        (subset_id, seed, plan_json, status, updated_at_utc)
                    VALUES (?, ?, ?, 'pending', ?)
                    """,
                    [
                        (plan.subset_id, plan.seed, _canonical_json(plan.to_dict()), now)
                        for plan in plans
                    ],
                )

            if definition is not None:
                serialized_definition = _canonical_json(definition)
                stored_definition = connection.execute(
                    "SELECT value FROM metadata WHERE key = 'study_definition'"
                ).fetchone()
                if stored_definition is None:
                    if database_had_plans:
                        raise ValueError(
                            "existing study database has no definition metadata; use a new database"
                        )
                    connection.execute(
                        "INSERT INTO metadata (key, value) VALUES ('study_definition', ?)",
                        (serialized_definition,),
                    )
                elif stored_definition[0] != serialized_definition:
                    raise ValueError("study database belongs to a different study definition")

            if reset:
                connection.execute(
                    """
                    UPDATE subsets
                    SET status = 'pending', result_json = NULL, error = NULL,
                        duration_seconds = NULL, updated_at_utc = ?
                    """,
                    (now,),
                )

    def completed_ids(self) -> set[int]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT subset_id FROM subsets
                WHERE status = 'completed' AND result_json IS NOT NULL
                """
            ).fetchall()
        return {int(row[0]) for row in rows}

    def definition(self) -> dict[str, object] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT value FROM metadata WHERE key = 'study_definition'"
            ).fetchone()
        return json.loads(row[0]) if row is not None else None

    def _planned_restarts(self, override: int | None) -> int:
        definition = self.definition()
        inferred: int | None = None
        if definition is not None:
            resampling = definition.get("resampling")
            optimization = definition.get("optimization")
            if isinstance(resampling, dict) and isinstance(optimization, dict):
                inferred = int(resampling["subsets"]) * int(optimization["restarts"])
        if override is not None:
            if isinstance(override, bool) or not isinstance(override, int) or override < 0:
                raise ValueError("planned_restarts must be a non-negative integer")
            if inferred is not None and override != inferred:
                raise ValueError(
                    f"planned_restarts does not match study metadata: expected {inferred}"
                )
            return override
        if inferred is None:
            raise ValueError("planned_restarts is required when study metadata is unavailable")
        return inferred

    def finish(
        self,
        subset_id: int,
        status: str,
        duration_seconds: float,
        result: dict[str, object] | None = None,
        error: str | None = None,
    ) -> None:
        if status not in {"completed", "failed"}:
            raise ValueError("status must be completed or failed")
        if status == "completed" and result is None:
            raise ValueError("a completed subset must include a result")
        result_json = _canonical_json(result) if result is not None else None
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE subsets
                SET status = ?, result_json = ?, error = ?, duration_seconds = ?,
                    updated_at_utc = ?
                WHERE subset_id = ?
                """,
                (
                    status,
                    result_json,
                    error,
                    duration_seconds,
                    datetime.now(timezone.utc).isoformat(),
                    subset_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"unknown subset_id: {subset_id}")

    def summary(self, planned_restarts: int | None = None) -> StudySummary:
        resolved_restarts = self._planned_restarts(planned_restarts)
        with self._connection() as connection:
            counts = dict(
                connection.execute(
                    "SELECT status, COUNT(*) FROM subsets GROUP BY status"
                ).fetchall()
            )
            total = int(connection.execute("SELECT COUNT(*) FROM subsets").fetchone()[0])
        completed = int(counts.get("completed", 0))
        failed = int(counts.get("failed", 0))
        return StudySummary(
            database=str(self.path),
            planned_subsets=total,
            planned_restarts=resolved_restarts,
            completed_subsets=completed,
            failed_subsets=failed,
            pending_subsets=total - completed - failed,
        )

    def export(
        self, output_dir: str | Path, planned_restarts: int | None = None
    ) -> tuple[Path, ...]:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT subset_id, seed, status, duration_seconds, error, result_json, plan_json
                FROM subsets ORDER BY subset_id
                """
            ).fetchall()
        subset_path = output / "subset_summary.csv"
        split_plan_path = output / "split_plan.json"
        restart_path = output / "restart_results.csv"
        with subset_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["subset_id", "seed", "status", "duration_seconds", "error"])
            writer.writerows(row[:5] for row in rows)
        split_plan_path.write_text(
            json.dumps([json.loads(row[6]) for row in rows], indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        restart_rows: list[tuple[object, ...]] = []
        test_score_rows: list[dict[str, object]] = []
        test_summary_rows: list[dict[str, object]] = []
        best_model_rows: list[dict[str, object]] = []
        with restart_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "subset_id",
                    "restart",
                    "initial_parameters",
                    "score",
                    "evaluations",
                    "invalid_evaluations",
                    "duration_seconds",
                    "converged",
                    "parameters",
                    "message",
                ]
            )
            for subset_id, _, status, _, _, result_json, _ in rows:
                if status != "completed" or not result_json:
                    continue
                optimization, test_scores, test_summaries = _result_sections(result_json, subset_id)
                for restart in optimization["restarts"]:
                    row = (
                        subset_id,
                        restart["restart"],
                        json.dumps(restart.get("initial_parameters")),
                        restart["score"],
                        restart["evaluations"],
                        restart.get("invalid_evaluations"),
                        restart.get("duration_seconds"),
                        restart["converged"],
                        json.dumps(restart["parameters"]),
                        restart["message"],
                    )
                    writer.writerow(row)
                    restart_rows.append(row)
                if {"training_mcc", "threshold", "best_restart", "filter"} <= set(optimization):
                    best_model_rows.append(
                        {
                            "subset_id": subset_id,
                            "training_mcc": optimization["training_mcc"],
                            "threshold": optimization["threshold"],
                            "best_restart": optimization["best_restart"],
                            **optimization["filter"],
                        }
                    )
                test_score_rows.extend({"subset_id": subset_id, **score} for score in test_scores)
                test_summary_rows.extend(
                    {"subset_id": subset_id, **summary} for summary in test_summaries
                )

        test_scores_path = output / "test_recording_metrics.csv"
        test_score_fields = [
            "subset_id",
            "dataset_id",
            "participant_id",
            "recording_id",
            "scorer",
            "status",
            "samples",
            "mcc",
            "accuracy",
            "balanced_accuracy",
            "kappa",
            "error",
        ]
        with test_scores_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=test_score_fields)
            writer.writeheader()
            writer.writerows(test_score_rows)

        test_summaries_path = output / "test_scorer_summary.csv"
        test_summary_fields = [
            "subset_id",
            "scope",
            "dataset_id",
            "scorer",
            "total_recordings",
            "valid_recordings",
            "failed_recordings",
            "mean_mcc",
            "std_mcc",
            "median_mcc",
            "mean_accuracy",
        ]
        with test_summaries_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=test_summary_fields)
            writer.writeheader()
            writer.writerows(test_summary_rows)

        models_path = output / "best_models.csv"
        model_fields = [
            "subset_id",
            "training_mcc",
            "threshold",
            "best_restart",
            "family",
            "sample_rate_hz",
            "passband_hz",
            "stopband_hz",
            "passband_loss_db",
            "stopband_attenuation_db",
        ]
        with models_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=model_fields)
            writer.writeheader()
            writer.writerows(best_model_rows)

        summary_path = output / "study_summary.json"
        summary_path.write_text(
            json.dumps(asdict(self.summary(planned_restarts)), indent=2) + "\n",
            encoding="utf-8",
        )
        paths = [
            subset_path,
            split_plan_path,
            restart_path,
            test_scores_path,
            test_summaries_path,
            models_path,
            summary_path,
        ]
        definition = self.definition()
        if definition is not None:
            definition_path = output / "study_definition.json"
            definition_path.write_text(
                json.dumps(definition, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            paths.append(definition_path)
        if restart_rows:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            scores_path = output / "optimization_scores.png"
            figure, axis = plt.subplots(figsize=(9, 5))
            axis.scatter(
                [row[0] for row in restart_rows],
                [row[3] for row in restart_rows],
                alpha=0.65,
            )
            axis.set(xlabel="Subset", ylabel="Training MCC", title="Optimization restarts")
            figure.tight_layout()
            figure.savefig(scores_path, dpi=160)
            plt.close(figure)

            parameter_values = np.asarray(
                [json.loads(str(row[8])) for row in restart_rows], dtype=float
            )
            parameters_path = output / "parameter_distributions.png"
            figure, axes = plt.subplots(2, 2, figsize=(10, 8))
            labels = ["passband", "transition", "passband loss", "attenuation gap"]
            for index, axis in enumerate(axes.flat):
                axis.hist(parameter_values[:, index], bins="auto", edgecolor="black")
                axis.set_title(labels[index])
            figure.tight_layout()
            figure.savefig(parameters_path, dpi=160)
            plt.close(figure)
            paths.extend([scores_path, parameters_path])
        return tuple(paths)


def run_optimization_study(
    recordings: Sequence[ActigraphyDataset],
    sample_rate_hz: float,
    database: str | Path,
    config: OptimizationStudyConfig | None = None,
    search_space: IIRSearchSpace | None = None,
    resume: bool = True,
) -> StudySummary:
    """Run pending study subsets and save each completed result to SQLite."""
    data = tuple(recordings)
    settings = config or OptimizationStudyConfig()
    if not is_finite_real(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    expected_epoch_seconds = 1 / sample_rate_hz
    incompatible = [
        recording.recording_id
        for recording in data
        if not np.isclose(recording.epoch_seconds, expected_epoch_seconds)
    ]
    if incompatible:
        raise ValueError(
            "recording epoch does not match sample rate: " + ", ".join(sorted(incompatible))
        )

    effective_search_space = search_space or IIRSearchSpace.for_sample_rate(sample_rate_hz)
    plans = plan_grouped_subsets(data, settings)
    definition = _study_definition(data, sample_rate_hz, settings, effective_search_space)
    store = StudyStore(database)
    store.register(plans, definition=definition, reset=not resume)
    completed = store.completed_ids() if resume else set()
    pending = [plan for plan in plans if plan.subset_id not in completed]
    by_participant: dict[ParticipantKey, list[ActigraphyDataset]] = {}
    for recording in data:
        key = (recording.dataset_id, recording.participant_id)
        by_participant.setdefault(key, []).append(recording)

    def run_subset(
        plan: SubsetPlan,
    ) -> tuple[int, str, float, dict[str, object] | None, str | None]:
        started = perf_counter()
        try:
            train = [item for key in plan.train_participants for item in by_participant[key]]
            test = [item for key in plan.test_participants for item in by_participant[key]]
            optimization_config = replace(
                settings.optimization,
                jobs=1,
                seed=plan.seed,
            )
            optimized = optimize_iir_filter(
                train,
                sample_rate_hz,
                config=optimization_config,
                search_space=effective_search_space,
            )
            scorer = IIRScorer(
                f"optimized-{optimization_config.family.value}", optimized.classifier
            )
            benchmark = benchmark_scorers(test, [scorer], jobs=1)
            result = {
                "plan": plan.to_dict(),
                "optimization": optimized.to_dict(),
                "test_scores": [row.to_dict() for row in benchmark.scores],
                "test_summaries": [row.to_dict() for row in benchmark.summaries],
            }
            return plan.subset_id, "completed", perf_counter() - started, result, None
        except (ArithmeticError, ValueError, RuntimeError) as error:
            message = f"{type(error).__name__}: {error}"
            return plan.subset_id, "failed", perf_counter() - started, None, message

    if settings.jobs == 1:
        results = map(run_subset, pending)
        for subset_id, status, duration, result, error in results:
            store.finish(subset_id, status, duration, result, error)
    else:
        with ThreadPoolExecutor(max_workers=settings.jobs) as executor:
            futures = [executor.submit(run_subset, plan) for plan in pending]
            for future in as_completed(futures):
                subset_id, status, duration, result, error = future.result()
                store.finish(subset_id, status, duration, result, error)
    return store.summary()

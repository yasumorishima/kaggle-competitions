# ============================================================
# NEW: SDR — Scorer Disagreement Reranking
# Rank 1 Locked / Rank 2–25 Only
# ============================================================

import os
import json
import shutil
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter

# ------------------------------------------------------------
# SDR Configuration
# ------------------------------------------------------------

SDR_ENABLED = True

SDR_LAM = 0.10
SDR_BLEND = 0.25  # Changed: 0.15 -> 0.25

SDR_MIN_RANK = 2
SDR_MAX_RANK = 25
SDR_MIN_COVERED = 3

SDR_MAX_SHIFT = 3

SDR_ROOT = Path(ROOT)

SDR_SUB = SDR_ROOT / "submission.csv"
SDR_PUBLIC = SDR_ROOT / "neural_public.parquet"
SDR_OURS = SDR_ROOT / "neural_ours.parquet"

SDR_BACKUP = SDR_ROOT / "submission_before_sdr.csv"
SDR_TEMP = SDR_ROOT / "submission_sdr.tmp.csv"
SDR_AUDIT = SDR_ROOT / "sdr_audit.json"


# ------------------------------------------------------------
# Load valid model scores
# ------------------------------------------------------------

def sdr_load_scores(path, score_name):

    df = pd.read_parquet(
        path,
        columns=[
            "molecule_id",
            "smiles",
            "neural_score",
            "neural_ok",
        ],
    )

    df["molecule_id"] = df["molecule_id"].astype(str)
    df["smiles"] = df["smiles"].astype(str)

    df["neural_score"] = pd.to_numeric(
        df["neural_score"],
        errors="coerce",
    )

    valid = (
        df["neural_ok"].eq(True)
        & np.isfinite(df["neural_score"])
        & df["smiles"].ne("")
    )

    df = df.loc[
        valid,
        ["molecule_id", "smiles", "neural_score"],
    ].copy()

    df = (
        df.groupby(
            ["molecule_id", "smiles"],
            as_index=False,
            sort=False,
        )["neural_score"]
        .mean()
    )

    return df.rename(
        columns={"neural_score": score_name}
    )


# ------------------------------------------------------------
# Molecule-wise score normalization
# ------------------------------------------------------------

def sdr_zscore(series):

    values = series.to_numpy(dtype=float)

    mean = np.mean(values)
    std = np.std(values)

    if std < 1e-6:
        return np.zeros_like(values)

    return np.clip(
        (values - mean) / std,
        -3.0,
        3.0,
    )


# ------------------------------------------------------------
# Construct agreement-aware scores
# ------------------------------------------------------------

def sdr_build_scores():

    public_df = sdr_load_scores(
        SDR_PUBLIC,
        "score_public",
    )

    ours_df = sdr_load_scores(
        SDR_OURS,
        "score_ours",
    )

    merged = public_df.merge(
        ours_df,
        on=["molecule_id", "smiles"],
        how="inner",
        validate="one_to_one",
    )

    score_maps = {}

    for mid, group in merged.groupby(
        "molecule_id",
        sort=False,
    ):

        if len(group) < SDR_MIN_COVERED:
            continue

        z_public = sdr_zscore(group["score_public"])
        z_ours = sdr_zscore(group["score_ours"])

        consensus = 0.5 * (z_public + z_ours)

        disagreement = np.abs(z_public - z_ours)

        sdr_score = (
            consensus
            - SDR_LAM * disagreement
        )

        score_maps[str(mid)] = dict(
            zip(group["smiles"], sdr_score)
        )

    return score_maps


# ------------------------------------------------------------
# Conservative candidate reranking
# ------------------------------------------------------------

def sdr_rerank_candidates(candidates, score_map):

    original = list(candidates)
    reordered = list(candidates)

    if len(candidates) < SDR_MIN_RANK:
        return original

    start = SDR_MIN_RANK - 1
    stop = min(SDR_MAX_RANK, len(candidates))

    covered_slots = [
        i
        for i in range(start, stop)
        if candidates[i] in score_map
    ]

    if len(covered_slots) < SDR_MIN_COVERED:
        return original

    final_scores = {}

    for i in covered_slots:

        smi = candidates[i]

        base_score = -np.log(i + 1)

        final_scores[smi] = (
            base_score
            + SDR_BLEND * score_map[smi]
        )

    # Reorder only candidates scored by both models.
    # Candidates with missing scores remain in their slots.

    ranked_smiles = sorted(
        [candidates[i] for i in covered_slots],
        key=lambda smi: -final_scores[smi],
    )

    for i, smi in zip(covered_slots, ranked_smiles):
        reordered[i] = smi

    # Safety: reject large ranking changes.

    old_positions = {
        smi: i
        for i, smi in enumerate(original)
    }

    max_shift = max(
        (
            abs(i - old_positions[smi])
            for i, smi in enumerate(reordered)
        ),
        default=0,
    )

    if max_shift > SDR_MAX_SHIFT:
        return original

    # Safety checks

    assert reordered[0] == original[0]
    assert len(reordered) == len(original)
    assert Counter(reordered) == Counter(original)
    assert reordered[SDR_MAX_RANK:] == original[SDR_MAX_RANK:]

    return reordered


# ------------------------------------------------------------
# Apply SDR to the final submission
# ------------------------------------------------------------

def run_sdr():

    if not SDR_ENABLED:
        print("[SDR] Disabled.")
        return

    if not globals().get("RUN_PIPELINE", False):
        print("[SDR] Fast commit: placeholder unchanged.")
        return

    if not globals().get("PIPELINE_DONE", False):
        print("[SDR] Real baseline unavailable. Skipping.")
        return

    required_files = [
        SDR_SUB,
        SDR_PUBLIC,
        SDR_OURS,
    ]

    if not all(p.is_file() for p in required_files):
        print("[SDR] Required files missing. Skipping.")
        return

    if str(PUB_BUNDLE) == str(OURS_BUNDLE):
        print("[SDR] Both bundles are identical. Skipping.")
        return

    # Backup the original final submission.

    shutil.copy2(SDR_SUB, SDR_BACKUP)

    sub = pd.read_csv(
        SDR_SUB,
        dtype=str,
        keep_default_na=False,
    )

    col = (
        "smiles"
        if "smiles" in sub.columns
        else "predicted_smiles"
    )

    score_maps = sdr_build_scores()

    new_predictions = []

    eligible_count = 0
    changed_count = 0
    moved_candidates = 0
    rank1_changes = 0

    for mid, raw in zip(
        sub["molecule_id"],
        sub[col],
    ):

        mid = str(mid)

        sep = ";" if ";" in raw else " "

        candidates = [
            smi
            for smi in raw.split(sep)
            if smi
        ]

        if (
            not candidates
            or mid not in score_maps
            or len(set(candidates)) != len(candidates)
        ):
            new_predictions.append(raw)
            continue

        score_map = score_maps[mid]

        n_covered = sum(
            smi in score_map
            for smi in candidates[
                SDR_MIN_RANK - 1:SDR_MAX_RANK
            ]
        )

        if n_covered < SDR_MIN_COVERED:
            new_predictions.append(raw)
            continue

        eligible_count += 1

        reranked = sdr_rerank_candidates(
            candidates,
            score_map,
        )

        if reranked != candidates:

            changed_count += 1

            moved_candidates += sum(
                a != b
                for a, b in zip(
                    candidates,
                    reranked,
                )
            )

            rank1_changes += int(
                candidates[0] != reranked[0]
            )

            new_predictions.append(
                sep.join(reranked)
            )

        else:
            new_predictions.append(raw)

    # Final validation before replacing submission.csv.

    assert rank1_changes == 0
    assert len(new_predictions) == len(sub)

    audit = {
        "status": "success",
        "lambda": SDR_LAM,
        "blend": SDR_BLEND,
        "max_shift": SDR_MAX_SHIFT,
        "total_molecules": len(sub),
        "scored_molecules": len(score_maps),
        "eligible_molecules": eligible_count,
        "reranked_molecules": changed_count,
        "moved_candidates": moved_candidates,
        "rank1_changes": rank1_changes,
    }

    if changed_count > 0:

        sub[col] = new_predictions

        sub.to_csv(
            SDR_TEMP,
            index=False,
        )

        check = pd.read_csv(
            SDR_TEMP,
            dtype=str,
            keep_default_na=False,
        )

        assert check.columns.tolist() == sub.columns.tolist()
        assert check["molecule_id"].tolist() == sub["molecule_id"].tolist()
        assert check[col].tolist() == new_predictions

    with open(SDR_AUDIT, "w") as f:
        json.dump(audit, f, indent=2)

    if changed_count > 0:
        os.replace(SDR_TEMP, SDR_SUB)

    print("[SDR] Completed.")
    print(json.dumps(audit, indent=2))
    print("[SDR] Submission:", SDR_SUB)


# ------------------------------------------------------------
# Fail-safe execution
# ------------------------------------------------------------

try:

    run_sdr()

except Exception as sdr_error:

    if SDR_TEMP.is_file():
        SDR_TEMP.unlink()

    print(
        f"[SDR] Non-fatal error: {sdr_error}",
        flush=True,
    )

    print(
        "[SDR] Original submission preserved.",
        flush=True,
    )
"""Group paired spectrum scores and adjudicate the two leaders of a STRAT list."""

import math
import re
import statistics


def _finite_number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _energy_bins(value):
    # The query parquet uses list<double>, including stepped acquisitions.
    if hasattr(value, "tolist"):
        value = value.tolist()
    values = value if isinstance(value, (list, tuple)) else (value,)
    if not values:
        return None
    bins = set()
    for item in values:
        ev = _finite_number(item)
        if ev is None or ev < 0:
            return None
        bins.add(10 * math.floor(ev / 10))
    return tuple(sorted(bins))


def _adduct_label(adduct, polarity):
    if not isinstance(adduct, str):
        return None
    # Preserve case in chemical formulas (Co and CO are different).
    adduct = "".join(adduct.split()).replace("−", "-")
    body = r"\d*M(?:[+-][A-Za-z0-9().]+)*"
    if adduct.startswith("["):
        match = re.fullmatch(r"\[(" + body + r")\](\d*[+-])?", adduct)
    else:
        # A terminal digit before an unbracketed sign could belong to the
        # formula or the charge. Abstain rather than create an ambiguous vote.
        if re.search(r"\d[+-]$", adduct):
            return None
        match = re.fullmatch(r"(" + body + r")([+-])?", adduct)
    if not match:
        return None
    formula, charge = match.groups()
    if not charge:
        # Recover standard singly charged adducts only when the formula
        # establishes their charge. Acquisition polarity alone gives no magnitude.
        ion = re.sub(r"^\d*M", "", formula)
        if ion in {"+H", "+Na", "+K", "+Li", "+NH4"}:
            charge = "+"
        elif ion in {"-H", "+Cl", "+Br", "+CH2O2-H"}:
            charge = "-"
        else:
            return None
    sign = charge[-1]
    magnitude = int(charge[:-1] or "1")
    if magnitude < 1 or sign != ("+" if polarity == "positive" else "-"):
        return None
    return f"[{formula}]{magnitude if magnitude != 1 else ''}{sign}"


def _condition(row):
    mode = str(row.get("ionization_mode")).strip().lower()
    polarity = {"+": "positive", "pos": "positive", "positive": "positive",
                "-": "negative", "neg": "negative", "negative": "negative"}.get(mode)
    if not polarity:
        return None
    adduct = _adduct_label(row.get("adduct"), polarity)
    if adduct is None:
        return None
    bins = _energy_bins(row.get("collision_energy_ev"))
    return (polarity, adduct, bins) if bins else None


def _observation(row):
    spectrum_id = row.get("spectrum_id")
    a = _finite_number(row.get("score_a"))
    b = _finite_number(row.get("score_b"))
    delta = _finite_number(b - a) if a is not None and b is not None else None
    return {"spectrum_id": str(spectrum_id) if spectrum_id is not None else None,
            "score_a": a, "score_b": b, "b_minus_a": delta}


def adjudicate(ranked, spectrum_rows, *, enabled=False, min_groups=2, group_win_frac=2/3):
    """Return original candidate strings in final order and JSON-serializable voting evidence.

    Each input row corresponds to one original acquisition, with optional aligned
    scores for the final pair. A group votes only from finite same-spectrum pairs.
    """
    if not isinstance(min_groups, int) or min_groups < 1 or not 0 < group_win_frac <= 1:
        raise ValueError("min_groups must be a positive integer and group_win_frac in (0, 1]")

    result = list(ranked)
    grouped = {}
    ungrouped = []
    for row in spectrum_rows:
        obs = _observation(row)
        condition = _condition(row)
        if condition is None:
            ungrouped.append(obs)
        else:
            grouped.setdefault(condition, []).append(obs)

    groups = []
    n_valid = n_wins = 0
    for (polarity, adduct, bins), observations in sorted(grouped.items()):
        deltas = [obs["b_minus_a"] for obs in observations if obs["b_minus_a"] is not None]
        median = statistics.median(deltas) if deltas else None
        winner = None
        if median is not None:
            n_valid += 1
            winner = "B" if median > 0 else ("A" if median < 0 else "tie")
            n_wins += winner == "B"
        groups.append({"ionization_mode": polarity, "adduct": adduct,
                       "ce_bin_lowers_ev": list(bins), "n_spectra": len(observations),
                       "n_paired": len(deltas), "median_b_minus_a": median,
                       "winner": winner, "spectra": observations})

    fraction = n_wins / n_valid if n_valid else None
    if len(result) < 2:
        reason = "no_top_pair"
    elif result[0] == result[1]:
        reason = "same_candidate"
    elif n_valid == 0:
        reason = "no_valid_group"
    elif n_valid < min_groups:
        reason = "too_few_groups"
    elif fraction < group_win_frac:
        reason = "below_win_fraction"
    else:
        reason = "swapped" if enabled else "disabled"
    swapped = reason == "swapped"
    if swapped:
        result[0], result[1] = result[1], result[0]
    return result, {"groups": groups, "ungrouped_spectra": ungrouped,
                    "n_valid_groups": n_valid, "n_b_wins": n_wins, "b_win_fraction": fraction,
                    "gate_passed": reason in {"swapped", "disabled"}, "swapped": swapped,
                    "reason": reason}

def e1_pool(work, rankings, spectrum_candidates, analog_seen=None):
    """Summarize distinct candidate connectivity keys seen for each processed molecule."""
    import json
    import math
    import re
    from functools import lru_cache
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from rdkit import Chem

    root = Path(work)
    states = {
        mid: dict(pool=set(), neural=set(), spectra=set(), sources=set(), direct=None,
                  direct_source=None, library_max=None)
        for mid in rankings
    }
    errors = []

    def raw_key(value):
        return isinstance(value, str) and re.fullmatch(r'[A-Z]{14}', value) is not None

    @lru_cache(maxsize=65536)
    def smiles_key(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                key = Chem.MolToInchiKey(mol)[:14]
                if raw_key(key):
                    return key
        except (ValueError, RuntimeError):
            pass
        return None

    def add_smiles(values, dest):
        if isinstance(values, str):
            values = [values]
        for smiles in values or ():
            if isinstance(smiles, str) and smiles:
                key = smiles_key(smiles)
                if key:
                    dest.add(key)

    def finite(value):
        try:
            value = float(value)
            return value if math.isfinite(value) else None
        except (TypeError, ValueError, OverflowError):
            return None

    def read_json(name):
        path = root / name
        if path.is_file():
            try:
                obj = json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(obj, dict):
                    raise ValueError('Expected JSON object')
                return obj
            except (ValueError, OSError) as exc:
                errors.append(f'{name} ({type(exc).__name__})')
        return {}

    e004 = read_json('e004_candidate_inputs.json')
    p5 = read_json('p5tail_e1.json').get('molecules_data') or {}
    vt = read_json('vt_lists.json')
    analog = read_json('analog_cands.json')
    truthy = (True, 1, 'True', 'true', '1')

    for mid, state in states.items():
        pool = state['pool']
        sources = state['sources']
        add_smiles(rankings[mid], pool)
        if pool:
            sources.add('final')

        for group in ('prefusion', 'base_tail', 'fusion_overflow', 'engine2', 'pubchem'):
            entry = (e004.get(group) or {}).get(mid)
            if isinstance(entry, dict):
                entry = entry.get({'engine2': 'smiles', 'pubchem': 'pc'}.get(group, 'smiles'))
            if entry:
                add_smiles(entry, pool)
                sources.add('e004')

        record = p5.get(mid) or {}
        for field, smiles_index in [('base', 0), ('gen', 1)]:
            for candidate in record.get(field) or ():
                if isinstance(candidate, (list, tuple)) and len(candidate) > smiles_index:
                    add_smiles(candidate[smiles_index], pool)
                    sources.add('p5')

        record = vt.get(mid) or {}
        if record:
            for field in ('keys', 'tower_keys'):
                pool.update(k for k in record.get(field) or () if raw_key(k))
            add_smiles(record.get('smiles'), pool)
            sources.add('vt')

        record = analog.get(mid) or {}
        if record:
            pool.update(k for k in record.get('cands') or {} if raw_key(k))
            sources.add('analog_dump')
            state['direct'] = finite(record.get('direct'))
            if state['direct'] is not None:
                state['direct_source'] = 'analog_dump'
        if mid in (analog_seen or {}):
            dm, keys = analog_seen[mid]
            pool.update(k for k in keys or () if raw_key(k))
            sources.add('analog_runtime')
            measured = finite(dm)
            if measured is not None:
                state['direct'], state['direct_source'] = measured, 'analog_runtime'

        add_smiles(spectrum_candidates.get(mid), state['spectra'])
        state['neural'].update(state['spectra'])
        if state['spectra']:
            sources.add('per_spectrum')

    evidence_names = ('frozen_candidate_evidence', 'outsider_evidence')
    neural_names = ('neural_candidate_features', 'outsider_neural_features',
                    'neural_public', 'neural_ours', 'outsider_public', 'outsider_ours')
    for name in (*evidence_names, *neural_names):
        path = root / (name + '.parquet')
        if not path.is_file():
            continue
        try:
            table = pq.ParquetFile(path)
            wanted = ['molecule_id', 'smiles', 'processed', 'library_max', 'neural_ok', 'neural_score']
            columns = [c for c in wanted if c in table.schema_arrow.names]
            if not {'molecule_id', 'smiles'} <= set(columns):
                raise ValueError('Missing candidate columns')
            frame = table.read(columns=columns, use_threads=False).to_pandas()
            frame = frame[frame.molecule_id.isin(states)]
            if 'processed' in frame:
                frame = frame[frame.processed.isin(truthy)]
            for mid, group in frame.groupby('molecule_id', sort=False):
                state = states[mid]
                add_smiles(group.smiles.tolist(), state['pool'])
                state['sources'].add(name)
                if name == 'frozen_candidate_evidence' and 'library_max' in group:
                    maxima = pd.to_numeric(group.library_max, errors='coerce')
                    state['library_max'] = finite(maxima[np.isfinite(maxima)].max())
                if {'neural_ok', 'neural_score'} <= set(columns):
                    valid = group.neural_ok.isin(truthy) & np.isfinite(pd.to_numeric(group.neural_score, errors='coerce'))
                    add_smiles(group.loc[valid, 'smiles'].tolist(), state['neural'])
        except (ValueError, OSError, TypeError) as exc:
            errors.append(f'{path.name} ({type(exc).__name__})')

    summary = {}
    for mid, state in states.items():
        state['pool'].update(state['neural'])
        summary[mid] = dict(
            n_candidates=len(state['pool']),
            n_neural_candidates=len(state['neural']),
            n_spectrum_candidates=len(state['spectra']),
            direct_match_max=state['direct'],
            direct_match_source=state['direct_source'],
            library_max=state['library_max'],
            pool_sources='|'.join(sorted(state['sources'])),
            pool_read_errors='|'.join(errors),
        )
    return summary

"""Apply E1 to 527's post-STRAT CSV and emit molecule-level evidence."""

import csv
import json
import operator
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd
from rdkit import Chem

if 'adjudicate' not in globals():
    from .e1_head import adjudicate, _finite_number
    from .e1_pool import e1_pool


@lru_cache(maxsize=65536)
def _e1_canonical(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else None


def _e1_read_queries(work, comp, submission_ids, is_rerun):
    columns = ['molecule_id', 'spectrum_id', 'ionization_mode', 'adduct', 'collision_energy_ev']
    effective = work / 'effective_query_spectra.parquet'
    data = pd.read_parquet(effective if effective.exists() else comp / 'test.parquet', columns=columns)
    data['molecule_id'] = data.molecule_id.astype(str)
    groups = {mid: group.to_dict('records') for mid, group in data.groupby('molecule_id', sort=False)}
    if is_rerun:
        active = set(submission_ids)
        missing = active.difference(groups)
        if missing and effective.exists() and (comp / 'test.parquet').exists():
            raw = pd.read_parquet(comp / 'test.parquet', columns=columns)
            raw['molecule_id'] = raw.molecule_id.astype(str)
            for mid, group in raw[raw.molecule_id.isin(missing)].groupby('molecule_id', sort=False):
                groups[mid] = group.to_dict('records')
    elif effective.exists():
        active = set(groups)
    else:
        # 527's frozen table distinguishes the 12 processed molecules from padding.
        frozen = work / 'frozen_candidate_evidence.parquet'
        if frozen.exists():
            import pyarrow.parquet as pq
            has_flag = 'processed' in pq.read_schema(frozen).names
        else:
            has_flag = False
        if has_flag:
            ids = pd.read_parquet(frozen, columns=['molecule_id', 'processed'])
            active = set(ids.loc[ids.processed.eq(True), 'molecule_id'].astype(str))
        else:
            # Same visible-ID selection as cell 30 in the pinned 527 inner notebook.
            active = set(submission_ids) if len(submission_ids) <= 12 else set(sorted(groups)[:12])
    return {mid: groups.get(mid, []) for mid in submission_ids if mid in active}


def _e1_load_scores(work, queries):
    # Every score must identify both the original spectrum and its row in this molecule.
    coordinates = {}
    for mid, rows in queries.items():
        ids = [str(r['spectrum_id']) if pd.notna(r['spectrum_id']) else '' for r in rows]
        counts = Counter(ids)
        coordinates[mid] = {sid: i for i, sid in enumerate(ids) if sid.strip() and counts[sid] == 1}
    scores = defaultdict(dict)
    cache_status = {}
    columns = ['molecule_id', 'smiles', 'spectrum_ids', 'spectrum_ordinals', 'scores']
    for pool in ('frozen', 'outsider'):
        path = work / f'e1_{pool}_spectra.parquet'
        if not path.exists():
            cache_status[pool] = 'missing'
            continue
        try:
            frame = pd.read_parquet(path, columns=columns)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            cache_status[pool] = f'unreadable ({type(exc).__name__})'
            continue
        rejected = 0
        for mid, smi, ids, ordinals, values in frame.itertuples(index=False, name=None):
            mid = str(mid)
            if mid not in coordinates:
                continue
            canonical = _e1_canonical(smi)
            try:
                if not canonical or not len(ids) == len(ordinals) == len(values):
                    rejected += 1
                    continue
                for sid, ordinal, raw in zip(ids, ordinals, values):
                    sid = str(sid)
                    score = _finite_number(raw)
                    if score is None or coordinates[mid].get(sid) != operator.index(ordinal):
                        rejected += 1
                        continue
                    by_id = scores[mid].setdefault(canonical, {})
                    # Colliding representations with inconsistent scores are ambiguous.
                    if sid in by_id and by_id[sid] != score:
                        by_id[sid] = None
                        rejected += 1
                    else:
                        by_id[sid] = score
            except (TypeError, ValueError, OverflowError):
                rejected += 1
        cache_status[pool] = f'rejected_entries={rejected}' if rejected else 'ok'
    return scores, cache_status


def _e1_dump_table(path, records, fields):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def run_e1(work, comp, *, enabled, min_groups, group_win_frac, is_rerun, analog_seen=None):
    work, comp = Path(work), Path(comp)
    submission = work / 'submission.csv'
    with submission.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        original = list(reader)
    ids = [r['molecule_id'] for r in original]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate molecule IDs in post-STRAT submission')
    queries = _e1_read_queries(work, comp, ids, is_rerun)
    rankings = {r['molecule_id']: r['smiles'].split(';') for r in original if r['molecule_id'] in queries}
    scores, cache_status = _e1_load_scores(work, queries)
    covered = {mid: {s for s, by_id in bucket.items() if any(v is not None for v in by_id.values())}
               for mid, bucket in scores.items()}
    pool = e1_pool(work, rankings, covered, analog_seen=analog_seen)

    diagnostics, summary, changes = [], [], {}
    for mid, ranked in rankings.items():
        first_five = [_e1_canonical(s) for s in ranked[:5]]
        a = first_five[0]
        b = first_five[1] if len(first_five) > 1 else None
        bucket = scores.get(mid, {})
        rows, gaps = [], []
        for row in queries[mid]:
            sid = str(row['spectrum_id'])
            sa = bucket.get(a, {}).get(sid)
            sb = bucket.get(b, {}).get(sid)
            rows.append(dict(row, score_a=sa, score_b=sb))
            if sa is not None and sb is not None:
                gaps.append(sa - sb)
        # Canonical identity is for cache lookup and display. CSV updates swap the original tokens.
        _, vote = adjudicate(first_five, rows, enabled=enabled, min_groups=min_groups,
                             group_win_frac=group_win_frac)
        after = ranked.copy()
        if vote['swapped']:
            after[0], after[1] = after[1], after[0]
            changes[mid] = ';'.join(after)
        diagnostics.append(dict(molecule_id=mid, n_spectra=len(rows), top1_smiles=a, top2_smiles=b,
                                top5_before=first_five, top5_after=[_e1_canonical(s) for s in after[:5]],
                                enabled=enabled, min_groups=min_groups, group_win_frac=group_win_frac,
                                n_paired_spectra=len(gaps), score_cache=cache_status, **vote))
        summary.append(dict(molecule_id=mid, **pool[mid], top1_top2_gap=sum(gaps)/len(gaps) if gaps else None))

    output = work / 'e1_diag.json'
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(diagnostics, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    tmp.replace(output)
    columns = list(summary[0]) if summary else [
        'molecule_id', 'n_candidates', 'n_neural_candidates', 'n_spectrum_candidates',
        'direct_match_max', 'library_max', 'top1_top2_gap']
    _e1_dump_table(work / 'cand_pool_summary.csv', summary, columns)
    if changes:
        for record in original:
            if record['molecule_id'] in changes:
                record['smiles'] = changes[record['molecule_id']]
        _e1_dump_table(submission, original, fields)
    print(f'[E1] molecules={len(diagnostics)} gate={sum(d["gate_passed"] for d in diagnostics)} '
          f'swaps={len(changes)} enabled={enabled}')


run_e1(ROOT, COMP, enabled=E1_MULTISPEC_ADJUDICATE, min_groups=E1_MIN_GROUPS,
       group_win_frac=E1_GROUP_WIN_FRAC, is_rerun=IS_RERUN,
       analog_seen=globals().get('_e1_analog_seen'))

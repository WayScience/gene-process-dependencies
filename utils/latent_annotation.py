"""
Shared, top-level pathway/drug-to-latent-dimension annotation core: given
an ensemble-wide GSEA/drug-correlation candidate table, decide which
pathway/drug gets permanently pinned to which single (model, dim, init)
latent slot, and score a new sample against those slots. Used by module 8
(Largaespada analysis) and, nominally, by modules 4 and 6's own pinwheel
scripts (both currently broken for unrelated, pre-existing reasons as of
this writing, so not live consumers today).

Split out of utils/pinwheels.py, which now holds only plot_pinwheel - the
statistical/assignment logic here had outgrown a file named after one
specific plot type, with zero test coverage to match (see
utils/tests/test_latent_annotation.py).
"""

import numpy as np
import pandas as pd

from pinwheels import plot_pinwheel


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg FDR-adjusted q-values for an array of p-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(q_sorted, 0, 1)
    return q


def filter_significant_candidates(df, p_col="p_value", q_threshold=0.05, extra_mask=None, effect_col=None, min_abs_effect=None):
    """
    Filters a candidate table (every tested pathway/drug x signature pair,
    not a pre-filtered subset) to the ones significant after Benjamini-
    Hochberg correction, replacing a bare nominal p-value cutoff.

    extra_mask (optional): a boolean mask applied BEFORE correction - it
    defines the family of tests being corrected together (e.g. excluding
    shuffled/negative-control rows, which aren't real tests), not a
    post-hoc filter. Correcting an already-pre-filtered-by-p-value subset
    would answer the wrong question, so this function always expects the
    full candidate pool (minus any such family-defining exclusion) as
    input, never one already thresholded by p_col.

    effect_col/min_abs_effect (optional): an additional filter on
    |df[effect_col]| applied AFTER the BH correction - a plain effect-size
    gate (e.g. drugs' existing |pearson_correlation| > 0.15), a separate
    concern from multiple-testing correction, not folded into the q-value.

    Adds a "q_value" column to the returned rows.
    """
    candidates = df[extra_mask] if extra_mask is not None else df
    # A non-finite p-value (e.g. a drug with zero-variance response across
    # the shared cell lines, where the correlation/t-stat is undefined) is
    # not a valid test and must not enter the correction family - BH's
    # cumulative-minimum step propagates a single NaN to every q-value in
    # the family, which would otherwise silently drop every candidate.
    candidates = candidates[np.isfinite(candidates[p_col].to_numpy(dtype=float))]
    result = candidates.copy()
    result["q_value"] = benjamini_hochberg(result[p_col].to_numpy())
    result = result[result["q_value"] <= q_threshold]
    if effect_col is not None and min_abs_effect is not None:
        result = result[result[effect_col].abs() >= min_abs_effect]
    return result


def filter_overloaded_slots(df, max_pileup=30, slot_cols=("z", "model", "full_model_z", "init")):
    """
    Drops every candidate row belonging to a latent slot (one (model,
    full_model_z, init, z) combination) where more than max_pileup
    pathways/complexes are simultaneously significant - a direct,
    symptom-level filter, not a proxy for an assumed root cause.

    Two named, literature-backed root-cause heuristics were tried first
    and rejected empirically against this ensemble, not on theoretical
    grounds: VAE posterior collapse (the Burda et al. 2016 active-units
    metric, computed from each VAE's real encoder over the real training
    data across all 405 saved VAE models) had ~zero correlation with
    pile-up size (Spearman rho in [-0.005, -0.003] across the three VAE
    variants, all p>0.68); an NMF first-component/magnitude-artifact
    heuristic (within-model weight-std percentile, checked across all 27
    saved NMF models) likewise had rho=0.043, p=0.15. Both of the single
    anecdotal dimensions that motivated these heuristics turned out to be
    coincidental outliers, not instances of a generalizable pattern - see
    the stress-test history in memory/commit messages before reviving
    either. Filtering directly on the measured pile-up count itself,
    instead, needs no unverified cause and empirically catches the actual
    problem (extreme pathway/complex pile-ups seen at specific slots
    across every algorithm, not just one) by construction.

    This operates on slots, not individual pathway rows: a slot with 31
    simultaneously-significant pathways has all 31 of those candidate
    rows removed, not just the excess over max_pileup - once a slot is
    judged too generic to trust for assignment, none of its candidates
    should win it, including ones that might otherwise have looked like
    a clean, low-pileup winner.

    Call this on the full significant-candidate table (filter_significant_candidates's
    output) before assign_unique_latent_dims, so excluded slots are never
    eligible to be any pathway's/drug's winning assignment, rather than
    filtering assign_unique_latent_dims's output after the fact (which
    would be too late - the slot could already have been claimed).

    Returns (filtered_df, excluded_slots): excluded_slots is a DataFrame
    with one row per excluded slot (slot_cols plus "pileup_size"), for
    logging/reporting how many and which slots were dropped - this is
    exactly the kind of silent, consequential exclusion that should never
    happen invisibly.
    """
    slot_sizes = df.groupby(list(slot_cols)).size().rename("pileup_size").reset_index()
    excluded_slots = slot_sizes[slot_sizes["pileup_size"] >= max_pileup]
    excluded_keys = set(map(tuple, excluded_slots[list(slot_cols)].to_numpy()))
    is_excluded = df[list(slot_cols)].apply(tuple, axis=1).isin(excluded_keys)
    return df[~is_excluded], excluded_slots


def compute_and_plot_latent_scores(model_id, latent_df, comp_df, id, score, name, make_plot=True, metadata_cols=(), extra_cols=()):
    """
    Computes pathway scores based on latent dimensions and generates a pinwheel plot.

    Parameters:
        model_id (str): Identifier for the model.
        latent_df (DataFrame): DataFrame containing latent dimension scores.
        comp_df (DataFrame): DataFrame containing pathway or drug comparison scores.
        id (str): Column name for pathway or drug identifiers.
        score (str): Column name for the score used in calculations.
        name (str): Type of plot - e.g. pathway or drug.
        make_plot (bool): Whether to generate and save a pinwheel plot. Default True,
            matching prior behavior; pass False to compute scores without plotting.
        metadata_cols (iterable of str): any extra, non-latent columns latent_df
            carries beyond the standard ModelID/model/latent_dim_total/init/seed
            columns (e.g. module 8 attaches whatever per-sample metadata came
            with a new dataset). Must be passed explicitly by the caller, who
            knows what it attached - a metadata column can be numeric (so a
            dtype check doesn't exclude it) and isn't guaranteed to avoid any
            particular name pattern (so a label-pattern check doesn't either).
        extra_cols (iterable of str): any columns on comp_df beyond the
            standard id/latent_dim_total/init/model/z/score set that should
            also survive into the returned table (e.g. assign_unique_latent_dims's
            n_candidates/assignment_score/shared_slot_with) - without this,
            they're silently dropped by the column selection below.
    """
    # Filter by ModelID
    latent_filtered = latent_df[latent_df["ModelID"] == model_id].copy()

    # Melt latent dataframe. value_vars is restricted to the actual latent
    # columns, identified as "every column that isn't an id_var or a
    # caller-declared metadata column" - not by dtype or name pattern, since
    # a metadata column can be numeric and/or digit-named just as validly as
    # a real latent column (this is what broke before: an exclude list that
    # didn't know about module 8's SUZ12/NF1/type columns, then a dtype/regex
    # check that couldn't tell a numeric metadata column from a real one).
    id_vars = ["ModelID", "model", "latent_dim_total", "init", "seed"]
    exclude = set(id_vars) | set(metadata_cols)
    z_columns = [c for c in latent_filtered.columns if c not in exclude]
    latent_long = latent_filtered.melt(
        id_vars=id_vars,
        value_vars=z_columns,
        var_name="z",  # Latent dimension names
        value_name="latent_score"
    )

    # Convert z from string to int. This assumes every latent column is
    # named "z_<int>" (PCA/ICA/NMF) or plain "<int>" (VAE variants) - the
    # only two conventions any model type in this project currently uses.
    latent_long["z"] = latent_long["z"].astype(str).str.replace(r"^z_", "", regex=True).astype(int)

    # Prepare GSEA/drug dataframe
    comp_long = comp_df.rename(columns={"full_model_z": "latent_dim_total"}).copy()
    comp_long = comp_long[[id, "latent_dim_total", "init", "model", "z", score] + list(extra_cols)]
    comp_long["z"] = comp_long["z"].astype(str).str.replace(r"^z_", "", regex=True).astype(int)

    # Merge latent and GSEA data while keeping only one "model" and "init"
    merged_df = latent_long.merge(
        comp_long,
        on=["z", "model", "latent_dim_total", "init"],
        how="inner"
    )

    # Compute final pathway scores. Using merged_df[score] here, not comp_long[score]:
    # merged_df is the result of an inner join and has its own fresh index, which
    # doesn't line up with comp_long's original index or length. Multiplying against
    # comp_long[score] directly silently misaligns rows (and can introduce NaNs) rather
    # than raising, so it must use the copy of the column that actually survived the merge.
    #
    # Signed, not abs()'d: the sign now carries real information - positive
    # means this sample sits on the side of the latent axis that originally
    # drove the association, negative means the opposite side. Collapsing
    # that to magnitude-only threw away information the new sample's own
    # latent_score actually carries. Callers that need a non-negative value
    # (e.g. a pinwheel plot's radius) take abs()/clip at that point instead.
    merged_df["pathway_score"] = merged_df["latent_score"] * merged_df[score]
    merged_df = merged_df.dropna(subset=["pathway_score"])

    print(model_id)

    if make_plot:
        plot_pinwheel(model_id, merged_df, id, name)

    return merged_df


def _top_k_median(scores, ascending, k=3):
    """
    The median of a group's top-k most extreme scores (k or fewer if the
    group has fewer candidates than k) - "most extreme" meaning largest
    when ascending=False, smallest (most negative) when ascending=True,
    matching assign_unique_latent_dims's own is_drug convention. Used to
    rank a pathway/drug for assignment by more than just its single best
    hit, so one lucky/unlucky draw among many candidates doesn't look
    identical to a pathway where several independent hits agree.
    """
    ordered = sorted(scores, reverse=not ascending)
    top_k = ordered[: min(k, len(ordered))]
    return float(np.median(top_k))


def assign_unique_latent_dims(df, score_col, target_col, latent_col="z"):
    """
    Assigns each pathway/drug to the best available latent dimension
    without replacement, ranking pathways/drugs by a robustness-adjusted
    score (the median of their top-3 surviving candidates) rather than
    their single best hit - a pathway/drug with only one surviving
    candidate anywhere in the ensemble is not dropped (see n_candidates
    below), just ranked lower than one several independent hits agree on.
    Rows with a non-finite score_col (inf/-inf/nan) are excluded from the
    candidate pool entirely before ranking - see the comment at the
    score_col filter below.

    Parameters:
    - df (pd.DataFrame): DataFrame containing pathways/drugs and their corresponding latent dimensions.
    - score_col (str): Column name for the enrichment score (e.g., "gsea_es_score", "drug_es_score").
    - target_col (str): Column name for the pathway or drug.
    - latent_col (str): Column name for the latent dimension (default: "z").

    Returns:
    - pd.DataFrame: one assigned row per pathway/drug, with two added
      columns: n_candidates (how many surviving candidates it had,
      ensemble-wide, before this assignment step - a corroboration
      count, not gated on) and assignment_score (the robustness score
      it was ranked by).
    """
    original_columns = list(df.columns)

    # Check to see if score is pearson correlation or not, so the ordering is the correct direction. GSEA results are non-directional, pearson correlation is
    is_drug = score_col == "pearson_correlation"

    # Ranking/sorting is by magnitude only, via a separate column - never by
    # mutating score_col itself. score_col is signed and that sign is real
    # information consumed downstream (compute_and_plot_latent_scores
    # multiplies it into pathway_score); abs()-ing it in place here used to
    # silently flip the sign of the final score for any negative GSEA/drug
    # hit. "Most important" is highest abs() for GSEA, most negative
    # (smallest raw value) for pearson correlation.
    df = df.copy()
    # A non-finite score_col (e.g. nes_score == inf, seen in practice for a
    # handful of CORUM pathways whose observed enrichment exceeds every
    # permutation in blitzgsea's null - p_value == 0 exactly) is a
    # computational artifact, not real evidence, but ranks as "best" under
    # abs()-magnitude ordering - letting it win assignment, then get
    # dropped later for being non-finite, silently wastes that pathway's
    # only slot. Excluding it from the candidate pool entirely (not just
    # from the final winner) lets a pathway with other real finite
    # candidates still be assigned on its genuine evidence, and correctly
    # leaves a pathway with zero finite candidates unassigned rather than
    # pinned to a slot it can never actually keep.
    df = df[np.isfinite(df[score_col].to_numpy(dtype=float))]
    df["_rank_key"] = df[score_col].abs() if not is_drug else df[score_col]

    # Sort so that the most important values are first (highest abs for GSEA, most negative for pearson correlation)
    df_sorted = df.sort_values("_rank_key", ascending=is_drug).copy()

    # Track used latent dimensions and their associated pathways
    used_latents = {}
    assigned_rows = []

    # Group by pathway or drug to process each one sequentially
    grouped = df_sorted.groupby(target_col)

    # Process the most important groups first: highest abs score for GSEA
    # (reverse=True, since is_drug=False), most negative correlation for
    # drugs (reverse=False, since ascending=True on _rank_key already put
    # the most negative first - reverse=True would undo that and process
    # the weakest drug correlations first instead).
    sorted_groups = sorted(
        grouped,
        key=lambda group: _top_k_median(group[1]["_rank_key"].tolist(), ascending=is_drug),
        reverse=not is_drug,
    )

    for pathway, group in sorted_groups:
        print(f"Processing pathway: {pathway}")

        # Filter out rows with already used latent dimensions
        available_latents = group[~group.apply(
            lambda r: (r[latent_col], r['model'], r['full_model_z'], r['init']) in used_latents.keys(), axis=1)]

        if available_latents.empty:
            print(f"No unused latent dimensions left for pathway {pathway}.")
            continue  # Skip to the next pathway

        # Sort by rank magnitude (descending for GSEA, ascending for drugs)
        # to pick the top available latent dimension - score_col itself
        # stays untouched/signed throughout.
        best_latent = available_latents.sort_values(by="_rank_key", ascending=is_drug).head(1).iloc[0].copy()
        best_latent["n_candidates"] = len(group)
        best_latent["assignment_score"] = _top_k_median(group["_rank_key"].tolist(), ascending=is_drug)

        # Record the assignment
        latent_key = (best_latent[latent_col], best_latent['model'], best_latent['full_model_z'], best_latent['init'])
        used_latents[latent_key] = pathway  # Assign the latent dimension to the pathway
        assigned_rows.append(best_latent)  # Add to assigned rows

        print(f"Assigned latent dimension {best_latent[latent_col]} for model {best_latent['model']}, {best_latent['full_model_z']}, init {best_latent['init']} to pathway {pathway}.")

    # Convert list of assigned rows back to DataFrame. When nothing survives
    # assignment (e.g. every candidate was filtered out upstream), still
    # return the input's columns plus n_candidates/assignment_score rather
    # than a zero-column frame - callers (scoring, export) select columns by
    # name on the result unconditionally, empty or not.
    if assigned_rows:
        result = pd.DataFrame(assigned_rows)
    else:
        result = pd.DataFrame(columns=original_columns + ["n_candidates", "assignment_score"])
    return result.drop(columns=["_rank_key"], errors="ignore")


def flag_shared_latent_slots(categories, latent_col="z"):
    """
    Cross-checks the independently-assigned results of several categories
    (e.g. CORUM, Reactome, drugs - each its own assign_unique_latent_dims()
    call) and flags where two categories landed on the identical
    (model, full_model_z, init, latent_col) slot - CORUM/Reactome/drugs
    are assigned independently by design (not one combined assignment),
    so this is possible and silent otherwise: two "independent" hits for
    a sample could be mechanically the same latent_score under two names.
    Purely diagnostic - never changes any assignment.

    Parameters:
    - categories: list of (label, assigned_df, target_col) tuples, one
      per category, each assigned_df the result of assign_unique_latent_dims.
    - latent_col (str): Column name for the latent dimension (default: "z").

    Returns:
    - list of dataframes, same order/shape as the input assigned_dfs, each
      with a new "shared_slot_with" column: a list of "label: name"
      strings for every other category sharing that row's exact slot
      (empty list if none).
    """
    def slot_key(row):
        return (row["model"], row["full_model_z"], row["init"], row[latent_col])

    slot_index = {}
    for label, assigned_df, target_col in categories:
        for _, row in assigned_df.iterrows():
            slot_index.setdefault(slot_key(row), []).append((label, row[target_col]))

    results = []
    for label, assigned_df, target_col in categories:
        shared_slot_with = []
        for _, row in assigned_df.iterrows():
            key = slot_key(row)
            others = [
                f"{other_label}: {other_name}"
                for other_label, other_name in slot_index[key]
                if not (other_label == label and other_name == row[target_col])
            ]
            shared_slot_with.append(others)
        out = assigned_df.copy()
        out["shared_slot_with"] = shared_slot_with
        results.append(out)
    return results


def weighted_set_cover(candidates, gene_sets, score_col, target_col,
                        min_new_genes=1, max_picks=20, coverage_target=0.95):
    """
    Greedy weighted set cover over a single latent slot's full pile of
    simultaneously-significant pathways/complexes (every row here is
    assumed to already share the same (model, full_model_z, init, z) -
    callers filter to one slot before calling this).

    Addresses a problem assign_unique_latent_dims's winner-take-all
    assignment doesn't: when dozens to hundreds of gene sets are
    significant at the same slot at once (confirmed empirically - some
    slots exceed 250), picking one winner and discarding the rest can
    throw away real, non-redundant signal just as easily as it throws
    away true duplicates. This produces a small, non-redundant SUMMARY
    of the pile instead: repeatedly pick whichever candidate maximizes
    (its own significance) x (how many genes it covers that no
    already-picked candidate already covers), remove those genes from
    play, and repeat. A near-duplicate of an already-picked pathway
    (e.g. two Reactome terms with ~100% gene overlap, seen in practice)
    contributes near-zero NEW coverage and is naturally dropped without
    any hand-set similarity threshold; a large but genuinely distinct
    pathway keeps contributing and keeps getting picked.

    This does not change which pathway "owns" the slot for
    assign_unique_latent_dims's exclusivity bookkeeping - it is a
    separate, additive interpretation layer over the full pile at an
    already-decided slot, not a replacement for the assignment step.

    Empirically (see the pilot against the real ensemble), this is not
    a magic compressor: a pile dominated by genuinely large, low-overlap
    pathways (most of what was actually found) still needs many picks to
    reach high coverage - that's the correct, honest behavior, not a
    tuning failure. It only collapses what is actually redundant.

    Parameters:
    - candidates (pd.DataFrame): rows for one slot's pile, with at least
      target_col (pathway/complex name) and score_col (e.g. nes_score -
      |score_col| is used as the significance weight; sign is not
      meaningful here the way it is for compute_and_plot_latent_scores).
    - gene_sets (dict[str, set]): the full gene-set library (e.g. from
      blitzgsea.enrichr.get_library), term name -> member genes. A
      candidate whose name isn't in gene_sets is skipped (contributes no
      genes, can never be picked) rather than raising - the candidate
      table and the live library can drift (e.g. a different library
      version) and that mismatch is a data issue to notice, not a reason
      to crash a shared summarization step.
    - min_new_genes: stop once the best remaining candidate would add
      fewer than this many previously-uncovered genes - the point where
      another pick would be functionally redundant, not just smaller.
    - max_picks: hard cap, independent of coverage_target, so one
      enormous pile with a long tail of small-but-technically-novel
      contributions can't produce an unreadably long "summary".
    - coverage_target: stop once this fraction of the pile's total gene
      universe (the union of every candidate's gene set) is covered.

    Returns (picks, universe_size):
    - picks: list of dicts, in selection order, each with "pathway"
      (the value from target_col), "weight" (|score_col| used to rank
      it), "new_genes_covered", and "cumulative_coverage" (fraction of
      universe_size covered by this pick and everything before it).
      Empty if candidates is empty or no candidate maps into gene_sets.
    - universe_size: total distinct genes across every candidate's gene
      set (0 if none mapped) - the denominator cumulative_coverage is
      computed against, and a useful "how big was this pile really"
      number on its own.
    """
    universe = set()
    pathway_genes = {}
    weights = {}
    for _, row in candidates.iterrows():
        name = row[target_col]
        genes = gene_sets.get(name)
        if not genes:
            continue
        pathway_genes[name] = set(genes)
        weights[name] = abs(row[score_col])
        universe |= pathway_genes[name]

    covered = set()
    remaining = dict(pathway_genes)
    picks = []
    while remaining and len(picks) < max_picks:
        # min_new_genes filters which candidates are ELIGIBLE to win this
        # round, applied before ranking - not just a post-hoc check on
        # whichever candidate happens to score highest. A candidate that is
        # highly significant but nearly fully redundant with what's already
        # covered can still "win" the weight*coverage product over a less
        # significant but genuinely novel one; checking only the winner
        # would then halt the whole process even though other eligible,
        # non-redundant candidates remain.
        best_name, best_score, best_new = None, -1.0, 0
        for name, genes in remaining.items():
            new_genes = genes - covered
            if len(new_genes) < min_new_genes:
                continue
            score = weights[name] * len(new_genes)
            if score > best_score:
                best_name, best_score, best_new = name, score, len(new_genes)
        if best_name is None:
            break
        covered |= pathway_genes[best_name]
        picks.append({
            "pathway": best_name,
            "weight": weights[best_name],
            "new_genes_covered": best_new,
            "cumulative_coverage": len(covered) / len(universe) if universe else 0.0,
        })
        del remaining[best_name]
        if universe and len(covered) / len(universe) >= coverage_target:
            break
    return picks, len(universe)


def summarize_latent_slot_piles(sig_df, gene_sets, score_col, target_col,
                                 slot_cols=("z", "model", "full_model_z", "init"), **set_cover_kwargs):
    """
    Runs weighted_set_cover independently for every distinct slot in
    sig_df (every ensemble-wide significant candidate table has many
    pathways/complexes per slot, not just the one assign_unique_latent_dims
    eventually picks as the slot's "owner"). Meant to be joined onto an
    assign_unique_latent_dims result by slot_cols, so every assigned
    pathway/complex also carries a summary of everything else that was
    significant at its own slot - the redundancy-reduced alternative to
    silently discarding the rest of the pile.

    Parameters: see weighted_set_cover for gene_sets/score_col/target_col/
    **set_cover_kwargs. slot_cols defaults to the convention used
    throughout this module (assign_unique_latent_dims, flag_shared_latent_slots).

    Returns a DataFrame with one row per slot: slot_cols, "pile_size" (how
    many candidates were significant at that slot), "universe_size" (from
    weighted_set_cover), and "pile_summary" (the list of pick dicts,
    in selection order - the caller decides how much of it to surface,
    e.g. just the pathway names, or the full weight/coverage detail).
    """
    rows = []
    for slot_values, group in sig_df.groupby(list(slot_cols)):
        picks, universe_size = weighted_set_cover(group, gene_sets, score_col, target_col, **set_cover_kwargs)
        row = dict(zip(slot_cols, slot_values))
        row["pile_size"] = len(group)
        row["universe_size"] = universe_size
        row["pile_summary"] = picks
        rows.append(row)
    return pd.DataFrame(rows)

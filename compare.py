import re
import pandas as pd
from tqdm import tqdm
from chunking_mapping_2 import InformationUnitEvaluator

distinct_values = set([
    "all anatomical parts",
    "pellet",
    "butchery process",
    "avian egg",
    "small",
    "crimson or dark-purple red",
    "sweet",
    "below the chuck primal",
    "underside of animal",
    "bright",
    "juicy",
    "no stone and no pit",
    "rounded",
    "species",
    "black marked",
    "(nonflexible) breastbone tip",
    "tender meat",
    "herbaceous",
    "perennial",
    "woody",
    "highly recognized",
    "commercial product",
    "ground",
    "monosaccharide fructose",
    "duckling crumble",
    "furled",
    "multiple food layer",
    "solid and gas",
    "state of matter",
    "pasteurizing process",
    "unwanted or inediable",
    "fleshy",
    "fruit cluster",
    "cherry tomato size",
    "cherry tomato sweetnese",
    "oval plum tomato shape",
    "mild to medium",
    "harden process",
    "cranberry -like",
    "tart",
    "flower nectar",
    "no peel",
    "kidney shape",
    "sugar refinery",
    "Castanospermum",
    "complex",
    "natural",
    "8-14mm",
    "round",
    "scalloped",
    "shallow",
    "small toy top or flying saucer shape",
    "fruit wall",
    "chicken skin",
    "sausage",
    "from second rib to the sternum and costal cartilage, spanning the length of the Rib cage",
    "intercostal meat (below the back ribs)",
    "longer rib bones",
    "rib",
    "reproductive body",
    "group",
    "family",
    "Old World",
    "commonly grown outside Asia",
    "vine",
    "strong",
])


def parse_axiom(axiom: str) -> list[dict] | None:
    """
    Parse 'Generated equivalent axiom' into key-value pairs.
    Returns None if axiom is not EL++ or not parseable.

    Valid pattern: EquivalentTo: 'A' and ('B' some 'C') and ...
    - A, B, C are single quoted terms (may contain 'or', 'and' as words)
    - Rejects only when the VALUE of 'some' is itself a nested expression
      e.g. ('in taxon' some ('pomelo plant' and 'citrus')) → rejected
    """
    if not isinstance(axiom, str) or not axiom.strip():
        return None

    axiom = axiom.strip()

    marker     = "Not possible"
    marker_pos = axiom.lower().find(marker.lower())

    if marker_pos != -1:
        return None  # marker found

    body = axiom

    if not body:
        return None

    pairs = []

    # Split on ' and ' that is NOT inside parentheses
    # Walk character by character to split correctly
    parts = []
    depth = 0
    current = []
    i = 0
    while i < len(body):
        # Track parenthesis depth
        if body[i] == '(':
            depth += 1
            current.append(body[i])
            i += 1
        elif body[i] == ')':
            depth -= 1
            current.append(body[i])
            i += 1
        # Only split on ' and ' when outside parentheses
        elif depth == 0 and body[i:i+5] == ' and ':
            parts.append(''.join(current).strip())
            current = []
            i += 5
        else:
            current.append(body[i])
            i += 1
    if current:
        parts.append(''.join(current).strip())

    for part in parts:
        part = part.strip()

        # Pattern 1: plain quoted entity → key="is"
        # e.g. 'fruit' or 'orange or red fruit'
        # Pattern 1a: plain quoted entity → key="is"  e.g. 'fruit'
        plain_quoted = re.fullmatch(r"'([^']+)'", part)
        if plain_quoted:
            pairs.append(("is", plain_quoted.group(1).strip()))
            continue

        # Pattern 1b: plain unquoted single term → key="is"  e.g. seed, fruit, whole
        plain_unquoted = re.fullmatch(r"([A-Za-z][A-Za-z0-9 _-]*)", part)
        if plain_unquoted:
            pairs.append(("is", plain_unquoted.group(1).strip()))
            continue

        # Pattern 2: ('relation' some 'value') — value must be a plain quoted term
        # Reject if value contains nested parens: ('rel' some ('a' and 'b'))
        rel = re.fullmatch(r"\(\s*'([^']+)'\s+some\s+'([^']+)'\s*\)", part)
        if rel:
            pairs.append((rel.group(1).strip(), rel.group(2).strip()))
            continue

        # Pattern 3: ('relation' some term-without-quotes) — e.g. ('has quality' some whole)
        rel_unquoted = re.fullmatch(r"\(\s*'([^']+)'\s+some\s+([^')]+)\s*\)", part)
        if rel_unquoted:
            value = rel_unquoted.group(2).strip()
            # Reject if value contains nested parens (complex expression)
            if '(' in value or ')' in value:
                return None
            pairs.append((rel_unquoted.group(1).strip(), value))
            continue

        # Anything else (nested form, complex expression) → not valid EL++
        return None

    return pairs if pairs else None

def build_information_units(
    df_sheet1: pd.DataFrame,
    df_sheet2: pd.DataFrame,
    key_col: str = "key",
    value_col: str = "value",
) -> dict[str, list[dict]]:
    """
    Build information unit sets from both sheets of File 2, grouped by label.

    Sheet 1: uses user-defined key/value columns.
    Sheet 2: uses 'Column3' as key and 'Column4' as value.

    Rules applied to both sheets:
    - Skip rows where key is "nil"
    - Fill empty key with "is"
    """
    units = {}

    def collect(df: pd.DataFrame, k_col: str, v_col: str):
        for label, group in df.groupby("label"):
            pairs = units.setdefault(label, [])
            for _, row in group.iterrows():
                key   = str(row[k_col]).strip() if pd.notna(row[k_col]) else ""
                value = str(row[v_col]).strip() if pd.notna(row[v_col]) else ""


                if 'Note' in row and str(row["Note"]).strip() != 'nan':
                    if "union" in row['Note'] or "negative" in row['Note']:
                        continue

                # Skip rows where key is "nil"
                if key.lower() == "nil" or value in distinct_values:
                    continue

                # Fill empty key with "is"
                if not key:
                    key = "is"

                if value:
                    pairs.append((key, value))

    collect(df_sheet1, key_col,   value_col)
    collect(df_sheet2, "Column3", "Column4")

    return units


def compare_axioms(
    file1_path: str,
    file2_path: str,
    tau: float = 0.8,
    sheet1: str = None,
    isClaude: bool = True,
    check_exist: bool = False,
    sheet1_key_col: str = "",
    sheet1_value_col: str = "",
    sheet2_key_col: str = "key",
    sheet2_value_col: str = "value",
) -> pd.DataFrame:
    """
    For each row in File 1:
      - Parse 'Generated equivalent axiom' into key-value pairs (ground truth A)
      - Match by 'Class label' == 'label' in File 2 (predicted B)
      - Run scoring_set_compare in both directions
      - Return a results DataFrame

    Args:
        file1_path:       Path to the axiom template Excel file (single sheet).
        file2_path:       Path to the key-value target Excel file (two sheets).
        tau:              Similarity threshold for InformationUnitEvaluator.
        sheet1:           Sheet name for file1 (defaults to active sheet).
        sheet2_key_col:   Column name to use as 'key' from File 2 sheet 1.
        sheet2_value_col: Column name to use as 'value' from File 2 sheet 1.
    """
    df1    = pd.read_excel(file1_path, sheet_name=sheet1 or 0)
    df2_s1 = pd.read_excel(file2_path, sheet_name=0)
    df2_s2 = pd.read_excel(file2_path, sheet_name=1, usecols=range(5))

    df2_s2.columns = ["label", "DefNL", "Column3", "Column4", "Column5"]

    # ── Build ground truth (A) from File 1 ───────────────────────────────
    ground_truth = {}
    skipped      = {}
  
    if isClaude:
        for _, row in df1.iterrows():
            label = str(row["Class label"]).strip()
            axiom = row["Generated equivalent axiom"]

            pairs = parse_axiom(axiom)
            if pairs is None:
                skipped[label] = "not EL++ or unparseable"
                continue

            ground_truth[label] = pairs
    else:
        df1[sheet1_key_col]   = df1[sheet1_key_col].fillna("").astype(str).str.strip().replace("nan", "is")
        df1[sheet1_value_col] = df1[sheet1_value_col].fillna("").astype(str).str.strip().replace("nan", "")
        
        for _, row in df1.iterrows():
            label = str(row["Column1"]).strip()
            if not label in ground_truth:
                ground_truth[label] = []
            ground_truth[label].append((row[sheet1_key_col], row[sheet1_value_col]))

    # ── Build predicted (B) from both sheets of File 2 ───────────────────
    llm = build_information_units(
        df2_s1, df2_s2,
        key_col=sheet2_key_col,
        value_col=sheet2_value_col,
    )

    # keys1 = set(ground_truth.keys())
    # keys2 = set(llm.keys())

    # only_in_1 = keys1 - keys2
    # only_in_2 = keys2 - keys1

    # print(only_in_2)
    # print(len(only_in_2))
    # raise Exception("check")

    # ── Run evaluation ────────────────────────────────────────────────────
    evaluator = InformationUnitEvaluator(
        model_name="sentence-transformers/sentence-t5-xxl",
        threshold=tau,
    )

    results = []

    for label in tqdm(ground_truth, desc="Comparing"):
        A_units = ground_truth[label]

        if label not in llm:
            results.append({
                "label":          label,
                "status":         "missing in file2",
                "A_count":        len(A_units),
            })
            continue

        B_units = llm[label]

        scoring_recall_result    = evaluator.scoring_set_compare(A_units, B_units, check_exist)
        scoring_precision_result = evaluator.scoring_set_compare(B_units, A_units, check_exist)

        scoring_matched_r = scoring_recall_result["matched_count"]
        scoring_matched_p = scoring_precision_result["matched_count"]

        scoring_recall    = scoring_matched_r / len(A_units) if A_units else 0.0
        scoring_precision = scoring_matched_p / len(B_units) if B_units else 0.0
        scoring_f1        = (2 * scoring_precision * scoring_recall / (scoring_precision + scoring_recall)
                     if (scoring_precision + scoring_recall) > 0 else 0.0)

        counting_recall_result    = evaluator.counting_set_compare(A_units, B_units, check_exist)
        counting_precision_result = evaluator.counting_set_compare(B_units, A_units, check_exist)

        counting_matched_r = counting_recall_result["matched_count"]
        counting_matched_p = counting_precision_result["matched_count"]

        counting_recall    = counting_matched_r / len(A_units) if A_units else 0.0
        counting_precision = counting_matched_p / len(B_units) if B_units else 0.0
        counting_f1        = (2 * counting_precision * counting_recall / (counting_precision + counting_recall)
                        if (counting_precision + counting_recall) > 0 else 0.0)

        existence_recall_result    = evaluator.existence_set_compare(A_units, B_units, check_exist)
        existence_precision_result = evaluator.existence_set_compare(B_units, A_units, check_exist)

        existence_matched_r = existence_recall_result["matched_count"]
        existence_matched_p = existence_precision_result["matched_count"]

        existence_recall    = existence_matched_r / len(A_units) if A_units else 0.0
        existence_precision = existence_matched_p / len(B_units) if B_units else 0.0
        existence_f1        = (2 * existence_precision * existence_recall / (existence_precision + existence_recall)
                                if (existence_precision + existence_recall) > 0 else 0.0)

        results.append({
            "label":          label,
            "status":         "compared",
            "scoring_precision":      round(scoring_precision, 4),
            "scoring_recall":         round(scoring_recall,    4),
            "scoring_f1":             round(scoring_f1,        4),
            "scoring_matched_A_in_B": scoring_matched_r,
            "scoring_matched_B_in_A": scoring_matched_p,
            "counting_precision":      round(counting_precision, 4),
            "counting_recall":         round(counting_recall,    4),
            "counting_f1":             round(counting_f1,        4),
            "counting_matched_A_in_B": counting_matched_r,
            "counting_matched_B_in_A": counting_matched_p,
            "existence_precision":      round(existence_precision, 4),
            "existence_recall":         round(existence_recall,    4),
            "existence_f1":             round(existence_f1,        4),
            "existence_matched_A_in_B": existence_matched_r,
            "existence_matched_B_in_A": existence_matched_p,
            "A_count":        len(A_units),
            "B_count":        len(B_units),
        })

    for label, reason in skipped.items():
        results.append({
            "label":          label,
            "status":         reason,
        })

    results_df = pd.DataFrame(results)

    # ── Print summary ─────────────────────────────────────────────────────
    compared = results_df[results_df["status"] == "compared"]
    print(f"\n{'─'*50}")
    print(f"  Total labels in File 1 : {len(df1)}")
    print(f"  Skipped (not EL++)     : {len(skipped)}")
    print(f"  Missing in File 2      : {len(results_df[results_df['status'] == 'missing in file2'])}")
    print(f"  Compared               : {len(compared)}")
    if len(compared):
        print('Scoring:')
        print(f"  Avg Precision          : {compared['scoring_precision'].mean():.4f}")
        print(f"  Avg Recall             : {compared['scoring_recall'].mean():.4f}")
        print(f"  Avg F1                 : {compared['scoring_f1'].mean():.4f}")

        print('Counting:')
        print(f"  Avg Precision          : {compared['counting_precision'].mean():.4f}")
        print(f"  Avg Recall             : {compared['counting_recall'].mean():.4f}")
        print(f"  Avg F1                 : {compared['counting_f1'].mean():.4f}")

        print('Existence:')
        print(f"  Avg Precision          : {compared['existence_precision'].mean():.4f}")
        print(f"  Avg Recall             : {compared['existence_recall'].mean():.4f}")
        print(f"  Avg F1                 : {compared['existence_f1'].mean():.4f}")
    print(f"{'─'*50}\n")

    return results_df

if __name__ == "__main__":
    # Custom key/value columns from sheet 1
    results_df = compare_axioms(
        file1_path       = "results/conjuncts/search_gemma4_t5_result.xlsx",
        file2_path       = "data/defNL_mannually.xlsx",
        tau              = 0.85,
        check_exist      = True,
        isClaude         = False,
        sheet1_key_col   = "pred_label",
        sheet1_value_col = "prop_pred_label",
        sheet2_key_col   = "Column1",
        sheet2_value_col = "Column2",
    )

    # Save results
    results_df.to_excel("results/conjuncts/gemma4_results.xlsx", index=False)

    # results_df = compare_axioms(
    #     file1_path       = "results/conjuncts/search_qwen_result.xlsx",
    #     file2_path       = "data/defNL_mannually.xlsx",
    #     tau              = 0.85,
    #     isClaude         = False,
    #     sheet1_key_col   = "prop_pred_label",
    #     sheet1_value_col = "pred_label",
    #     sheet2_key_col   = "Column1",
    #     sheet2_value_col = "Column2",
    # )

    # # Save results
    # results_df.to_excel("results/conjuncts/qwen3_t5_results.xlsx", index=False)


    # results_df = compare_axioms(
    #     file1_path       = "results/conjuncts/search_phi4_result.xlsx",
    #     file2_path       = "data/defNL_mannually.xlsx",
    #     tau              = 0.85,
    #     isClaude         = False,
    #     sheet1_key_col   = "Column3",
    #     sheet1_value_col = "Column4",
    #     sheet2_key_col   = "key",
    #     sheet2_value_col = "value",
    # )

    # # Save results
    # results_df.to_excel("results/information_units/phi4_information_unit_results.xlsx", index=False)

    # results_df = compare_axioms(
    #     file1_path       = "data/claude_generated_2.xlsx",
    #     file2_path       = "data/defNL_mannually.xlsx",
    #     tau              = 0.85,
    #     isClaude         = True,
    #     sheet1           = 'Generated axioms',
    #     # sheet1_key_col   = "Column3",
    #     # sheet1_value_col = "Column4",
    #     sheet2_key_col   = "Column1",
    #     sheet2_value_col = "Column2",
    # )

    # Save results
    # results_df.to_excel("results/conjuncts/claude_2_t5_results.xlsx", index=False)

    # results_df = compare_axioms(
    #         file1_path       = "results/conjuncts/search_manual_gtrxxl_result.xlsx",
    #         file2_path       = "data/defNL_mannually.xlsx",
    #         tau              = 0.85,
    #         isClaude         = False,
    #         sheet1_key_col   = "prop_pred_label",
    #         sheet1_value_col = "pred_label",
    #         sheet2_key_col   = "Column1",
    #         sheet2_value_col = "Column2",
    #     )
    
    # # Save results
    # results_df.to_excel("results/conjuncts/linking_gtrxxl_results.xlsx", index=False)
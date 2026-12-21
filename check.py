# import os
# import pandas as pd

# def split_excel_by_rules(filepath: str, output_dir: str = "."):
#     full_path = os.path.abspath(filepath)
#     if not os.path.exists(full_path):
#         raise FileNotFoundError(f"Excel file not found: {full_path}")

#     os.makedirs(output_dir, exist_ok=True)

#     df = pd.read_excel(full_path)

#     col1_counts = df["Column1"].value_counts()

#     # ── File 1 groups ─────────────────────────────────────────────────────
#     # Group where Column1 occurs only once
#     single_occurrence_groups = set(
#         col1_counts[col1_counts == 1].index
#     )

#     # Groups where ANY row has "something that" in Column4
#     something_that_groups = set(
#         df.loc[
#             df["Column4"].str.contains("something that", case=False, na=False),
#             "Column1"
#         ]
#     )

#     file1_groups = single_occurrence_groups | something_that_groups
#     file1_mask   = df["Column1"].isin(file1_groups)

#     # ── File 2 groups ─────────────────────────────────────────────────────
#     # From remaining rows, groups where ANY row has "n" or "?" in Column5
#     remaining_df = df[~file1_mask]

#     file2_groups = set(
#         remaining_df.loc[
#             remaining_df["Column5"].isin(["n", "?"]),
#             "Column1"
#         ]
#     )
#     file2_mask = (~file1_mask) & df["Column1"].isin(file2_groups)

#     # ── File 3: everything else ───────────────────────────────────────────
#     file3_mask = ~file1_mask & ~file2_mask

#     # ── Save ──────────────────────────────────────────────────────────────
#     splits = {
#         "file1_single_and_something_that.xlsx": df[file1_mask],
#         "file2_n_or_question_mark.xlsx":        df[file2_mask],
#         "file3_rest.xlsx":                      df[file3_mask],
#     }

#     for filename, data in splits.items():
#         out_path = os.path.join(output_dir, filename)
#         data.to_excel(out_path, index=False)
#         print(f"Saved {len(data):>5} rows → {out_path}")

#     total_split = sum(len(d) for d in splits.values())
#     print(f"\nOriginal: {len(df)} rows | Split total: {total_split} rows | "
#           f"{'✓ Match' if total_split == len(df) else '✗ Mismatch — check rules'}")


# if __name__ == "__main__":
#     split_excel_by_rules(
#         filepath   = "data/axiom_manually.xlsx",
#         output_dir = "data/split"
#     )

import torch

print("Python version: 3.12")
print("PyTorch version:", torch.__version__)
print("PyTorch CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Unavailable")
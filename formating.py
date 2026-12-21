import csv
import json
import pandas as pd
import os
import re
import openpyxl


def extract_first_json(text):
    decoder = json.JSONDecoder()

    for i, char in enumerate(text):
        if char == '{':
            try:
                obj, end = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError("Empty string", text, 0)


def extract_csv_to_structure(filepath: str, output_path: str = None) -> pd.DataFrame:
    """
    Reads a pipe-delimited CSV with columns:
        Column1 | Column2 | Column3 (JSON key-value pairs)
    
    Expands the JSON into rows matching the structure:
        Column1 | Column2 | Column3 | Column4
    where Column3 = key, Column4 = value (one row per key-value pair).
    
    Multi-value keys (lists) produce one row per value.
    """
    rows = []

    with open(filepath, newline='', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='|')
        for record in reader:
            if len(record) < 3:
                continue

            col1 = record[0].strip()
            col2 = record[1].strip()
            json_str = record[2].strip()

            try:
                pairs = extract_first_json(json_str)
            except json.JSONDecodeError:
                # Skip rows where JSON is malformed
                print(f"Skipping malformed JSON for: {col1}")
                continue

            for key, value in pairs.items():
                if isinstance(value, list):
                    # Expand list values into separate rows
                    for v in value:
                        rows.append({
                            "Column1": col1,
                            "Column2": col2,
                            "Column3": key,
                            "Column4": str(v).strip(),
                        })
                else:
                    rows.append({
                        "Column1": col1,
                        "Column2": col2,
                        "Column3": key,
                        "Column4": str(value).strip(),
                    })

    df = pd.DataFrame(rows, columns=["Column1", "Column2", "Column3", "Column4"])

    if output_path:
        df.to_excel(output_path, index=False)
        print(f"Saved {len(df)} rows → {output_path}")

    return df


def extract_or_values_from_column_e(filepath: str, sheet_name: str = None) -> list[str]:
    """
    Reads all cells in column E of an Excel sheet.
    Returns a list of cell values that contain the word 'or' (whole word, case-insensitive).
    
    Args:
        filepath: Full or relative path to the Excel file, e.g. "/data/reports/my_file.xlsx"
        sheet_name: Sheet name to read from. Defaults to the active sheet.
    """
    full_path = os.path.abspath(filepath)

    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Excel file not found: {full_path}")

    wb = openpyxl.load_workbook(full_path, data_only=True)
    ws = wb[sheet_name] if sheet_name else wb.active

    or_matches = []

    for row in ws.iter_rows(min_col=5, max_col=5, min_row=2):  # skip header row
        cell = row[0]
        value = cell.value

        if value is None:
            continue

        text = str(value).strip()

        if re.search(r'\bor\b', text, re.IGNORECASE):
            continue
        or_matches.append(text)

    wb.close()
    print(len(or_matches))
    return or_matches
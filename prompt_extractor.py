"""
Prompt Extractor Tool

Given one or more chart_record_id values, this script rebuilds and prints
the exact LLM prompts that would be used for those charts, with optional
filtering by coding_mode (e.g., d2b, d2b_edited, copilot, copilot_edited, manual).
"""

import os
from pathlib import Path
from typing import List

import pandas as pd

from openai_config import OPENAI_API_KEY
from dynamic_complexity_analysis_final import DynamicComplexityAnalyzer, SpecialtyConfig


def parse_id_input(raw: str) -> List[str]:
    """
    Parse a comma- or whitespace-separated list of ids like:
    UVA26-49992, UVA26-50001 UVA26-50002
    """
    tokens = []
    for part in raw.replace(",", " ").split():
        val = part.strip()
        if val:
            tokens.append(val)
    return tokens


def main():
    # Analyzer; we don't rely on actual API key since we only build prompts
    api_key = OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")
    analyzer = DynamicComplexityAnalyzer(api_key=api_key)

    print("\n[Prompt Extractor]")
    print("This tool rebuilds prompts for specific chart_record_id values.")

    # Choose specialty
    print("\nAvailable specialties:")
    for name, sid in SpecialtyConfig.SPECIALTY_IDS.items():
        display_name = SpecialtyConfig.SPECIALTY_NAMES.get(name, name.title())
        print(f"{sid}: {display_name} ({name})")

    try:
        chosen_id = int(input("\nEnter specialty ID to extract prompts for: ").strip())
    except ValueError:
        print("Invalid specialty ID. Exiting.")
        return

    specialty_key = None
    for name, sid in SpecialtyConfig.SPECIALTY_IDS.items():
        if sid == chosen_id:
            specialty_key = name
            break

    if not specialty_key:
        print(f"Unknown specialty ID: {chosen_id}")
        return

    base_dir = Path(__file__).resolve().parent
    charts_dir = base_dir / "charts"

    # Resolve chart source file
    if specialty_key == "obgyn":
        charts_path = charts_dir / "obgyn_all_charts.xlsx"
    else:
        file_map = {
            "gastroenterology": "gastro_charts.xlsx",
            "internal_medicine": "internal_medicine_charts.xlsx",
        }
        charts_file = file_map.get(specialty_key)
        if not charts_file:
            print(f"No chart file configured for specialty '{specialty_key}'.")
            return
        charts_path = charts_dir / charts_file

    try:
        df = pd.read_excel(charts_path)
    except FileNotFoundError:
        print(f"Charts file not found at {charts_path}.")
        return

    # Optional coding_mode filter for specialties that have it
    if "coding_mode" in df.columns:
        # Normalize coding_mode
        df["coding_mode_norm"] = df["coding_mode"].astype(str).str.strip().str.lower().str.replace(" ", "").str.replace("_", "")
        available_modes = sorted(df["coding_mode_norm"].unique())
        print("\nAvailable coding_mode values in this file:", ", ".join(available_modes))
        mode_input = input(
            "Enter coding_mode types to include (comma-separated, e.g., d2b,d2bedited,copilot) or press Enter for all: "
        ).strip().lower()

        if mode_input:
            requested_raw = [m.strip() for m in mode_input.replace(",", " ").split() if m.strip()]

            def norm_mode(s: str) -> str:
                return s.replace(" ", "").replace("_", "")

            requested_norm = {norm_mode(m) for m in requested_raw}
            df = df[df["coding_mode_norm"].isin(requested_norm)]
            if df.empty:
                print("No charts match the requested coding_mode filters; exiting.")
                return
    else:
        print("\nNo 'coding_mode' column in this file; proceeding without bucket filter.")

    # Ask for chart_record_id list
    raw_ids = input(
        "\nEnter chart_record_id values to extract prompts for "
        "(comma- or space-separated, e.g., UVA26-49992,UVA26-50001): "
    )
    ids = parse_id_input(raw_ids)
    if not ids:
        print("No chart_record_id values provided; exiting.")
        return

    # Filter dataframe by ids (support column name variations)
    id_column_candidates = ["chart_record_id", "chart_record_id_x", "id"]
    id_col = None
    for col in id_column_candidates:
        if col in df.columns:
            id_col = col
            break

    if not id_col:
        print("No chart_record_id-like column found in the sheet; exiting.")
        return

    filtered = df[df[id_col].astype(str).isin(ids)]
    if filtered.empty:
        print("No matching charts found for the provided chart_record_id values (after coding_mode filter, if any).")
        return

    print(f"\nFound {len(filtered)} matching charts. Building prompts...\n")

    # Build prompts and collect into a dataframe
    records = []
    for idx, (_, row) in enumerate(filtered.iterrows(), start=1):
        prompt, meta = analyzer.build_prompt(row, specialty_key)
        chart_identifier = str(row.get(id_col, f"row-{idx}"))
        coding_mode = row.get("coding_mode", "")

        records.append(
            {
                "chart_record_id": chart_identifier,
                "coding_mode": coding_mode,
                "specialty": meta.get("specialty"),
                "specialty_name": meta.get("specialty_name"),
                "specialty_id": meta.get("specialty_id"),
                "facility_id": meta.get("facility_id"),
                "report_type": meta.get("report_type"),
                "prompt": prompt,
            }
        )

    prompts_df = pd.DataFrame(records)

    # Save to Excel in outputs directory
    base_dir = Path(__file__).resolve().parent
    outputs_dir = base_dir / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    # Use specialty name in file for clarity
    out_path = outputs_dir / f"prompt_extract_{specialty_key}.xlsx"
    prompts_df.to_excel(out_path, index=False)

    print(f"Prompt extraction complete. Saved {len(prompts_df)} prompts to {out_path}")


if __name__ == "__main__":
    main()



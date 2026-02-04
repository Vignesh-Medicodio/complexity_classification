"""
Specialty Prompt Preview Tool

This script is for debugging and reviewing the final prompts that will be sent
to the LLM for each specialty. It does NOT call the OpenAI API – it only builds
and prints the prompts using the same logic as the main analyzer.
"""

import os
from pathlib import Path

import pandas as pd

from openai_config import OPENAI_API_KEY
from dynamic_complexity_analysis_final import DynamicComplexityAnalyzer, SpecialtyConfig


def main():
    # We don't actually need a real API key here, but DynamicComplexityAnalyzer
    # expects one in its constructor. An empty or dummy key is safe because we
    # never call the API in this script.
    api_key = OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")
    analyzer = DynamicComplexityAnalyzer(api_key=api_key)

    print("\n[Specialty Prompt Preview]")
    print("This tool only builds and prints prompts; no API calls are made.")

    # Ask user to choose specialty by ID
    print("\nAvailable specialties:")
    for name, sid in SpecialtyConfig.SPECIALTY_IDS.items():
        display_name = SpecialtyConfig.SPECIALTY_NAMES.get(name, name.title())
        print(f"{sid}: {display_name} ({name})")

    try:
        chosen_id = int(input("\nEnter specialty ID to preview prompts for: ").strip())
    except ValueError:
        print("Invalid specialty ID. Exiting.")
        return

    # Resolve specialty key from ID
    specialty_key = None
    for name, sid in SpecialtyConfig.SPECIALTY_IDS.items():
        if sid == chosen_id:
            specialty_key = name
            break

    if not specialty_key:
        print(f"Unknown specialty ID: {chosen_id}")
        return

    print("\n" + "=" * 70)
    print(f"PROMPT PREVIEW - {SpecialtyConfig.SPECIALTY_NAMES.get(specialty_key, specialty_key.title()).upper()}")
    print("=" * 70)

    # Map specialty to expected chart file (reuse same mapping as main script)
    file_map = {
        "gastroenterology": "gastro_charts.xlsx",
        "internal_medicine": "internal_medicine_charts.xlsx",
        "obgyn": "obgyn_all_charts.xlsx",
    }

    charts_file = file_map.get(specialty_key)
    if not charts_file:
        print(f"No chart file configured for specialty '{specialty_key}'.")
        return

    base_dir = Path(__file__).resolve().parent
    charts_path = base_dir / "charts" / charts_file

    try:
        df = pd.read_excel(charts_path)
    except FileNotFoundError:
        print(f"Charts file not found for specialty '{specialty_key}' at {charts_path}.")
        return

    # For preview, show prompts for the first N charts (configurable)
    preview_count = min(10, len(df))
    sample_df = df.head(preview_count)

    print(f"\nBuilding prompts for the first {preview_count} charts in {charts_file}...\n")

    for idx, (_, row) in enumerate(sample_df.iterrows(), start=1):
        prompt, _meta = analyzer.build_prompt(row, specialty_key)
        chart_identifier = (
            row.get("chart_record_id")
            or row.get("chart_record_id_x")
            or row.get("claim_id")
            or row.get("id", f"row-{idx}")
        )
        print("=" * 70)
        print(f"PROMPT {idx} / {preview_count} - CHART ID: {chart_identifier}")
        print("=" * 70)
        print(prompt)
        print("=" * 70 + "\n")

    print("Prompt preview complete.")


if __name__ == "__main__":
    main()



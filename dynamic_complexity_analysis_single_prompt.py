"""
Dynamic Medical Complexity Analysis - SINGLE PROMPT VERSION

This module reuses all of the orchestration / IO logic from
`dynamic_complexity_analysis_final.py` but swaps the master prompt
for a single, generic prompt that does NOT reference specialty-specific
rule blocks.
"""

import os
from pathlib import Path
from typing import Tuple, Dict, List

import pandas as pd

from openai_config import OPENAI_API_KEY
from dynamic_complexity_analysis_final import (
    SpecialtyConfig,
    DynamicComplexityAnalyzer,
    _apply_date_filter,
)


SINGLE_PROMPT_TEMPLATE = """ROLE
You are an expert medical coding and billing analyst.

OBJECTIVE
Evaluate the chart strictly from a medical coding perspective and classify it as exactly ONE:
- simple
- medium
- complex

INSURANCE CATEGORY
{insurance}

CODING MODE
{coding_mode}

DATE OF SERVICE
{date_of_service}

KEY INPUT (CHART DATA)
{key_input}

CONSTRAINTS AND CONDITIONS
You must analyze:
- Diagnoses (count, clarity, specificity, ambiguity, diagnostic uncertainty)
- Procedures (count, type, documentation clarity, modifiers, ordered vs performed)
- Provider interactions (single vs multiple, specialist involvement, referrals)
- Documentation quality (completeness, internal consistency, reliance on inference)
- Presence of co-morbidities and complicating or interacting factors
- Medical decision-making indicators (risk, management options, data reviewed)
- Coding ambiguity due to missing, implicit, or unclear documentation
- Use of screening, preventive, and Z-codes and their linkage to documentation

IMPORTANT
- Do NOT assume missing information
- Treat missing, vague, or implied documentation as increasing complexity
- Classify based on coding difficulty and audit risk
- Do NOT classify based on visit length or narrative detail
- Final classification MUST be based solely on documentation evidence

PARAMETER DEFINITIONS
- rationale: Exact reason for the classification
- confidence_score: Degree of certainty based on documentation clarity
- complexity: Coding difficulty based on volume, clarity, interdependence,
  diagnostic uncertainty, and management decisions

--------------------------------------------------
CLASSIFICATION RULES (STRICT AND HIERARCHICAL)
--------------------------------------------------
IMPORTANT:
- If ANY Complex condition is met → classify as complex
- Else if ANY Medium condition is met → classify as medium
- Simple ONLY if ALL Simple conditions are met

--------------------------------------------------
SIMPLE — ALL conditions must be met
--------------------------------------------------
Diagnoses:
- ≤2 clinically active diagnoses
- Preventive, screening, counseling, history, and surveillance Z-codes
  do NOT count toward diagnosis total
- Diagnoses are clearly documented, non-overlapping, and unambiguous
- Primary diagnosis explicitly stated
- No diagnostic uncertainty, differential discussion, or pending evaluation

Procedures:
- ≤1 procedure
- Non-invasive routine screening or basic lab only
- Clearly documented as ordered or performed
- No complex or multiple modifiers
- Clear diagnosis-to-procedure linkage

Documentation:
- Complete, internally consistent, and straightforward
- No reliance on coder inference or speculation

Clinical Context:
- Single provider
- No specialist coordination
- No unresolved or evolving conditions
- Purely routine, preventive, or straightforward follow-up visit

IMPORTANT SIMPLE SAFE HARBORS
The following do NOT increase complexity when routine and clearly documented:
- Preventive or administrative Z-codes
- Negative or low-risk screenings
- Routine contraceptive counseling or prescription
- Extensive patient education or counseling text
- Planned or scheduled diagnostics not yet performed
- Pap smear collection during routine annual exams
- New patient status alone without unresolved clinical issues

--------------------------------------------------
MEDIUM — ANY applies (AND no Complex applies)
--------------------------------------------------
Diagnoses:
- 3–5 clinically active diagnoses
- Combination of symptoms and conditions
- Primary diagnosis inferable but not explicitly stated
- Minor specificity gaps without conflicting diagnoses
- Conditions largely addressed or resolved

Procedures:
- 2–3 procedures
- Imaging or multiple labs may be present
- Documentation requires interpretation but is not contradictory
- Standard modifiers may be present and appropriate

Documentation:
- Minor gaps or partial ambiguity
- Coding requires professional judgment but not speculation

Clinical Context:
- One specialist involved OR
- Multiple provider interactions within the same specialty
- Limited co-morbidities influencing coding
- Management largely routine with limited risk discussion

--------------------------------------------------
COMPLEX — ANY ONE condition triggers classification
--------------------------------------------------
Diagnoses:
- ≥3 diagnoses WITH diagnostic uncertainty, OR
- Unknown, evolving, or unresolved etiology, OR
- Preventive/screening diagnoses PLUS active problem diagnoses
  requiring separate assessment or plan, OR
- Multiple related symptoms without a definitive primary diagnosis

Procedures / Data:
- Multiple diagnostic tests affecting clinical reasoning, OR
- Planned imaging, biopsy, or further diagnostic workup
  influencing current coding decisions, OR
- Ambiguity between ordered vs performed services, OR
- External records or outside results reviewed

Management / Decision-Making:
- Prescription drug initiation, continuation, or adjustment
- Hormonal therapy or long-term medication management
- Documented risk–benefit discussion or shared decision-making
- Moderate or higher clinical risk (explicit or implied)

Documentation:
- Requires coder inference to resolve diagnosis priority or linkage
- Supports multiple plausible coding interpretations
- Missing clarity increases audit or compliance risk

Clinical Context:
- Evaluation of non-routine gynecologic or specialty conditions
- Preventive care combined with problem-oriented evaluation
  requiring separate clinical reasoning
- Follow-up planning for unresolved conditions or pending diagnostics

--------------------------------------------------

OUTPUT INSTRUCTIONS
- Provide exactly ONE classification
- Always include rationale
- Include confidence_score (0–100)
- Follow the output format below

 
"""


class SinglePromptAnalyzer(DynamicComplexityAnalyzer):
    """
    Analyzer that uses a single generic prompt instead of the master + specialty blocks.
    All other behavior (field selection, client rules, summaries) is inherited.
    """

    def build_prompt(self, row: pd.Series, specialty: str) -> Tuple[str, Dict]:
        """
        Build the full prompt for a given chart and specialty, plus basic metadata,
        using the SINGLE_PROMPT_TEMPLATE (no specialty-specific rules).
        """
        specialty_lower = specialty.lower()

        # Get specialty configuration
        specialty_id = SpecialtyConfig.SPECIALTY_IDS.get(specialty_lower, 0)
        specialty_name = SpecialtyConfig.SPECIALTY_NAMES.get(
            specialty_lower, specialty.title()
        )

        # Get report type ID and name
        report_type_id = row.get("report_type_id", 3)
        report_type = (
            "E&M" if report_type_id == 3 else "Operative" if report_type_id == 2 else "Other"
        )

        # Build chart data (excluding any source 'complexity' field)
        chart_data = self.build_chart_data(row, specialty_lower, report_type_id)

        # Get insurance
        insurance = row.get("insurance_categories", "")

        # Get client constraints
        facility_id = row.get("facility_id", 0)
        client_constraints = self.get_client_constraints(facility_id)

        # Coding mode (bucket) if present
        coding_mode = row.get("coding_mode", "")

        # Try to pick a date-of-service style column if present
        dos_value = ""
        for col in ["date_of_service", "dos", "service_date", "encounter_date", "dos_date"]:
            if col in row and pd.notna(row[col]):
                dos_value = str(row[col])
                break

        # Format instructions
        format_instructions = """
{
  "rationale": "Explain the coding effort and inference burden",
  "confidence_score": number,
  "complexity": "Simple | Medium | Complex"
}
"""

        # Build final prompt using SINGLE PROMPT
        prompt = SINGLE_PROMPT_TEMPLATE.format(
            key_input=chart_data,
            insurance=insurance,
            coding_mode=coding_mode,
            date_of_service=dos_value,
            client_constraints=client_constraints
            if client_constraints
            else "No client-specific rules",
            format_instructions=format_instructions,
        )

        meta = {
            "specialty": specialty_lower,
            "specialty_name": specialty_name,
            "specialty_id": specialty_id,
            "facility_id": facility_id,
            "report_type": report_type,
        }

        return prompt, meta

    def analyze_row(self, row: pd.Series, specialty: str) -> Dict:
        """
        Use the base analyzer to call the model, then normalize the
        returned complexity so downstream code never KeyErrors.
        Always forces complexity into one of: Simple, Medium, Complex.
        """
        result = super().analyze_row(row, specialty)

        raw_complexity = result.get("complexity")
        if isinstance(raw_complexity, str):
            norm = raw_complexity.strip().lower()
        else:
            norm = ""

        if norm in ("simple", "medium", "complex"):
            # Canonicalize casing
            result["complexity"] = norm.title()
        else:
            # If the model failed to return a valid label, fall back to Simple
            # while preserving the raw value for debugging.
            if raw_complexity is not None:
                result["raw_complexity_value"] = raw_complexity
            result["complexity"] = "Simple"

        return result

    def _create_summary(self, outputs: List[Dict], output_file: str, specialty: str):
        """
        Override summary to ensure confidence_score is always numeric
        before delegating to the base implementation.
        """
        normalized_outputs: List[Dict] = []
        for o in outputs:
            o_norm = dict(o)
            raw_conf = o_norm.get("confidence_score", 0)
            try:
                o_norm["confidence_score"] = float(raw_conf)
            except Exception:
                o_norm["confidence_score"] = 0.0
            normalized_outputs.append(o_norm)

        # Delegate to base class summary once scores are clean
        return super()._create_summary(normalized_outputs, output_file, specialty)

    def build_chart_data(self, row: pd.Series, specialty: str, report_type_id: int) -> str:
        """
        Override to build chart data WITHOUT any source 'complexity' field.
        """
        specialty_lower = specialty.lower()

        # Get specialty-specific fields
        fields = self.get_specialty_mandatory_fields(specialty_lower, report_type_id)

        # Also try client-specific fields if facility_id exists
        if "facility_id" in row:
            client_fields = self.get_client_mandatory_fields(
                specialty_lower, report_type_id, row["facility_id"]
            )
            # Combine and deduplicate
            fields = list(set(fields + client_fields))

        # Remove excluded fields for this specialty and any explicit 'complexity' field
        excluded = SpecialtyConfig.SPECIALTY_EXCLUDE_FIELDS.get(specialty_lower, [])
        fields = [
            f
            for f in fields
            if f not in excluded and f.lower() != "complexity"
        ]

        # Build formatted chart data
        chart_lines = ["=== Patient Chart Data ==="]
        for field in fields:
            value = row.get(field, "")
            if (
                pd.isna(value)
                or str(value).strip() == ""
                or str(value).lower() == "nan"
            ):
                value = "Not Provided"
            chart_lines.append(f"{field.upper().replace('_', ' ')}:\n{value}\n")

        # Add a compact view of which fields are mandatory for this specialty/client
        chart_lines.append("\n=== FIELD CONFIGURATION SNAPSHOT ===")
        chart_lines.append("Specialty Mandatory Fields:")
        chart_lines.append(
            ", ".join(
                sorted(
                    f
                    for f in self.get_specialty_mandatory_fields(
                        specialty_lower, report_type_id
                    )
                    if f.lower() != "complexity"
                )
            )
        )
        if "facility_id" in row:
            client_fields_snapshot = self.get_client_mandatory_fields(
                specialty_lower, report_type_id, row["facility_id"]
            )
            client_fields_snapshot = [
                f for f in client_fields_snapshot if f.lower() != "complexity"
            ]
            chart_lines.append("\nClient Mandatory Fields:")
            chart_lines.append(
                ", ".join(sorted(client_fields_snapshot))
                if client_fields_snapshot
                else "None"
            )

        return "\n".join(chart_lines)


def _filter_by_chart_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optionally filter dataframe by specific chart IDs entered by the user.
    Supports chart_record_id, chart_record_id_x, or id columns.
    """
    raw = input(
        "\nOptionally enter specific chart IDs to run "
        "(comma- or space-separated, e.g., UVA26-49992,UVA26-50001), "
        "or press Enter to run all selected charts: "
    ).strip()

    if not raw:
        return df

    tokens: List[str] = []
    for part in raw.replace(",", " ").split():
        val = part.strip()
        if val:
            tokens.append(val)

    if not tokens:
        return df

    id_column_candidates = ["chart_record_id", "chart_record_id_x", "id"]
    id_col = None
    for col in id_column_candidates:
        if col in df.columns:
            id_col = col
            break

    if not id_col:
        print("⚠️  No chart_record_id / id column found; cannot filter by IDs. Running all charts.")
        return df

    filtered = df[df[id_col].astype(str).isin(tokens)]
    print(f"Chart ID filter: {len(filtered)} of {len(df)} charts matched the provided IDs.")
    return filtered if not filtered.empty else df


def main():
    """Entry point for the single-prompt analyzer."""

    # Configuration: prefer key from config module / environment
    api_key = OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")

    if not api_key:
        print(
            "⚠️  WARNING: Please set your OPENAI_API_KEY in environment or openai_config.py"
        )
        return

    # Load mandatory field dataframes (optional)
    try:
        specialty_mandatory_df = pd.read_csv("speciality_mandatory_df.csv")
        client_mandatory_df = pd.read_csv("client_mandatory_df.csv")
        print("✅ Loaded mandatory field definitions")
    except FileNotFoundError:
        print(
            "⚠️  Mandatory field CSVs not found in current directory, using default configurations"
        )
        specialty_mandatory_df = pd.DataFrame()
        client_mandatory_df = pd.DataFrame()

    # Initialize analyzer
    analyzer = SinglePromptAnalyzer(
        api_key=api_key,
        specialty_mandatory_df=specialty_mandatory_df,
        client_mandatory_df=client_mandatory_df,
    )

    # Ask user to choose specialty by ID
    print("\nAvailable specialties:")
    for name, sid in SpecialtyConfig.SPECIALTY_IDS.items():
        display_name = SpecialtyConfig.SPECIALTY_NAMES.get(name, name.title())
        print(f"{sid}: {display_name} ({name})")

    try:
        chosen_id = int(input("\nEnter specialty ID to analyze: ").strip())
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
    print(
        f"{SpecialtyConfig.SPECIALTY_NAMES.get(specialty_key, specialty_key.title()).upper()} ANALYSIS (SINGLE PROMPT)"
    )
    print("=" * 70)

    base_dir = Path(__file__).resolve().parent
    outputs_dir = base_dir / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    output_json = outputs_dir / f"{specialty_key}_single_prompt_outputs.json"
    output_summary = outputs_dir / f"{specialty_key}_single_prompt_summary.txt"

    try:
        if specialty_key == "obgyn":
            charts_path = base_dir / "charts" / "obgyn_all_charts.xlsx"
            df_all = pd.read_excel(charts_path)
            df_all = _apply_date_filter(df_all)
            if df_all.empty:
                print("No charts remain after date filter; exiting.")
                return

            # Handle coding_mode-based selection
            if "coding_mode" not in df_all.columns:
                print("⚠️  No 'coding_mode' column found; running on all filtered charts.")
                sample_df = df_all
            else:
                # Normalize coding_mode values
                def normalize_coding_mode(val):
                    if pd.isna(val):
                        return None
                    s = str(val).strip().lower()
                    s_no_space = s.replace(" ", "").replace("_", "")
                    if s_no_space == "d2b":
                        return "d2b"
                    elif s_no_space == "d2bedited":
                        return "d2b_edited"
                    elif s_no_space == "copilot":
                        return "copilot"
                    elif s_no_space == "copilotedited":
                        return "copilot_edited"
                    elif s_no_space == "manual":
                        return "manual"
                    return s_no_space

                df_all["coding_mode_normalized"] = df_all["coding_mode"].apply(normalize_coding_mode)
                available_types_raw = df_all["coding_mode_normalized"].dropna().unique().tolist()
                available_types = sorted([t for t in available_types_raw if t])

                print("\nAvailable coding_mode types in OB/GYN file:")
                for t in available_types:
                    count_t = len(df_all[df_all["coding_mode_normalized"] == t])
                    print(f"  {t}: {count_t} charts")

                type_input = input(
                    "\nEnter coding_mode types to run (comma-separated, e.g., d2b,d2b_edited) or 'all' for all types: "
                ).strip().lower()

                if type_input == "all":
                    requested_types = available_types
                    print(f"Selected all types: {', '.join(requested_types)}")
                else:
                    requested_types_raw = [t.strip().lower() for t in type_input.split(",") if t.strip()]

                    def normalize_user_input(s: str) -> str:
                        return s.replace(" ", "").replace("_", "")

                    type_mapping = {
                        "d2b": "d2b",
                        "d2bedited": "d2b_edited",
                        "copilot": "copilot",
                        "copilotedited": "copilot_edited",
                        "manual": "manual",
                    }

                    requested_types = []
                    for t in requested_types_raw:
                        norm = normalize_user_input(t)
                        mapped = type_mapping.get(norm, norm)
                        if mapped in available_types:
                            requested_types.append(mapped)

                    if not requested_types:
                        print("No valid coding_mode types selected; exiting.")
                        return

                # Ask how many charts per type
                n_input = input(
                    "Enter number of charts per selected coding_mode (e.g., 10) or 'all' for all charts in each: "
                ).strip().lower()

                if n_input == "all":
                    n_charts = None
                    print("Will take all charts for each selected coding_mode.")
                else:
                    try:
                        n_charts = int(n_input)
                        if n_charts <= 0:
                            print("Number must be positive; exiting.")
                            return
                    except ValueError:
                        print("Invalid number; exiting.")
                        return

                parts = []
                for cm in requested_types:
                    df_type = df_all[df_all["coding_mode_normalized"] == cm].copy()
                    if df_type.empty:
                        print(f"Type '{cm}': 0 charts available (skipped).")
                        continue

                    # Set standardized coding_mode label
                    df_type["coding_mode"] = cm

                    if n_charts is None:
                        take_n = len(df_type)
                        df_part = df_type
                    else:
                        take_n = min(n_charts, len(df_type))
                        df_part = df_type.head(take_n)
                    print(f"Type '{cm}': taking {take_n} of {len(df_type)} charts.")
                    parts.append(df_part)

                if not parts:
                    print("No charts found for the selected coding_mode types; exiting.")
                    return

                sample_df = pd.concat(parts, ignore_index=True)
                if "coding_mode_normalized" in sample_df.columns:
                    sample_df = sample_df.drop(columns=["coding_mode_normalized"])
        else:
            file_map = {
                "gastroenterology": "gastro_charts.xlsx",
                "internal_medicine": "internal_medicine_charts.xlsx",
            }
            charts_file = file_map.get(specialty_key)
            if not charts_file:
                print(f"No chart file configured for specialty '{specialty_key}'.")
                return

            charts_path = base_dir / "charts" / charts_file
            df_all = pd.read_excel(charts_path)
            df_all = _apply_date_filter(df_all)
            if df_all.empty:
                print("No charts remain after date filter; exiting.")
                return

            # Ask how many charts to run
            try:
                n_charts = int(
                    input(
                        f"Enter number of charts to run (1–{len(df_all)}), default 10: "
                    ).strip()
                    or "10"
                )
            except ValueError:
                n_charts = 10

            n_charts = max(1, min(n_charts, len(df_all)))
            sample_df = df_all.head(n_charts)

        # Optional filter by specific chart IDs
        sample_df = _filter_by_chart_ids(sample_df)
        if sample_df.empty:
            print("No charts remain after chart ID filter; exiting.")
            return

        # Optional shuffle of charts before running
        shuffle_input = input(
            "\nShuffle selected charts before running? (y/n): "
        ).strip().lower()
        if shuffle_input in ("y", "yes"):
            sample_df = sample_df.sample(frac=1).reset_index(drop=True)
            print(f"Shuffled {len(sample_df)} charts.")

        results = analyzer.analyze_dataframe(
            df=sample_df,
            specialty=specialty_key,
            output_json_file=str(output_json),
            output_summary_file=str(output_summary),
        )

        print(f"\nProcessed {len(results)} charts with single generic prompt.")

    except FileNotFoundError as e:
        print(f"Charts file not found: {e}")

    print("\n" + "=" * 70)
    print("SINGLE PROMPT ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()



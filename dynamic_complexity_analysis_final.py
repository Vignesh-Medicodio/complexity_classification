"""
Dynamic Medical Complexity Analysis System - FINAL VERSION
Supports multiple specialties with master prompt + specialty-specific rule blocks
"""

import pandas as pd
import json
from openai import OpenAI
from datetime import datetime
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import os

from openai_config import OPENAI_API_KEY

# =========================
# SPECIALTY RULE BLOCKS
# =========================

OBGYN_RULE_BLOCK = """
Additional Foundational Principles
- Simple is a terminal classification, not a default
- Do NOT assume missing information
- Classify based on coding difficulty and audit risk, not visit length or narrative detail

SIMPLE — ALL conditions must be met

- Diagnoses:
  - Total clinically active diagnoses ≤ 2
  - Preventive, screening, counseling, history, and surveillance Z-codes
    (e.g., Z01.419, Z13.31, Z30.xx, status/history codes) do NOT count
    toward the diagnosis total
  - Diagnoses are clearly documented, non-overlapping, and unambiguous
  - Primary diagnosis explicitly stated
  - No diagnostic uncertainty, differential discussion, or pending evaluation
 
- Procedures:
  - Total procedures ≤ 1
  - Non-invasive, routine screening or basic lab only
  - Clearly documented as performed or ordered
  - No complex or multiple modifiers
  - Clear diagnosis-to-procedure linkage
 
- Documentation:
  - Complete, internally consistent, and straightforward
  - No reliance on coder inference or speculation
 
- Clinical Context:
  - Single provider
  - No specialist coordination
  - No unresolved or evolving clinical conditions
  - Purely routine, preventive, or follow-up visit
 
IMPORTANT SIMPLE SAFE-HARBOR RULES:
The following do NOT increase complexity when clearly documented and routine:
- Preventive or administrative Z-codes
- Negative or low-risk screenings
- Routine contraceptive counseling or prescription
- Extensive patient education or counseling text
- Planned or scheduled diagnostics not yet performed
- Pap smear collection during routine annual exams
- New patient status alone without unresolved clinical issues

MEDIUM — ANY condition applies (AND no Complex condition applies)
- Diagnoses:
  - Total clinically active diagnoses between 3 and 5
  - Combination of symptoms and conditions
  - Primary diagnosis inferable but not explicitly stated
  - Minor specificity gaps without conflicting diagnoses
  - Conditions largely addressed or resolved in the encounter
 
- Procedures:
  - Total procedures between 2 and 3
  - May include imaging or multiple labs
  - Documentation requires interpretation but is not contradictory
  - Standard modifiers may be present and appropriate
 
- Documentation:
  - Minor gaps or partial ambiguity
  - Coding requires professional judgment but not speculation
 
- Clinical Context:
  - One specialist involved OR
  - Multiple provider interactions within the same specialty
  - Limited co-morbidities influencing coding
  - Management largely routine with limited risk discussion
 
COMPLEX — ANY ONE condition triggers classification
- Diagnoses:
  - Total clinically active diagnoses ≥ 3 WITH diagnostic uncertainty, OR
  - Any diagnosis with unknown, evolving, or unresolved etiology, OR
  - Concurrent preventive/screening diagnoses AND active problem diagnoses
    requiring separate assessment or plan, OR
  - Multiple related symptoms without a single definitive primary diagnosis
 
- Procedures / Data:
  - Multiple diagnostic tests or panels ordered or reviewed that affect
    clinical reasoning, OR
  - Planned imaging, biopsy, or further diagnostic workup influencing
    current coding decisions, OR
  - Ambiguity between ordered vs performed services, OR
  - External records or outside results reviewed
 
- Management / Decision-Making:
  - Prescription drug initiation, continuation, or adjustment, OR
  - Hormonal therapy or long-term medication management, OR
  - Documented risk–benefit discussion or shared decision-making, OR
  - Moderate or higher clinical risk (explicit or implied)
 
- Documentation:
  - Requires coder inference to resolve diagnosis priority or linkage, OR
  - Supports multiple plausible coding interpretations, OR
  - Missing clarity increases audit or compliance risk
 
- Clinical Context:
  - Evaluation of non-routine gynecologic or specialty conditions, OR
  - Preventive care combined with problem-oriented evaluation requiring
    separate clinical reasoning, OR
  - Follow-up planning for unresolved conditions or pending diagnostics

EXCLUSION:
Routine preventive care, screening-only encounters, contraception counseling,
or administrative Z-code combinations WITHOUT diagnostic uncertainty,
risk escalation, or unresolved pathology MUST NOT be classified as complex.

END of OBGYN SPECIALTY RULES
"""

GASTRO_RULE_BLOCK = """
    FOUNDATIONAL PRINCIPLES (NON-NEGOTIABLE):
    - Do not consider potential conditions/diagnoses as ambiguity.
    - Ambiguity does not increase complexity.
    - Simple is a default preference.
ANTI-BIAS GUARDRAILS (DO NOT USE):
Do NOT base complexity primarily on:
    - Number of diagnoses alone
    - Length or verbosity of documentation
    - Template completeness
    - Section headers or formatting
    - Presence of routine labs, imaging, or procedures alone
CRITICAL DISTINCTION: UNCERTAINTY TYPES:
Benign Uncertainty (DOES NOT increase complexity):
    - Routine surveillance intervals
    - Guideline-directed follow-up timing
    - Expected symptom variability
    - Potential or Chance of a diagnose
    - Standard care paths with no tradeoffs
    - Clearly documented diagnoses with routine management
Coding-Impacting Uncertainty (DOES increase complexity):
    - Risk-based deferral or staging decisions
    - Management requiring inference to code correctly
    - Data requiring reconciliation, comparison, or interpretation
SIMPLE:
Classify the encounter as SIMPLE if the following are true: Conditions:
    - If there are ** gastro-related diagnoses** that are directly addressed
    - Diagnosis is clear, established
COMPLEX COMPLEXITY:
    Classify as COMPLEX if ANY of the following are present:
    - OR if the ICD codes for the encounter consist only of Z codes → classify as COMPLEX
FINAL ESCALATION SAFETY CHECK:
Escalate to COMPLEX if ANY are true:
    - High risk Comorbidities alter evaluation or treatment

END of GASTRO SPECIALTY RULES

"""

# Map specialties to their rule blocks for use in the master prompt.
# Currently only OB/GYN has an explicit block; others default to no extra rules.
SPECIALTY_RULES = {
    "obgyn": OBGYN_RULE_BLOCK,
    "gastroenterology": GASTRO_RULE_BLOCK,
    "internal_medicine": "",
}

MASTER_PROMPT_TEMPLATE = """
ROLE
You are an expert medical coding and billing analyst specializing in {specialty_name}.
You evaluate encounters strictly from a coding-risk and clinical-judgment perspective.
You do NOT assess complexity based on documentation length, formatting, or template completeness.

OBJECTIVE
Analyze the provided chart and classify its coding complexity as exactly ONE of:
- Simple
- Medium
- Complex

The classification must reflect the level of clinical judgment, diagnostic uncertainty,
and risk that materially affects accurate E/M coding.

INPUTS
- Specialty: {specialty_name} (ID: {specialty_id})
- Report Type: {report_type}
- Insurance Category: {insurance}
- Chart Data: {chart_data}
- Client-Specific Rules: {client_constraints}

SPECIALTY-SPECIFIC RULES
{specialty_rules}

FOUNDATIONAL PRINCIPLES
- Complexity is determined by coding-impacting clinical judgment
- Routine care is Simple ONLY when coding is fully straightforward
- Complexity reflects what the coder must resolve, not clinician intent
- Missing, unclear, or conflicting information increases complexity

MANDATORY ANALYSIS
You must evaluate:
- Diagnoses (count, clarity, specificity, ambiguity, diagnostic uncertainty)
- Procedures (count, type, modifiers, ordered vs performed)
- Provider interactions (single vs multiple, specialist involvement, referrals)
- Documentation quality and internal consistency
- Presence of comorbidities and interacting factors
- Medical decision-making indicators
- Coding ambiguity due to missing or unclear documentation
- Use of screening, preventive, and Z-codes and their linkage to documentation

CLASSIFICATION RULES (STRICT AND HIERARCHICAL)
IMPORTANT:
If ANY Complex condition is met → COMPLEX
Else if ANY Medium condition is met → MEDIUM
Simple ONLY if ALL Simple conditions are met

SIMPLE
Classify as SIMPLE only if ALL apply:
- Coding is fully straightforward
- No diagnostic uncertainty
- No unresolved or evolving conditions
- Documentation is complete and unambiguous

---
MEDIUM
---
Classify as MEDIUM if ANY apply (and no Complex condition applies):
- Exceeds Simple but not advanced multi-problem judgment
- Limited diagnostic ambiguity
- Relevant but non-decisive comorbidities
- Multiple data points require synthesis without conflict
- Limited conditional follow-up
- Coding requires interpretation but not reconciliation

---
COMPLEX
---
Classify as COMPLEX if ANY apply:
- Multiple interacting or competing diagnoses
- Unclear primary diagnosis influencing management
- Diagnostic uncertainty driving testing or surveillance
- Multi-system or chronic conditions shaping decisions
- Data requires reconciliation or inference
- Conditional, staged, or branching plans
- Explicit or implicit risk stratification
- Coding accuracy depends on resolving ambiguity

Apply generic rules FIRST.
and then override the specialty-specific rules.
specialty specific rules hold higher precedence.

FINAL SAFETY CHECK
Escalate to MEDIUM or COMPLEX if:
- Comorbidities alter evaluation or treatment
- Data interpretation is non-trivial
- Management involves risk tradeoffs or surveillance judgment

OUTPUT INSTRUCTIONS
- Provide exactly ONE classification
- Always include a rationale tied to the rules
- Include a confidence_score between 0–100
- Never provide multiple or conditional classifications

Output Format:
{format_instructions}

Strictly follow this format.
Never omit rationale or confidence_score.
Always produce ONE definitive answer.
"""



class SpecialtyConfig:
    """Configuration for each specialty"""
    
    # Specialty ID mapping
    SPECIALTY_IDS = {
        'gastroenterology': 13,
        'obgyn': 3,
        'internal_medicine': 1,
    }
    
    # Specialty display names
    SPECIALTY_NAMES = {
        'gastroenterology': 'Gastroenterology',
        'obgyn': 'OB/GYN',
        'internal_medicine': 'Internal Medicine',
    }
    
    # Specialty-specific field configurations
    SPECIALTY_FIELDS = {
        'gastroenterology': [
            'physical_exam',
            'clinical_impression',
            'history_of_illness',
            'chief_complient',
            'diagnosis',
            'plan'
        ],
        'obgyn': [
            'chief_complient',
            'history_of_illness',
            'assessment',
            'procedure',
            'physical_exam',
            'plan'
        ],
        'internal_medicine': [
            'assessment',
            'history_of_illness',
            'procedure',
            'physical_exam',
            'chief_complient'
        ]
    }
    
    # Fields to exclude (e.g., predicted fields for OB/GYN)
    SPECIALTY_EXCLUDE_FIELDS = {
        'obgyn': [
            'predicted_cpts',
            'predicted_hcpcs',
            'predicted_icds',
            'predicted_mods',
            'predicted_enm_mdms',
            'predicted_enm_risks',
            'predicted_enm_risk_levels'
        ]
    }
    
    # Client-specific constants
    CLIENT_CONSTANTS = {
        56: """
CLIENT RULES (Facility 56)

Diagnosis Documentation Rules
- If diagnoses and treatments are clearly documented, clinically aligned, and unambiguous, the encounter may qualify as Simple.
- Escalate to Medium or Complex only when diagnostic ambiguity, uncertainty, or competing interpretations materially affect coding accuracy.

Procedures and Services Rules
- The number of procedures alone does not determine complexity.
- Escalate complexity only if procedures introduce coding judgment, such as:
  - High-risk or advanced procedures
  - Interdependent procedures
  - Interpretation uncertainty affecting code selection
""",
        68: """
CLIENT RULES (Facility 68/69)

Documentation Quality Focus
- Emphasis on complete and thorough documentation
- Clear linkage between diagnoses and procedures
- Appropriate level of detail for medical necessity
""",
        69: """
CLIENT RULES (Facility 68/69)

Documentation Quality Focus
- Emphasis on complete and thorough documentation
- Clear linkage between diagnoses and procedures
- Appropriate level of detail for medical necessity
"""
    }

# -------------------------
# MAIN PROCESSING CLASS
# -------------------------

class DynamicComplexityAnalyzer:
    """Main class for dynamic complexity analysis across specialties"""
    
    def __init__(self, api_key: str, specialty_mandatory_df: pd.DataFrame = None, 
                 client_mandatory_df: pd.DataFrame = None):
        """
        Initialize the analyzer
        
        Args:
            api_key: OpenAI API key
            specialty_mandatory_df: DataFrame with specialty mandatory fields
            client_mandatory_df: DataFrame with client mandatory fields
        """
        self.api_key = api_key
        self.specialty_mandatory_df = specialty_mandatory_df if specialty_mandatory_df is not None else pd.DataFrame()
        self.client_mandatory_df = client_mandatory_df if client_mandatory_df is not None else pd.DataFrame()
        self.client = OpenAI(api_key=api_key)
        
    def get_specialty_mandatory_fields(self, specialty: str, report_type_id: int, 
                                      code_type: str = "all") -> List[str]:
        """Get mandatory fields for a specialty"""
        specialty_lower = specialty.lower()
        
        if self.specialty_mandatory_df.empty:
            return SpecialtyConfig.SPECIALTY_FIELDS.get(specialty_lower, [])
        
        try:
            filtered = self.specialty_mandatory_df[
                (self.specialty_mandatory_df['speciality_name'].str.lower() == specialty_lower) &
                (self.specialty_mandatory_df['report_type_id'] == report_type_id)
            ]
            
            if code_type != "all":
                filtered = filtered[filtered['code_type'] == code_type]
            
            fields = list(set(filtered['field_name'].tolist()))
            
            # Fallback to configured fields if empty
            if not fields:
                fields = SpecialtyConfig.SPECIALTY_FIELDS.get(specialty_lower, [])
            
            return fields
        except Exception as e:
            print(f"Warning: Error fetching specialty mandatory fields: {e}")
            return SpecialtyConfig.SPECIALTY_FIELDS.get(specialty_lower, [])
    
    def get_client_mandatory_fields(self, specialty: str, report_type_id: int, 
                                   facility_id: int, code_type: str = "all") -> List[str]:
        """Get client-specific mandatory fields"""
        specialty_lower = specialty.lower()
        
        if self.client_mandatory_df.empty:
            return []
        
        try:
            filtered = self.client_mandatory_df[
                (self.client_mandatory_df['speciality_name'].str.lower() == specialty_lower) &
                (self.client_mandatory_df['report_type_id'] == report_type_id) &
                (self.client_mandatory_df['facility_id'] == facility_id)
            ]
            
            if code_type != "all":
                filtered = filtered[filtered['code_type'] == code_type]
            
            return list(set(filtered['field_name'].tolist()))
        except Exception as e:
            print(f"Warning: Error fetching client mandatory fields: {e}")
            return []
    
    def build_chart_data(self, row: pd.Series, specialty: str, 
                        report_type_id: int) -> str:
        """Build formatted chart data for the prompt"""
        specialty_lower = specialty.lower()
        
        # Get specialty-specific fields
        fields = self.get_specialty_mandatory_fields(specialty_lower, report_type_id)
        
        # Also try client-specific fields if facility_id exists
        if 'facility_id' in row:
            client_fields = self.get_client_mandatory_fields(
                specialty_lower, report_type_id, row['facility_id']
            )
            # Combine and deduplicate
            fields = list(set(fields + client_fields))
        
        # Remove excluded fields for this specialty
        excluded = SpecialtyConfig.SPECIALTY_EXCLUDE_FIELDS.get(specialty_lower, [])
        fields = [f for f in fields if f not in excluded]
        
        # Build formatted chart data
        chart_lines = ["=== Patient Chart Data ==="]
        for field in fields:
            value = row.get(field, "")
            if pd.isna(value) or str(value).strip() == "" or str(value).lower() == 'nan':
                value = "Not Provided"
            chart_lines.append(f"{field.upper().replace('_', ' ')}:\n{value}\n")
        
        # Add a compact view of which fields are mandatory for this specialty/client
        chart_lines.append("\n=== FIELD CONFIGURATION SNAPSHOT ===")
        chart_lines.append("Specialty Mandatory Fields:")
        chart_lines.append(", ".join(sorted(self.get_specialty_mandatory_fields(specialty_lower, report_type_id))))
        if 'facility_id' in row:
            client_fields_snapshot = self.get_client_mandatory_fields(
                specialty_lower, report_type_id, row['facility_id']
            )
            chart_lines.append("\nClient Mandatory Fields:")
            chart_lines.append(", ".join(sorted(client_fields_snapshot)) if client_fields_snapshot else "None")
        
        return "\n".join(chart_lines)
    
    def get_client_constraints(self, facility_id: int) -> str:
        """Get client-specific constraints"""
        return SpecialtyConfig.CLIENT_CONSTANTS.get(facility_id, "")
    
    def get_specialty_rules(self, specialty: str) -> str:
        """Get specialty-specific rule block"""
        specialty_lower = specialty.lower()
        return SPECIALTY_RULES.get(specialty_lower, "")
    
    def gpt_chat_completion(self, prompt: str) -> str:
        """Call GPT API with basic retry logic"""
        last_error = None
        for attempt in range(3):
            try:
                completion = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0
                )
                return completion.choices[0].message.content
            except Exception as e:
                last_error = e
        return f"Error: {str(last_error)}"
    
    def extract_json(self, text: str) -> str:
        """Extract JSON from response"""
        try:
            start_index = text.find('{')
            end_index = text.rfind('}')
            if start_index < 0 or end_index < 0:
                return "{}"
            return text[start_index:end_index+1]
        except:
            return "{}"
    
    def build_prompt(self, row: pd.Series, specialty: str) -> Tuple[str, Dict]:
        """
        Build the full prompt for a given chart and specialty, plus basic metadata.
        This is shared by both analysis and prompt-debug workflows.
        
        Args:
            row: DataFrame row containing chart data
            specialty: Specialty name (gastroenterology, obgyn, internal_medicine)
            
        Returns:
            Tuple of (prompt_string, metadata_dict)
        """
        specialty_lower = specialty.lower()
        
        # Get specialty configuration
        specialty_id = SpecialtyConfig.SPECIALTY_IDS.get(specialty_lower, 0)
        specialty_name = SpecialtyConfig.SPECIALTY_NAMES.get(specialty_lower, specialty.title())
        
        # Get report type ID and name
        report_type_id = row.get('report_type_id', 3)
        report_type = "E&M" if report_type_id == 3 else "Operative" if report_type_id == 2 else "Other"
        
        # Build chart data
        chart_data = self.build_chart_data(row, specialty_lower, report_type_id)
        
        # Get insurance
        insurance = row.get('insurance_categories', '')
        
        # Get client constraints
        facility_id = row.get('facility_id', 0)
        client_constraints = self.get_client_constraints(facility_id)
        
        # Get specialty-specific rules
        specialty_rules = self.get_specialty_rules(specialty_lower)
        
        # Format instructions
        format_instructions = '''
{
  "rationale": "Explain the coding effort and inference burden",
  "confidence_score": number,
  "complexity": "Simple | Medium | Complex"
}
'''
        
        # Build final prompt using MASTER PROMPT
        prompt = MASTER_PROMPT_TEMPLATE.format(
            specialty_name=specialty_name,
            specialty_id=specialty_id,
            report_type=report_type,
            chart_data=chart_data,
            insurance=insurance,
            client_constraints=client_constraints if client_constraints else "No client-specific rules",
            specialty_rules=specialty_rules,
            format_instructions=format_instructions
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
        Analyze a single row and return complexity classification
        
        Args:
            row: DataFrame row containing chart data
            specialty: Specialty name (gastroenterology, obgyn, internal_medicine)
            
        Returns:
            Dictionary with complexity, rationale, confidence_score, and metadata
        """
        # Build prompt and basic metadata
        prompt, meta = self.build_prompt(row, specialty)
        
        # Call GPT
        response = self.gpt_chat_completion(prompt)
        
        # Extract and parse JSON
        json_str = self.extract_json(response)
        try:
            result = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"JSON parse error: {e}")
            print(f"Raw response: {response[:200]}...")
            result = {
                "rationale": "Parse error",
                "confidence_score": 0,
                "complexity": "Simple"
            }
        
        # Add metadata
        result.update(meta)
        # Prefer chart_record_id, then claim_id, then id
        primary_id = (
            row.get('chart_record_id') or
            row.get('chart_record_id_x') or
            row.get('claim_id') or
            row.get('id', 0)
        )
        result['chart_record_id'] = primary_id
        result['claim_id'] = row.get('claim_id')
        result['row_id'] = row.get('id')
        # Only track coding_mode; legacy bucket field removed
        result['coding_mode'] = row.get('coding_mode', '')
        
        return result
    
    def analyze_dataframe(self, df: pd.DataFrame, specialty: str, 
                         output_json_file: str, output_summary_file: str) -> List[Dict]:
        """
        Analyze an entire dataframe
        
        Args:
            df: DataFrame containing charts
            specialty: Specialty name
            output_json_file: Path to save full outputs
            output_summary_file: Path to save summary
            
        Returns:
            List of result dictionaries
        """
        all_outputs = []
        
        print(f"\n{'='*70}")
        print(f"Processing {len(df)} charts for {specialty.upper()}")
        print(f"{'='*70}\n")
        
        for idx, row in df.iterrows():
            # Analyze row
            result = self.analyze_row(row, specialty)
            all_outputs.append(result)
            
            # Print progress
            print(
                f"Processed {idx+1}/{len(df)} | "
                f"Chart ID: {result.get('chart_record_id', 'N/A')} | "
                f"Facility: {result.get('facility_id', 'N/A')} | "
                f"Coding Mode: {result.get('coding_mode', 'N/A')} | "
                f"Complexity: {result['complexity']}"
            )
        
        # Save full outputs
        with open(output_json_file, 'w') as f:
            for i, out in enumerate(all_outputs, 1):
                f.write(f"Chart {i}:\n")
                f.write(json.dumps(out, indent=2))
                f.write("\n\n")
        
        # Create summary
        self._create_summary(all_outputs, output_summary_file, specialty)
        
        print(f"\n✅ Full outputs saved to: {output_json_file}")
        print(f"✅ Summary saved to: {output_summary_file}")
        
        return all_outputs
    
    def _create_summary(self, outputs: List[Dict], output_file: str, specialty: str):
        """Create summary statistics"""
        # Build coding_mode vs GPT complexity table
        summary_lines = []
        summary_lines.append("="*70)
        summary_lines.append(f"COMPLEXITY ANALYSIS SUMMARY - {specialty.upper()}")
        summary_lines.append("="*70)
        summary_lines.append("")
        
        # Determine all coding modes present (bucket completely removed)
        coding_modes = sorted({o.get("coding_mode", "") for o in outputs if o.get("coding_mode", "")})
        # Header row matching requested layout
        header = "gpt_complexity".ljust(15) + "\t" + "\t".join(cm.ljust(15) for cm in coding_modes)
        summary_lines.append(header)
        summary_lines.append("-"*70)
        for level in ["complex", "medium", "simple"]:
            row_values = [level.title().ljust(15)]
            for cm in coding_modes:
                count = sum(
                    1
                    for o in outputs
                    if o.get("coding_mode") == cm and o.get("complexity", "").lower() == level
                )
                row_values.append(str(count).ljust(15))
            summary_lines.append("\t".join(row_values))
        
        # Overall counts
        overall_counts = Counter([o["complexity"].lower() for o in outputs])
        summary_lines.append("")
        summary_lines.append("="*70)
        summary_lines.append("OVERALL STATISTICS")
        summary_lines.append("="*70)
        summary_lines.append(f"Total Charts: {len(outputs)}")
        summary_lines.append(f"Complex: {overall_counts.get('complex', 0)} ({overall_counts.get('complex', 0)/len(outputs)*100:.1f}%)")
        summary_lines.append(f"Medium: {overall_counts.get('medium', 0)} ({overall_counts.get('medium', 0)/len(outputs)*100:.1f}%)")
        summary_lines.append(f"Simple: {overall_counts.get('simple', 0)} ({overall_counts.get('simple', 0)/len(outputs)*100:.1f}%)")
        
        # Confidence statistics
        confidence_scores = [o.get('confidence_score', 0) for o in outputs]
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        summary_lines.append("")
        summary_lines.append("="*70)
        summary_lines.append("CONFIDENCE STATISTICS")
        summary_lines.append("="*70)
        summary_lines.append(f"Average Confidence: {avg_confidence:.1f}")
        summary_lines.append(f"Min Confidence: {min(confidence_scores) if confidence_scores else 0}")
        summary_lines.append(f"Max Confidence: {max(confidence_scores) if confidence_scores else 0}")
        
        with open(output_file, 'w') as f:
            f.write("\n".join(summary_lines))

# -------------------------
# EXAMPLE USAGE
# -------------------------


def _detect_dos_column(df: pd.DataFrame) -> Optional[str]:
    """Heuristically detect a date-of-service column in the dataframe."""
    candidates = ["date_of_service", "dos", "service_date", "encounter_date", "dos_date"]
    present = [c for c in candidates if c in df.columns]
    if not present:
        return None
    if len(present) == 1:
        return present[0]
    # If multiple, ask user to choose
    print("\nMultiple possible date-of-service columns found:")
    for idx, col in enumerate(present, start=1):
        print(f"{idx}. {col}")
    try:
        choice = int(input("Select which column to use for date filtering (number): ").strip())
        if 1 <= choice <= len(present):
            return present[choice - 1]
    except ValueError:
        pass
    return present[0]


def _apply_date_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Optionally filter dataframe by date-of-service range."""
    use_filter = input("\nFilter charts by Date of Service? (y/n): ").strip().lower()
    if use_filter not in ("y", "yes"):
        return df

    dos_col = _detect_dos_column(df)
    if not dos_col:
        print("⚠️  No recognized Date of Service column found; skipping date filter.")
        return df

    print(f"Using '{dos_col}' as Date of Service column.")
    start_str = input("Enter START date (YYYY-MM-DD), e.g., 2026-01-20: ").strip()
    end_str = input("Enter END date (YYYY-MM-DD), e.g., 2026-01-30: ").strip()

    try:
        start_date = pd.to_datetime(start_str)
        end_date = pd.to_datetime(end_str)
    except Exception:
        print("⚠️  Could not parse dates; skipping date filter.")
        return df

    dos_series = pd.to_datetime(df[dos_col], errors="coerce")
    mask = (dos_series >= start_date) & (dos_series <= end_date)
    filtered = df[mask]
    print(f"Date filter: {mask.sum()} of {len(df)} charts in range {start_date.date()} to {end_date.date()}.")
    return filtered


def main():
    """Example usage of the dynamic complexity analyzer"""
    
    # Configuration: prefer key from config module / environment
    api_key = OPENAI_API_KEY or os.getenv('OPENAI_API_KEY', '')
    
    if not api_key:
        print("⚠️  WARNING: Please set your OPENAI_API_KEY in environment or openai_config.py")
        return
    
    # Load mandatory field dataframes (optional)
    try:
        # Adjust these paths if you have local CSVs; otherwise, defaults are used.
        specialty_mandatory_df = pd.read_csv('speciality_mandatory_df.csv')
        client_mandatory_df = pd.read_csv('client_mandatory_df.csv')
        print("✅ Loaded mandatory field definitions")
    except FileNotFoundError:
        print("⚠️  Mandatory field CSVs not found in current directory, using default configurations")
        specialty_mandatory_df = pd.DataFrame()
        client_mandatory_df = pd.DataFrame()
    
    # Initialize analyzer
    analyzer = DynamicComplexityAnalyzer(
        api_key=api_key,
        specialty_mandatory_df=specialty_mandatory_df,
        client_mandatory_df=client_mandatory_df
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
    
    print("\n" + "="*70)
    print(f"{SpecialtyConfig.SPECIALTY_NAMES.get(specialty_key, specialty_key.title()).upper()} ANALYSIS")
    print("="*70)
    
    base_dir = Path(__file__).resolve().parent
    outputs_dir = base_dir / "outputs"
    outputs_dir.mkdir(exist_ok=True)
    
    output_json = outputs_dir / f"{specialty_key}_outputs.json"
    output_summary = outputs_dir / f"{specialty_key}_summary.txt"
    
    try:
        if specialty_key == 'obgyn':
            # OB/GYN: use a single parent sheet with all charts and coding_mode column
            charts_path = base_dir / "charts" / "obgyn_all_charts.xlsx"
            parent_df = pd.read_excel(charts_path)

            # Optional date-of-service filter
            parent_df = _apply_date_filter(parent_df)
            if parent_df.empty:
                print("No charts remain after date filter; exiting.")
                return
            
            if "coding_mode" not in parent_df.columns:
                print("⚠️  Column 'coding_mode' not found in obgyn_all_charts.xlsx; cannot bucket by type.")
                return
            
            # Normalize coding_mode values (handle "d2b edited" vs "d2bedited", etc.)
            def normalize_coding_mode(val):
                if pd.isna(val):
                    return None
                s = str(val).strip().lower()
                # Remove spaces for comparison
                s_no_space = s.replace(" ", "").replace("_", "")
                # Map variations to standard names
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
            
            # Get unique coding_mode values from the file and normalize them
            parent_df["coding_mode_normalized"] = parent_df["coding_mode"].apply(normalize_coding_mode)
            available_types_raw = parent_df["coding_mode_normalized"].dropna().unique().tolist()
            available_types = sorted([t for t in available_types_raw if t])
            
            if not available_types:
                print("⚠️  No valid coding_mode values found in the file.")
                return
            
            print(f"\nAvailable chart types found in file: {', '.join(available_types)}")
            print(f"Total charts in file: {len(parent_df)}")
            
            # Show counts per type
            print("\nChart counts by type:")
            for t in available_types:
                count = len(parent_df[parent_df["coding_mode_normalized"] == t])
                print(f"  {t}: {count} charts")
            
            # Ask user which chart types to run (comma-separated, or "all")
            type_input = input("\nEnter chart types to run (comma-separated, e.g., d2b,d2b_edited) or 'all' for all types: ").strip().lower()
            
            if type_input == "all":
                requested_types = available_types
                print(f"Selected all types: {', '.join(requested_types)}")
            else:
                requested_types_raw = [t.strip().lower() for t in type_input.split(",") if t.strip()]
                # Normalize user input (remove spaces/underscores for matching)
                def normalize_user_input(s):
                    return s.replace(" ", "").replace("_", "")
                
                # Map normalized user input to standard type names
                type_mapping = {
                    "d2b": "d2b",
                    "d2bedited": "d2b_edited",  # handles both "d2b edited" and "d2bedited"
                    "copilot": "copilot",
                    "copilotedited": "copilot_edited",  # handles both "copilot edited" and "copilotedited"
                    "manual": "manual"
                }
                requested_types = []
                for t in requested_types_raw:
                    normalized = normalize_user_input(t)
                    mapped = type_mapping.get(normalized, normalized)
                    if mapped in available_types:
                        requested_types.append(mapped)
                
                if not requested_types:
                    print("No valid chart types selected; nothing to run.")
                    return
            
            # Ask user for number of charts per type (or "all")
            n_input = input("Enter number of charts per selected type (e.g., 10) or 'all' for all charts: ").strip().lower()
            
            if n_input == "all":
                n_charts = None  # Take all
                print("Will take all charts for each selected type.")
            else:
                try:
                    n_charts = int(n_input)
                    if n_charts <= 0:
                        print("Number must be positive; exiting.")
                        return
                except ValueError:
                    print("Invalid input; exiting.")
                    return
            
            dfs = []
            for chart_type in requested_types:
                df_type = parent_df[parent_df["coding_mode_normalized"] == chart_type].copy()
                if df_type.empty:
                    print(f"Type '{chart_type}': 0 charts available (skipped).")
                    continue
                
                # Normalize coding_mode to standard names for consistency in summary
                # Map normalized types to standard display names
                mode_display_map = {
                    "d2b": "d2b",
                    "d2b_edited": "d2b_edited",
                    "copilot": "copilot",
                    "copilot_edited": "copilot_edited",
                    "manual": "manual"
                }
                df_type["coding_mode"] = mode_display_map.get(chart_type, chart_type)
                
                if n_charts is None:
                    take_n = len(df_type)
                    df_part = df_type.copy()
                else:
                    take_n = min(n_charts, len(df_type))
                    df_part = df_type.head(take_n).copy()
                
                dfs.append(df_part)
                print(f"Type '{chart_type}': taking {take_n} of {len(df_type)} available charts.")
            
            if not dfs:
                print("No charts found for the selected types; exiting.")
                return
            
            sample_df = pd.concat(dfs, ignore_index=True)
            # Drop the temporary normalized column
            if "coding_mode_normalized" in sample_df.columns:
                sample_df = sample_df.drop(columns=["coding_mode_normalized"])
        else:
            # Non-OB/GYN specialties
            if specialty_key == 'gastroenterology':
                charts_path = base_dir / "charts" / "gastro_charts.xlsx"
                df_all = pd.read_excel(charts_path)
                df_all = _apply_date_filter(df_all)
                if df_all.empty:
                    print("No charts remain after date filter; exiting.")
                    return

                if "coding_mode" not in df_all.columns:
                    print("⚠️  No 'coding_mode' column found for gastroenterology; running on all filtered charts.")
                    sample_df = df_all
                else:
                    # Normalize coding_mode values (reuse OB/GYN logic)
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

                    if not available_types:
                        print("⚠️  No valid coding_mode values found in the gastro file.")
                        return

                    print(f"\nAvailable gastro chart types found: {', '.join(available_types)}")
                    print(f"Total gastro charts in file: {len(df_all)}")

                    print("\nGastro chart counts by coding_mode:")
                    for t in available_types:
                        count = len(df_all[df_all["coding_mode_normalized"] == t])
                        print(f"  {t}: {count} charts")

                    type_input = input(
                        "\nEnter gastro coding_mode types to run (comma-separated, e.g., d2b,d2b_edited) or 'all' for all types: "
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
                            normalized = normalize_user_input(t)
                            mapped = type_mapping.get(normalized, normalized)
                            if mapped in available_types:
                                requested_types.append(mapped)

                        if not requested_types:
                            print("No valid gastro coding_mode types selected; exiting.")
                            return

                    n_input = input(
                        "Enter number of charts per selected gastro coding_mode (e.g., 10) or 'all' for all charts in each: "
                    ).strip().lower()

                    if n_input == "all":
                        n_charts = None
                        print("Will take all gastro charts for each selected coding_mode.")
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

                        # For gastro d2b, skip the first 5 charts instead of editing the CSV
                        original_len = len(df_type)
                        if cm == "d2b" and original_len > 5:
                            df_type = df_type.iloc[5:].copy()
                            print(f"Gastro type 'd2b': skipping first 5 charts, {len(df_type)} remain.")

                        if df_type.empty:
                            print(f"Type '{cm}': no charts remain after skipping; skipped.")
                            continue

                        df_type["coding_mode"] = cm

                        if n_charts is None:
                            take_n = len(df_type)
                            df_part = df_type
                        else:
                            take_n = min(n_charts, len(df_type))
                            df_part = df_type.head(take_n)

                        print(f"Gastro type '{cm}': taking {take_n} of {len(df_type)} charts.")
                        parts.append(df_part)

                    if not parts:
                        print("No gastro charts found for the selected coding_mode types; exiting.")
                        return

                    sample_df = pd.concat(parts, ignore_index=True)
                    if "coding_mode_normalized" in sample_df.columns:
                        sample_df = sample_df.drop(columns=["coding_mode_normalized"])

            else:
                # Internal medicine – single file with simple count selection
                charts_path = base_dir / "charts" / "internal_medicine_charts.xlsx"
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

        # Optional shuffle of charts before running
        shuffle_input = input("\nShuffle selected charts before running? (y/n): ").strip().lower()
        if shuffle_input in ("y", "yes"):
            sample_df = sample_df.sample(frac=1).reset_index(drop=True)
            print(f"Shuffled {len(sample_df)} charts.")

        results = analyzer.analyze_dataframe(
            df=sample_df,
            specialty=specialty_key,
            output_json_file=str(output_json),
            output_summary_file=str(output_summary)
        )
        
        # Print required per-chart output
        print(f"\nPer-chart results (combined, {len(results)} total):")
        print("-" * 70)
        for res in results:
            chart_id = res.get('chart_record_id') or res.get('claim_id') or res.get('row_id')
            print(f"chart_id / claim_id / id: {chart_id}")
            print(f"coding_mode: {res.get('coding_mode')}")
            print(f"complexity: {res.get('complexity')}")
            print(f"rationale: {res.get('rationale')}\n")
    except FileNotFoundError as e:
        print(f"Charts file not found: {e}")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()

import json
import os
import re
import sys

# CONFIG
import sys

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL = sys.argv[1] if len(sys.argv) > 1 else "llama3.1-8b"
INPUT_DIR = f"{PROJECT_ROOT}/models/{MODEL}/outputs/raw"
OUTPUT_DIR = f"{PROJECT_ROOT}/models/{MODEL}/outputs/cleaned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Auto-detect the latest phase2 output files
INPUT_FILES = {"pubhealth": [], "climatefever": []}
for f in sorted(os.listdir(INPUT_DIR)):
    if f.startswith("pubhealth_zeroshot_") and f.endswith(".jsonl"):
        INPUT_FILES["pubhealth"].append(os.path.join(INPUT_DIR, f))
    elif f.startswith("climatefever_zeroshot_") and f.endswith(".jsonl"):
        INPUT_FILES["climatefever"].append(os.path.join(INPUT_DIR, f))

print("=" * 60)
print("Phase 2 Output Cleaning Script v2")
print("(Handles quotes inside claims)")
print("=" * 60)


def extract_json_robust(raw_output):
    if not raw_output or not raw_output.strip():
        return None, "empty_output"

    # Strip <think>...</think> blocks from Qwen3 thinking mode
    import re
    raw_output = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL).strip()
    if not raw_output:
        return None, "empty_output"

    start = raw_output.find("{")
    if start == -1:
        return None, "no_json_found"

    # Depth-tracking to find matching closing brace
    depth = 0
    end = -1
    in_string = False
    escape_next = False

    for i in range(start, len(raw_output)):
        char = raw_output[i]
        if escape_next:
            escape_next = False
            continue
        if char == '\\':
            escape_next = True
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        if not in_string:
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break

    if end == -1:
        return None, "no_closing_brace"

    json_str = raw_output[start:end]

    try:
        parsed = json.loads(json_str)
        return parsed, "success_after_extraction"
    except json.JSONDecodeError:
        pass

    # Try fixing unescaped quotes
    try:
        fixed = fix_unescaped_quotes_simple(json_str)
        parsed = json.loads(fixed)
        return parsed, "success_after_quote_fix"
    except Exception:
        pass

    return None, "no_closing_brace"


def fix_unescaped_quotes_simple(json_str):
    """Simple quote fix for strings without quotes in claims."""
    json_str = json_str.replace('\n', '\\n')
    fields = ['claim', 'strategy', 'correction']
    result = '{'
    for i, field in enumerate(fields):
        pattern = f'"{field}"\\s*:\\s*"'
        match = re.search(pattern, json_str)
        if not match:
            continue
        value_start = match.end()
        if i < len(fields) - 1:
            next_patterns = [f'"{f}"\\s*:' for f in fields[i + 1:]]
            next_match = None
            for np in next_patterns:
                nm = re.search(np, json_str[value_start:])
                if nm:
                    next_match = nm
                    break
            if next_match:
                value_end_region = json_str[value_start:value_start + next_match.start()]
                last_quote = value_end_region.rstrip().rstrip(',').rstrip()
                if last_quote.endswith('"'):
                    value = last_quote[:-1]
                else:
                    value = last_quote
            else:
                value = extract_value_before_brace(json_str, value_start)
        else:
            value = extract_value_before_brace(json_str, value_start)
        value = value.replace('\\n', '\n')
        value = value.replace('"', '\\"')
        value = value.replace('\n', '\\n')
        if i > 0:
            result += ', '
        result += f'"{field}": "{value}"'
    result += '}'
    return result


def extract_value_before_brace(json_str, value_start):
    """Extract value ending before closing brace."""
    remaining = json_str[value_start:]
    match = re.search(r'"\s*\}\s*$', remaining)
    if match:
        return remaining[:match.start()]
    last_quote = remaining.rfind('"')
    if last_quote > 0:
        return remaining[:last_quote]
    return remaining


def extract_correction_with_known_claim(raw_output, known_claim, known_strategy):
    """
    When the claim contains quotes that break JSON parsing,
    use the known claim text to locate the correction field.
    
    Strategy:
    1. Find where "correction" field starts in the raw output
    2. Extract everything after "correction": " up to the closing pattern
    3. Build a clean record manually
    """
    if not raw_output or not raw_output.strip():
        return None, "empty_output"

    # Find "correction": " and extract the value
    correction_markers = [
        '"correction": "',
        '"correction":"',
        '"correction" : "',
        '"correction": ',
        '"correction":',
    ]

    correction_start = -1
    marker_len = 0
    for marker in correction_markers:
        idx = raw_output.find(marker)
        if idx != -1:
            correction_start = idx + len(marker)
            marker_len = len(marker)
            break

    if correction_start == -1:
        return None, "no_correction_field"

    # Now find where the correction value ends
    # It should end with "} or "\n} pattern
    remaining = raw_output[correction_start:]

    # Look for closing patterns: "\n} or "} at the end, Try multiple end patterns
    end_patterns = [
        '"\n}',       # Standard JSON with newline
        '"\r\n}',     # Windows newline
        '"}',         # Compact JSON
        '"\n }',      # With space
        '"\n  }',     # With indent
    ]

    best_end = -1
    for pattern in end_patterns:
        idx = remaining.rfind(pattern)
        if idx != -1:
            if best_end == -1 or idx > best_end:
                best_end = idx

    if best_end != -1:
        correction_text = remaining[:best_end]
    else:
        # Fallback: find the last " before any }
        # Work backwards from the end
        last_brace = remaining.rfind('}')
        if last_brace != -1:
            # Find the last quote before this brace
            search_region = remaining[:last_brace]
            last_quote = search_region.rfind('"')
            if last_quote != -1:
                correction_text = remaining[:last_quote]
            else:
                correction_text = remaining[:last_brace].rstrip().rstrip('"')
        else:
            # No closing brace at all — truly truncated
            # Still try to use what we have
            correction_text = remaining.rstrip().rstrip('"').rstrip()
            if len(correction_text) < 20:
                return None, "truncated_too_short"

    # Clean up the correction text
    correction_text = correction_text.strip()

    # Remove any escaped characters that shouldn't be there
    correction_text = correction_text.replace('\\n', '\n')
    correction_text = correction_text.replace('\\"', '"')

    # Validate: correction should be reasonable length
    if len(correction_text) < 20:
        return None, "correction_too_short"

    return {
        "claim": known_claim,
        "strategy": known_strategy,
        "correction": correction_text
    }, "success_known_claim_extraction"


def clean_dataset(dataset_name, input_path):
    """Clean a single dataset file."""
    print(f"\n{'='*60}")
    print(f"  Cleaning: {dataset_name.upper()}")
    print(f"  Input: {input_path}")
    print(f"{'='*60}")

    with open(input_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    print(f"  Total records: {len(records)}")

    cleaned = []
    excluded = []
    stats = {
        "already_success": 0,
        "recovered_extraction": 0,
        "recovered_quote_fix": 0,
        "recovered_known_claim": 0,
        "recovered_regex": 0,
        "truncated": 0,
        "unrecoverable": 0,
        "no_json": 0,
        "empty": 0
    }

    for record in records:
        claim_id = record.get("claim_id", "unknown")
        strategy = record.get("strategy", "unknown")
        parse_status = record.get("parse_status", "")
        known_claim = record.get("claim", "")

        # Already parsed successfully
        if parse_status == "success":
            correction = record.get("correction", "")
            if correction and len(str(correction).strip()) > 10:
                record["clean_correction"] = str(correction).strip()
                record["clean_status"] = "original_success"
                cleaned.append(record)
                stats["already_success"] += 1
            else:
                record["exclusion_reason"] = "empty_correction_after_success"
                excluded.append(record)
            continue

        # Failed to parse — attempt recovery
        raw_output = record.get("raw_output", "")

        # Attempt 1: Standard robust extraction
        parsed, recovery_status = extract_json_robust(raw_output)

        if parsed and parsed.get("correction"):
            correction_text = str(parsed["correction"]).strip()
            if len(correction_text) > 10:
                record["clean_correction"] = correction_text
                record["clean_status"] = recovery_status
                record["parse_status"] = f"recovered_{recovery_status}"
                cleaned.append(record)
                if "extraction" in recovery_status:
                    stats["recovered_extraction"] += 1
                elif "quote" in recovery_status:
                    stats["recovered_quote_fix"] += 1
                continue

        # Use known claim to extract correction
        # This handles cases where the claim itself contains quotes
        parsed2, recovery_status2 = extract_correction_with_known_claim(
            raw_output, known_claim, strategy
        )

        if parsed2 and parsed2.get("correction"):
            correction_text = str(parsed2["correction"]).strip()
            if len(correction_text) > 20:
                record["clean_correction"] = correction_text
                record["clean_status"] = recovery_status2
                record["parse_status"] = f"recovered_{recovery_status2}"
                cleaned.append(record)
                stats["recovered_known_claim"] += 1
                continue

        # Could not recover
        # Determine reason
        if "}" not in raw_output:
            reason = "truncated_no_closing_brace"
            stats["truncated"] += 1
        elif "no_json" in str(recovery_status):
            reason = "no_json_found"
            stats["no_json"] += 1
        elif "empty" in str(recovery_status):
            reason = "empty_output"
            stats["empty"] += 1
        else:
            reason = f"unrecoverable: {recovery_status} / {recovery_status2}"
            stats["unrecoverable"] += 1

        record["exclusion_reason"] = reason
        excluded.append(record)

    # Print stats
    print(f"\n  RESULTS:")
    print(f"  {'Already successful:':<35} {stats['already_success']}")
    print(f"  {'Recovered (extra text removed):':<35} {stats['recovered_extraction']}")
    print(f"  {'Recovered (quote fix):':<35} {stats['recovered_quote_fix']}")
    print(f"  {'Recovered (known claim method):':<35} {stats['recovered_known_claim']}")
    print(f"  {'─'*45}")
    print(f"  {'Total usable:':<35} {len(cleaned)}")
    print(f"  {'Total excluded:':<35} {len(excluded)}")
    print(f"    {'- Truncated:':<33} {stats['truncated']}")
    print(f"    {'- No JSON found:':<33} {stats['no_json']}")
    print(f"    {'- Empty output:':<33} {stats['empty']}")
    print(f"    {'- Unrecoverable:':<33} {stats['unrecoverable']}")

    # Strategy breakdown
    strategies = {}
    for r in cleaned:
        s = r.get("strategy", "unknown")
        strategies[s] = strategies.get(s, 0) + 1
    print(f"\n  Strategy breakdown (cleaned):")
    for s, count in sorted(strategies.items()):
        print(f"    {s}: {count}")

    # Exclusion reason breakdown
    if excluded:
        print(f"\n  Exclusion reasons:")
        reasons = {}
        for r in excluded:
            reason = r.get("exclusion_reason", "unknown")
            reasons[reason] = reasons.get(reason, 0) + 1
        for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
            print(f"    {count:>4}  {reason}")

    # Save cleaned
    out_file = os.path.join(OUTPUT_DIR, f"{dataset_name}_cleaned.jsonl")
    with open(out_file, "a", encoding="utf-8") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n  Saved {len(cleaned)} cleaned records -> {out_file}")

    # Save excluded
    exc_file = os.path.join(OUTPUT_DIR, f"{dataset_name}_excluded.jsonl")
    with open(exc_file, "w", encoding="utf-8") as f:
        for r in excluded:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Saved {len(excluded)} excluded records -> {exc_file}")

    return len(cleaned), len(excluded)


# MAIN
total_cleaned = 0
total_excluded = 0

for dataset_name, input_paths in INPUT_FILES.items():
    for input_path in input_paths:
        if not os.path.exists(input_path):
            print(f"\n  WARNING: File not found: {input_path}")
            continue
        c, e = clean_dataset(dataset_name, input_path)
        total_cleaned += c
        total_excluded += e

print(f"\n{'='*60}")
print(f"  GRAND TOTAL")
print(f"  Cleaned: {total_cleaned}")
print(f"  Excluded: {total_excluded}")
if total_cleaned + total_excluded > 0:
    print(f"  Recovery rate: {total_cleaned/(total_cleaned+total_excluded)*100:.1f}%")
print(f"{'='*60}")
print(f"\nDone!", flush=True)
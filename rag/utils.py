import json
import logging
import os
import tempfile
from datetime import datetime, timezone

import config
from utils.locks import feedback_lock

logger = logging.getLogger(__name__)

def format_carrier_document(c):
    def _parse_list(val):
        if isinstance(val, list):
            return ", ".join(val)
        if isinstance(val, str):
            if val.startswith("["):
                try:
                    parsed = json.loads(val)
                    if isinstance(parsed, list):
                        return ", ".join(parsed)
                except Exception as parse_e:
                    logger.debug(f"Non-JSON list field left as raw string: {parse_e}")
            return val
        return ""

    return (
        f"Carrier Name: {c.get('carrier_name', '')}\n"
        f"DOT Number: {c.get('dot_number', '')}\n"
        f"MC Number: {c.get('mc_number', '')}\n"
        f"HQ State: {c.get('hq_state', '')}\n"
        f"Service Regions: {_parse_list(c.get('service_regions'))}\n"
        f"Equipment: {_parse_list(c.get('equipment_types'))}\n"
        f"Specializations: {_parse_list(c.get('cargo_specializations'))}\n"
        f"Safety Rating: {c.get('safety_rating', '')}\n"
        f"Years Operating: {c.get('years_operating', '')} years\n"
        f"Contact: {c.get('contact_email', '')}\n"
        f"Notes: {c.get('notes', '')}"
    )

def format_message_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            elif isinstance(block, str):
                text_parts.append(block)
        return "".join(text_parts)
    return str(content)
def load_feedback(filepath=None):
    feedback_file = filepath or config.FEEDBACK_PATH
    if not os.path.exists(feedback_file):
        return []
    
    with feedback_lock:
        try:
            with open(feedback_file, encoding="utf-8") as f:
                content = f.read().strip()
            if not content:
                return []
            if content.startswith("["):
                try:
                    return json.loads(content)
                except Exception as arr_e:
                    logger.debug(f"Feedback file marked as JSON array but failed to parse; treating as JSONL: {arr_e}")
            records = []
            for line in content.splitlines():
                line = line.strip()
                if line and not line.startswith("[") and not line.startswith("]"):
                    try:
                        records.append(json.loads(line.rstrip(",")))
                    except Exception as line_e:
                        logger.debug(f"Skipping malformed JSONL feedback line: {line_e}")
            return records
        except Exception as e:
            logger.error(f"Failed to read feedback from {feedback_file}: {e}")
            return []

def save_feedback(query, response, feedback_type, filepath=None):
    feedback_file = filepath or config.FEEDBACK_PATH
    parent = os.path.dirname(feedback_file)
    if parent:
        os.makedirs(parent, exist_ok=True)
    
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": format_message_content(query),
        "response": format_message_content(response),
        "feedback": feedback_type
    }
    
    record_line = json.dumps(record, ensure_ascii=False)
    
    with feedback_lock:
        try:
            # If existing file is a JSON array, migrate to JSONL format once (peek header only)
            if os.path.exists(feedback_file):
                with open(feedback_file, encoding="utf-8") as f:
                    header = f.read(64).lstrip()
                if header.startswith("["):
                    with open(feedback_file, encoding="utf-8") as f:
                        content = f.read().strip()
                    try:
                        existing = json.loads(content)
                        if isinstance(existing, list):
                            tmp_path = None
                            try:
                                with tempfile.NamedTemporaryFile(
                                    mode="w",
                                    encoding="utf-8",
                                    dir=parent or ".",
                                    prefix=".feedback_",
                                    suffix=".tmp",
                                    delete=False,
                                ) as tmp_f:
                                    tmp_path = tmp_f.name
                                    tmp_f.writelines(
                                        json.dumps(item, ensure_ascii=False) + "\n" for item in existing
                                    )
                                os.replace(tmp_path, feedback_file)
                                tmp_path = None
                            finally:
                                if tmp_path and os.path.exists(tmp_path):
                                    os.unlink(tmp_path)
                    except Exception as migrate_e:
                        logger.debug(f"JSON array→JSONL migration skipped: {migrate_e}")
            
            with open(feedback_file, "a", encoding="utf-8") as f:
                f.write(record_line + "\n")
        except Exception as e:
            logger.error(f"Failed to write feedback record: {e}")

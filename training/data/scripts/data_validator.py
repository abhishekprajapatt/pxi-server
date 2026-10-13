#!/usr/bin/env python3
"""
Data Validator - Check data quality and format
Validates against rules defined in validation_rules.json
"""

import json
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1]


class DataValidator:
    """Validate data quality and format"""
    
    def __init__(self, data_dir: str = str(DEFAULT_DATA_DIR)):
        self.data_dir = Path(data_dir)
        self.config_dir = self.data_dir / "config"
        self.quarantine_dir = self.data_dir / "quarantine"
        
        # Load validation rules
        self.rules = self._load_rules()
        self.seen_hashes = set()  # Track seen hashes for deduplication
    
    def _load_rules(self) -> dict:
        """Load validation rules from config"""
        rules_path = self.config_dir / "validation_rules.json"
        if rules_path.exists():
            with open(rules_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        logger.warning("Validation rules not found")
        return {}
    
    def _calculate_hash(self, text: str) -> str:
        """Calculate SHA256 hash of text for deduplication"""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
    
    def validate_qa_pair(self, question: str, answer: str) -> Tuple[bool, List[str]]:
        """
        Validate Q&A pair against rules
        
        Returns:
            (is_valid, list_of_errors)
        """
        errors = []
        qa_rules = self.rules.get("data_quality_rules", {}).get("question_answer_validation", {})
        
        # Check for required fields
        if not question:
            errors.append("Question is empty")
        if not answer:
            errors.append("Answer is empty")
        
        # Check lengths
        if len(question) < qa_rules.get("min_question_length", 5):
            errors.append(f"Question too short (min: {qa_rules.get('min_question_length')})")
        if len(question) > qa_rules.get("max_question_length", 200):
            errors.append(f"Question too long (max: {qa_rules.get('max_question_length')})")
        
        if len(answer) < qa_rules.get("min_answer_length", 10):
            errors.append(f"Answer too short (min: {qa_rules.get('min_answer_length')})")
        if len(answer) > qa_rules.get("max_answer_length", 2000):
            errors.append(f"Answer too long (max: {qa_rules.get('max_answer_length')})")
        
        # Check for gibberish
        if self._is_gibberish(question + answer):
            errors.append("Content appears to be gibberish")
        
        return len(errors) == 0, errors
    
    def validate_jsonl_record(self, record: dict) -> Tuple[bool, List[str], float]:
        """
        Validate JSONL record
        
        Returns:
            (is_valid, list_of_errors, quality_score)
        """
        errors = []
        quality_score = 1.0
        
        # Check required fields
        required_fields = ["user_id", "timestamp", "input", "output"]
        for field in required_fields:
            if field not in record:
                errors.append(f"Missing required field: {field}")
                quality_score -= 0.25
        
        # Validate quality score if present
        if "quality_score" in record:
            score = record["quality_score"]
            if not isinstance(score, (int, float)) or score < 0 or score > 1:
                errors.append(f"Invalid quality_score: {score}")
                quality_score = 0.5
        
        # Check text content
        input_text = record.get("input", "")
        output_text = record.get("output", "")
        
        if not input_text:
            errors.append("Input is empty")
            quality_score -= 0.2
        if not output_text:
            errors.append("Output is empty")
            quality_score -= 0.2
        
        # Check for gibberish
        if self._is_gibberish(input_text + output_text):
            errors.append("Content appears to be gibberish")
            quality_score -= 0.3
        
        return len(errors) == 0, errors, max(quality_score, 0.1)
    
    def _is_gibberish(self, text: str) -> bool:
        """Detect likely gibberish (very basic check)"""
        if not text or len(text) < 3:
            return False
        
        # Simple checks for gibberish patterns
        char_types = {"vowel": 0, "consonant": 0, "digit": 0, "special": 0}
        
        vowels = set("aeiouAEIOU")
        for char in text:
            if char in vowels:
                char_types["vowel"] += 1
            elif char.isalpha():
                char_types["consonant"] += 1
            elif char.isdigit():
                char_types["digit"] += 1
            else:
                char_types["special"] += 1
        
        # If too many special characters or missing vowels, likely gibberish
        total = sum(char_types.values())
        if total > 0:
            special_ratio = char_types["special"] / total
            vowel_ratio = char_types["vowel"] / total
            
            if special_ratio > 0.3 or vowel_ratio < 0.1:
                return True
        
        return False
    
    def check_duplicate(self, text: str) -> bool:
        """Check if text is already seen (deduplication)"""
        text_hash = self._calculate_hash(text)
        
        if text_hash in self.seen_hashes:
            return True  # It's a duplicate
        
        self.seen_hashes.add(text_hash)
        return False  # It's new
    
    def validate_file(self, file_path: str) -> Dict:
        """
        Validate entire file and generate report
        
        Returns:
            {"total": int, "valid": int, "invalid": int, "duplicates": int, "errors": list}
        """
        file_path = Path(file_path)
        report = {
            "file": str(file_path),
            "validated_at": datetime.now().isoformat(),
            "total_records": 0,
            "valid_records": 0,
            "invalid_records": 0,
            "duplicates": 0,
            "issues": []
        }
        
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return report
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                report["total_records"] += 1
                
                try:
                    record = json.loads(line)
                    
                    # Check for duplicate
                    text_key = record.get("text") or (record.get("input") + record.get("output", ""))
                    if self.check_duplicate(text_key):
                        report["duplicates"] += 1
                        report["issues"].append({"line": line_num, "issue": "duplicate"})
                        continue
                    
                    # Validate record
                    is_valid, errors, quality = self.validate_jsonl_record(record)
                    
                    if is_valid:
                        report["valid_records"] += 1
                    else:
                        report["invalid_records"] += 1
                        report["issues"].append({
                            "line": line_num,
                            "errors": errors
                        })
                
                except json.JSONDecodeError as e:
                    report["invalid_records"] += 1
                    report["issues"].append({
                        "line": line_num,
                        "error": f"Invalid JSON: {e}"
                    })
        
        logger.info(f"Validation report: {report['valid_records']}/{report['total_records']} valid")
        return report
    
    def quarantine_invalid_record(self, record: dict, reason: str):
        """Move invalid record to quarantine"""
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        
        quarantine_file = self.quarantine_dir / f"quarantined_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        
        record["quarantine_reason"] = reason
        record["quarantined_at"] = datetime.now().isoformat()
        
        with open(quarantine_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + "\n")
        
        logger.warning(f"Quarantined record: {reason}")


# Example usage
if __name__ == "__main__":
    validator = DataValidator()
    
    # Test Q&A validation
    print("Testing Q&A validation...")
    is_valid, errors = validator.validate_qa_pair(
        "What is AI?",
        "Artificial intelligence is a field of computer science..."
    )
    print(f"Valid: {is_valid}, Errors: {errors}")
    
    # Test duplicate detection
    print("\nTesting duplicate detection...")
    text = "This is a test"
    print(f"First call: {validator.check_duplicate(text)}")  # Should be False
    print(f"Second call: {validator.check_duplicate(text)}")  # Should be True

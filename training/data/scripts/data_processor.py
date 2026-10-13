#!/usr/bin/env python3
"""
Data Processor - Clean, format, and prepare data for training
Converts raw data to processed batches
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Iterator, Optional
import logging
from datetime import datetime
import hashlib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1]


class DataProcessor:
    """Process and prepare data for model training"""
    
    def __init__(self, data_dir: str = str(DEFAULT_DATA_DIR)):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.config_dir = self.data_dir / "config"
        
        # Load configuration
        self.batch_config = self._load_config("batch_config.json")
        self.data_split = self.batch_config.get("data_split", {})
    
    def _load_config(self, config_file: str) -> dict:
        """Load configuration file"""
        config_path = self.config_dir / config_file
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def process_raw_qa_file(self, file_path: str) -> Iterator[Dict]:
        """
        Process raw Q&A text file
        Handle both formats:
        1. "Q: ...\nA: ..." (formal format)
        2. "Question? Answer" (informal - one line per record)
        
        Yields:
            Processed record dictionaries
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return
        
        logger.info(f"Processing raw file: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Try both formats
            question = None
            answer = None
            
            # Format 1: "Q: question\nA: answer" (blocks separated by blank lines)
            if line.startswith("Q:"):
                # This is formal format, needs different handling
                continue  # Skip for now, handle in proper blocks
            
            # Format 2: "Question? Answer explanation" (one line)
            elif "?" in line and len(line) > 20:
                # Split by first question mark
                parts = line.split("?", 1)
                if len(parts) == 2:
                    question = parts[0].strip() + "?"
                    answer = parts[1].strip()
            
            if question and answer and len(question) > 3 and len(answer) > 5:
                # Create processed record
                combined_text = f"Q: {question}\nA: {answer}"
                
                record = {
                    "id": self._generate_id(),
                    "text": combined_text,
                    "tokens": self._estimate_tokens(combined_text),
                    "source": str(file_path.relative_to(self.data_dir)),
                    "quality": "high",
                    "added_date": datetime.now().isoformat(),
                    "hash": self._calculate_hash(combined_text)
                }
                
                yield record
    
    def process_jsonl_file(self, file_path: str) -> Iterator[Dict]:
        """
        Process JSONL file (user interactions)
        Handle formats:
        1. {"user_id": ..., "input": ..., "output": ...}
        2. {"q": ..., "a": ...}
        
        Yields:
            Processed record dictionaries
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return
        
        logger.info(f"Processing JSONL file: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    
                    # Handle different input format
                    # Format 1: {"input": ..., "output": ...}
                    if "input" in record and "output" in record:
                        input_text = record.get("input", "").strip()
                        output_text = record.get("output", "").strip()
                    # Format 2: {"q": ..., "a": ...}
                    elif "q" in record and "a" in record:
                        input_text = record.get("q", "").strip()
                        output_text = record.get("a", "").strip()
                    else:
                        continue
                    
                    # Skip if empty or too short
                    if not input_text or not output_text or len(input_text) < 2 or len(output_text) < 2:
                        continue
                    
                    # Skip obvious gibberish (but be lenient)
                    if self._is_likely_gibberish(output_text):
                        logger.warning(f"Skipping gibberish record from {file_path.name}")
                        continue
                    
                    # Create processed record
                    combined_text = f"Q: {input_text}\nA: {output_text}"
                    quality_score = record.get("quality_score", 0.5)
                    
                    # Map quality score to quality level
                    if quality_score >= 0.85:
                        quality = "high"
                    elif quality_score >= 0.6:
                        quality = "medium"
                    else:
                        quality = "low"
                    
                    processed_record = {
                        "id": self._generate_id(),
                        "text": combined_text,
                        "tokens": self._estimate_tokens(combined_text),
                        "source": str(file_path.relative_to(self.data_dir)),
                        "quality": quality,
                        "added_date": datetime.now().isoformat(),
                        "hash": self._calculate_hash(combined_text),
                        "user_id": record.get("user_id"),
                        "quality_score": quality_score
                    }
                    
                    yield processed_record
                
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON in line: {e}")
                    continue
    
    def _is_likely_gibberish(self, text: str) -> bool:
        """Simple gibberish detection - check for excessive special characters"""
        if not text or len(text) < 5:
            return False
        
        special_count = sum(1 for c in text if not (c.isalnum() or c.isspace()))
        special_ratio = special_count / len(text)
        
        # If more than 20% special chars, likely gibberish
        return special_ratio > 0.2
    
    def generate_batches(self, records: List[Dict], output_dir: str):
        """
        Generate training/validation/test batches
        Split data according to config ratios
        
        Args:
            records: List of processed records
            output_dir: Output directory (train/validation/test)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        batch_size = self.batch_config.get("batch_processing", {}).get("max_records_per_batch", 1000)
        
        logger.info(f"Generating batches: {len(records)} records, batch_size={batch_size}")
        
        batch_num = 1
        current_batch = []
        
        for record in records:
            current_batch.append(record)
            
            if len(current_batch) >= batch_size:
                self._write_batch(current_batch, output_dir, batch_num)
                batch_num += 1
                current_batch = []
        
        # Write remaining records
        if current_batch:
            self._write_batch(current_batch, output_dir, batch_num)
        
        logger.info(f"✅ Generated {batch_num - 1} batch files in {output_dir}")
    
    def _write_batch(self, batch: List[Dict], output_dir: Path, batch_num: int):
        """Write batch to file"""
        batch_file = output_dir / f"batch_{batch_num}.jsonl"
        
        with open(batch_file, 'w', encoding='utf-8') as f:
            for record in batch:
                f.write(json.dumps(record) + "\n")
        
        logger.info(f"Wrote batch {batch_num}: {batch_file.name}")
    
    def split_and_save(self, all_records: List[Dict]):
        """
        Split records into train/validation/test
        Save as separate batches
        """
        train_ratio = self.data_split.get("training_ratio", 0.8)
        val_ratio = self.data_split.get("validation_ratio", 0.1)
        test_ratio = self.data_split.get("test_ratio", 0.1)
        
        total = len(all_records)
        train_count = int(total * train_ratio)
        val_count = int(total * val_ratio)
        
        logger.info(f"Splitting {total} records: train={train_count}, val={val_count}, test={total - train_count - val_count}")
        
        # Generate batches
        train_records = all_records[:train_count]
        val_records = all_records[train_count:train_count + val_count]
        test_records = all_records[train_count + val_count:]
        
        self.generate_batches(train_records, str(self.processed_dir / "train"))
        self.generate_batches(val_records, str(self.processed_dir / "validation"))
        self.generate_batches(test_records, str(self.processed_dir / "test"))
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough estimate of token count (1 token ≈ 4 characters)"""
        return len(text) // 4
    
    def _generate_id(self) -> str:
        """Generate unique record ID"""
        import uuid
        return f"rec_{str(uuid.uuid4())[:8]}"
    
    def _calculate_hash(self, text: str) -> str:
        """Calculate SHA256 hash"""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()


# Example usage
if __name__ == "__main__":
    processor = DataProcessor()
    
    print("📊 Processing data...")
    
    all_records = []
    
    # Process all raw files
    for raw_file in processor.raw_dir.glob("**//*.txt"):
        print(f"\n🔄 Processing: {raw_file.name}")
        for record in processor.process_raw_qa_file(str(raw_file)):
            all_records.append(record)
            if len(all_records) <= 3:
                print(f"Example: {json.dumps(record, indent=2)}")
    
    # Process all JSONL files
    for jsonl_file in processor.raw_dir.glob("**//*.jsonl"):
        print(f"\n🔄 Processing: {jsonl_file.name}")
        for record in processor.process_jsonl_file(str(jsonl_file)):
            all_records.append(record)
    
    print(f"\n📊 Total records: {len(all_records)}")
    
    # Split and save batches
    if all_records:
        processor.split_and_save(all_records)
        print("✅ Processing complete!")
    else:
        print("⚠️ No records found to process")

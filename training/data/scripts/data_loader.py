#!/usr/bin/env python3
"""
Data Loader - Efficiently load data from Prajapatt AI data structure
Handles batched loading, streaming, and various formats
"""

import json
import os
from pathlib import Path
from typing import Iterator, Dict, List, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1]


class DataLoader:
    """Load data efficiently from Prajapatt AI structure"""
    
    def __init__(self, data_dir: str = str(DEFAULT_DATA_DIR)):
        self.data_dir = Path(data_dir)
        self.config_dir = self.data_dir / "config"
        self.processed_dir = self.data_dir / "processed"
        
        # Load configuration
        self.batch_config = self._load_config("batch_config.json")
        self.schema = self._load_config("data_schema.json")
    
    def _load_config(self, config_file: str) -> dict:
        """Load configuration file"""
        config_path = self.config_dir / config_file
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        logger.warning(f"Config file not found: {config_file}")
        return {}
    
    def load_training_data_streaming(self, batch_size: Optional[int] = None) -> Iterator[List[Dict]]:
        """
        Load training data in batches (memory efficient)
        
        Args:
            batch_size: Records per batch (default: from config)
            
        Yields:
            List of records for each batch
        """
        batch_size = batch_size or self.batch_config.get("batch_processing", {}).get("max_records_per_batch", 1000)
        train_dir = self.processed_dir / "train"
        
        if not train_dir.exists():
            logger.error(f"Training directory not found: {train_dir}")
            return
        
        batch = []
        
        for batch_file in sorted(train_dir.glob("batch_*.jsonl")):
            logger.info(f"Loading batch file: {batch_file.name}")
            
            with open(batch_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        record = json.loads(line)
                        batch.append(record)
                        
                        if len(batch) >= batch_size:
                            yield batch
                            batch = []
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON in {batch_file}: {e}")
        
        # Yield remaining records
        if batch:
            yield batch
    
    def load_validation_data(self) -> List[Dict]:
        """Load all validation data"""
        val_dir = self.processed_dir / "validation"
        records = []
        
        if not val_dir.exists():
            logger.warning(f"Validation directory not found: {val_dir}")
            return records
        
        for batch_file in sorted(val_dir.glob("batch_*.jsonl")):
            with open(batch_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON: {e}")
        
        logger.info(f"Loaded {len(records)} validation records")
        return records
    
    def load_test_data(self) -> List[Dict]:
        """Load all test data"""
        test_dir = self.processed_dir / "test"
        records = []
        
        if not test_dir.exists():
            logger.warning(f"Test directory not found: {test_dir}")
            return records
        
        for batch_file in sorted(test_dir.glob("batch_*.jsonl")):
            with open(batch_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON: {e}")
        
        logger.info(f"Loaded {len(records)} test records")
        return records
    
    def get_data_statistics(self) -> Dict:
        """Get statistics about loaded data"""
        index_file = self.data_dir / "metadata" / "dataset_index.json"
        
        if index_file.exists():
            with open(index_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        
        return {"error": "Dataset index not found"}


# Example usage
if __name__ == "__main__":
    from config import CONFIG
    loader = DataLoader()
    
    # Example: Stream training data
    print("🔄 Streaming training data...")
    batch_count = 0
    for batch in loader.load_training_data_streaming(batch_size=CONFIG['batch_size']):
        batch_count += 1
        print(f"✅ Batch {batch_count}: {len(batch)} records")
        
        # Show first record as example
        if batch_count == 1:
            print(f"Example record:\n{json.dumps(batch[0], indent=2)}")
    
    # Example: Load validation data
    print("\n🔍 Loading validation data...")
    val_data = loader.load_validation_data()
    print(f"✅ Loaded {len(val_data)} validation records")
    
    # Example: Get statistics
    print("\n📊 Data statistics...")
    stats = loader.get_data_statistics()
    print(f"✅ Statistics:\n{json.dumps(stats, indent=2)}")

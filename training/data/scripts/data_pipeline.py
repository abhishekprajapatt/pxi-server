#!/usr/bin/env python3
"""
Data Pipeline - Orchestrate entire data processing workflow
Automatically handles: validation → processing → batching → metadata update
"""

import json
import logging
from pathlib import Path
from typing import Dict, List
from datetime import datetime
import sys
import schedule
import time

# Import our modules
from data_loader import DataLoader
from data_validator import DataValidator
from data_processor import DataProcessor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1]


class DataPipeline:
    """Orchestrate complete data processing pipeline"""
    
    def __init__(self, data_dir: str = str(DEFAULT_DATA_DIR)):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.metadata_file = self.data_dir / "metadata" / "dataset_index.json"
        
        # Initialize components
        self.validator = DataValidator(data_dir)
        self.processor = DataProcessor(data_dir)
        self.loader = DataLoader(data_dir)
        
        # Load config
        self.config_file = self.data_dir / "config" / "batch_config.json"
        self.load_batch_config()
    
    def load_batch_config(self):
        """Load batch configuration"""
        if self.config_file.exists():
            with open(self.config_file, 'r') as f:
                self.batch_config = json.load(f)
        else:
            self.batch_config = {}
    
    def run_full_pipeline(self):
        """
        Run complete pipeline in sequence:
        1. Discover new data
        2. Validate
        3. Process
        4. Generate batches
        5. Update metadata
        """
        logger.info("=" * 60)
        logger.info("🚀 Starting Data Pipeline")
        logger.info("=" * 60)
        
        try:
            # Step 1: Discover data
            logger.info("\n📁 Step 1: Discovering data sources...")
            raw_files = self.discover_raw_data()
            
            if not raw_files:
                logger.warning("⚠️ No new data files found")
                return
            
            logger.info(f"✅ Found {len(raw_files)} data file(s)")
            
            # Step 2: Validate
            logger.info("\n🔍 Step 2: Validating data...")
            validation_report = self.validate_all_data(raw_files)
            
            # Step 3: Process
            logger.info("\n⚙️ Step 3: Processing data...")
            all_records = self.process_all_data(raw_files)
            
            if not all_records:
                logger.warning("⚠️ No valid records to process")
                return
            
            logger.info(f"✅ Processed {len(all_records)} records")
            
            # Step 4: Generate batches
            logger.info("\n📦 Step 4: Generating batches...")
            self.processor.split_and_save(all_records)
            
            # Step 5: Update metadata
            logger.info("\n📊 Step 5: Updating metadata...")
            self.update_metadata(all_records, validation_report, raw_files)
            
            logger.info("\n" + "=" * 60)
            logger.info("✅ Pipeline completed successfully!")
            logger.info("=" * 60)
            
            return {
                "status": "success",
                "total_records": len(all_records),
                "validation_report": validation_report
            }
        
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {e}", exc_info=True)
            return {"status": "error", "error": str(e)}
    
    def discover_raw_data(self) -> List[Path]:
        """Discover all raw data files"""
        raw_files = []
        
        # Find all .txt files (Q&A format)
        for txt_file in self.raw_dir.rglob("*.txt"):
            raw_files.append(txt_file)
            logger.info(f"  📄 {txt_file.relative_to(self.data_dir)}")
        
        # Find all .jsonl files (User interactions)
        for jsonl_file in self.raw_dir.rglob("*.jsonl"):
            raw_files.append(jsonl_file)
            logger.info(f"  📋 {jsonl_file.relative_to(self.data_dir)}")
        
        return raw_files
    
    def validate_all_data(self, files: List[Path]) -> Dict:
        """Validate all discovered files"""
        total_report = {
            "validated_at": datetime.now().isoformat(),
            "total_files": len(files),
            "files": {}
        }
        
        for file_path in files:
            logger.info(f"  Validating: {file_path.name}")
            report = self.validator.validate_file(str(file_path))
            total_report["files"][file_path.name] = report
        
        return total_report
    
    def process_all_data(self, files: List[Path]) -> List[Dict]:
        """Process all discovered files"""
        all_records = []
        
        for file_path in files:
            logger.info(f"  Processing: {file_path.name}")
            
            if file_path.suffix == ".txt":
                for record in self.processor.process_raw_qa_file(str(file_path)):
                    all_records.append(record)
            
            elif file_path.suffix == ".jsonl":
                for record in self.processor.process_jsonl_file(str(file_path)):
                    all_records.append(record)
        
        return all_records
    
    def update_metadata(self, records: List[Dict], validation_report: Dict, raw_files: List[Path]):
        """Update metadata/dataset_index.json"""
        # Load existing metadata
        metadata = {}
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                metadata = json.load(f)
        
        # Calculate statistics
        quality_counts = {"high": 0, "medium": 0, "low": 0}
        for record in records:
            quality = record.get("quality", "medium")
            quality_counts[quality] = quality_counts.get(quality, 0) + 1
        
        total_quality = sum(q * {"high": 1.0, "medium": 0.5, "low": 0.2}[k] for k, q in quality_counts.items())
        avg_quality = total_quality / len(records) if records else 0
        
        # Update metadata
        metadata.update({
            "version": "2.0",
            "total_records": len(records),
            "last_updated": datetime.now().isoformat(),
            "quality_metrics": {
                "high_quality_records": quality_counts.get("high", 0),
                "medium_quality_records": quality_counts.get("medium", 0),
                "low_quality_records": quality_counts.get("low", 0),
                "average_quality_score": round(avg_quality, 3)
            },
            "processed": {
                "train": {
                    "records": int(len(records) * 0.8),
                    "last_processed": datetime.now().isoformat()
                },
                "validation": {
                    "records": int(len(records) * 0.1),
                    "last_processed": datetime.now().isoformat()
                },
                "test": {
                    "records": int(len(records) * 0.1),
                    "last_processed": datetime.now().isoformat()
                }
            },
            "data_sources": {}
        })
        
        # Add source info
        for file_path in raw_files:
            file_size = file_path.stat().st_size / (1024 * 1024)  # MB
            metadata["data_sources"][file_path.name] = {
                "path": str(file_path.relative_to(self.data_dir)),
                "size_mb": round(file_size, 2),
                "last_updated": datetime.now().isoformat()
            }
        
        # Save updated metadata
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"✅ Metadata updated: {self.metadata_file}")
    
    def schedule_pipeline(self, interval_hours: int = 6):
        """Schedule pipeline to run automatically"""
        logger.info(f"\n⏰ Scheduling pipeline to run every {interval_hours} hours...")
        
        # Schedule the job
        schedule.every(interval_hours).hours.do(self.run_full_pipeline)
        
        # Run scheduler
        try:
            while True:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
        except KeyboardInterrupt:
            logger.info("⏹️ Scheduler stopped")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Prajapatt AI Data Pipeline")
    parser.add_argument("--mode", choices=["once", "schedule"], default="once",
                       help="Run once or schedule to run periodically")
    parser.add_argument("--interval", type=int, default=6,
                       help="Interval in hours for scheduled runs")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                       help="Path to data directory")
    
    args = parser.parse_args()
    
    pipeline = DataPipeline(args.data_dir)
    
    if args.mode == "once":
        logger.info("Running pipeline once...")
        pipeline.run_full_pipeline()
    else:
        logger.info(f"Starting scheduled pipeline (every {args.interval} hours)...")
        pipeline.schedule_pipeline(args.interval)


if __name__ == "__main__":
    main()

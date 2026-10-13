#!/usr/bin/env python3
"""
PACKAGE.PY - Create a code distribution without local datasets or model weights
"""

import os
import shutil
import zipfile
import json
from pathlib import Path
from datetime import datetime

print("\n" + "=" * 80)
print("PRAJAPATT AI - PACKAGING FOR DISTRIBUTION")
print("=" * 80 + "\n")

# Setup
output_dir = Path("dist")
output_dir.mkdir(exist_ok=True)

date_str = datetime.now().strftime("%Y%m%d")
package_name = f"prajapatt_ai_v{date_str}"
zip_path = output_dir / f"{package_name}.zip"

# Files to include
include_files = [
    "app/main.py",
    "training/train.py",
    "app/decode.py",
    "diagnosis.py",
    "config.py",
    "training/registry.py",
    "model_store.py",
    "training/requirements-qlora.txt",
    "app/models/registry.json",
    "setup.bat",
    "setup.sh",
    "setup.py",
    "requirements.txt",
]
if Path("README.md").is_file():
    include_files.append("README.md")

include_dirs = [
    "app",
    "training",
]

print(f"Creating package: {zip_path}\n")

# Create ZIP
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    # Add files
    print("Adding files:")
    for file in include_files:
        fpath = Path(file)
        if fpath.exists():
            zf.write(fpath, arcname=file)
            size = fpath.stat().st_size
            print(f"  ✅ {file} ({size:,} bytes)")
        else:
            print(f"  ⚠️  {file} (missing)")
    
    # Add directories
    print("\nAdding directories:")
    for dirpath in include_dirs:
        dpath = Path(dirpath)
        if dpath.is_dir():
            for fpath in dpath.rglob("*"):
                if not fpath.is_file():
                    continue
                relative_path = fpath.relative_to(dpath)
                excluded_parts = {"__pycache__", "tests", "data", "models"}
                if any(part in excluded_parts for part in relative_path.parts):
                    continue
                if fpath.suffix in {".pyc", ".pt", ".pth", ".bin", ".msgpack"}:
                    continue
                zf.write(fpath, arcname=str(fpath))
            print(f"  ✅ {dirpath}/")

# Get zip size
zip_size = zip_path.stat().st_size

print("\n" + "=" * 80)
print("PACKAGE CREATED!")
print("=" * 80)
print(f"\n📦 Package: {zip_path}")
print(f"   Size: {zip_size / (1024*1024):.1f} MB\n")

print("""
🚀 DEPLOYMENT READY!

Users can now:
1. Download: prajapatt_ai_v*.zip
2. Extract: unzip prajapatt_ai_v*.zip
3. Install: python setup.py
4. Run: python -m app.main

✅ Prajapatt AI ready to distribute!
""")

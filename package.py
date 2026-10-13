#!/usr/bin/env python3
"""
PACKAGE.PY - Create Prajapatt AI Distribution
Packages model and code for users to download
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
    "main.py",
    "training/train.py",
    "decode.py",
    "diagnosis.py",
    "config.py",
    "registry.py",
    "setup.bat",
    "setup.sh",
    "setup.py",
    "requirements.txt",
]
if Path("readme.md").is_file():
    include_files.append("readme.md")

include_dirs = [
    "api",
    "training",
    "src",
    "models",
    "data",
    "configs",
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
                if fpath.is_file():
                    arcname = str(fpath)
                    zf.write(fpath, arcname=arcname)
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
4. Run: python main.py

✅ Prajapatt AI ready to distribute!
""")

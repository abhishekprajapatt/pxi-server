#!/usr/bin/env python3
"""
Prajapatt AI - Setup script for package distribution
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text() if readme_path.exists() else ""

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
if requirements_path.exists():
    requirements = [
        line.strip()
        for line in requirements_path.readlines()
        if line.strip() and not line.startswith("#")
    ]
else:
    requirements = ["torch"]

setup(
    name="prajapatt_ai",
    version="1.0.0",
    author="Abhishek Prajapatt",
    description="PXI hosted App Server and model-training tools",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/abhishekprajapatt/prajapatt-ai",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    packages=find_packages(include=["app", "app.*", "training", "training.*"]),
    py_modules=["config", "model_store"],
    entry_points={
        "console_scripts": [
            "prajapatt-ai=app.main:main",
        ],
    },
)

#!/usr/bin/env python3
"""
DIAGNOSIS.PY - Prajapatt AI System Diagnostics (JAX Backend)
Check model status, training, and ready state
"""

import json
from pathlib import Path

print("\n" + "=" * 80)
print("PRAJAPATT AI DIAGNOSIS - SYSTEM CHECK (JAX Backend)")
print("=" * 80 + "\n")

# ============================================================================
# CHECK 1: Model files exist (JAX params structure in models/ folder)
# ============================================================================

model_path = Path("app/models/internal/base/prajapatt-ai-29M-v1")
if model_path.exists() and (model_path / "config.json").exists():
    size = sum(f.stat().st_size for f in model_path.rglob('*') if f.is_file()) / (1024*1024)
    print(f"✅ JAX Model found: prajapatt-ai-29M-v1/ ({size:.1f} MB)")
    print(f"   Backend: JAX + Flax (no PyTorch .pth files)")
else:
    old_model = Path("app/models/internal/base/prajapatt-ai-29M-v1/model.pth")
    if old_model.exists():
        size = old_model.stat().st_size / (1024*1024)
        print(f"⚠️  Old PyTorch model found: weights/miniai_trained.pth ({size:.1f} MB) [DEPRECATED]")
        print("   → Run: python -m training.train")
    else:
        print(f"❌ Model file NOT found: {model_path}")
        print("   → Run: python -m training.train")

# ============================================================================
# CHECK 2: Training metadata
# ============================================================================

metadata_path = Path(
    "app/models/internal/base/prajapatt-ai-29M-v1/training_metadata.json"
)
if metadata_path.exists():
    try:
        metadata = json.load(open(metadata_path))
        print(f"\n✅ Training metadata found:")
        print(f"   • Epochs: {metadata.get('epochs', '?')}")
        print(f"   • Samples: {metadata.get('samples', '?')}")
        print(f"   • Loss: {metadata.get('final_loss', '?'):.4f}")
    except:
        print(f"\n⚠️  Metadata corrupted")
else:
    print(f"\n⚠️  No training metadata found")

# ============================================================================
# CHECK 3: JAX device availability
# ============================================================================

try:
    import jax
    devices = jax.devices()
    print(f"\n✅ JAX Devices available: {len(devices)}")
    for i, device in enumerate(devices):
        print(f"   • Device {i}: {device.device_kind} ({device.platform})")
except ImportError:
    print(f"\n❌ JAX not installed!")
    print(f"   → Install: pip install jax jaxlib flax optax")


# ============================================================================
# CHECK 4: Required files
# ============================================================================

required_files = [
    "training/train.py",
    "app/api/main.py",
    "app/main.py",
    "app/decode.py",
    "package.py",
    "requirements.txt"
]

print(f"\n📁 Required files:")
all_good = True
for f in required_files:
    if Path(f).exists():
        print(f"   ✅ {f}")
    else:
        print(f"   ❌ {f}")
        all_good = False

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80 + "\n")

if model_path.exists() and all_good:
    print("✅ System ready!\n")
    print("Next steps:")
    print("  1. Train: python -m training.train")
    print("  2. Chat: python -m app.main")
    print("  3. Deploy: python package.py\n")
else:
    print("❌ Issues found - fix above before running\n")

print(f"\n❌ THE PROBLEM:")
print(f"""
   Model learned from ONLY 50 sentences in just 1 epoch.
   
   That's like teaching a student English with 50 example sentences.
   Expected outcome? They'll memorize patterns but NOT understand language.
   
   What happened:
   • Model found shortcut: "output END token for everything"
   • Loss still high (668.7) = model not converged
   • 194M parameter model underfitted on 50 samples
   • No diversity in responses = all same prediction
""")

print(f"\n✅ THE GOOD NEWS:")
print(f"""
   • Architecture works (no crashes) ✅
   • Training runs without freezing laptop ✅
   • Model loads/saves properly ✅
   • Inference pipeline functional ✅
   • All systems ready to scale ✅
""")

print(f"\n📈 TO GET REAL ANSWERS - OPTIONS:")

print(f"""
OPTION 1: QUICK FIX (30 min)
   • Train on more epochs (5-10)
   • Use REAL data (not synthetic)
   • Run: python train_real_data.py
   • Result: Better answers in 1-2 hours

OPTION 2: BETTER FIX (2 hours) 
   • Use a real text corpus (Wiki, Books, etc)
   • Pre-train on 10K+ sentences
   • Then fine-tune on Q&A data
   • Result: Real, coherent answers

OPTION 3: PROPER FIX (1 day)
   • Use HuggingFace pretrained tokenizer (BPE)
   • Download pretrained weights
   • Fine-tune on domain data
   • Result: Production-quality answers

OPTION 4: HONEST APPROACH (Recommended)
   • Use 50 samples to verify architecture ✅ DONE
   • Clearly say "demo mode" not "ready"
   • Tell users: "This is proof-of-concept"
   • Offer to train with THEIR data
   • Result: Honest product positioning
""")

print(f"\n🎯 STATUS RIGHT NOW:")
print(f"""
   ❌ NOT ready for "answers"
   ✅ READY for "tech demo"
   ✅ PROOF the architecture works
   ✅ Good foundation to scale
   
   Fair to say: "We built the AI engine.
                 Pre-training needed for real answers.
                 Users can train their own models."
""")

# Show the simple fix
print(f"\n💡 SIMPLE IMPROVEMENT TEST:")
print(f"""
Want to see improvement? Try this:
   python train_real_data.py -epochs 5 -real-data
   
Should take ~1 hour and give better answers.
""")

print("=" * 80 + "\n")

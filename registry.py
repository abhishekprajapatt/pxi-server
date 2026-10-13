#!/usr/bin/env python3
"""
🤖 AUTO MODEL REGISTRY (Claude/ChatGPT Style!)
Manages model versions with PUBLIC aliases + INTERNAL storage

PUBLIC: prajapatt-ai-1, prajapatt-ai-2, prajapatt-ai-3
INTERNAL: prajapatt-ai-29M-v1, prajapatt-ai-45M-v2, prajapatt-ai-100M-v1

Like Claude: claude-3 → internal/claude-3-200B-v4
Like GPT: gpt-4 → internal/gpt-4-180B-v3
"""

import json
from pathlib import Path
from datetime import datetime
import hashlib
from config import CONFIG


class ModelVersionManager:
    """Auto-manage model versions - Claude/ChatGPT style!"""
    
    def __init__(self, base_path=None):
        if base_path is None:
            base_path = Path.cwd()
            if base_path.name != "prajapatt-ai":
                parent = base_path.parent / "prajapatt-ai"
                if parent.exists():
                    base_path = parent
        
        self.base_path = Path(base_path)
        self.models_dir = self.base_path / "models"  # ← CHANGED from weights!
        self.internal_dir = self.models_dir / "internal"
        self.registry_file = self.models_dir / "registry.json"
        
        # Create main directories
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.internal_dir.mkdir(parents=True, exist_ok=True)
        (self.internal_dir / "base").mkdir(exist_ok=True)
        (self.internal_dir / "finetuned").mkdir(exist_ok=True)
        (self.internal_dir / "checkpoints").mkdir(exist_ok=True)
        
        # Load or create registry
        self.registry = self._load_registry()
    
    def _load_registry(self):
        """Load registry.json or create empty"""
        if self.registry_file.exists():
            with open(self.registry_file, 'r') as f:
                return json.load(f)
        return {
            "models": [],
            "current_model": None,
            "created": datetime.now().isoformat()
        }
    
    def _save_registry(self):
        """Save registry to JSON"""
        with open(self.registry_file, 'w') as f:
            json.dump(self.registry, f, indent=2)
    
    def _calculate_total_params(self):
        """Get total parameters from CONFIG (don't hardcode!)"""
        # Use CONFIG's calculation - single source of truth!
        return CONFIG.get('total_params', 0) / (1000 * 1000)  # Convert to millions
    
    def _get_model_signature(self):
        """Create unique signature from CONFIG"""
        config_str = json.dumps(CONFIG, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def get_base_model_name(self):
        """Get base model name from config (prajapatt-ai-29M-v1)"""
        total_params = self._calculate_total_params()
        params_rounded = int(total_params)
        return f"prajapatt-ai-{params_rounded}M-v1"
    
    def get_finetuned_model_name(self, variant="chat"):
        """Get finetuned model name (prajapatt-ai-chat-v1)"""
        return f"prajapatt-ai-{variant}-v1"
    
    def get_model_path(self, model_type="base"):
        """
        Get model folder path in INTERNAL storage
        model_type: "base" or "chat" or any variant name
        """
        if model_type == "base":
            model_name = self.get_base_model_name()
            folder = self.internal_dir / "base" / model_name
        else:
            model_name = self.get_finetuned_model_name(model_type)
            folder = self.internal_dir / "finetuned" / model_name
        
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    
    def get_checkpoint_dir(self):
        """Get checkpoints folder in INTERNAL storage"""
        model_name = self.get_base_model_name()
        checkpoint_dir = self.internal_dir / "checkpoints" / model_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return checkpoint_dir
    
    def get_public_alias_number(self):
        """Get next public number: prajapatt-ai-1, 2, 3..."""
        existing = []
        for item in self.models_dir.iterdir():
            if item.is_dir() and item.name.startswith("prajapatt-ai-") and item.name[-1].isdigit():
                try:
                    num = int(item.name.split("-")[-1])
                    existing.append(num)
                except:
                    pass
        
        return max(existing) + 1 if existing else 1
    
    def create_public_alias(self, model_path, public_number=None):
        """
        Create PUBLIC alias to INTERNAL model
        Like: prajapatt-ai-1/ → current → ../internal/prajapatt-ai-29M-v1/
        """
        if public_number is None:
            public_number = self.get_public_alias_number()
        
        public_folder = self.models_dir / f"prajapatt-ai-{public_number}"
        public_folder.mkdir(exist_ok=True)
        
        current_link = public_folder / "current"
        
        # Get relative path from public to internal
        internal_path = model_path.relative_to(self.models_dir)
        target = Path("..") / internal_path
        
        # Create symlink (or copy path file on Windows if symlink fails)
        try:
            # Try symlink (Unix/Linux/Mac)
            if current_link.exists():
                current_link.unlink()
            current_link.symlink_to(target)
            print(f"   ✅ PUBLIC alias: prajapatt-ai-{public_number}/ → {internal_path}")
        except OSError:
            # Windows fallback: create .txt with path
            path_file = public_folder / "model_path.txt"
            with open(path_file, 'w') as f:
                f.write(str(internal_path))
            print(f"   ✅ PUBLIC alias: prajapatt-ai-{public_number}/ (path file created)")
        
        return public_number
    
    def register_model(self, model_path, model_type="base", metadata=None):
        """Register trained model in registry"""
        
        if model_type == "base":
            model_name = self.get_base_model_name()
        else:
            model_name = self.get_finetuned_model_name(model_type)
        
        signature = self._get_model_signature()
        total_params = self._calculate_total_params()
        
        model_info = {
            "name": model_name,
            "type": model_type,
            "signature": signature,
            "params_millions": total_params,
            "created": datetime.now().isoformat(),
            "config": dict(CONFIG),
            "metadata": metadata or {}
        }
        
        # Check if already registered
        for model in self.registry["models"]:
            if model["name"] == model_name and model["type"] == model_type:
                # Update existing
                idx = self.registry["models"].index(model)
                self.registry["models"][idx] = model_info
                self._save_registry()
                return model_info
        
        # Add new model
        self.registry["models"].append(model_info)
        self.registry["current_model"] = model_name
        self._save_registry()
        
        return model_info
    
    def list_all_models(self):
        """List all trained models by type"""
        print("\n" + "="*70)
        print("📊 ALL TRAINED MODELS")
        print("="*70)
        
        if not self.registry["models"]:
            print("No models trained yet!")
            return
        
        # Group by type
        base_models = [m for m in self.registry["models"] if m.get("type") == "base"]
        finetuned_models = [m for m in self.registry["models"] if m.get("type") != "base"]
        
        if base_models:
            print("\n🔹 BASE MODELS:")
            for model in base_models:
                print(f"   • {model['name']}")
                print(f"     Parameters: {model['params_millions']:.1f}M")
                print(f"     Created: {model['created']}")
        
        if finetuned_models:
            print("\n🔹 FINETUNED MODELS:")
            for model in finetuned_models:
                print(f"   • {model['name']}")
                print(f"     Type: {model.get('type', 'unknown')}")
                print(f"     Parameters: {model['params_millions']:.1f}M")
                print(f"     Created: {model['created']}")
    
    def get_latest_model(self, model_type="base"):
        """Get path to latest trained model of given type (in INTERNAL storage)"""
        if model_type == "base":
            model_name = self.get_base_model_name()
            return self.internal_dir / "base" / model_name
        else:
            model_name = self.get_finetuned_model_name(model_type)
            return self.internal_dir / "finetuned" / model_name
    
    def auto_create_directories(self, model_type="base"):
        """Auto-create all directories and return paths"""
        
        if model_type == "base":
            model_path = self.get_model_path("base")
            folder_type = "base"
        else:
            model_path = self.get_model_path(model_type)
            folder_type = "finetuned"
        
        checkpoint_dir = self.get_checkpoint_dir()
        
        print(f"\n✅ AUTO-CREATED directories (INTERNAL):")
        print(f"   Model: models/internal/{folder_type}/{model_path.name}/")
        print(f"   Checkpoints: models/internal/checkpoints/{model_path.name}/")
        print(f"   Registry: registry.json")
        
        return {
            "model_path": model_path,
            "checkpoint_dir": checkpoint_dir,
            "registry": self.registry_file,
            "type": folder_type
        }


# USAGE EXAMPLES:

def example_current_model():
    """Show current base model"""
    vm = ModelVersionManager()
    
    print("\n" + "="*70)
    print("� CURRENT MODEL INFO")
    print("="*70)
    
    model_name = vm.get_base_model_name()
    total_params = vm._calculate_total_params()
    
    print(f"\nBase Model: {model_name}")
    print(f"Total Params: {total_params:.1f}M")
    print(f"Base Path: {vm.get_model_path('base')}")
    print(f"Checkpoints: {vm.get_checkpoint_dir()}")
    
    print(f"\nFinetuned Example: {vm.get_finetuned_model_name('chat')}")
    print(f"Finetuned Path: {vm.get_model_path('chat')}")


if __name__ == "__main__":
    example_current_model()

#!/usr/bin/env python3
"""Interactive local chat interface for trained Prajapatt JAX releases."""

from pathlib import Path
import argparse
import json

BASE_PATH = Path(__file__).resolve().parent

# ============================================================================
# ============================================================================
# PRAJAPATT AI APP (Using a trained local JAX checkpoint)
# ============================================================================

class PrajapattAIApp:
    """Interactive chat application with auto-learning (JAX Backend)"""
    
    def __init__(self, model_id=None):
        """Initialize from a trained Prajapatt JAX release; never use random weights."""
        from app.src.agent.jax_reasoner import JaxCheckpointReasoner

        self.reasoner = JaxCheckpointReasoner(
            server_root=Path(__file__).resolve().parent,
            model_id=model_id,
            max_new_tokens=200,
            temperature=0.5,
            top_p=0.85,
        )
        print("Prajapatt local JAX checkpoint loaded.")
        print(f"Model config: {self.reasoner.config}")
        
        self.data_dir = BASE_PATH.parent / "training" / "data"
        self.data_dir.mkdir(exist_ok=True)
        
        # Training is an explicit operation, separate from chat inference.
    
    def check_and_autotrain(self):
        """Check if there's new training data and auto-train if needed"""
        # Uses shard files (shard_0001.jsonl - shard_0004.jsonl) from data/raw/v1.0/
        # No user_interactions.jsonl dependency - clean data only!
        pass  # Training is started explicitly with python -m training.train.
    
    def auto_train(self):
        """Inspect shard files without training the model.
        Loads from: data/raw/v1.0/shard_00XX.jsonl (clean Q&A data)
        """
        
        print("   📂 Loading training data from shards...")
        texts = []
        
        # Load from shard files in data/raw/v1.0/
        raw_v1_dir = self.data_dir / "raw" / "v1.0"
        if raw_v1_dir.exists():
            shard_files = sorted(raw_v1_dir.glob("shard_*.jsonl"))
            
            for shard_file in shard_files:
                with open(shard_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            try:
                                item = json.loads(line)
                                if 'question' in item and 'answer' in item:
                                    texts.append(f"{item['question']} {item['answer']}")
                                elif 'text' in item:
                                    texts.append(item['text'])
                            except:
                                pass
        
        if not texts:
            print("   ⚠️  No training data found in shards")
            return
        
        print(f"   ✅ Loaded {len(texts)} training examples from shards")
        print("   Training is available with: python -m training.train")
    
    def check_and_autotrain(self):
        """Check if there's new training data and auto-train if needed"""
        # Uses shard files (shard_0001.jsonl - shard_0004.jsonl) from data/raw/v1.0/
        # No user_interactions.jsonl dependency - clean data only!
        pass  # Training is started explicitly with python -m training.train.
    
    def auto_train(self):
        """Legacy data preview; it does not train the model.
        Loads from: data/raw/v1.0/shard_00XX.jsonl (clean Q&A data)
        """
        
        print("   📂 Loading training data from shards...")
        texts = []
        
        # Load from shard files in data/raw/v1.0/
        raw_v1_dir = self.data_dir / "raw" / "v1.0"
        if raw_v1_dir.exists():
            shard_files = sorted(raw_v1_dir.glob("shard_*.jsonl"))
            
            for shard_file in shard_files:
                with open(shard_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            try:
                                item = json.loads(line)
                                if 'question' in item and 'answer' in item:
                                    texts.append(f"{item['question']} {item['answer']}")
                                elif 'text' in item:
                                    texts.append(item['text'])
                            except:
                                pass
        
        if not texts:
            print("   ⚠️  No training data found in shards")
            return
        
        print(f"   ✅ Loaded {len(texts)} training examples from shards")
        print("   Training is available with: python -m training.train")
        print("   " + "=" * 70)
        print("   Training and chat inference are separate operations.")
        print("   " + "=" * 70)
    

    def generate(self, prompt: str) -> dict[str, object]:
        """Generate text with the same trained checkpoint used by the API."""
        from app.src.agent.runtime import ConversationMessage

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        decision = self.reasoner.decide(
            prompt=prompt,
            conversation=(ConversationMessage(role="user", content=prompt),),
            memories=(),
            tools=(),
        )
        if decision.reply is None:
            raise RuntimeError("The local language model did not return a text reply.")
        generated_tokens = self.reasoner.tokenizer.encode(decision.reply).ids
        return {"text": decision.reply, "tokens": generated_tokens}
    
    def auto_archive_interactions(self):
        """DEPRECATED: user_interactions.jsonl no longer used.
        All data comes from shard files (shard_0001-0004.jsonl) in data/raw/v1.0/
        """
        pass
    
    def save_interaction(self, question, answer):
        """Save Q&A pair to user data folder for auto-learning & next training
        Stores in data/user_data/ with year-month organization
        
        AUTOMATIC: When user_interactions.jsonl gets too big,
        auto-archives to next shard!
        """
        
        # Save to data/user_data/ with date organization
        from datetime import datetime
        now = datetime.now()
        user_data_dir = self.data_dir / "user_data" / f"{now.year}-{now.month:02d}"
        user_data_dir.mkdir(parents=True, exist_ok=True)
        
        interaction_file = user_data_dir / "interactions.jsonl"
        
        # Create combined text
        combined = f"{question} {answer}"
        
        # Append to JSONL file (one JSON object per line)
        try:
            with open(interaction_file, 'a', encoding='utf-8') as f:
                entry = {
                    "text": combined,
                    "timestamp": now.isoformat(),
                    "q": question,
                    "a": answer
                }
                f.write(json.dumps(entry) + '\n')
            print(f"   ✅ Saved interaction to: {interaction_file.relative_to(self.data_dir.parent)}")
            
            # Note: All data loads from shard files only
            
        except Exception as e:
            print(f"⚠️  Could not save interaction: {e}")
    
    def chat(self):
        """Simple chat loop - Backend/Text processing only
        Frontend (web/app) handles:
        - File uploads
        - Audio recording  
        - TTS (voice output)
        """
        print("\n" + "=" * 70)
        print("🤖 Prajapatt AI - Text Backend")
        print("=" * 70)
        print("Enter text (images/audio converted to text by frontend)")
        print("Type 'quit' or 'exit' to leave\n")
        
        while True:
            try:
                user_input = input("📣 You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                # Generate text response
                print("   🔄 Processing...")
                result = self.generate(user_input)
                answer_text = result["text"]
                answer_tokens = result["tokens"]
                
                print(f"\n✅ RESPONSE:")
                print(f"A: {answer_text}")
                print(f"   📊 Tokens: {len(answer_tokens)} | Length: {len(answer_text)} chars\n")
                
                # Save to user data
                self.save_interaction(user_input, answer_text)
                
            except KeyboardInterrupt:
                print("\n\n👋 Interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"   ⚠️  Error: {e}\n")
    
    # ========================================================================
    # Backend API Methods (for future REST API)
    # ========================================================================
    
    def process_text_input(self, text: str):
        """API endpoint: Process text input
        Returns: dict with text response
        """
        result = self.generate(text)
        return {
            "status": "success",
            "text": result["text"],
            "tokens_used": len(result["tokens"])
        }
    
    def process_image_input(self, image_path: str, question: str = ""):
        """API endpoint: Process image + question
        Returns: dict with text response based on image analysis
        Custom image analysis: color distribution, brightness, contrast, edges, texture
        """
        try:
            from app.src.modalities.vision import VisionModule
            vision = VisionModule()
            img_desc = vision.forward(image_path)
            
            full_prompt = f"{question}\n\nImage Analysis: {img_desc}" if question else img_desc
            result = self.generate(full_prompt)
            
            return {
                "status": "success",
                "text": result["text"],
                "image_analysis": img_desc,
                "tokens_used": len(result["tokens"])
            }
        except Exception as e:
            return {
                "status": "error",
                "message": str(e)
            }
    
    def process_audio_input(self, audio_path: str, question: str = ""):
        """API endpoint: Process audio file
        Returns: dict with text response based on audio analysis
        Custom audio analysis: frequency, amplitude, silence, sound patterns
        """
        try:
            from app.src.modalities.audio import AudioModule
            audio = AudioModule()
            audio_desc = audio.forward(audio_path)
            
            full_prompt = f"{question}\n\nAudio Analysis: {audio_desc}" if question else audio_desc
            result = self.generate(full_prompt)
            
            return {
                "status": "success",
                "text": result["text"],
                "audio_analysis": audio_desc,
                "tokens_used": len(result["tokens"])
            }
        except Exception as e:
            return {
                "status": "error",
                "message": str(e)
            }
    
    def process_file_input(self, file_path: str, question: str = ""):
        """API endpoint: Process document files (PDF, Word, Excel, TXT, CSV)
        Returns: dict with file content and text response
        Supported formats: .pdf, .docx, .doc, .txt, .xlsx, .xls, .csv
        """
        try:
            from app.src.modalities.file_processor import FileProcessor
            processor = FileProcessor()
            
            # Process file and get content + description
            result = processor.process_file(file_path)
            
            if 'error' in result:
                return {
                    "status": "error",
                    "message": result['error']
                }
            
            file_desc = processor.forward(file_path)
            file_content = result.get('content', '')[:2000]  # First 2000 chars for context
            
            full_prompt = f"{question}\n\nFile: {file_desc}\n\nContent: {file_content}..." if question else file_desc
            response = self.generate(full_prompt)
            
            return {
                "status": "success",
                "text": response["text"],
                "file_analysis": file_desc,
                "file_type": result.get('file_type'),
                "word_count": result.get('word_count'),
                "tokens_used": len(response["tokens"])
            }
        except Exception as e:
            return {
                "status": "error",
                "message": str(e)
            }



# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Prajapatt AI Interactive Chat")
    parser.add_argument("--prompt", type=str, help="Single question to ask")
    parser.add_argument("--model", type=str, help="Registered Prajapatt JAX release ID (defaults to the current release)")
    args = parser.parse_args()
    
    app = PrajapattAIApp(args.model)
    
    if args.prompt:
        print(f"Q: {args.prompt}")
        result = app.generate(args.prompt)
        print(f"A: {result['text']}")
        print(f"   📊 Tokens: {result['tokens']}")
    else:
        app.chat()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Proof of Concept #1: Simple Token Continuation
For each alternative token, generate the next 20 tokens to see what the model would produce.
"""

import torch
import time
from typing import List, Dict, Tuple, Any
from token_surprise_analyzer import OptimizedTransformersAnalyzer

class SimpleTokenContinuation:
    """Generate continuations for alternative tokens to show likely paths."""
    
    def __init__(self, analyzer: OptimizedTransformersAnalyzer):
        self.analyzer = analyzer
        self.model = analyzer.model
        self.tokenizer = analyzer.tokenizer
        self.device = analyzer.device
    
    def generate_continuations(self, prefix_text: str, target_word: str, num_continuations: int = 20) -> Dict[str, Any]:
        """
        Generate continuations for the top 3 alternatives to a target word.
        
        Args:
            prefix_text: Text leading up to the target word
            target_word: The word we want alternatives for
            num_continuations: Number of tokens to generate for each alternative
        
        Returns:
            Dictionary with analysis results and continuations
        """
        
        # First, analyze the full text to get alternatives for the target word
        full_text = prefix_text + " " + target_word
        analysis = self.analyzer.analyze_text_single_pass(full_text, show_progress=False)
        
        # Find the target word in the analysis
        target_analysis = None
        target_position = None
        
        for token_analysis in analysis:
            if target_word.lower() in token_analysis.token.lower():
                target_analysis = token_analysis
                target_position = token_analysis.position
                break
        
        if not target_analysis:
            return {"error": f"Target word '{target_word}' not found in analysis"}
        
        # Get top 3 alternatives
        top_alternatives = sorted(target_analysis.alternatives, key=lambda x: x[2], reverse=True)[:3]
        
        results = {
            "target_word": target_word,
            "target_surprise": target_analysis.surprise,
            "target_probability": target_analysis.probability,
            "alternatives": []
        }
        
        # Generate continuations for each alternative
        for alt_token, alt_token_id, alt_prob in top_alternatives:
            # Create new text with alternative token
            alternative_text = prefix_text + " " + alt_token
            
            # Generate continuation
            continuation = self._generate_continuation(alternative_text, num_continuations)
            
            results["alternatives"].append({
                "token": alt_token,
                "probability": alt_prob,
                "surprise": -torch.log(torch.tensor(alt_prob)).item(),
                "continuation": continuation,
                "full_alternative": alternative_text + " " + continuation
            })
        
        return results
    
    def _generate_continuation(self, prompt: str, max_new_tokens: int = 20) -> str:
        """Generate continuation tokens for a given prompt."""
        
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generate with temperature for more interesting results
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                use_cache=True
            )
        
        # Decode only the new tokens
        new_tokens = outputs[0][inputs.input_ids.shape[1]:]
        continuation = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        
        return continuation.strip()


def main():
    """Test the simple continuation approach."""
    
    # Example text with target word "permanently"
    example_text = '''I understand you, I think," John muttered. "You don't want to save the world, you want the world to just… be. There's humility in that. You plucked the Lorylim out of the world because that was the only way for humanity to truly prosper. You caged Tiamat in with them because'''
    target_word = "permanently"
    
    print("🚀 Token Alternatives - Simple Continuation Approach")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = OptimizedTransformersAnalyzer()
    
    if not analyzer.load_model():
        print("Failed to load model")
        return
    
    # Initialize continuation generator
    continuator = SimpleTokenContinuation(analyzer)
    
    print(f"\n📝 Analyzing alternatives for: '{target_word}'")
    print(f"📄 Context: ...{example_text[-100:]}")
    print("\n" + "=" * 60)
    
    # Generate continuations
    start_time = time.time()
    results = continuator.generate_continuations(example_text, target_word, num_continuations=20)
    analysis_time = time.time() - start_time
    
    if "error" in results:
        print(f"❌ {results['error']}")
        return
    
    # Display results
    print(f"\n🎯 Target Word: '{results['target_word']}'")
    print(f"   Surprise Score: {results['target_surprise']:.2f}")
    print(f"   Probability: {results['target_probability']:.4f}")
    
    print(f"\n🔄 Top 3 Alternatives with Continuations:")
    print("-" * 60)
    
    for i, alt in enumerate(results['alternatives'], 1):
        print(f"\n{i}. Alternative: '{alt['token']}'")
        print(f"   Probability: {alt['probability']:.4f} (surprise: {alt['surprise']:.2f})")
        print(f"   Continuation: {alt['continuation']}")
        print(f"   Full text: ...{alt['full_alternative'][-150:]}")
        print("-" * 40)
    
    print(f"\n⚡ Analysis completed in {analysis_time:.2f}s")
    print("\n💡 Insights:")
    print("   - Each alternative shows a different narrative direction")
    print("   - Higher probability alternatives often lead to more coherent text")
    print("   - This approach helps understand what the model 'expects' to happen")


if __name__ == "__main__":
    main()
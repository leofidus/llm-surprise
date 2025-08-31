#!/usr/bin/env python3
"""
Proof of Concept #2: Beam Search Alternatives
Use beam search to generate multiple diverse paths, filtering for meaningful differences.
"""

import torch
import time
from typing import List, Dict, Tuple, Any, Set
from token_surprise_analyzer import OptimizedTransformersAnalyzer
from difflib import SequenceMatcher

class BeamSearchAlternatives:
    """Generate diverse alternatives using beam search with difference filtering."""
    
    def __init__(self, analyzer: OptimizedTransformersAnalyzer):
        self.analyzer = analyzer
        self.model = analyzer.model
        self.tokenizer = analyzer.tokenizer
        self.device = analyzer.device
    
    def generate_beam_alternatives(self, prefix_text: str, target_word: str, 
                                 beam_width: int = 5, max_length: int = 10,
                                 min_difference: float = 0.5) -> Dict[str, Any]:
        """
        Generate diverse alternatives using beam search.
        
        Args:
            prefix_text: Text leading up to the target word
            target_word: The word we want alternatives for
            beam_width: Number of beams to maintain during search
            max_length: Maximum number of tokens to generate
            min_difference: Minimum token difference ratio between beams (0.0-1.0)
        
        Returns:
            Dictionary with diverse beam search results
        """
        
        # First, analyze the original text to understand the target word's context
        full_text = prefix_text + " " + target_word
        analysis = self.analyzer.analyze_text_single_pass(full_text, show_progress=False)
        
        # Find the target word in the analysis for context
        target_analysis = None
        for token_analysis in analysis:
            if target_word.lower() in token_analysis.token.lower():
                target_analysis = token_analysis
                break
        
        if not target_analysis:
            return {"error": f"Target word '{target_word}' not found in analysis"}
        
        # Get top alternatives as starting points for beam search
        top_alternatives = sorted(target_analysis.alternatives, key=lambda x: x[2], reverse=True)[:beam_width]
        
        results = {
            "target_word": target_word,
            "target_surprise": target_analysis.surprise,
            "beam_results": []
        }
        
        # Perform beam search starting from each alternative
        for alt_token, alt_token_id, alt_prob in top_alternatives:
            # Create starting point
            start_text = prefix_text + " " + alt_token
            
            # Perform beam search
            beam_sequences = self._beam_search(start_text, beam_width, max_length)
            
            # Filter for diversity
            diverse_beams = self._filter_diverse_beams(beam_sequences, min_difference)
            
            results["beam_results"].append({
                "starting_token": alt_token,
                "starting_probability": alt_prob,
                "starting_surprise": -torch.log(torch.tensor(alt_prob)).item(),
                "diverse_sequences": diverse_beams
            })
        
        return results
    
    def _beam_search(self, prompt: str, beam_width: int, max_length: int) -> List[Dict[str, Any]]:
        """Perform beam search to generate multiple diverse sequences."""
        
        # Tokenize initial prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_length = inputs.input_ids.shape[1]
        
        # Initialize beams with the starting sequence
        beams = [{
            "sequence": inputs.input_ids,
            "score": 0.0,
            "tokens": []
        }]
        
        # Generate tokens step by step
        for step in range(max_length):
            all_candidates = []
            
            # For each current beam, get next token candidates
            for beam in beams:
                with torch.no_grad():
                    outputs = self.model(beam["sequence"])
                    logits = outputs.logits[0, -1, :]  # Last token logits
                    probs = torch.softmax(logits, dim=-1)
                    
                    # Get top k candidates for this beam
                    top_k = torch.topk(probs, beam_width)
                    
                    for prob, token_id in zip(top_k.values, top_k.indices):
                        # Create new candidate sequence
                        new_sequence = torch.cat([beam["sequence"], token_id.unsqueeze(0).unsqueeze(0)], dim=1)
                        new_score = beam["score"] + torch.log(prob).item()
                        new_tokens = beam["tokens"] + [token_id.item()]
                        
                        all_candidates.append({
                            "sequence": new_sequence,
                            "score": new_score,
                            "tokens": new_tokens
                        })
            
            # Keep only top beam_width candidates
            beams = sorted(all_candidates, key=lambda x: x["score"], reverse=True)[:beam_width]
        
        # Convert to human-readable format
        results = []
        for beam in beams:
            # Decode only the generated part
            generated_tokens = beam["sequence"][0][input_length:]
            generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            results.append({
                "text": generated_text.strip(),
                "score": beam["score"],
                "tokens": beam["tokens"],
                "full_sequence": prompt + " " + generated_text.strip()
            })
        
        return results
    
    def _filter_diverse_beams(self, beam_sequences: List[Dict[str, Any]], 
                            min_difference: float) -> List[Dict[str, Any]]:
        """Filter beam sequences to ensure meaningful diversity."""
        
        if not beam_sequences:
            return []
        
        # Start with the highest scoring beam
        diverse_beams = [beam_sequences[0]]
        
        # Add beams that are sufficiently different
        for candidate in beam_sequences[1:]:
            is_diverse = True
            
            for existing in diverse_beams:
                # Calculate token-level similarity
                similarity = self._calculate_token_similarity(
                    candidate["tokens"], existing["tokens"]
                )
                
                if similarity > (1.0 - min_difference):
                    is_diverse = False
                    break
            
            if is_diverse:
                diverse_beams.append(candidate)
                
                # Limit to 3 diverse beams for clarity
                if len(diverse_beams) >= 3:
                    break
        
        return diverse_beams
    
    def _calculate_token_similarity(self, tokens1: List[int], tokens2: List[int]) -> float:
        """Calculate similarity ratio between two token sequences."""
        
        # Convert to strings for sequence matching
        str1 = " ".join(map(str, tokens1))
        str2 = " ".join(map(str, tokens2))
        
        return SequenceMatcher(None, str1, str2).ratio()


def main():
    """Test the beam search approach."""
    
    # Example text with target word "permanently"
    example_text = '''I understand you, I think," John muttered. "You don't want to save the world, you want the world to just… be. There's humility in that. You plucked the Lorylim out of the world because that was the only way for humanity to truly prosper. You caged Tiamat in with them because'''
    target_word = "permanently"
    
    print("🔍 Token Alternatives - Beam Search Approach")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = OptimizedTransformersAnalyzer()
    
    if not analyzer.load_model():
        print("Failed to load model")
        return
    
    # Initialize beam search generator
    beam_generator = BeamSearchAlternatives(analyzer)
    
    print(f"\n📝 Analyzing alternatives for: '{target_word}'")
    print(f"📄 Context: ...{example_text[-100:]}")
    print("\n" + "=" * 60)
    
    # Generate beam search alternatives
    start_time = time.time()
    results = beam_generator.generate_beam_alternatives(
        example_text, 
        target_word, 
        beam_width=5, 
        max_length=20,
        min_difference=0.5
    )
    analysis_time = time.time() - start_time
    
    if "error" in results:
        print(f"❌ {results['error']}")
        return
    
    # Display results
    print(f"\n🎯 Target Word: '{results['target_word']}'")
    print(f"   Original Surprise Score: {results['target_surprise']:.2f}")
    
    print(f"\n🌳 Beam Search Results (diverse paths):")
    print("-" * 60)
    
    for i, beam_result in enumerate(results['beam_results'], 1):
        print(f"\n{i}. Starting Alternative: '{beam_result['starting_token']}'")
        print(f"   Starting Probability: {beam_result['starting_probability']:.4f}")
        print(f"   Starting Surprise: {beam_result['starting_surprise']:.2f}")
        
        print(f"\n   📊 Diverse Beam Paths:")
        for j, sequence in enumerate(beam_result['diverse_sequences'], 1):
            print(f"   {j}. Score: {sequence['score']:.2f}")
            print(f"      Text: {sequence['text']}")
            print(f"      Full: ...{sequence['full_sequence'][-120:]}")
            print()
        
        print("-" * 40)
    
    print(f"\n⚡ Analysis completed in {analysis_time:.2f}s")
    print("\n💡 Insights:")
    print("   - Beam search explores multiple narrative branches simultaneously")
    print("   - Diversity filtering ensures meaningfully different alternatives")
    print("   - Higher beam scores indicate more 'natural' continuations")
    print("   - This approach reveals the model's internal decision tree")


if __name__ == "__main__":
    main()
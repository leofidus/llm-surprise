#!/usr/bin/env python3
"""
Proof of Concept #4: Embedding-Guided Beam Search
Combines beam search with embedding similarity - maintains beams closest to original context,
then selects the highest probability beam at the end.
"""

import torch
import torch.nn.functional as F
import time
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from token_surprise_analyzer import OptimizedTransformersAnalyzer
from sklearn.metrics.pairwise import cosine_similarity

class EmbeddingGuidedBeamSearch:
    """Beam search guided by embedding similarity to original context."""
    
    def __init__(self, analyzer: OptimizedTransformersAnalyzer):
        self.analyzer = analyzer
        self.model = analyzer.model
        self.tokenizer = analyzer.tokenizer
        self.device = analyzer.device
        self.embedding_model = None
        self._load_embedding_model()
    
    def _load_embedding_model(self):
        """Load a dedicated embedding model for semantic similarity."""
        try:
            from sentence_transformers import SentenceTransformer
            print("🧠 Loading embedding model (all-MiniLM-L6-v2)...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            print("✅ Embedding model loaded successfully!")
        except ImportError:
            print("⚠️  sentence-transformers not available")
            print("   Install with: pip install sentence-transformers")
            self.embedding_model = None
        except Exception as e:
            print(f"⚠️  Failed to load embedding model: {e}")
            self.embedding_model = None
    
    def generate_embedding_guided_alternatives(self, prefix_text: str, target_word: str,
                                             beam_width: int = 5, max_length: int = 30,
                                             context_before: int = 50) -> Dict[str, Any]:
        """
        Generate alternatives using embedding-guided beam search.
        
        Args:
            prefix_text: Text leading up to the target word
            target_word: The word we want alternatives for
            beam_width: Number of beams to maintain (based on embedding similarity)
            max_length: Number of tokens to generate in beam search
            context_before: Tokens before target word to include in reference embedding
        
        Returns:
            Dictionary with embedding-guided beam search results
        """
        
        # First, analyze the original text to get target word context
        full_original_text = prefix_text + " " + target_word
        analysis = self.analyzer.analyze_text_single_pass(full_original_text, show_progress=False)
        
        # Find target word in analysis
        target_analysis = None
        target_position = None
        
        for token_analysis in analysis:
            if target_word.lower() in token_analysis.token.lower():
                target_analysis = token_analysis
                target_position = token_analysis.position
                break
        
        if not target_analysis:
            return {"error": f"Target word '{target_word}' not found in analysis"}
        
        # Check if embedding model is available
        if self.embedding_model is None:
            return {"error": "Embedding model not available. Install sentence-transformers: pip install sentence-transformers"}
        
        # Create reference context for embedding comparison
        # Extract context_before tokens before target + max_length tokens after target
        full_tokens = self.tokenizer.encode(full_original_text)
        
        # Find approximate target position in full token sequence
        target_token_pos = self._find_target_token_position(full_tokens, target_word, target_position)
        
        # Create reference context window
        ref_start = max(0, target_token_pos - context_before)
        ref_end = min(len(full_tokens), target_token_pos + max_length)
        reference_context_tokens = full_tokens[ref_start:ref_end]
        reference_context_text = self.tokenizer.decode(reference_context_tokens, skip_special_tokens=True)
        
        # Get reference embedding for comparison
        reference_embedding = self._get_text_embedding(reference_context_text)
        
        if reference_embedding is None:
            return {"error": "Could not generate reference embedding"}
        
        results = {
            "target_word": target_word,
            "target_position": target_position,
            "reference_context": reference_context_text,
            "reference_embedding_dim": reference_embedding.shape[0],
            "original_surprise": target_analysis.surprise
        }
        
        # Run single embedding-guided beam search starting from the prefix
        beam_result = self._embedding_guided_beam_search(
            prefix_text, reference_embedding, reference_context_text,
            target_token_pos, context_before, beam_width, max_length
        )
        
        if beam_result:
            results["beam_search_result"] = beam_result
        else:
            results["error"] = "Beam search failed to generate results"
        
        return results
    
    def _find_target_token_position(self, tokens: List[int], target_word: str, approx_position: int) -> int:
        """Find the actual token position of the target word in the token sequence."""
        
        # This is an approximation - in practice, we'd need more sophisticated alignment
        # For now, use the approximate position from analysis
        return min(approx_position, len(tokens) - 1)
    
    def _get_text_embedding(self, text: str) -> Optional[np.ndarray]:
        """Extract text embedding using the dedicated embedding model."""
        
        try:
            if self.embedding_model is None:
                return None
            
            # Use sentence transformer to get embedding
            embedding = self.embedding_model.encode(text, convert_to_tensor=False)
            return embedding
            
        except Exception as e:
            print(f"Warning: Could not extract text embedding: {e}")
            return None
    
    def _embedding_guided_beam_search(self, start_text: str, reference_embedding: np.ndarray,
                                    reference_context: str, target_pos: int, context_before: int,
                                    beam_width: int, max_length: int) -> Optional[Dict[str, Any]]:
        """Perform beam search guided by embedding similarity."""
        
        # Initialize beams starting from the prefix
        inputs = self.tokenizer(start_text, return_tensors="pt").to(self.device)
        input_length = inputs.input_ids.shape[1]
        
        beams = [{
            "sequence": inputs.input_ids,
            "log_prob": 0.0,
            "tokens": [],
            "embedding_similarity": 1.0,  # Will be calculated properly in first step
            "text": start_text
        }]
        
        beam_history = []  # Track evolution of beams
        
        # Generate tokens step by step
        for step in range(max_length):
            print(f"Step {step} of {max_length}")
            all_candidates = []
            
            # Generate candidates for each beam
            for beam in beams:
                with torch.no_grad():
                    outputs = self.model(beam["sequence"])
                    logits = outputs.logits[0, -1, :]  # Last token logits
                    log_probs = torch.log_softmax(logits, dim=-1)
                    
                    # Get top candidates
                    top_k = torch.topk(log_probs, beam_width * 100)  # More candidates for filtering
                    
                    for log_prob, token_id in zip(top_k.values, top_k.indices):
                        # Create new sequence
                        new_sequence = torch.cat([beam["sequence"], token_id.unsqueeze(0).unsqueeze(0)], dim=1)
                        new_log_prob = beam["log_prob"] + log_prob.item()
                        new_tokens = beam["tokens"] + [token_id.item()]
                        
                        # Decode current sequence for embedding calculation
                        current_text = self.tokenizer.decode(new_sequence[0], skip_special_tokens=True)
                        
                        # Calculate embedding similarity to reference
                        similarity = self._calculate_contextual_similarity(
                            current_text, reference_embedding, reference_context, target_pos, context_before, step + 1
                        )
                        
                        all_candidates.append({
                            "sequence": new_sequence,
                            "log_prob": new_log_prob,
                            "tokens": new_tokens,
                            "embedding_similarity": similarity,
                            "text": current_text
                        })
            
            # Select top beam_width candidates based on embedding similarity
            # Sort by similarity first, then by probability as tiebreaker
            all_candidates.sort(key=lambda x: (x["embedding_similarity"], x["log_prob"]), reverse=True)
            beams = all_candidates[:beam_width]

            # outpout top beam
            print(f"Top beam: {beams[0]['text']}")
            
            # Record beam state for analysis
            beam_history.append([{
                "step": step,
                "text": beam["text"],
                "log_prob": beam["log_prob"],
                "similarity": beam["embedding_similarity"]
            } for beam in beams[:3]])  # Top 3 for history
        
        # Return top 3 beams sorted by probability
        if beams:
            # Sort beams by probability (highest first)
            final_beams = sorted(beams, key=lambda x: x["log_prob"], reverse=True)[:3]
            
            # Format results
            top_beams = []
            for i, beam in enumerate(final_beams):
                # Extract generated portion
                generated_tokens = beam["sequence"][0][input_length:]
                generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                
                top_beams.append({
                    "rank": i + 1,
                    "generated_text": generated_text.strip(),
                    "full_text": beam["text"],
                    "log_probability": beam["log_prob"],
                    "embedding_similarity": beam["embedding_similarity"],
                    "num_tokens": len(beam["tokens"]),
                    "probability": torch.exp(torch.tensor(beam["log_prob"])).item()
                })
            
            return {
                "top_beams": top_beams,
                "beam_history": beam_history,
                "total_beams_maintained": beam_width
            }
        
        return None
    
    def _calculate_contextual_similarity(self, current_text: str, reference_embedding: np.ndarray,
                                       reference_context: str, target_pos: int, context_before: int,
                                       tokens_generated: int) -> float:
        """Calculate embedding similarity for the relevant context window."""
        
        try:
            # Extract comparable context from current text
            # We want the same window: context_before tokens before + tokens_generated after
            current_tokens = self.tokenizer.encode(current_text)
            
            # Find approximate position in current text (similar to target position)
            if len(current_tokens) >= context_before + tokens_generated:
                context_start = max(0, len(current_tokens) - context_before - tokens_generated)
                context_end = len(current_tokens)
                context_tokens = current_tokens[context_start:context_end]
                context_text = self.tokenizer.decode(context_tokens, skip_special_tokens=True)
            else:
                context_text = current_text
            
            # Get embedding for this context
            current_embedding = self._get_text_embedding(context_text)
            
            if current_embedding is None:
                return 0.0
            
            # Calculate cosine similarity using sentence transformers embeddings
            ref_np = reference_embedding.reshape(1, -1)
            curr_np = current_embedding.reshape(1, -1)
            
            similarity = cosine_similarity(ref_np, curr_np)[0, 0]
            return float(similarity)
            
        except Exception as e:
            # print(f"Warning: Could not calculate contextual similarity: {e}")
            return 0.0


def main():
    """Test the embedding-guided beam search approach."""
    
    # Example text with target word "permanently"
    example_text = '''I understand you, I think," John muttered. "You don't want to save the world, you want the world to just… be. There's humility in that. You plucked the Lorylim out of the world because that was the only way for humanity to truly prosper. You caged Tiamat in with them because'''
    target_word = "permanently"
    
    print("🧠⚡ Token Alternatives - Embedding-Guided Beam Search")
    print("📦 Using: sentence-transformers (all-MiniLM-L6-v2) for semantic similarity")
    print("=" * 70)
    
    # Initialize analyzer
    analyzer = OptimizedTransformersAnalyzer()
    
    if not analyzer.load_model():
        print("Failed to load model")
        return
    
    # Check required dependencies
    try:
        import sklearn
        print("✅ sklearn available for similarity calculations")
    except ImportError:
        print("⚠️  sklearn not available - install with: pip install scikit-learn")
        return
    
    try:
        import sentence_transformers
        print("✅ sentence-transformers available for embeddings")
    except ImportError:
        print("⚠️  sentence-transformers not available - install with: pip install sentence-transformers")
        return
    
    # Initialize embedding-guided beam search
    beam_generator = EmbeddingGuidedBeamSearch(analyzer)
    
    print(f"\n📝 Analyzing alternatives for: '{target_word}'")
    print(f"📄 Context: ...{example_text[-100:]}")
    print(f"🎯 Parameters: beam_width=5, max_length=30, context_before=50")
    print(f"🔄 Strategy: Single beam search → Top 3 results (not pre-filtered by alternatives)")
    print("\n" + "=" * 70)
    
    # Generate embedding-guided beam search alternatives
    start_time = time.time()
    results = beam_generator.generate_embedding_guided_alternatives(
        example_text,
        target_word,
        beam_width=10,
        max_length=30,
        context_before=20
    )
    analysis_time = time.time() - start_time
    
    if "error" in results:
        print(f"❌ {results['error']}")
        return
    
    # Display results
    print(f"\n🎯 Target Word: '{results['target_word']}'")
    print(f"   Target Position: {results['target_position']}")
    print(f"   Original Surprise: {results['original_surprise']:.2f}")
    print(f"   Reference Context Length: {len(results['reference_context'])} chars")
    print(f"   Reference Embedding Dim: {results['reference_embedding_dim']}")
    
    print(f"\n📄 Reference Context:")
    print(f"   {results['reference_context'][:200]}...")
    
    if 'beam_search_result' in results and results['beam_search_result']:
        beam_result = results['beam_search_result']
        print(f"\n🌟 Top 3 Embedding-Guided Beam Search Results:")
        print(f"   (Maintained {beam_result['total_beams_maintained']} beams based on similarity)")
        print("-" * 70)
        
        for beam in beam_result['top_beams']:
            print(f"\n{beam['rank']}. Beam Rank: #{beam['rank']}")
            print(f"   Generated Text: {beam['generated_text']}")
            print(f"   Log Probability: {beam['log_probability']:.2f}")
            print(f"   Probability: {beam['probability']:.4f}")
            print(f"   Embedding Similarity: {beam['embedding_similarity']:.3f}")
            print(f"   Tokens Generated: {beam['num_tokens']}")
            print(f"   Full Text: ...{beam['full_text'][-150:]}")
            print("-" * 50)
        
        # Show beam evolution for analysis
        if beam_result.get('beam_history'):
            print(f"\n📊 Beam Evolution (first 3 steps):")
            for step_idx, step_beams in enumerate(beam_result['beam_history'][:3]):
                print(f"\n   Step {step_idx + 1}:")
                for j, beam in enumerate(step_beams[:3], 1):  # Top 3 beams per step
                    print(f"     {j}. Similarity: {beam['similarity']:.3f}, LogProb: {beam['log_prob']:.2f}")
                    print(f"        Text: ...{beam['text'][-60:]}")
    else:
        print(f"\n⚠️  No beam search results generated")
    
    print(f"\n⚡ Analysis completed in {analysis_time:.2f}s")
    print("\n💡 Key Insights:")
    print("   🎯 Single beam search explores all possibilities from original prefix")
    print("   📊 Embedding similarity filters for contextual coherence")
    print("   🏆 Top 3 beams show diverse high-probability alternatives")
    print("   🧠 Combines semantic consistency with natural language flow")
    print("   ⚖️  Better exploration than starting from pre-selected alternatives")


if __name__ == "__main__":
    main()
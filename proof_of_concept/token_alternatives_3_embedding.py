#!/usr/bin/env python3
"""
Proof of Concept #3: Embedding-Based Similarity Alternatives
Generate alternatives that are less surprising but maintain semantic similarity to the context.
"""

import torch
import torch.nn.functional as F
import time
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from token_surprise_analyzer import OptimizedTransformersAnalyzer
from sklearn.metrics.pairwise import cosine_similarity

class EmbeddingSimilarityAlternatives:
    """Generate semantically similar but less surprising alternatives using embeddings."""
    
    def __init__(self, analyzer: OptimizedTransformersAnalyzer):
        self.analyzer = analyzer
        self.model = analyzer.model
        self.tokenizer = analyzer.tokenizer
        self.device = analyzer.device
    
    def generate_embedding_alternatives(self, prefix_text: str, target_word: str,
                                      context_window: int = 50, num_candidates: int = 100,
                                      similarity_threshold: float = 0.7) -> Dict[str, Any]:
        """
        Generate alternatives that maintain semantic similarity but reduce surprise.
        
        Args:
            prefix_text: Text leading up to the target word
            target_word: The word we want alternatives for  
            context_window: Number of tokens around target to use for context embedding
            num_candidates: Number of alternative sequences to generate and evaluate
            similarity_threshold: Minimum cosine similarity to original context
        
        Returns:
            Dictionary with embedding-based alternatives
        """
        
        # Analyze original text to get baseline
        full_text = prefix_text + " " + target_word
        analysis = self.analyzer.analyze_text_single_pass(full_text, show_progress=False)
        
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
        
        # Get context embedding around the target word
        context_embedding = self._get_context_embedding(full_text, target_position, context_window)
        
        # Generate multiple alternative sequences
        candidates = self._generate_candidate_sequences(prefix_text, target_analysis.alternatives, num_candidates)
        
        # Evaluate each candidate for similarity and surprise
        evaluated_candidates = []
        
        for candidate in candidates:
            # Get embedding for this candidate
            candidate_embedding = self._get_context_embedding(candidate["text"], target_position, context_window)
            
            # Calculate similarity to original context
            similarity = self._calculate_embedding_similarity(context_embedding, candidate_embedding)
            
            # Get surprise score for the alternative token
            alt_surprise = candidate["surprise"]
            
            # Only keep candidates above similarity threshold
            if similarity >= similarity_threshold:
                evaluated_candidates.append({
                    "text": candidate["text"],
                    "alternative_token": candidate["alternative_token"],
                    "original_surprise": target_analysis.surprise,
                    "new_surprise": alt_surprise,
                    "surprise_reduction": target_analysis.surprise - alt_surprise,
                    "semantic_similarity": similarity,
                    "score": self._calculate_composite_score(similarity, target_analysis.surprise - alt_surprise)
                })
        
        # Sort by composite score (balance of similarity and surprise reduction)
        evaluated_candidates.sort(key=lambda x: x["score"], reverse=True)
        
        return {
            "target_word": target_word,
            "original_surprise": target_analysis.surprise,
            "context_embedding_dim": context_embedding.shape[0] if context_embedding is not None else 0,
            "total_candidates_generated": len(candidates),
            "candidates_above_threshold": len(evaluated_candidates),
            "best_alternatives": evaluated_candidates[:5]  # Top 5 alternatives
        }
    
    def _get_context_embedding(self, text: str, target_position: int, window_size: int) -> Optional[torch.Tensor]:
        """Extract context embedding around the target position."""
        
        try:
            # Tokenize the text
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            
            # Get embeddings from the model
            with torch.no_grad():
                outputs = self.model(inputs.input_ids, output_hidden_states=True)
                # Use the last hidden layer
                hidden_states = outputs.hidden_states[-1]  # Shape: [1, seq_len, hidden_dim]
            
            # Extract context window around target position
            seq_len = hidden_states.shape[1]
            start_pos = max(0, target_position - window_size // 2)
            end_pos = min(seq_len, target_position + window_size // 2)
            
            # Average embeddings in the context window
            context_embeddings = hidden_states[0, start_pos:end_pos, :]  # [window_size, hidden_dim]
            context_embedding = torch.mean(context_embeddings, dim=0)  # [hidden_dim]
            
            return context_embedding
            
        except Exception as e:
            print(f"Warning: Could not extract context embedding: {e}")
            return None
    
    def _generate_candidate_sequences(self, prefix_text: str, alternatives: List[Tuple[str, int, float]], 
                                    num_candidates: int) -> List[Dict[str, Any]]:
        """Generate candidate sequences using different alternative tokens."""
        
        candidates = []
        
        # Get more alternatives if we don't have enough
        top_alternatives = sorted(alternatives, key=lambda x: x[2], reverse=True)[:min(len(alternatives), 10)]
        
        for alt_token, alt_token_id, alt_prob in top_alternatives:
            # Create alternative text
            alt_text = prefix_text + " " + alt_token
            
            # Calculate surprise for this alternative
            alt_surprise = -torch.log(torch.tensor(alt_prob)).item()
            
            candidates.append({
                "text": alt_text,
                "alternative_token": alt_token,
                "probability": alt_prob,
                "surprise": alt_surprise
            })
            
            # Generate variations with different continuations
            if len(candidates) < num_candidates:
                variations = self._generate_token_variations(prefix_text, alt_token, num_candidates - len(candidates))
                candidates.extend(variations)
        
        return candidates[:num_candidates]
    
    def _generate_token_variations(self, prefix_text: str, alt_token: str, num_variations: int) -> List[Dict[str, Any]]:
        """Generate variations by continuing with different next tokens."""
        
        variations = []
        base_text = prefix_text + " " + alt_token
        
        try:
            # Get next token probabilities
            inputs = self.tokenizer(base_text, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model(inputs.input_ids)
                logits = outputs.logits[0, -1, :]  # Last token logits
                probs = torch.softmax(logits, dim=-1)
            
            # Get top candidates for next token
            top_k = torch.topk(probs, min(num_variations, 20))
            
            for prob, token_id in zip(top_k.values, top_k.indices):
                next_token = self.tokenizer.decode([token_id.item()], skip_special_tokens=True)
                
                variation_text = base_text + " " + next_token.strip()
                variation_surprise = -torch.log(prob).item()
                
                variations.append({
                    "text": variation_text,
                    "alternative_token": alt_token + " " + next_token.strip(),
                    "probability": prob.item(),
                    "surprise": variation_surprise
                })
                
                if len(variations) >= num_variations:
                    break
        
        except Exception as e:
            print(f"Warning: Could not generate variations: {e}")
        
        return variations
    
    def _calculate_embedding_similarity(self, embedding1: Optional[torch.Tensor], 
                                      embedding2: Optional[torch.Tensor]) -> float:
        """Calculate cosine similarity between two embeddings."""
        
        if embedding1 is None or embedding2 is None:
            return 0.0
        
        try:
            # Convert to numpy for sklearn
            emb1_np = embedding1.cpu().numpy().reshape(1, -1)
            emb2_np = embedding2.cpu().numpy().reshape(1, -1)
            
            similarity = cosine_similarity(emb1_np, emb2_np)[0, 0]
            return float(similarity)
            
        except Exception as e:
            print(f"Warning: Could not calculate similarity: {e}")
            return 0.0
    
    def _calculate_composite_score(self, similarity: float, surprise_reduction: float) -> float:
        """Calculate composite score balancing similarity and surprise reduction."""
        
        # Normalize surprise reduction (higher is better)
        normalized_surprise_reduction = max(0, surprise_reduction) / 10.0  # Assume max surprise ~10
        
        # Weighted combination: prioritize similarity but reward surprise reduction
        score = 0.7 * similarity + 0.3 * normalized_surprise_reduction
        
        return score


def main():
    """Test the embedding-based similarity approach."""
    
    # Example text with target word "permanently"  
    example_text = '''I understand you, I think," John muttered. "You don't want to save the world, you want the world to just… be. There's humility in that. You plucked the Lorylim out of the world because that was the only way for humanity to truly prosper. You caged Tiamat in with them because'''
    target_word = "permanently"
    
    print("🧠 Token Alternatives - Embedding Similarity Approach")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = OptimizedTransformersAnalyzer()
    
    if not analyzer.load_model():
        print("Failed to load model")
        return
    
    # Check if sklearn is available
    try:
        import sklearn
        print("✅ sklearn available for similarity calculations")
    except ImportError:
        print("⚠️  sklearn not available - install with: pip install scikit-learn")
        return
    
    # Initialize embedding generator
    embedding_generator = EmbeddingSimilarityAlternatives(analyzer)
    
    print(f"\n📝 Analyzing alternatives for: '{target_word}'")
    print(f"📄 Context: ...{example_text[-100:]}")
    print("\n" + "=" * 60)
    
    # Generate embedding-based alternatives
    start_time = time.time()
    results = embedding_generator.generate_embedding_alternatives(
        example_text,
        target_word,
        context_window=50,
        num_candidates=50,
        similarity_threshold=0.6
    )
    analysis_time = time.time() - start_time
    
    if "error" in results:
        print(f"❌ {results['error']}")
        return
    
    # Display results
    print(f"\n🎯 Target Word: '{results['target_word']}'")
    print(f"   Original Surprise Score: {results['original_surprise']:.2f}")
    print(f"   Context Embedding Dimension: {results['context_embedding_dim']}")
    
    print(f"\n📊 Candidate Statistics:")
    print(f"   Total Generated: {results['total_candidates_generated']}")
    print(f"   Above Similarity Threshold: {results['candidates_above_threshold']}")
    
    if results['best_alternatives']:
        print(f"\n🌟 Best Semantic Alternatives:")
        print("-" * 60)
        
        for i, alt in enumerate(results['best_alternatives'], 1):
            print(f"\n{i}. Alternative: '{alt['alternative_token']}'")
            print(f"   Semantic Similarity: {alt['semantic_similarity']:.3f}")
            print(f"   Surprise Reduction: {alt['surprise_reduction']:.2f}")
            print(f"   Original → New Surprise: {alt['original_surprise']:.2f} → {alt['new_surprise']:.2f}")
            print(f"   Composite Score: {alt['score']:.3f}")
            print(f"   Text: ...{alt['text'][-120:]}")
            print("-" * 40)
    else:
        print(f"\n⚠️  No alternatives found above similarity threshold")
        print("   Try lowering similarity_threshold or increasing context_window")
    
    print(f"\n⚡ Analysis completed in {analysis_time:.2f}s")
    print("\n💡 Insights:")
    print("   - Embedding similarity preserves semantic meaning")
    print("   - Surprise reduction identifies less 'shocking' alternatives")
    print("   - Composite scoring balances meaning preservation with predictability")
    print("   - This approach finds alternatives that 'make more sense' contextually")


if __name__ == "__main__":
    main()
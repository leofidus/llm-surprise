#!/usr/bin/env python3
"""
Test runner for all three token alternative approaches.
Runs each approach and compares their outputs.
"""

import time
import sys
from typing import Dict, Any

# Import all four approaches
from token_alternatives_1_simple import SimpleTokenContinuation
from token_alternatives_2_beam import BeamSearchAlternatives  
from token_alternatives_3_embedding import EmbeddingSimilarityAlternatives
from token_alternatives_4_embedding_beam import EmbeddingGuidedBeamSearch
from token_surprise_analyzer import OptimizedTransformersAnalyzer


def test_all_approaches():
    """Test all four alternative generation approaches."""
    
    # Example text with target word
    example_text = '''I understand you, I think," John muttered. "You don't want to save the world, you want the world to just… be. There's humility in that. You plucked the Lorylim out of the world because that was the only way for humanity to truly prosper. You caged Tiamat in with them because'''
    target_word = "permanently"
    
    print("🧪 Testing All Token Alternative Approaches")
    print("=" * 80)
    print(f"Target word: '{target_word}'")
    print(f"Context: ...{example_text[-100:]}")
    print("=" * 80)
    
    # Initialize shared analyzer
    print("\n🚀 Loading model...")
    analyzer = OptimizedTransformersAnalyzer()
    
    if not analyzer.load_model():
        print("❌ Failed to load model")
        return
    
    print("✅ Model loaded successfully!")
    
    # Test results storage
    results = {}
    
    # Test Approach 1: Simple Continuation
    print(f"\n{'='*20} APPROACH 1: SIMPLE CONTINUATION {'='*20}")
    try:
        start_time = time.time()
        continuator = SimpleTokenContinuation(analyzer)
        result1 = continuator.generate_continuations(example_text, target_word, num_continuations=15)
        time1 = time.time() - start_time
        
        results["simple"] = {"result": result1, "time": time1}
        
        if "error" not in result1:
            print(f"✅ Success! Generated {len(result1['alternatives'])} alternatives in {time1:.2f}s")
            for i, alt in enumerate(result1['alternatives'], 1):
                print(f"   {i}. '{alt['token']}' (prob: {alt['probability']:.4f})")
                print(f"      → {alt['continuation'][:60]}...")
        else:
            print(f"❌ Error: {result1['error']}")
            
    except Exception as e:
        print(f"❌ Exception in Approach 1: {e}")
        results["simple"] = {"result": {"error": str(e)}, "time": 0}
    
    # Test Approach 2: Beam Search
    print(f"\n{'='*20} APPROACH 2: BEAM SEARCH {'='*25}")
    try:
        start_time = time.time()
        beam_generator = BeamSearchAlternatives(analyzer)
        result2 = beam_generator.generate_beam_alternatives(
            example_text, target_word, beam_width=5, max_length=10, min_difference=0.5
        )
        time2 = time.time() - start_time
        
        results["beam"] = {"result": result2, "time": time2}
        
        if "error" not in result2:
            print(f"✅ Success! Generated beam search results in {time2:.2f}s")
            for i, beam_result in enumerate(result2['beam_results'], 1):
                print(f"   {i}. Starting with '{beam_result['starting_token']}' (prob: {beam_result['starting_probability']:.4f})")
                for j, seq in enumerate(beam_result['diverse_sequences'][:2], 1):  # Show top 2
                    print(f"      {j}. {seq['text'][:50]}... (score: {seq['score']:.2f})")
        else:
            print(f"❌ Error: {result2['error']}")
            
    except Exception as e:
        print(f"❌ Exception in Approach 2: {e}")
        results["beam"] = {"result": {"error": str(e)}, "time": 0}
    
    # Test Approach 3: Embedding Similarity
    print(f"\n{'='*20} APPROACH 3: EMBEDDING SIMILARITY {'='*18}")
    try:
        # Check sklearn availability
        import sklearn
        
        start_time = time.time()
        embedding_generator = EmbeddingSimilarityAlternatives(analyzer)
        result3 = embedding_generator.generate_embedding_alternatives(
            example_text, target_word, context_window=40, num_candidates=30, similarity_threshold=0.6
        )
        time3 = time.time() - start_time
        
        results["embedding"] = {"result": result3, "time": time3}
        
        if "error" not in result3:
            print(f"✅ Success! Generated embedding-based alternatives in {time3:.2f}s")
            print(f"   Candidates above threshold: {result3['candidates_above_threshold']}")
            for i, alt in enumerate(result3['best_alternatives'][:3], 1):  # Show top 3
                print(f"   {i}. '{alt['alternative_token']}' (similarity: {alt['semantic_similarity']:.3f}, surprise: {alt['new_surprise']:.2f})")
        else:
            print(f"❌ Error: {result3['error']}")
            
    except ImportError:
        print("⚠️  Sklearn not available - skipping embedding approach")
        print("   Install with: pip install scikit-learn")
        results["embedding"] = {"result": {"error": "sklearn not available"}, "time": 0}
    except Exception as e:
        print(f"❌ Exception in Approach 3: {e}")
        results["embedding"] = {"result": {"error": str(e)}, "time": 0}
    
    # Test Approach 4: Embedding-Guided Beam Search
    print(f"\n{'='*15} APPROACH 4: EMBEDDING-GUIDED BEAM SEARCH {'='*15}")
    try:
        # Check required dependencies
        import sklearn
        import sentence_transformers
        
        start_time = time.time()
        embedding_beam_generator = EmbeddingGuidedBeamSearch(analyzer)
        result4 = embedding_beam_generator.generate_embedding_guided_alternatives(
            example_text, target_word, beam_width=5, max_length=30, context_before=50
        )
        time4 = time.time() - start_time
        
        results["embedding_beam"] = {"result": result4, "time": time4}
        
        if "error" not in result4:
            print(f"✅ Success! Generated embedding-guided beam results in {time4:.2f}s")
            print(f"   Reference context: {len(result4['reference_context'])} chars")
            if 'beam_search_result' in result4 and result4['beam_search_result']:
                beam_result = result4['beam_search_result']
                for i, beam in enumerate(beam_result['top_beams'][:2], 1):  # Show top 2
                    print(f"   {i}. Rank #{beam['rank']} → similarity: {beam['embedding_similarity']:.3f}, prob: {beam['probability']:.4f}")
                    print(f"      Generated: {beam['generated_text'][:50]}...")
            else:
                print("   No beam results generated")
        else:
            print(f"❌ Error: {result4['error']}")
            
    except ImportError as e:
        missing_lib = "sklearn" if "sklearn" in str(e) else "sentence-transformers" 
        print(f"⚠️  {missing_lib} not available - skipping embedding-guided beam search")
        print(f"   Install with: pip install {missing_lib}")
        results["embedding_beam"] = {"result": {"error": f"{missing_lib} not available"}, "time": 0}
    except Exception as e:
        print(f"❌ Exception in Approach 4: {e}")
        results["embedding_beam"] = {"result": {"error": str(e)}, "time": 0}
    
    # Summary comparison
    print(f"\n{'='*25} SUMMARY COMPARISON {'='*25}")
    
    successful_approaches = [name for name, data in results.items() if "error" not in data["result"]]
    
    if successful_approaches:
        print(f"✅ Successful approaches: {', '.join(successful_approaches)}")
        
        print(f"\n⏱️  Performance Comparison:")
        for name, data in results.items():
            if "error" not in data["result"]:
                print(f"   {name.capitalize()}: {data['time']:.2f}s")
        
        print(f"\n🎯 Approach Characteristics:")
        print(f"   Simple Continuation: Shows likely narrative paths")
        print(f"   Beam Search: Explores multiple decision branches")  
        print(f"   Embedding Similarity: Finds semantically coherent alternatives")
        print(f"   Embedding-Guided Beam: Combines semantic coherence with natural flow")
        
        print(f"\n💡 Best Use Cases:")
        print(f"   Simple: Quick exploration of 'what happens next'")
        print(f"   Beam: Understanding model's branching decisions")
        print(f"   Embedding: Finding contextually appropriate alternatives")
        print(f"   Embedding-Beam: Best balance of meaning preservation and naturalness")
        
    else:
        print("❌ No approaches succeeded")
    
    print(f"\n{'='*80}")
    print("🏁 Testing complete!")
    
    return results


if __name__ == "__main__":
    test_all_approaches()
#!/usr/bin/env python3
"""
Test script to verify CUDA installation and GPU functionality
"""

import sys

def test_pytorch_cuda():
    """Test PyTorch CUDA installation"""
    print("🧪 Testing PyTorch CUDA Installation")
    print("=" * 50)
    
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ PyTorch compiled with CUDA: {torch.version.cuda}")
        
        # Test CUDA availability
        cuda_available = torch.cuda.is_available()
        print(f"✅ CUDA available: {cuda_available}")
        
        if cuda_available:
            print(f"✅ CUDA devices: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"   Device {i}: {torch.cuda.get_device_name(i)}")
                props = torch.cuda.get_device_properties(i)
                print(f"   Memory: {props.total_memory / 1e9:.1f}GB")
                print(f"   Compute Capability: {props.major}.{props.minor}")
        
        return cuda_available
        
    except ImportError as e:
        print(f"❌ Failed to import PyTorch: {e}")
        return False
    except Exception as e:
        print(f"❌ Error testing PyTorch: {e}")
        return False

def test_transformers():
    """Test transformers library"""
    print("\n🤖 Testing Transformers Library")
    print("=" * 35)
    
    try:
        import transformers
        print(f"✅ Transformers version: {transformers.__version__}")
        return True
    except ImportError as e:
        print(f"❌ Failed to import transformers: {e}")
        return False

def test_simple_gpu_operation():
    """Test a simple GPU operation"""
    print("\n⚡ Testing GPU Operations")
    print("=" * 30)
    
    try:
        import torch
        
        if not torch.cuda.is_available():
            print("⚠️  CUDA not available, skipping GPU test")
            return True
            
        # Create tensors on GPU
        device = torch.device("cuda:0")
        print(f"✅ Using device: {device}")
        
        # Simple matrix multiplication
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)
        
        # Time the operation
        import time
        start_time = time.time()
        z = torch.matmul(x, y)
        gpu_time = time.time() - start_time
        
        print(f"✅ GPU matrix multiplication: {gpu_time:.4f}s")
        print(f"✅ Result shape: {z.shape}")
        
        # Test memory usage
        allocated = torch.cuda.memory_allocated() / 1e9
        cached = torch.cuda.memory_reserved() / 1e9
        print(f"✅ GPU memory allocated: {allocated:.2f}GB")
        print(f"✅ GPU memory cached: {cached:.2f}GB")
        
        # Clean up
        del x, y, z
        torch.cuda.empty_cache()
        
        return True
        
    except Exception as e:
        print(f"❌ GPU operation failed: {e}")
        return False

def test_model_loading():
    """Test loading a small transformer model"""
    print("\n🔄 Testing Model Loading")
    print("=" * 28)
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        
        model_name = "gpt2"  # Small model for testing
        print(f"📥 Loading {model_name}...")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load model with appropriate device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None
        )
        
        if device == "cpu":
            model = model.to(device)
            
        print(f"✅ Model loaded on {device}")
        print(f"✅ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Test inference
        text = "Hello world"
        inputs = tokenizer(text, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
        print(f"✅ Inference successful, output shape: {outputs.logits.shape}")
        
        # Clean up
        del model, tokenizer, inputs, outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return True
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 CUDA and Model Testing Suite")
    print("================================\n")
    
    tests = [
        ("PyTorch CUDA", test_pytorch_cuda),
        ("Transformers", test_transformers),
        ("GPU Operations", test_simple_gpu_operation),
        ("Model Loading", test_model_loading),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results[test_name] = False
    
    # Summary
    print("\n📊 Test Results Summary")
    print("=" * 25)
    
    passed = 0
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\n🎯 {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All tests passed! Your setup is ready for LLM analysis.")
        return 0
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
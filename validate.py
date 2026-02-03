import sys
import os
sys.path.append('src')

def test_imports():
    print("🔍 Testing imports...")
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow: {tf.__version__}")
        
        import numpy as np
        print(f"✅ NumPy: {np.__version__}")
        
        import pandas as pd
        print(f"✅ Pandas: {pd.__version__}")
        
        import sklearn
        print(f"✅ Scikit-learn: {sklearn.__version__}")
        
        import matplotlib.pyplot as plt
        print(f"✅ Matplotlib imported successfully")
        
        import seaborn as sns
        print(f"✅ Seaborn imported successfully")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_modules():
    print("\n🔍 Testing custom modules...")
    try:
        from data_loader import DataLoader
        print("✅ DataLoader imported")
        
        from models import LSTMSentimentModel, BaselineModel
        print("✅ Models imported")
        
        return True
    except ImportError as e:
        print(f"❌ Module import error: {e}")
        return False

def test_data_loading():
    print("\n🔍 Testing data loading...")
    try:
        from data_loader import DataLoader
        data_loader = DataLoader()
        
        # Test just the first few samples to verify data loading works
        print("Loading small sample of IMDB data...")
        from tensorflow.keras.datasets import imdb
        (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=1000, maxlen=100)
        
        print(f"✅ Sample data loaded: {len(x_train)} training samples")
        return True
    except Exception as e:
        print(f"❌ Data loading error: {e}")
        return False

def test_model_creation():
    print("\n🔍 Testing model creation...")
    try:
        from models import LSTMSentimentModel
        model = LSTMSentimentModel(max_features=1000, max_length=100)
        model.build_model()
        print("✅ LSTM model created successfully")
        return True
    except Exception as e:
        print(f"❌ Model creation error: {e}")
        return False

def main():
    print("🧪 VALIDATION TESTS")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Module Test", test_modules),
        ("Data Loading Test", test_data_loading),
        ("Model Creation Test", test_model_creation)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 50)
    print("📋 TEST RESULTS SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\n📊 {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All tests passed! Ready to run the main training pipeline.")
        print("💡 Run 'python run.py' to start training.")
    else:
        print("⚠️  Some tests failed. Please check the error messages above.")
        print("💡 Make sure to install requirements: pip install -r requirements.txt")

if __name__ == "__main__":
    main()
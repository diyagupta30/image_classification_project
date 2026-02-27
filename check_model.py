import sys, traceback

try:
    import tensorflow as tf
    print('TensorFlow version:', tf.__version__)
    from tensorflow.keras.models import load_model
    print('Attempting to load model: cat_dog_model.h5')
    m = load_model('cat_dog_model.h5')
    print('Model loaded successfully')
    # Print model summary shape info
    try:
        m.summary()
    except Exception:
        print('Model summary not available')
except Exception as e:
    print('ERROR during model import/load:')
    traceback.print_exc()
    sys.exit(1)

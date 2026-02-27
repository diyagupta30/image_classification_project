import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model('cat_dog_model.h5')
print('Model loaded')
print('Input shape:', model.input_shape)
print('Output shape:', model.output_shape)

# Create dummy image batch
dummy_img = np.random.rand(150, 150, 3).astype('float32') / 255.0
dummy_batch = np.expand_dims(dummy_img, axis=0)
print('Batch shape:', dummy_batch.shape)

# Predict
try:
    pred = model.predict(dummy_batch, verbose=0)
    print('Prediction successful!')
    print('Prediction shape:', pred.shape)
    print('Prediction value:', pred[0])
except Exception as e:
    print('Prediction failed:', e)
    import traceback
    traceback.print_exc()

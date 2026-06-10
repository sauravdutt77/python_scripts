import tensorflow as tf

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

#declare model
model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(3, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])


# Compile the model
loss_fn = tf.keras.losses.MeanSquaredError()

model.compile(optimizer='adam', loss=loss_fn, metrics=['accuracy'])

data = pd.read_csv("https://tinyurl.com/y2qmhfsr")

# Extract the input columns, scale down by 255
X = (data.iloc[:, 0:3].values / 255.0)
Y = data.iloc[:, -1].values

# Split train and test data sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=1/3)

# Fit the model
model.fit (X_train, Y_train, epochs=100, batch_size=32)

# Evaluate the model
scores = model.evaluate(X_test, Y_test, verbose=0)
print(f"Test Dataset Score: {scores[1]}")
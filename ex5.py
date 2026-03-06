import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from art.estimators.classification import KerasClassifier
from art.attacks.evasion import FastGradientMethod

x_train = np.random.rand(100, 10)
y_train = np.eye(2)[np.random.randint(0, 2, 100)]

x_test = np.random.rand(20, 10)
y_test = np.eye(2)[np.random.randint(0, 2, 20)]

model = Sequential([
    Dense(32, activation='relu', input_shape=(10,)),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(x_train, y_train, epochs=5, verbose=0)

classifier = KerasClassifier(model=model, clip_values=(0.0, 1.0))

attack = FastGradientMethod(estimator=classifier, eps=0.2)

x_test_adv = attack.generate(x=x_test)

predictions = classifier.predict(x_test_adv)

accuracy = np.sum(np.argmax(predictions, axis=1) == np.argmax(y_test, axis=1)) / len(y_test)

print("Accuracy:", accuracy * 100)
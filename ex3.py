import numpy as np
from art.estimators.classification import KerasClassifier
from art.attacks.evasion import FastGradientMethod

classifier = KerasClassifier(model=model, clip_values=(0, 1))

attack = FastGradientMethod(estimator=classifier, eps=0.2)

x_test_adv = attack.generate(x=x_test)

predictions = classifier.predict(x_test_adv)

accuracy = np.sum(
    np.argmax(predictions, axis=1) == np.argmax(y_test, axis=1)
) / len(y_test)

print("Accuracy on adversarial samples:", accuracy * 100)
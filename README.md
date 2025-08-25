### Implementation of some machine learning models

#### Decision Tree Classifier (`TreeCLF`)

This repository includes a custom implementation of a Decision Tree Classifier (`TreeCLF`) from scratch. The implementation is designed to mimic the behavior of scikit-learn's `DecisionTreeClassifier` while providing flexibility for educational purposes.

##### Parameters:
- `max_depth` (int, optional): The maximum depth of the tree. If `None`, the tree will grow until all leaves are pure or contain fewer than `min_samples_split` samples.
- `min_samples_split` (int, optional): The minimum number of samples required to split an internal node. Default is `2`.

##### Example Usage:
```python
from DTreeCLF import TreeCLF
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

# Load dataset
data = pd.read_csv('datasets/iris.csv')
X = data.drop(['Species', 'Id'], axis=1).to_numpy()
y = data.Species.to_numpy()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# Train custom decision tree
dtree = TreeCLF(min_samples_split=2, max_depth=5)
dtree.fit(X_train, y_train)

# Evaluate
accuracy = accuracy_score(y_test, dtree.predict(X_test))
print(f"Custom Decision Tree Accuracy: {accuracy}")
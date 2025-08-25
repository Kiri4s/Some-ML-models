import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
from icecream import ic

class TreeCLF(ClassifierMixin, BaseEstimator):
    """
    A custom implementation of a Decision Tree Classifier.

    Parameters:
    -----------
    max_depth : int, optional (default=None)
        The maximum depth of the tree. If None, the tree will grow until all leaves are pure or contain fewer than `min_samples_split` samples.
    min_samples_split : int, optional (default=2)
        The minimum number of samples required to split an internal node.

    Attributes:
    -----------
    tree : dict
        The dictionary representation of the decision tree.
    is_fitted_ : bool
        Whether the model has been fitted.
    """

    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = {}

    def _split_with_predicator(self, feature_idx, t, X, y):
        """
        Splits the dataset based on a feature and a threshold.

        Parameters:
        -----------
        feature_idx : int
            The index of the feature to split on.
        t : float
            The threshold value for the split.
        X : ndarray
            The feature matrix.
        y : ndarray
            The target vector.

        Returns:
        --------
        X_left, y_left, X_right, y_right : tuple
            The split datasets.
        """
        left_idx = []
        right_idx = []
        for i in range(X.shape[0]):
            if X[i, feature_idx] <= t:
                left_idx.append(i)
            else:
                right_idx.append(i)
        return X[left_idx], y[left_idx], X[right_idx], y[right_idx]
    
    def cross_entropy_criterion(self, y):
        """
        Computes the cross-entropy criterion for a given target vector.

        Parameters:
        -----------
        y : ndarray
            The target vector.

        Returns:
        --------
        H : float
            The cross-entropy value.
        """
        statistics = {}
        batch_size = y.shape[0]
        for i in y:
            statistics[i] = statistics.get(i, 0) + 1
        H = 0.0
        for key, value in statistics.items():
            H += -value / batch_size * np.log(value / batch_size)
        return H
    
    def _build_node(self, X, y):
        """
        Finds the best split for the current node.

        Parameters:
        -----------
        X : ndarray
            The feature matrix.
        y : ndarray
            The target vector.

        Returns:
        --------
        best_split : dict
            The best split parameters (feature index and threshold).
        split_data : tuple
            The split datasets.
        """
        best_split = {'feature_idx': 0, 'split_value': 0}
        max_criterion_value = 0
        for f in range(X.shape[1]):
            unique_values = np.unique(X[:, f])
            for t in unique_values:
                _, y_l, _, y_r = self._split_with_predicator(f, t, X, y)
                if (y_l.shape[0] == 0) or (y_r.shape[0] == 0):
                    continue
                criterion_value = y.shape[0] * self.cross_entropy_criterion(y) - \
                                  y_l.shape[0] * self.cross_entropy_criterion(y_l) - \
                                  y_r.shape[0] * self.cross_entropy_criterion(y_r)
                if criterion_value > max_criterion_value:
                    max_criterion_value = criterion_value
                    best_split['feature_idx'] = f
                    best_split['split_value'] = t
                    
        return best_split, self._split_with_predicator(best_split['feature_idx'], best_split['split_value'], X, y)

    def _build_tree_recursive(self, node, X, y):
        """
        Recursively builds the decision tree without a depth limit.

        Parameters:
        -----------
        node : dict
            The current node.
        X : ndarray
            The feature matrix.
        y : ndarray
            The target vector.

        Returns:
        --------
        node : dict
            The updated node.
        """
        if y.shape[0] >= self.min_samples_split:
            node, (X_l, y_l, X_r, y_r) = self._build_node(X, y)

            if y_l.shape[0] == 0:
                node['left_node'] = None
                node['right_node'] = None
                node['y'] = y_r
                del node['feature_idx']
                del node['split_value']
                return node
            
            if y_r.shape[0] == 0:
                node['left_node'] = None
                node['right_node'] = None
                node['y'] = y_l
                del node['feature_idx']
                del node['split_value']
                return node
            
            node['left_node'] = self._build_tree_recursive({}, X_l, y_l)
            node['right_node'] = self._build_tree_recursive({}, X_r, y_r)

            return node

        node['left_node'] = None
        node['right_node'] = None
        node['y'] = y

        return node

    def _build_tree_recursive_max_depth(self, node, X, y, depth):
        """
        Recursively builds the decision tree with a depth limit.

        Parameters:
        -----------
        node : dict
            The current node.
        X : ndarray
            The feature matrix.
        y : ndarray
            The target vector.
        depth : int
            The current depth of the tree.

        Returns:
        --------
        node : dict
            The updated node.
        """
        if depth >= self.max_depth:
            node['y'] = y
            node['left_node'] = None
            node['right_node'] = None
            return node
        
        if y.shape[0] >= self.min_samples_split:
            node, (X_l, y_l, X_r, y_r) = self._build_node(X, y)
            if y_l.shape[0] == 0:
                node['left_node'] = None
                node['right_node'] = None
                node['y'] = y_r
                del node['feature_idx']
                del node['split_value']
                return node
            
            if y_r.shape[0] == 0:
                node['left_node'] = None
                node['right_node'] = None
                node['y'] = y_l
                del node['feature_idx']
                del node['split_value']
                return node
            
            node['left_node'] = self._build_tree_recursive_max_depth({}, X_l, y_l, depth+1)
            node['right_node'] = self._build_tree_recursive_max_depth({}, X_r, y_r, depth+1)

            return node

        node['left_node'] = None
        node['right_node'] = None
        node['y'] = y

        return node

    def fit(self, X, y):
        """
        Fits the decision tree to the training data.

        Parameters:
        -----------
        X : ndarray
            The feature matrix.
        y : ndarray
            The target vector.

        Returns:
        --------
        self : TreeCLF
            The fitted model.
        """
        self.is_fitted_ = True
        X = np.array(X)
        y = np.array(y)

        if self.max_depth is None:
            self.tree = self._build_tree_recursive(self.tree, X, y)
        else:
            self.tree = self._build_tree_recursive_max_depth(self.tree, X, y, 1)
        return self
    
    def _most_frequent(self, y):
        """
        Finds the most frequent class in the target vector.

        Parameters:
        -----------
        y : ndarray
            The target vector.

        Returns:
        --------
        most_freq : int or str
            The most frequent class.
        """
        statistics = {}
        for i in y:
            statistics[i] = statistics.get(i, 0) + 1
        most_freq = max(statistics.values())
        return [i for i in statistics.keys() if statistics[i] == most_freq][0]

    def predict(self, X):
        """
        Predicts the class labels for the input data.

        Parameters:
        -----------
        X : ndarray
            The feature matrix.

        Returns:
        --------
        predictions : ndarray
            The predicted class labels.
        """
        if not self.is_fitted_:
            print("Model should be fitted first")
            return
        
        X = np.array(X)
        predictions = []
        for i in range(X.shape[0]):
            node = self.tree
            while not ((node['left_node'] is None) and (node['right_node'] is None)):
                if X[i, node['feature_idx']] <= node['split_value']:
                    node = node['left_node']
                else:
                    node = node['right_node']
            
            predictions.append(self._most_frequent(node['y']))

        return np.array(predictions)


if __name__ == "__main__":
    # load and split data
    data = pd.read_csv('../datasets/iris.csv')
    X = data.drop(['Species', 'Id'], axis=1).to_numpy()
    y = data.Species.to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    
    # fit custom model
    dtree = TreeCLF(min_samples_split=2, max_depth=5)
    dtree.fit(X_train, y_train)
    print(f"my tree accuracy: {accuracy_score(y_true=y_test, y_pred=dtree.predict(X_test))}")
    
    # fit sklearn model
    sklearn_dtree = DecisionTreeClassifier(min_samples_split=2, max_depth=5)
    sklearn_dtree.fit(X_train, y_train)
    print(f"sklearn tree accuracy: {accuracy_score(y_true=y_test, y_pred=sklearn_dtree.predict(X_test))}")
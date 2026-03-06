import numpy as np
import pandas as pd

from typing import List, Tuple, Any

'''
Implementation of an uplift-tree with the DeltaDeltaP partitioning criterion.
'''

class Node:
    """
    A class representing a node in a decision tree.
    """

    def __init__(self, 
                 feature=None, 
                 threshold=None, 
                 left=None, 
                 right=None, 
                 gain=None, 
                 ate=None, 
                 n_items=None,
                 n_treated=None,
                 n_control=None
                ):
        """
        Initializes a new instance of the Node class.

        Args:
            :feature: The feature used for splitting at this node. Defaults to None.
            :threshold: The threshold used for splitting at this node. Defaults to None.
            :left: The left child node. Defaults to None.
            :right: The right child node. Defaults to None.
            :gain: The gain of the split. Defaults to None.
            :value: If this node is a leaf node, this attribute represents the predicted value
                   for the target variable. Defaults to None.
        """
        
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.ATE = ate
        self.n_items = n_items
        self.n_treated = n_treated
        self.n_control = n_control        
    
    def is_leaf(self):
        return self.feature is None
    

    
class UpliftTreeRegressor:
    """
    Uplift regressor tree realize DeltaDeltaP methodology of data splitting
    """
    def __init__(self,
                 max_depth: int = 3, # максимальная глубина дерева.
                 min_samples_leaf: int = 1000, # минимальное необходимое число обучающих объектов в листе дерева.
                 min_samples_leaf_treated: int = 300, # минимальное необходимое число обучающих объектов с T=1 в листе дерева.
                 min_samples_leaf_control: int = 300, # минимальное необходимое число обучающих объектов с T=0 в листе дерева.
                ):
        """
        Args:
            :max_depth: Мaximum tree depth;
            :min_samples_leaf: The minimum required number of training objects in a tree leaf;
            :min_samples_leaf_treated: The minimum required number of training objects with T=1 in a tree leaf;
            :min_samples_leaf_control: The minimum required number of training objects with T=0 in a tree leaf.
        """

        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_leaf_treated = min_samples_leaf_treated
        self.min_samples_leaf_control = min_samples_leaf_control

        self.root = None
        
    def _is_finished(self, depth: int, n_samples: int, n_samples_treated: int, n_samples_control: int) -> bool:
        '''
        Returns True if at least one stopping criterion is satisfied.
        '''
        if (depth >= self.max_depth
            or n_samples < 2 * self.min_samples_leaf
            or n_samples_treated < 2 * self.min_samples_leaf_treated
            or n_samples_control < 2 * self.min_samples_leaf_control):
            return True
        return False
    
    def _calc_ate(self, treatment: np.ndarray, y: np.ndarray) -> float: 
        '''
        Calculating ATE (Average treatment effect) for y 
        '''
        idx0 = np.where(treatment == 0)
        idx1 = np.where(treatment == 1)
        ate = y[idx1].mean() - y[idx0].mean()
        return ate
        
    
    def _build_tree(
        self, 
        X: np.ndarray, 
        treatment: np.ndarray, 
        y: np.ndarray, 
        depth: int = 0
        ) -> Node:
        '''
        Recursive tree building
        '''
        n_samples, n_features = X.shape
        n_samples_treated = (treatment == 1).sum()
        n_samples_control = n_samples - n_samples_treated
        
        ate = self._calc_ate(treatment, y)
        
        # if stopping criteria met, return the final leaf (Node)
        if self._is_finished(depth, n_samples, n_samples_treated, n_samples_control):
            #ate = self._calc_ate(treatment, y)
            return Node(ate = ate, 
                        n_items = n_samples, 
                        n_treated = n_samples_treated,
                        n_control = n_samples_control)
        
        # finding the best split based on partitioning criterion 
        best_feat, best_thresh = self._best_split(X, treatment, y, n_features)
        
        # splitting the data and continue recursive building for left and right nodes
        left_idx, right_idx = self._create_split(X[:, best_feat], best_thresh)        
        left_child = self._build_tree(X[left_idx, :], treatment[left_idx], y[left_idx], depth + 1)
        right_child = self._build_tree(X[right_idx, :], treatment[right_idx], y[right_idx], depth + 1)
        return Node(feature = best_feat, 
                    threshold = best_thresh, 
                    left = left_child, 
                    right = right_child,
                    ate = ate,
                    n_items = n_samples,
                    n_treated = n_samples_treated,
                    n_control = n_samples_control)

        
    def fit(
        self, 
        X: np.ndarray, 
        treatment: np.ndarray, 
        y: np.ndarray
        ) -> None:
        '''
        Fit the tree. 
        Args: 
            :X: array of features (n * k);
            :treatment: impact flag array (n);
            :y: target variable (n)
        '''
        self.root = self._build_tree(X, treatment, y)
        

    def _create_split(self, X: np.ndarray, thresh: float) -> Tuple[np.ndarray[int], np.ndarray[int]]:
        '''
        Splitting the feature array (X) into left and right nodes.
        '''
        left_idx = np.argwhere(X <= thresh).flatten()
        right_idx = np.argwhere(X > thresh).flatten()
        return left_idx, right_idx


    def _delta_gain(self, 
                    X: np.ndarray, 
                    treatment: np.ndarray, 
                    y: np.ndarray, 
                    thresh: float) -> float:
        """
        Calculating DeltaDelteP partitioning criterion for data splitting
        """
        left_idx, right_idx = self._create_split(X, thresh)
        n, n_left, n_right = len(y), len(left_idx), len(right_idx)
        left_treatment, right_treatment = treatment[left_idx], treatment[right_idx]
        left_treated, right_treated = left_treatment.sum(), right_treatment.sum()
        left_control, right_control = n_left - left_treated, n_right - right_treated

        # Checking stopping criteria.
        # If satisfied, -1 is returned to not continue.
        if (n < self.min_samples_leaf
            or n_left < self.min_samples_leaf
            or n_right < self.min_samples_leaf
            or left_treated < self.min_samples_leaf_treated
            or right_treated < self.min_samples_leaf_treated
            or left_control < self.min_samples_leaf_control
            or right_control < self.min_samples_leaf_control):            
            return -1
        
        delta_left = self._calc_ate(left_treatment, y[left_idx])
        delta_right = self._calc_ate(right_treatment, y[right_idx])
        delta = abs(delta_left - delta_right)        
        return delta
    

    def _get_thresholds(self, column_values: np.ndarray) -> np.ndarray:
        '''
        Returns possible threshold values defined by the task condition based on percentiles of the feature distribution. 
            :column_values: one-dimensional array with the feature values at the current node.
            :threshold_options: the resulting threshold options.
        '''
        unique_values = np.unique(column_values)
        if len(unique_values) > 10:
            percentiles = np.percentile(column_values, [3, 5, 10, 20, 30, 50, 70, 80, 90, 95, 97])
        else:
            percentiles = np.percentile(unique_values, [10, 50, 90])
        threshold_options = np.unique(percentiles)
        return threshold_options


    def _best_split(self, 
                    X: np.ndarray, 
                    treatment: np.ndarray, 
                    y: np.ndarray, 
                    n_features: int
                    ) -> Tuple[int, float]:
        """
        Searching for the best option for data partitioning.
        """
        split = {'score':-1, 'feat': None, 'thresh': None}

        for feat_index in range(n_features):
            X_feat = X[:, feat_index]
            thresholds = self._get_thresholds(X_feat)
            for thresh in thresholds:
                score = self._delta_gain(X_feat, treatment, y, thresh)

                if score > split['score']:
                    split['score'] = score
                    split['feat'] = feat_index
                    split['thresh'] = thresh

        return split['feat'], split['thresh']

    
    def _traverse_tree(self, x, node):
        '''
        Recursive tree traversal for prediction at point x. 
        '''
        if node.is_leaf():
            return node.ATE
        
        # Continue to the left or right node
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    
    def predict(self, X: np.ndarray) -> np.ndarray[float]:
        """
        Computing predictions for the data X. 
        """
        predictions = [self._traverse_tree(x, self.root) for x in X]
        return np.array(predictions)
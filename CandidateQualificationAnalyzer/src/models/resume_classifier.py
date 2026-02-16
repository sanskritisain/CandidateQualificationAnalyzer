"""
Machine learning models for the Candidate Qualification Analyzer.
Handles training, evaluation, and prediction of candidate categories.
"""

import pickle
import logging
from typing import Dict, List, Tuple, Any
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.multiclass import OneVsRestClassifier
import joblib


class ResumeClassifier:
    """
    Handles machine learning model training, evaluation, and prediction for resume classification.
    """
    
    def __init__(self):
        """
        Initialize the classifier with available models.
        """
        self.logger = logging.getLogger(__name__)
        
        # Import config
        try:
            from config import config
        except ImportError:
            import sys
            import os
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
            from config import config
        
        # Define available models
        self.models = {
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=config.MODEL_CONFIG['random_state']),
            'GradientBoosting': GradientBoostingClassifier(random_state=config.MODEL_CONFIG['random_state']),
            'SVM': SVC(kernel='rbf', probability=True, random_state=config.MODEL_CONFIG['random_state']),
            'NaiveBayes': MultinomialNB(),
            'LogisticRegression': LogisticRegression(max_iter=config.PERFORMANCE_CONFIG['max_iterations'], random_state=config.MODEL_CONFIG['random_state'])
        }
        
        self.trained_models = {}
        self.best_model = None
        self.best_model_name = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def train_models(self, features, targets):
        """
        Train all available models on the provided features and targets.
        
        Args:
            features: Feature matrix for training
            targets: Target labels for training
        """
        self.logger.info("Splitting data for training and testing...")
        try:
            from config import config
        except ImportError:
            import sys
            import os
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
            from config import config
        
        self.X_train, self.X_test, y_train, y_test = train_test_split(
            features, targets, test_size=config.MODEL_CONFIG['test_size'], random_state=config.MODEL_CONFIG['random_state'], stratify=targets
        )
        
        self.logger.info(f"Training set shape: {self.X_train.shape}")
        self.logger.info(f"Test set shape: {self.X_test.shape}")
        
        # Store the test labels
        self.y_train = y_train
        self.y_test = y_test
        
        self.logger.info("Training models...")
        for name, model in self.models.items():
            self.logger.info(f"Training {name}...")
            try:
                model.fit(self.X_train, self.y_train)
                self.trained_models[name] = model
                self.logger.info(f"{name} trained successfully")
            except Exception as e:
                self.logger.error(f"Error training {name}: {str(e)}")
        
        # Select best model based on test accuracy
        self._select_best_model()
    
    def _select_best_model(self):
        """
        Select the best performing model based on test accuracy.
        """
        if not self.trained_models:
            self.logger.warning("No models trained, cannot select best model")
            return
        
        best_accuracy = 0
        for name, model in self.trained_models.items():
            y_pred = model.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, y_pred)
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                self.best_model = model
                self.best_model_name = name
        
        self.logger.info(f"Best model selected: {self.best_model_name} with accuracy: {best_accuracy:.4f}")
    
    def evaluate_models(self, features=None, targets=None) -> Dict[str, float]:
        """
        Evaluate all trained models and return performance metrics.
        
        Args:
            features: Features to evaluate on (defaults to test set if None)
            targets: Targets to evaluate on (defaults to test set if None)
            
        Returns:
            Dictionary with model names and their accuracy scores
        """
        eval_features = features if features is not None else self.X_test
        eval_targets = targets if targets is not None else self.y_test
        
        results = {}
        
        for name, model in self.trained_models.items():
            try:
                # Predictions
                y_pred = model.predict(eval_features)
                
                # Accuracy score
                accuracy = accuracy_score(eval_targets, y_pred)
                results[name] = accuracy
                
                # Detailed classification report for the best model
                if name == self.best_model_name:
                    self.logger.info(f"\nDetailed classification report for {name}:")
                    self.logger.info(classification_report(eval_targets, y_pred))
                    
            except Exception as e:
                self.logger.error(f"Error evaluating {name}: {str(e)}")
                results[name] = 0.0
        
        return results
    
    def predict_single(self, features) -> Dict[str, Any]:
        """
        Predict category for a single candidate profile.
        
        Args:
            features: Vectorized features for a single candidate
            
        Returns:
            Dictionary with prediction and confidence score
        """
        if self.best_model is None:
            raise ValueError("Models must be trained before making predictions")
        
        # Get prediction
        prediction = self.best_model.predict(features)[0]
        
        # Get prediction probabilities if available
        if hasattr(self.best_model, 'predict_proba'):
            probabilities = self.best_model.predict_proba(features)[0]
            max_prob = np.max(probabilities)
        else:
            # If no probability method, return a dummy confidence
            max_prob = 0.8  # Default confidence
        
        return {
            'category': prediction,
            'confidence': max_prob
        }
    
    def get_feature_importance(self, model_name: str = None):
        """
        Get feature importance from the specified model.
        
        Args:
            model_name: Name of the model to get importance from (default: best model)
            
        Returns:
            Feature importance array or None if not available
        """
        model_key = model_name or self.best_model_name
        
        if model_key not in self.trained_models:
            return None
        
        model = self.trained_models[model_key]
        
        if hasattr(model, 'feature_importances_'):
            return model.feature_importances_
        elif hasattr(model, 'coef_'):
            # For linear models, return absolute coefficients
            if len(model.coef_.shape) > 1:
                # Multiclass - return mean absolute coefficient
                return np.mean(np.abs(model.coef_), axis=0)
            else:
                return np.abs(model.coef_[0])
        else:
            return None
    
    def save_model(self, filepath: str):
        """
        Save the trained models to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.trained_models:
            raise ValueError("No models to save. Train models first.")
        
        model_data = {
            'models': self.trained_models,
            'best_model_name': self.best_model_name,
            'best_model': self.best_model
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        self.logger.info(f"Models saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load trained models from disk.
        
        Args:
            filepath: Path to load the model from
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.trained_models = model_data['models']
        self.best_model_name = model_data['best_model_name']
        self.best_model = model_data['best_model']
        
        self.logger.info(f"Models loaded from {filepath}")
    
    def cross_validate_model(self, model_name: str, features, targets, cv_folds: int = 5) -> List[float]:
        """
        Perform cross-validation on a specific model.
        
        Args:
            model_name: Name of the model to validate
            features: Features for cross-validation
            targets: Targets for cross-validation
            cv_folds: Number of cross-validation folds
            
        Returns:
            List of cross-validation scores
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not available")
        
        model = self.models[model_name]
        scores = cross_val_score(model, features, targets, cv=cv_folds)
        
        self.logger.info(f"Cross-validation scores for {model_name}: {scores}")
        self.logger.info(f"Mean CV score: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return scores.tolist()
"""
Candidate Qualification Analyzer
Main application module for automated resume screening and candidate qualification assessment.
"""

import os
import sys
import logging
from typing import Dict, List, Optional, Tuple
import pandas as pd

from ..config import config

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__)))

from models.resume_classifier import ResumeClassifier
from utils.text_processor import TextProcessor
from data.dataloader import DataLoader
from visualization.plots import Visualizer


class CandidateQualificationAnalyzer:
    """
    Main class for candidate qualification analysis and resume screening.
    Provides functionality for loading, processing, and classifying candidate profiles.
    """
    
    def __init__(self, dataset_path: str = None):
        """
        Initialize the analyzer with optional dataset path.
        
        Args:
            dataset_path: Path to the candidate profiles dataset
        """
        self.dataset_path = dataset_path or config.DATASET_PATH
        self.data_loader = DataLoader(self.dataset_path)
        self.text_processor = TextProcessor()
        self.classifier = ResumeClassifier()
        self.visualizer = Visualizer()
        
        self.candidate_data_frame = None
        self.processed_features = None
        self.target_labels = None
        
    def load_and_process_data(self) -> bool:
        """
        Load the dataset and process it for analysis.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info("Loading candidate profile data...")
            self.candidate_data_frame = self.data_loader.load_data()
            
            logger.info("Processing text data...")
            self.candidate_data_frame['sanitized_profile'] = self.candidate_data_frame['Resume'].apply(
                lambda x: self.text_processor.sanitize_candidate_profile(x)
            )
            
            logger.info(f"Data loaded successfully. Shape: {self.candidate_data_frame.shape}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading or processing data: {str(e)}")
            return False
    
    def train_models(self):
        """
        Train the classification models on the processed data.
        """
        if self.candidate_data_frame is None:
            raise ValueError("Data must be loaded before training models")
        
        # Prepare features and targets
        self.processed_features = self.text_processor.vectorize_text(
            self.candidate_data_frame['sanitized_profile']
        )
        self.target_labels = self.candidate_data_frame['Category']
        
        # Train models
        logger.info("Training classification models...")
        self.classifier.train_models(self.processed_features, self.target_labels)
        
        logger.info("Model training completed")
    
    def evaluate_models(self) -> Dict[str, float]:
        """
        Evaluate all trained models and return performance metrics.
        
        Returns:
            Dictionary containing model names and their scores
        """
        if self.processed_features is None or self.target_labels is None:
            raise ValueError("Models must be trained before evaluation")
        
        logger.info("Evaluating model performance...")
        results = self.classifier.evaluate_models(
            self.processed_features, 
            self.target_labels
        )
        
        return results
    
    def analyze_single_candidate(self, resume_text: str) -> Dict:
        """
        Analyze a single candidate profile and return classification results.
        
        Args:
            resume_text: The resume text to analyze
            
        Returns:
            Dictionary containing classification results and confidence scores
        """
        if not hasattr(self.classifier, 'best_model'):
            raise ValueError("Models must be trained before analyzing candidates")
        
        # Process the resume text
        sanitized_text = self.text_processor.sanitize_candidate_profile(resume_text)
        vectorized_text = self.text_processor.vectorize_single_text(sanitized_text)
        
        # Classify the candidate
        classification_result = self.classifier.predict_single(vectorized_text)
        
        return {
            'predicted_category': classification_result['category'],
            'confidence_score': classification_result['confidence'],
            'skills_extracted': self.text_processor.extract_skills(resume_text),
            'overall_score': self.calculate_overall_score(resume_text, classification_result['confidence'])
        }
    
    def calculate_overall_score(self, resume_text: str, confidence: float) -> float:
        """
        Calculate an overall qualification score for the candidate.
        
        Args:
            resume_text: The resume text
            confidence: The model's confidence in the prediction
            
        Returns:
            Overall score (0-100)
        """
        # Simple scoring algorithm - can be enhanced
        word_count = len(resume_text.split())
        length_score = min(100, (word_count / 100) * 100)  # Normalize based on word count
        
        # Combine confidence and length factors
        overall_score = (confidence * 0.7) + (length_score * 0.3)
        return round(overall_score, 2)
    
    def generate_visualizations(self):
        """
        Generate visualizations for the dataset.
        """
        if self.candidate_data_frame is None:
            raise ValueError("Data must be loaded before generating visualizations")
        
        logger.info("Generating data visualizations...")
        
        # Create category distribution plot
        self.visualizer.plot_category_distribution(self.candidate_data_frame)
        
        # Create word cloud
        self.visualizer.generate_word_cloud(self.candidate_data_frame)
    
    def save_trained_model(self, model_path: str = "trained_model.pkl"):
        """
        Save the trained model to disk.
        
        Args:
            model_path: Path to save the model
        """
        self.classifier.save_model(model_path)
        logger.info(f"Model saved to {model_path}")
    
    def load_trained_model(self, model_path: str = "trained_model.pkl"):
        """
        Load a trained model from disk.
        
        Args:
            model_path: Path to load the model from
        """
        self.classifier.load_model(model_path)
        logger.info(f"Model loaded from {model_path}")


def main():
    """
    Main function to demonstrate the candidate qualification analyzer.
    """
    print("Initializing Candidate Qualification Analyzer...")
    
    # Create analyzer instance
    analyzer = CandidateQualificationAnalyzer()
    
    # Load and process data
    if not analyzer.load_and_process_data():
        logger.error("Failed to load data. Exiting.")
        return
    
    # Generate visualizations
    analyzer.generate_visualizations()
    
    # Train models
    analyzer.train_models()
    
    # Evaluate models
    results = analyzer.evaluate_models()
    print("\nModel Performance Results:")
    for model_name, score in results.items():
        print(f"{model_name}: {score:.4f}")
    
    # Example of analyzing a single candidate
    sample_resume = """
    Experienced software engineer with 5 years of experience in Python, Java, and JavaScript.
    Developed multiple web applications and led a team of 3 developers.
    Proficient in Django, React, and AWS cloud services.
    Bachelor's degree in Computer Science.
    """
    
    analysis_result = analyzer.analyze_single_candidate(sample_resume)
    print(f"\nSample Candidate Analysis:")
    print(f"Predicted Category: {analysis_result['predicted_category']}")
    print(f"Confidence Score: {analysis_result['confidence_score']:.2f}")
    print(f"Overall Score: {analysis_result['overall_score']}/100")
    print(f"Skills Extracted: {', '.join(analysis_result['skills_extracted'][:5])}")  # Show first 5 skills


if __name__ == "__main__":
    main()
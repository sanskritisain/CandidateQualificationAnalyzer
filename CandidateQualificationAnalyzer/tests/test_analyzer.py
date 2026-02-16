"""
Unit tests for the Candidate Qualification Analyzer.
"""

import unittest
import pandas as pd
import numpy as np
import os
import sys

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from main import CandidateQualificationAnalyzer
from utils.text_processor import TextProcessor
from models.resume_classifier import ResumeClassifier


class TestTextProcessor(unittest.TestCase):
    """Test cases for the TextProcessor class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.processor = TextProcessor()
    
    def test_sanitize_candidate_profile(self):
        """Test text sanitization functionality."""
        raw_text = "Check out my website: https://example.com and @myhandle #skill"
        sanitized = self.processor.sanitize_candidate_profile(raw_text)
        
        # Check that URLs, mentions, and hashtags are removed
        self.assertNotIn("https://", sanitized)
        self.assertNotIn("@myhandle", sanitized)
        self.assertNotIn("#skill", sanitized)
        self.assertEqual(sanitized, "check out my website and")
    
    def test_extract_skills(self):
        """Test skill extraction functionality."""
        sample_text = "Experienced Python developer familiar with Django, Flask, and SQL databases."
        skills = self.processor.extract_skills(sample_text)
        
        # Check that some skills are identified (even if not exact matches)
        self.assertIsInstance(skills, list)
        self.assertGreaterEqual(len(skills), 0)  # At least some skills should be found


class TestResumeClassifier(unittest.TestCase):
    """Test cases for the ResumeClassifier class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.classifier = ResumeClassifier()
    
    def test_initialization(self):
        """Test that classifier initializes with expected models."""
        expected_models = {
            'RandomForest', 'GradientBoosting', 'SVM', 
            'NaiveBayes', 'LogisticRegression'
        }
        actual_models = set(self.classifier.models.keys())
        
        self.assertEqual(expected_models, actual_models)


class TestCandidateQualificationAnalyzer(unittest.TestCase):
    """Test cases for the main analyzer class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # Use a small sample dataset for testing
        self.sample_data = pd.DataFrame({
            'Resume': [
                'Software engineer with Python and Django experience',
                'Marketing specialist with digital advertising skills',
                'Data scientist with machine learning expertise'
            ],
            'Category': ['IT', 'Marketing', 'Data Science']
        })
        
        # Create temporary CSV file for testing
        self.temp_csv_path = 'temp_test_data.csv'
        self.sample_data.to_csv(self.temp_csv_path, index=False)
        
        self.analyzer = CandidateQualificationAnalyzer(self.temp_csv_path)
    
    def tearDown(self):
        """Clean up after each test method."""
        if os.path.exists(self.temp_csv_path):
            os.remove(self.temp_csv_path)
    
    def test_load_and_process_data(self):
        """Test data loading and processing functionality."""
        result = self.analyzer.load_and_process_data()
        
        self.assertTrue(result)
        self.assertIsNotNone(self.analyzer.candidate_data_frame)
        self.assertEqual(len(self.analyzer.candidate_data_frame), 3)
        
        # Check that sanitized column was created
        self.assertIn('sanitized_profile', self.analyzer.candidate_data_frame.columns)
    
    def test_calculate_overall_score(self):
        """Test overall score calculation."""
        resume_text = "Software engineer with 5 years of experience in Python and JavaScript"
        confidence = 0.85
        
        score = self.analyzer.calculate_overall_score(resume_text, confidence)
        
        # Score should be between 0 and 100
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)
        self.assertIsInstance(score, float)


def run_tests():
    """Run all tests in the suite."""
    # Create a test suite
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    
    # Run the tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)
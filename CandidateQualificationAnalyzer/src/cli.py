"""
Command Line Interface for the Candidate Qualification Analyzer.
"""

import argparse
import sys
import os
from typing import Optional

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__)))

from main import CandidateQualificationAnalyzer


def main():
    """
    Main CLI function for the Candidate Qualification Analyzer.
    """
    parser = argparse.ArgumentParser(
        description="AI-powered system for automated resume screening and candidate qualification assessment"
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to the candidate profiles dataset CSV file"
    )
    
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train the models on the provided dataset"
    )
    
    parser.add_argument(
        "--analyze",
        type=str,
        help="Analyze a single resume text file"
    )
    
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the web application"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        import logging
        logging.basicConfig(level=logging.INFO)
    
    if args.web:
        # Launch web application
        print("Launching web application...")
        print("To run the web app, execute: streamlit run web_app.py")
        return
    
    # Initialize analyzer
    analyzer = CandidateQualificationAnalyzer(args.dataset)
    
    if args.train:
        print("Loading and processing data...")
        if not analyzer.load_and_process_data():
            print("Error: Failed to load and process data")
            return
        
        print("Training models...")
        analyzer.train_models()
        
        print("Evaluating models...")
        results = analyzer.evaluate_models()
        
        print("\nModel Performance Results:")
        for model_name, score in results.items():
            print(f"{model_name}: {score:.4f}")
    
    if args.analyze:
        if not args.train and not any(analyzer.trained_models):
            print("Error: Models must be trained before analysis. Use --train flag.")
            return
        
        # Read resume from file
        try:
            with open(args.analyze, 'r', encoding='utf-8') as f:
                resume_text = f.read()
        except FileNotFoundError:
            print(f"Error: Resume file '{args.analyze}' not found")
            return
        
        print("Analyzing candidate profile...")
        analysis_result = analyzer.analyze_single_candidate(resume_text)
        
        print(f"\nAnalysis Results:")
        print(f"Predicted Category: {analysis_result['predicted_category']}")
        print(f"Confidence Score: {analysis_result['confidence_score']:.2f}")
        print(f"Overall Score: {analysis_result['overall_score']}/100")
        
        if analysis_result['skills_extracted']:
            print(f"Skills Identified: {', '.join(analysis_result['skills_extracted'][:10])}")


if __name__ == "__main__":
    main()
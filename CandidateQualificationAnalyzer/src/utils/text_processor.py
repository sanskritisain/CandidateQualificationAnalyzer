"""
Text processing utilities for the Candidate Qualification Analyzer.
Handles text sanitization, vectorization, and NLP operations.
"""

import re
import string
import nltk
import spacy
import numpy as np
from typing import List, Union
from sklearn.feature_extraction.text import TfidfVectorizer
import logging

# Download required NLTK data
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass  # Handle offline environments

# Load spaCy model (fallback if not available)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    nlp = None
    print("spaCy English model not found. Install with: python -m spacy download en_core_web_sm")


class TextProcessor:
    """
    Handles text processing operations including sanitization, vectorization, and feature extraction.
    """
    
    def __init__(self):
        """
        Initialize the text processor with required components.
        """
        self.logger = logging.getLogger(__name__)
        
        # Initialize stop words
        try:
            from nltk.corpus import stopwords
            self.stop_words = set(stopwords.words('english') + ['``', "''"])
        except LookupError:
            self.stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
            self.logger.warning("NLTK stopwords not available, using basic stop words")
        
        # Import config at module level
        try:
            from config import config
        except ImportError:
            # Fallback to direct import if running from different context
            import sys
            import os
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
            from config import config
        
        # Initialize TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            stop_words='english',
            max_features=config.MODEL_CONFIG['vectorizer_max_features'],
            ngram_range=config.MODEL_CONFIG['vectorizer_ngram_range']  # Include bigrams for better context
        )
        
    def sanitize_candidate_profile(self, profile_text: str) -> str:
        """
        Clean and sanitize candidate profile text by removing noise and standardizing format.
        
        Args:
            profile_text: Raw candidate profile text
            
        Returns:
            Sanitized text ready for processing
        """
        if not isinstance(profile_text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+\s*', ' ', profile_text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\S+', ' ', text)  # Remove mentions
        text = re.sub(r'#\S+', ' ', text)  # Remove hashtags
        
        # Remove special characters and punctuation
        text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)
        
        # Remove non-ASCII characters
        text = re.sub(r'[^\x00-\x7f]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text.lower()
    
    def vectorize_text(self, text_series) -> object:
        """
        Convert text series to TF-IDF vectors.
        
        Args:
            text_series: Pandas Series or list of text documents
            
        Returns:
            TF-IDF matrix representation of the text
        """
        self.logger.info("Vectorizing text data...")
        text_list = [str(text) for text in text_series]  # Ensure all texts are strings
        tfidf_matrix = self.tfidf_vectorizer.fit(text_list)
        tfidf_matrix = self.tfidf_vectorizer.transform(text_list)
        self.logger.info(f"Text vectorized. Shape: {tfidf_matrix.shape}")
        return tfidf_matrix
    
    def vectorize_single_text(self, text: str) -> object:
        """
        Vectorize a single text document using the fitted vectorizer.
        
        Args:
            text: Single text document to vectorize
            
        Returns:
            TF-IDF vector representation of the text
        """
        if not hasattr(self, 'tfidf_vectorizer') or not hasattr(self.tfidf_vectorizer, 'vocabulary_'):
            raise ValueError("Vectorizer must be fitted before transforming single text")
        
        # Ensure text is a list for compatibility
        text_list = [str(text)]
        tfidf_vector = self.tfidf_vectorizer.transform(text_list)
        return tfidf_vector
    
    def extract_skills(self, text: str) -> List[str]:
        """
        Extract potential skills from the text using NLP techniques.
        
        Args:
            text: Text to extract skills from
            
        Returns:
            List of potential skills identified in the text
        """
        if nlp is None:
            # Fallback to simple keyword matching if spaCy is not available
            skill_keywords = [
                'python', 'java', 'javascript', 'react', 'angular', 'node.js', 'sql', 'mysql', 'mongodb',
                'machine learning', 'data science', 'ai', 'artificial intelligence', 'deep learning',
                'tensorflow', 'pytorch', 'aws', 'azure', 'docker', 'kubernetes', 'git', 'linux',
                'html', 'css', 'php', 'c++', 'c#', 'ruby', 'swift', 'kotlin', 'spring', 'django',
                'flask', 'rest api', 'api', 'database', 'frontend', 'backend', 'full stack',
                'project management', 'leadership', 'communication', 'teamwork', 'problem solving'
            ]
            
            text_lower = text.lower()
            found_skills = []
            for skill in skill_keywords:
                if skill in text_lower:
                    found_skills.append(skill.title())
            
            return list(set(found_skills))  # Return unique skills
        
        # Use spaCy for more sophisticated skill extraction
        doc = nlp(text)
        
        # Extract noun phrases and named entities that could be skills
        potential_skills = []
        
        # Look for compound nouns and proper nouns that might be technologies
        for chunk in doc.noun_chunks:
            if len(chunk.text.split()) <= 4:  # Reasonable length for a skill
                potential_skills.append(chunk.text.strip())
        
        # Look for entities that might be skills
        for ent in doc.ents:
            if ent.label_ in ['ORG', 'PRODUCT', 'WORK_OF_ART']:
                potential_skills.append(ent.text.strip())
        
        # Filter for common skill-related terms
        skill_indicators = ['programming', 'language', 'framework', 'library', 'tool', 'technology']
        filtered_skills = []
        
        for skill in potential_skills:
            skill_lower = skill.lower()
            if any(indicator in skill_lower for indicator in skill_indicators) or len(skill) > 2:
                filtered_skills.append(skill.title())
        
        return list(set(filtered_skills))
    
    def preprocess_for_nlp(self, text: str) -> str:
        """
        Preprocess text for advanced NLP operations.
        
        Args:
            text: Text to preprocess
            
        Returns:
            Preprocessed text ready for NLP analysis
        """
        # Sanitize the text first
        cleaned_text = self.sanitize_candidate_profile(text)
        
        # Additional preprocessing for NLP
        if nlp:
            doc = nlp(cleaned_text)
            # Remove stop words and punctuation, keep only alpha tokens
            tokens = [token.lemma_.lower() for token in doc 
                     if not token.is_stop and not token.is_punct and token.is_alpha and len(token.text) > 2]
            return ' '.join(tokens)
        else:
            # Basic preprocessing without spaCy
            words = cleaned_text.split()
            filtered_words = [word for word in words 
                            if word not in self.stop_words and word not in string.punctuation and len(word) > 2]
            return ' '.join(filtered_words)
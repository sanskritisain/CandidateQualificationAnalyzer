"""
Streamlit web application for the Candidate Qualification Analyzer.
Provides a user-friendly interface for resume screening and analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.main import CandidateQualificationAnalyzer
from src.utils.text_processor import TextProcessor


def main():
    """
    Main function for the Streamlit web application.
    """
    # Set page configuration
    st.set_page_config(
        page_title="Candidate Qualification Analyzer",
        page_icon="📋",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">📋 Candidate Qualification Analyzer</h1>', unsafe_allow_html=True)
    st.markdown("""
    <p style='text-align: center; font-size: 1.1rem;'>
    Advanced AI-powered system for automated resume screening and candidate qualification assessment.
    </p>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = None
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Dataset upload option
        uploaded_file = st.file_uploader(
            "Upload Candidate Dataset (CSV)",
            type=['csv'],
            help="Upload a CSV file with 'Resume' and 'Category' columns"
        )
        
        # Training section
        st.subheader("Model Training")
        if st.button("Load & Train Models", disabled=st.session_state.model_trained):
            with st.spinner("Loading and training models..."):
                try:
                    # Initialize analyzer with uploaded file or default
                    if uploaded_file is not None:
                        # Save uploaded file temporarily
                        dataset_path = "temp_dataset.csv"
                        with open(dataset_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        analyzer = CandidateQualificationAnalyzer(dataset_path)
                    else:
                        analyzer = CandidateQualificationAnalyzer()  # Use default
                    
                    # Load and process data
                    if analyzer.load_and_process_data():
                        # Train models
                        analyzer.train_models()
                        
                        # Store in session state
                        st.session_state.analyzer = analyzer
                        st.session_state.model_trained = True
                        
                        st.success("Models trained successfully!")
                    else:
                        st.error("Failed to load and process data")
                        
                except Exception as e:
                    st.error(f"Error during training: {str(e)}")
        
        if st.session_state.model_trained:
            st.success("✅ Models are ready for analysis")
        else:
            st.warning("⚠️ Models need to be trained first")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">🔍 Analyze Individual Resume</h2>', unsafe_allow_html=True)
        
        # Text area for resume input
        resume_input = st.text_area(
            "Paste candidate resume text:",
            height=300,
            placeholder="Paste the candidate's resume here..."
        )
        
        if st.button("Analyze Resume", disabled=not st.session_state.model_trained or not resume_input.strip()):
            with st.spinner("Analyzing candidate profile..."):
                try:
                    analysis_result = st.session_state.analyzer.analyze_single_candidate(resume_input)
                    
                    # Display results
                    st.success(f"Predicted Category: **{analysis_result['predicted_category']}**")
                    
                    # Metrics
                    col1_1, col1_2 = st.columns(2)
                    with col1_1:
                        st.metric("Confidence Score", f"{analysis_result['confidence_score']:.2f}")
                    with col1_2:
                        st.metric("Overall Score", f"{analysis_result['overall_score']}/100")
                    
                    # Skills extracted
                    if analysis_result['skills_extracted']:
                        st.subheader("Skills Identified:")
                        skills_str = ", ".join(analysis_result['skills_extracted'][:10])  # Show first 10
                        st.write(skills_str)
                    else:
                        st.info("No specific skills identified")
                        
                except Exception as e:
                    st.error(f"Error analyzing resume: {str(e)}")
    
    with col2:
        st.markdown('<h2 class="sub-header">📊 Model Performance</h2>', unsafe_allow_html=True)
        
        if st.session_state.model_trained:
            with st.spinner("Evaluating models..."):
                try:
                    # Get model performance
                    results = st.session_state.analyzer.evaluate_models()
                    
                    # Display performance table
                    perf_df = pd.DataFrame(list(results.items()), columns=['Model', 'Accuracy'])
                    perf_df = perf_df.sort_values('Accuracy', ascending=False)
                    
                    st.dataframe(perf_df, use_container_width=True)
                    
                    # Show best model
                    best_model = perf_df.iloc[0]['Model']
                    best_score = perf_df.iloc[0]['Accuracy']
                    st.success(f"🏆 Best Model: **{best_model}** with accuracy **{best_score:.4f}**")
                    
                except Exception as e:
                    st.error(f"Error evaluating models: {str(e)}")
        else:
            st.info("Train models to see performance metrics")
    
    # Batch processing section
    st.markdown('<h2 class="sub-header">📁 Batch Resume Processing</h2>', unsafe_allow_html=True)
    
    batch_upload = st.file_uploader(
        "Upload resumes for batch processing (TXT files)",
        type=['txt'],
        accept_multiple_files=True,
        help="Upload multiple text files containing resumes"
    )
    
    if batch_upload and st.session_state.model_trained:
        if st.button("Process Batch Resumes"):
            with st.spinner("Processing batch resumes..."):
                results = []
                for uploaded_resume in batch_upload:
                    try:
                        # Read resume text
                        resume_text = uploaded_resume.getvalue().decode("utf-8")
                        
                        # Analyze resume
                        analysis = st.session_state.analyzer.analyze_single_candidate(resume_text)
                        
                        # Add to results
                        results.append({
                            'File': uploaded_resume.name,
                            'Category': analysis['predicted_category'],
                            'Confidence': analysis['confidence_score'],
                            'Score': analysis['overall_score']
                        })
                    except Exception as e:
                        results.append({
                            'File': uploaded_resume.name,
                            'Category': 'Error',
                            'Confidence': 0.0,
                            'Score': 0.0,
                            'Error': str(e)
                        })
                
                # Display results
                if results:
                    results_df = pd.DataFrame(results)
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Option to download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="batch_analysis_results.csv",
                        mime="text/csv"
                    )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
    <p>Candidate Qualification Analyzer v1.0 | Powered by Machine Learning</p>
    <p>Upload a dataset and train models to start analyzing candidate profiles</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
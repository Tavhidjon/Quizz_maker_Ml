#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Flask web application for the Book Quiz Generator.
This provides a simple web interface for uploading books and generating quizzes.
"""

import os
import json
import tempfile
import logging
from flask import Flask, request, render_template, jsonify, send_file, Response

# Add the src directory to the Python path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.book_processor import BookProcessor
from src.core.quiz_generator import QuizGenerator
from src.core.book_analyzer import BookAnalyzer
from src.core.ml_manager import MLModelManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Create Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload size
app.config['UPLOAD_FOLDER'] = tempfile.mkdtemp()

# Initialize ML Model Manager
ml_manager = MLModelManager()

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle book file uploads."""
    if 'book' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['book']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file:
        # Save uploaded file to temporary location
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)
        
        return jsonify({'file_path': file_path, 'filename': file.filename}), 200
    
    return jsonify({'error': 'File upload failed'}), 400

@app.route('/generate_quiz', methods=['POST'])
def generate_quiz():
    """Generate a quiz from an uploaded book."""
    # Check if the file_path is valid
    file_path = request.form.get('file_path')
    if not file_path or not os.path.exists(file_path):
        return jsonify({'error': 'Invalid file path'}), 400
    
    # Get parameters
    quiz_count = int(request.form.get('quiz_count', 10))
    difficulty = request.form.get('difficulty', 'medium')
    
    try:
        # Process the book
        logger.info(f"Processing book: {file_path}")
        book_processor = BookProcessor(file_path)
        
        try:
            book_content = book_processor.extract_content()
            
            # Check if we have enough content to work with
            if not book_content or len(book_content.strip()) < 500:  # Arbitrary minimum content length
                logger.warning("Not enough content was extracted from the book")
                return jsonify({
                    'quiz': [],
                    'quiz_file': None,
                    'question_count': 0,
                    'warning': 'Not enough text content could be extracted from the book. It may be scanned, image-based, or have content protection.'
                }), 200
        except Exception as e:
            logger.error(f"Error extracting content from book: {e}")
            return jsonify({
                'quiz': [],
                'quiz_file': None,
                'question_count': 0,
                'error': f"Failed to extract content from book: {str(e)}"
            }), 200  # Return 200 with error message instead of 500 for better UX
        
        # Generate the quiz
        logger.info(f"Generating quiz with {quiz_count} questions at {difficulty} difficulty")
        quiz_generator = QuizGenerator(ml_manager)
        quiz = quiz_generator.generate_questions(
            content=book_content,
            count=quiz_count,
            difficulty=difficulty
        )
        
        # Save the quiz to a temporary file
        temp_quiz_file = None
        if quiz:
            temp_quiz_file = os.path.join(app.config['UPLOAD_FOLDER'], 'quiz.json')
            with open(temp_quiz_file, 'w', encoding='utf-8') as f:
                json.dump(quiz, f, indent=2, ensure_ascii=False)
                logger.info(f"Quiz saved to {temp_quiz_file}")
        else:
            logger.warning("No quiz questions were generated")
        
        return jsonify({
            'quiz': quiz,
            'quiz_file': temp_quiz_file,
            'question_count': len(quiz)
        }), 200
        
    except Exception as e:
        logger.error(f"Error generating quiz: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/analyze_book', methods=['POST'])
def analyze_book():
    """Analyze a book and provide insights."""
    # Check if the file_path is valid
    file_path = request.form.get('file_path')
    if not file_path or not os.path.exists(file_path):
        return jsonify({'error': 'Invalid file path'}), 400
    
    try:
        # Process the book
        logger.info(f"Processing book for analysis: {file_path}")
        book_processor = BookProcessor(file_path)
        book_content = book_processor.extract_content()
        
        # Analyze the book
        logger.info("Analyzing book content")
        book_analyzer = BookAnalyzer(ml_manager)
        analysis = book_analyzer.analyze_book(book_content)
        
        # Generate opinion if requested
        if request.form.get('include_opinion') == 'true':
            logger.info("Generating book opinion")
            opinion = book_analyzer.generate_book_opinion(book_content)
            analysis['opinion'] = opinion
        
        return jsonify(analysis), 200
        
    except Exception as e:
        logger.error(f"Error analyzing book: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/download_quiz/<filename>', methods=['GET'])
def download_quiz(filename):
    """Download the generated quiz file."""
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    else:
        return jsonify({'error': 'File not found'}), 404

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({'status': 'ok'}), 200

def run_app(debug=True, port=5000):
    """Run the Flask application."""
    # Create templates directory if it doesn't exist
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    os.makedirs(templates_dir, exist_ok=True)
    
    # Create static directory if it doesn't exist
    static_dir = os.path.join(os.path.dirname(__file__), 'static')
    os.makedirs(static_dir, exist_ok=True)
    
    # Run the app
    app.run(debug=debug, host='0.0.0.0', port=port)

if __name__ == '__main__':
    run_app()

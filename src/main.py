#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Main script for the Book Quiz Generator application.
This script serves as the entry point and coordinates the application flow.
"""

import os
import argparse
import sys
import logging
from datetime import datetime

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.book_processor import BookProcessor
from src.core.quiz_generator import QuizGenerator
from src.core.book_analyzer import BookAnalyzer
from src.core.ml_manager import MLModelManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Generate quizzes from books using CoreML.")
    
    parser.add_argument(
        "--book", "-b", 
        required=True,
        help="Path to the book file (PDF, EPUB, or TXT format)"
    )
    
    parser.add_argument(
        "--output", "-o", 
        default="quiz.json",
        help="Output file to save the generated quiz (default: quiz.json)"
    )
    
    parser.add_argument(
        "--quiz-count", "-n", 
        type=int, 
        default=10,
        help="Number of questions to generate (default: 10)"
    )
    
    parser.add_argument(
        "--difficulty", "-d", 
        choices=["easy", "medium", "hard"], 
        default="medium",
        help="Difficulty level of questions (default: medium)"
    )
    
    parser.add_argument(
        "--analyze", "-a", 
        action="store_true",
        help="Generate a book analysis report"
    )
    
    return parser.parse_args()


def main():
    """Main function to run the book quiz generator."""
    # Parse command-line arguments
    args = parse_arguments()
    
    try:
        # Initialize components
        logger.info(f"Initializing book processor for {args.book}")
        book_processor = BookProcessor(args.book)
        
        # Process the book content
        book_content = book_processor.extract_content()
        
        # Initialize the ML model manager
        model_manager = MLModelManager()
        
        # Generate quizzes based on the book content
        logger.info(f"Generating {args.quiz_count} quiz questions at {args.difficulty} difficulty")
        quiz_generator = QuizGenerator(model_manager)
        quiz = quiz_generator.generate_questions(
            content=book_content,
            count=args.quiz_count,
            difficulty=args.difficulty
        )
        
        # Save the quiz to the output file
        quiz_generator.save_quiz(quiz, args.output)
        logger.info(f"Quiz saved to {args.output}")
        
        # If requested, generate a book analysis
        if args.analyze:
            logger.info("Generating book analysis")
            analyzer = BookAnalyzer(model_manager)
            analysis = analyzer.analyze_book(book_content)
            analysis_output = f"{os.path.splitext(args.output)[0]}_analysis.json"
            analyzer.save_analysis(analysis, analysis_output)
            logger.info(f"Book analysis saved to {analysis_output}")
            
        logger.info("Process completed successfully")
        
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

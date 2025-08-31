#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
BookProcessor module for extracting and processing content from books.
Supports multiple formats like PDF, EPUB, and TXT.
"""

import os
import re
import logging
import PyPDF2
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

class BookProcessor:
    """Class to process and extract content from various book formats."""
    
    def __init__(self, book_path):
        """
        Initialize the BookProcessor with the path to a book.
        
        Args:
            book_path (str): Path to the book file.
        """
        self.book_path = book_path
        self.file_extension = os.path.splitext(book_path)[1].lower()
        
        if not os.path.exists(book_path):
            raise FileNotFoundError(f"Book file not found: {book_path}")
        
        logger.info(f"Initialized BookProcessor for {book_path}")
    def extract_content(self):
        """
        Extract the content from the book based on its format.
        
        Returns:
            str: The extracted text content from the book.
        """
        if self.file_extension == '.pdf':
            return self._extract_from_pdf()
        elif self.file_extension == '.epub':
            return self._extract_from_epub()
        elif self.file_extension == '.txt':
            return self._extract_from_txt()
        else:
            raise ValueError(f"Unsupported file format: {self.file_extension}")
    
    def _extract_from_pdf(self):
        """Extract text from a PDF file."""
        logger.info("Extracting content from PDF file")
        text = ""
        
        try:
            with open(self.book_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                num_pages = len(pdf_reader.pages)
                
                if pdf_reader.is_encrypted:
                    logger.error("PDF is encrypted and cannot be processed")
                    raise ValueError("PDF is encrypted")
                
                logger.info(f"PDF has {num_pages} pages")
                page_count_with_text = 0
                
                for page_num in range(num_pages):
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    
                    if page_text:
                        text += page_text + "\n"
                        page_count_with_text += 1
                    
                    # Log progress periodically
                    if (page_num + 1) % 50 == 0 or page_num + 1 == num_pages:
                        logger.info(f"Processed {page_num + 1}/{num_pages} pages")
                
                # Check if we extracted a reasonable amount of text
                if page_count_with_text == 0:
                    logger.warning("No text could be extracted from the PDF. It may be image-based or scanned.")
                    return ""
                
                logger.info(f"Successfully extracted text from {page_count_with_text}/{num_pages} pages")
        
        except Exception as e:
            logger.error(f"Error extracting content from PDF: {e}")
            raise
        
        cleaned_text = self._clean_text(text)
        
        # Validate that we have enough content
        if len(cleaned_text.split()) < 100:  # Require at least 100 words
            logger.warning(f"Extracted text is too short ({len(cleaned_text.split())} words)")
            raise ValueError(f"Not enough text could be extracted from the PDF. It may be scanned or have content protection.")
        
        return cleaned_text
    
    def _extract_from_epub(self):
        """Extract text from an EPUB file."""
        logger.info("Extracting content from EPUB file")
        text = ""
        
        try:
            book = epub.read_epub(self.book_path)
            
            for item in book.get_items():
                if item.get_type() == ebooklib.ITEM_DOCUMENT:
                    content = item.get_content()
                    soup = BeautifulSoup(content, 'html.parser')
                    text += soup.get_text() + "\n"
        
        except Exception as e:
            logger.error(f"Error extracting content from EPUB: {e}")
            raise
        
        return self._clean_text(text)
    
    def _extract_from_txt(self):
        """Extract text from a plain text file."""
        logger.info("Extracting content from text file")
        
        try:
            with open(self.book_path, 'r', encoding='utf-8') as file:
                text = file.read()
        except UnicodeDecodeError:
            # Try with a different encoding if utf-8 fails
            with open(self.book_path, 'r', encoding='latin-1') as file:
                text = file.read()
        except Exception as e:
            logger.error(f"Error extracting content from text file: {e}")
            raise
        
        return self._clean_text(text)
    
    def _clean_text(self, text):
        """
        Clean and normalize the extracted text.
        
        Args:
            text (str): The raw extracted text.
            
        Returns:
            str: The cleaned and normalized text.
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers and headers/footers (simple heuristic)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        # Normalize newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()

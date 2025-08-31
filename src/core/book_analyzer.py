#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
BookAnalyzer module for providing insights and analysis about books.
Uses NLP techniques to analyze themes, sentiment, and other characteristics.
"""

import logging
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.probability import FreqDist
from nltk.sentiment import SentimentIntensityAnalyzer
from collections import Counter

# Import zipfile for handling BadZipFile exceptions
import zipfile

# Download necessary NLTK resources
def ensure_nltk_resource(resource_path, package_name):
    try:
        nltk.data.find(resource_path)
    except (LookupError, zipfile.BadZipFile):
        print(f"Downloading NLTK resource: {package_name}")
        nltk.download(package_name)

# Ensure all required NLTK resources are available
ensure_nltk_resource("tokenizers/punkt", "punkt")
ensure_nltk_resource("corpora/stopwords", "stopwords")
ensure_nltk_resource("sentiment/vader_lexicon", "vader_lexicon")

logger = logging.getLogger(__name__)

class BookAnalyzer:
    """Class to analyze book content and provide insights."""
    
    def __init__(self, ml_manager=None):
        """
        Initialize the BookAnalyzer.
        
        Args:
            ml_manager: An optional ML model manager for advanced analysis.
        """
        self.ml_manager = ml_manager
        self.stop_words = set(stopwords.words("english"))
        
        try:
            self.sentiment_analyzer = SentimentIntensityAnalyzer()
        except Exception as e:
            logger.warning(f"Failed to initialize sentiment analyzer: {e}")
            self.sentiment_analyzer = None
        
        logger.info("BookAnalyzer initialized")
    
    def analyze_book(self, content):
        """
        Analyze the book content and provide insights.
        
        Args:
            content (str): The text content of the book.
            
        Returns:
            dict: A dictionary containing various analysis results.
        """
        if not content:
            logger.error("No content provided for analysis")
            return {}
        
        logger.info("Starting book analysis")
        
        # Use ML manager if available
        try:
            if self.ml_manager and hasattr(self.ml_manager, "analyze_text"):
                logger.info("Using ML model for book analysis")
                ml_analysis = self.ml_manager.analyze_text(content)
            else:
                ml_analysis = {}
        except Exception as e:
            logger.error(f"Error using ML model for analysis: {e}")
            ml_analysis = {}
        
        try:
            # Basic text statistics
            try:
                word_count = len(word_tokenize(content))
                sentence_count = len(sent_tokenize(content))
            except Exception as e:
                logger.warning(f"Error tokenizing text: {e}")
                word_count = len(content.split())
                sentence_count = len([s for s in content.split(".") if s.strip()])
                
            # Calculate reading difficulty metrics
            readability_metrics = self._calculate_readability_metrics(content)
            
            # Perform content analysis
            key_topics = self._extract_key_topics(content)
            sentiment_analysis = self._analyze_sentiment(content)
            named_entities = self._extract_named_entities(content)
        except Exception as e:
            logger.error(f"Error in content analysis: {e}")
            # Provide default values if analysis fails
            word_count = len(content.split())
            sentence_count = len(content.split("."))
            readability_metrics = {"reading_level": "Unknown", "flesch_reading_ease": 50, 
                                 "avg_sentence_length": 20.0, "avg_syllables_per_word": 1.5}
            key_topics = []
            sentiment_analysis = {"overall": "neutral", "score": 0, 
                                "distribution": {"positive": 33.3, "neutral": 33.3, "negative": 33.3}}
            named_entities = []
        
        analysis_results = {
            "text_statistics": {
                "word_count": word_count,
                "sentence_count": sentence_count,
                "average_sentence_length": word_count / sentence_count if sentence_count else 0
            },
            "readability": readability_metrics,
            "content_analysis": {
                "key_topics": key_topics,
                "sentiment": sentiment_analysis,
                "named_entities": named_entities
            }
        }
        
        # Merge ML analysis results if available
        if ml_analysis:
            analysis_results["ml_analysis"] = ml_analysis
        
        logger.info("Book analysis completed")
        return analysis_results
    
    def _calculate_readability_metrics(self, text):
        """Calculate readability metrics for the text."""
        try:
            sentences = sent_tokenize(text)
        except Exception as e:
            logger.warning(f"Error using sent_tokenize: {e}")
            # Fallback to simple sentence splitting
            sentences = [s.strip() for s in text.split(".") if s.strip()]
        
        try:
            words = word_tokenize(text)
        except Exception as e:
            logger.warning(f"Error using word_tokenize: {e}")
            # Fallback to simple word splitting
            words = text.split()
        
        # Count syllables (approximation)
        syllable_count = 0
        for word in words:
            syllable_count += self._count_syllables(word)
        
        # Calculate Flesch Reading Ease
        try:
            avg_sentence_length = len(words) / len(sentences)
            avg_syllables_per_word = syllable_count / len(words)
            flesch_reading_ease = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
        except ZeroDivisionError:
            flesch_reading_ease = 0
        
        # Determine reading level
        if flesch_reading_ease >= 90:
            reading_level = "Very Easy"
        elif flesch_reading_ease >= 80:
            reading_level = "Easy"
        elif flesch_reading_ease >= 70:
            reading_level = "Fairly Easy"
        elif flesch_reading_ease >= 60:
            reading_level = "Standard"
        elif flesch_reading_ease >= 50:
            reading_level = "Fairly Difficult"
        elif flesch_reading_ease >= 30:
            reading_level = "Difficult"
        else:
            reading_level = "Very Difficult"
        
        return {
            "flesch_reading_ease": round(flesch_reading_ease, 2),
            "reading_level": reading_level,
            "avg_sentence_length": round(len(words) / len(sentences), 2) if len(sentences) else 0,
            "avg_syllables_per_word": round(syllable_count / len(words), 2) if len(words) else 0
        }
    
    def _count_syllables(self, word):
        """Count the approximate number of syllables in a word."""
        word = word.lower()
        
        # Exception cases
        if len(word) <= 3:
            return 1
        
        # Count vowel groups
        vowels = "aeiouy"
        count = 0
        prev_is_vowel = False
        
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_is_vowel:
                count += 1
            prev_is_vowel = is_vowel
        
        # Adjust count for common patterns
        if word.endswith("e"):
            count -= 1
        if word.endswith("le") and len(word) > 2 and word[-3] not in vowels:
            count += 1
        if count == 0:
            count = 1
        
        return count
    
    def _extract_key_topics(self, text):
        """Extract key topics from the text."""
        try:
            words = word_tokenize(text.lower())
            
            # Remove stopwords and punctuation
            filtered_words = [word for word in words if word.isalnum() and word not in self.stop_words]
            
            # Get word frequency distribution
            fdist = FreqDist(filtered_words)
            
            # Extract top words
            top_words = fdist.most_common(20)
            
            # Group related words (simple approach)
            topics = {}
            
            for word, freq in top_words:
                # Skip very short words
                if len(word) < 4:
                    continue
                    
                found_group = False
                
                # Check if the word fits into an existing topic group
                for topic_name, topic_words in topics.items():
                    # Simple check: if the word starts with the same 4 letters as the topic name
                    if word.startswith(topic_name[:min(4, len(topic_name))]) or \
                       topic_name.startswith(word[:min(4, len(word))]):
                        topic_words["words"].append(word)
                        topic_words["frequency"] += freq
                        found_group = True
                        break
                
                if not found_group:
                    topics[word] = {"words": [word], "frequency": freq}
            
            # Convert to list and sort by frequency
            topic_list = [
                {
                    "name": self._get_topic_name(topic_data["words"]),
                    "frequency": topic_data["frequency"],
                    "related_words": topic_data["words"][:5]  # Limit to 5 related words
                }
                for topic_name, topic_data in topics.items()
            ]
            
            # Sort by frequency and take top 10
            topic_list.sort(key=lambda x: x["frequency"], reverse=True)
            
            return topic_list[:10]
        except Exception as e:
            logger.error(f"Error extracting key topics: {e}")
            return []
    
    def _get_topic_name(self, related_words):
        """Determine the best name for a topic based on related words."""
        # Simple approach: use the most frequent or longest word
        if not related_words:
            return "Unknown Topic"
            
        # Choose the longest word as the topic name
        return max(related_words, key=len)
    
    def _analyze_sentiment(self, text):
        """Analyze the sentiment of the text."""
        if not self.sentiment_analyzer:
            return {"overall": "neutral", "score": 0}
        
        try:
            # Split text into chunks to analyze (VADER works best on sentences)
            sentences = sent_tokenize(text)
            
            # Get sentiment scores for each sentence
            compound_scores = []
            for sentence in sentences[:500]:  # Limit to first 500 sentences for performance
                try:
                    scores = self.sentiment_analyzer.polarity_scores(sentence)
                    compound_scores.append(scores["compound"])
                except Exception:
                    continue
            
            if not compound_scores:
                return {"overall": "neutral", "score": 0}
            
            # Calculate average compound score
            avg_compound = sum(compound_scores) / len(compound_scores)
            
            # Determine sentiment category
            if avg_compound >= 0.05:
                sentiment = "positive"
            elif avg_compound <= -0.05:
                sentiment = "negative"
            else:
                sentiment = "neutral"
            
            # Distribution of sentiments
            positive_count = sum(1 for score in compound_scores if score >= 0.05)
            negative_count = sum(1 for score in compound_scores if score <= -0.05)
            neutral_count = len(compound_scores) - positive_count - negative_count
            
            return {
                "overall": sentiment,
                "score": round(avg_compound, 2),
                "distribution": {
                    "positive": round(positive_count / len(compound_scores) * 100, 1),
                    "neutral": round(neutral_count / len(compound_scores) * 100, 1),
                    "negative": round(negative_count / len(compound_scores) * 100, 1)
                }
            }
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {e}")
            return {"overall": "neutral", "score": 0}
    
    def _extract_named_entities(self, text):
        """Extract named entities from the text."""
        # This is a simplified version without full NER
        # In production, you would use a proper NER model
        try:
            words = word_tokenize(text)
            tagged = nltk.pos_tag(words)
            
            # Extract proper nouns (potential named entities)
            proper_nouns = [word for word, tag in tagged if tag.startswith("NNP")]
            
            # Count frequencies
            entity_counter = Counter(proper_nouns)
            
            # Return top entities
            top_entities = [
                {"name": entity, "count": count}
                for entity, count in entity_counter.most_common(30)
                if len(entity) > 1  # Filter out single characters
            ]
            
            return top_entities
        except Exception as e:
            logger.error(f"Error extracting named entities: {e}")
            return []
    
    def generate_book_opinion(self, content):
        """
        Generate an opinion about the book based on analysis.
        
        Args:
            content (str): The text content of the book.
            
        Returns:
            dict: A dictionary containing the book opinion.
        """
        # First analyze the book
        analysis = self.analyze_book(content)
        
        # Use ML model if available
        if self.ml_manager and hasattr(self.ml_manager, "generate_book_opinion"):
            logger.info("Using ML model to generate book opinion")
            return self.ml_manager.generate_book_opinion(content, analysis)
        
        # Otherwise, generate a rule-based opinion
        logger.info("Generating rule-based book opinion")
        
        # Extract key information from analysis
        reading_level = analysis.get("readability", {}).get("reading_level", "Standard")
        top_topics = analysis.get("content_analysis", {}).get("key_topics", [])
        sentiment = analysis.get("content_analysis", {}).get("sentiment", {}).get("overall", "neutral")
        
        # Generate opinion based on analysis
        topics_str = ", ".join([topic["name"] for topic in top_topics[:3]]) if top_topics else "various topics"
        
        opinions = {
            "summary": f"This book primarily focuses on {topics_str}.",
            "reading_difficulty": f"The text has a {reading_level.lower()} reading level.",
            "tone": f"Overall, the book has a {sentiment} tone."
        }
        
        # Add some specific observations
        if top_topics:
            opinions["main_topic"] = f"The most prominent theme appears to be related to '{top_topics[0]['name']}'."
        
        if sentiment == "positive":
            opinions["sentiment_note"] = "The positive tone suggests the book may be inspirational or optimistic."
        elif sentiment == "negative":
            opinions["sentiment_note"] = "The negative tone indicates the book may deal with challenging or critical topics."
        
        return opinions

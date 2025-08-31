#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
QuizGenerator module for creating questions and answers from book content.
Uses NLP and ML techniques to generate meaningful quiz questions.
"""

import os
import json
import random
import logging
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.tag import pos_tag
import zipfile

# Download necessary NLTK resources
def ensure_nltk_resource(resource_path, package_name):
    try:
        nltk.data.find(resource_path)
    except (LookupError, zipfile.BadZipFile):
        print(f"Downloading NLTK resource: {package_name}")
        nltk.download(package_name)

# Ensure all required NLTK resources are available
ensure_nltk_resource('tokenizers/punkt', 'punkt')
ensure_nltk_resource('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger')
ensure_nltk_resource('corpora/stopwords', 'stopwords')

logger = logging.getLogger(__name__)

class QuizGenerator:
    """Class to generate quiz questions from book content."""
    
    def __init__(self, ml_manager=None):
        """
        Initialize the QuizGenerator.
        
        Args:
            ml_manager: An optional ML model manager for advanced question generation.
        """
        self.ml_manager = ml_manager
        logger.info("QuizGenerator initialized")

    def generate_questions(self, content, count=10, difficulty="medium"):
        """
        Generate quiz questions from the provided content.

        Args:
            content (str): The text content to generate questions from.
            count (int): Number of questions to generate.
            difficulty (str): Difficulty level ('easy', 'medium', 'hard').
            
        Returns:
            list: A list of question dictionaries.
        """
        logger.info(f"Generating {count} questions at {difficulty} difficulty")
        
        # Basic structure validation
        if not content or not isinstance(content, str):
            logger.error("Invalid content provided")
            return []
        
        # If ML manager is available, use it for advanced question generation
        if self.ml_manager and hasattr(self.ml_manager, 'generate_questions'):
            try:
                logger.info("Using ML model for question generation")
                ml_questions = self.ml_manager.generate_questions(content, count, difficulty)
                if ml_questions and len(ml_questions) > 0:
                    return ml_questions
                logger.info("ML model didn't generate questions, falling back to rule-based")
            except Exception as e:
                logger.error(f"Error using ML model for generation: {e}")
                logger.info("Falling back to rule-based question generation")
        
        # Use rule-based question generation
        logger.info("Using rule-based question generation")
        return self._generate_rule_based_questions(content, count, difficulty)
        
    def _generate_rule_based_questions(self, content, count, difficulty):
        """Generate questions using rule-based methods."""
        questions = []
        
        # Check if we have enough content
        if not content or len(content) < 500:
            logger.warning("Content too short for question generation")
            return questions
        
        try:
            # First, ensure NLTK punkt is available
            try:
                nltk.data.find('tokenizers/punkt')
            except (LookupError, zipfile.BadZipFile):
                logger.info("Downloading NLTK punkt resource")
                nltk.download('punkt', quiet=True)
            
            # Tokenize into sentences with robust error handling
            try:
                sentences = sent_tokenize(content)
                logger.info(f"Content has {len(sentences)} sentences and approximately {len(content.split())} words")
            except Exception as e:
                logger.error(f"Error tokenizing sentences: {e}")
                # Fall back to simpler sentence splitting
                sentences = [s.strip() for s in content.split(".") if s.strip()]
                logger.info(f"Falling back to simple sentence splitting: {len(sentences)} sentences found")
            
            if len(sentences) < count * 2:
                logger.warning(f"Not enough content to generate {count} questions")
                count = max(1, len(sentences) // 2)  # Ensure at least 1 question if possible
            
            # Ensure POS tagger is available
            try:
                nltk.data.find('taggers/averaged_perceptron_tagger')
            except (LookupError, zipfile.BadZipFile):
                logger.info("Downloading NLTK averaged_perceptron_tagger resource")
                nltk.download('averaged_perceptron_tagger', quiet=True)
            
            # Filter out short sentences and those unlikely to contain facts
            candidate_sentences = [s for s in sentences if len(s.split()) > 8 and self._is_factual_sentence(s)]
            
            logger.info(f"Found {len(candidate_sentences)} candidate sentences for questions")
            
            if not candidate_sentences:
                logger.warning("No suitable candidate sentences found")
                return questions
        except Exception as e:
            logger.error(f"Error processing content for question generation: {e}")
            logger.error(f"Exception details: {str(e)}")
            # Try a simpler approach if NLTK fails
            try:
                # Generate simple questions without NLTK
                return self._generate_simple_questions(content, count)
            except Exception as e2:
                logger.error(f"Simple question generation also failed: {e2}")
                return questions
        
        # Shuffle sentences to get different results each time
        random.shuffle(candidate_sentences)
        
        # Generate different question types based on difficulty
        question_types = self._get_question_types_by_difficulty(difficulty)
        
        # Generate questions until we reach the requested count
        attempts = 0
        max_attempts = count * 10  # Avoid infinite loop
        
                while len(questions) < count and attempts < max_attempts:
            if not candidate_sentences:
                break
                
            sentence = candidate_sentences.pop(0)
            question_type = random.choice(question_types)
            
            try:
                if question_type == "multiple_choice":
                    question = self._generate_multiple_choice_question(sentence, content)
                elif question_type == "true_false":
                    question = self._generate_true_false_question(sentence)
                elif question_type == "fill_in_blank":
                    question = self._generate_fill_in_blank_question(sentence)
                else:
                    continue
                
                if question:
                    questions.append(question)
                    
            except Exception as e:
                logger.debug(f"Failed to generate question: {e}")
            
            attempts += 1
        
        logger.info(f"Generated {len(questions)} questions after {attempts} attempts")
        return questions
        
    def _is_factual_sentence(self, sentence):
        """Check if a sentence is likely to contain factual information."""
        try:
            # Simple heuristics for factual sentences
            words = word_tokenize(sentence.lower())
            tagged = pos_tag(words)
            
            # Factual sentences often have proper nouns, numbers, or specific verbs
            has_proper_noun = any(tag.startswith('NNP') for _, tag in tagged)
            has_number = any(tag == 'CD' for _, tag in tagged)
            has_verb = any(tag.startswith('VB') for _, tag in tagged)
            
            # Avoid questions and very short sentences
            is_question = sentence.strip().endswith('?')
            too_short = len(words) < 8
            
            return (has_proper_noun or has_number) and has_verb and not is_question and not too_short
        except Exception as e:
            # If tokenization fails, use simpler heuristics
            logger.debug(f"Error in _is_factual_sentence: {e}")
            
            # Simple fallback logic
            words = sentence.lower().split()
            is_question = sentence.strip().endswith('?')
            too_short = len(words) < 8
            
            # Look for capitalized words (potential proper nouns)
            has_proper_noun = any(word[0].isupper() for word in sentence.split() if word)
            
            # Look for numbers
            has_number = any(word.isdigit() or word.replace('.', '').isdigit() for word in words)
            
            # Basic check (not as accurate as POS tagging)
            return has_proper_noun and not is_question and not too_short
    
    def _get_question_types_by_difficulty(self, difficulty):
        """Return question types based on difficulty level."""
        if difficulty == "easy":
            return ["multiple_choice", "true_false"]
        elif difficulty == "medium":
            return ["multiple_choice", "true_false", "fill_in_blank"]
        else:  # hard
            return ["multiple_choice", "fill_in_blank"]
    
    def _generate_multiple_choice_question(self, sentence, content):
        """Generate a multiple-choice question from a sentence."""
        try:
            words = word_tokenize(sentence)
            tagged = pos_tag(words)
            
            # Find nouns or named entities that could be answer candidates
            nouns = [(word, i) for i, (word, tag) in enumerate(tagged) 
                    if tag.startswith('NN') and len(word) > 3]
            
            if not nouns:
                return None
            
            # Select a noun to be the answer
            answer_word, answer_pos = random.choice(nouns)
            
            # Create a question by replacing the answer word with a blank
            question_text = ' '.join(
                words[:answer_pos] + 
                ['_____'] + 
                words[answer_pos + 1:]
            )
            
            # Generate distractors (wrong answers)
            try:
                all_words = word_tokenize(content)
                all_tagged = pos_tag(all_words)
                
                # Find words with same part of speech but different from the answer
                similar_words = [word for word, tag in all_tagged 
                                if tag == tagged[answer_pos][1] and word != answer_word]
            except Exception as e:
                logger.debug(f"Error generating distractors: {e}")
                # Fallback: use simple word splitting
                all_words = content.split()
                similar_words = [w for w in all_words if w != answer_word and len(w) > 3]
            
            # If not enough distractors, add some common words
            if len(similar_words) < 3:
                common_words = ["factor", "element", "aspect", "component", "feature", 
                              "person", "place", "thing", "event", "process",
                              "system", "method", "approach", "strategy", "concept"]
                similar_words.extend(common_words)
            
            # Remove duplicates and get 3 random distractors
            distractors = list(set(similar_words))
            random.shuffle(distractors)
            distractors = distractors[:3]
            
            # Add the correct answer and shuffle options
            options = distractors + [answer_word]
            random.shuffle(options)
            
            # Find the index of the correct answer
            correct_index = options.index(answer_word)
            
            return {
                "type": "multiple_choice",
                "question": f"Fill in the blank: {question_text}",
                "options": options,
                "answer_index": correct_index,
                "answer": answer_word
            }
        except Exception as e:
            logger.error(f"Error generating multiple choice question: {e}")
            return None
    
    def _generate_true_false_question(self, sentence):
        """Generate a true/false question from a sentence."""
        # 50% chance of creating a false statement
        make_false = random.choice([True, False])
        
        if make_false:
            try:
                # Create a false statement by modifying the sentence
                words = word_tokenize(sentence)
                tagged = pos_tag(words)
                
                # Find nouns, adjectives, or numbers to replace
                candidates = [(word, i) for i, (word, tag) in enumerate(tagged) 
                            if tag.startswith('NN') or tag.startswith('JJ') or tag == 'CD']
                
                if not candidates:
                    # If no suitable words to replace, return the original as a true statement
                    return {
                        "type": "true_false",
                        "question": f"True or False: {sentence}",
                        "answer": True
                    }
                
                # Replace one word to make the statement false
                word_to_replace, pos = random.choice(candidates)
                
                # Get a replacement word
                replacement_options = ["different", "opposite", "unrelated", "alternative"]
                if tagged[pos][1] == 'CD':  # If it's a number
                    try:
                        num = int(word_to_replace)
                        replacement = str(num + random.randint(1, 10))
                    except:
                        replacement = random.choice(replacement_options)
                else:
                    replacement = random.choice(replacement_options)
                
                # Create the modified false sentence
                false_sentence = ' '.join(
                    words[:pos] + 
                    [replacement] + 
                    words[pos + 1:]
                )
            except Exception as e:
                # Fallback to simpler approach if tokenization fails
                logger.debug(f"Error in true/false question generation: {e}")
                words = sentence.split()
                
                if len(words) >= 5:
                    # Pick a position roughly in the middle
                    pos = len(words) // 2
                    
                    # Replace with a negative word
                    words[pos] = "not"
                    false_sentence = ' '.join(words)
                else:
                    # Just negate the short sentence
                    false_sentence = f"It is NOT true that {sentence}"
            
            return {
                "type": "true_false",
                "question": f"True or False: {false_sentence}",
                "answer": False,
                "original": sentence
            }
        else:
            # Use the original sentence as a true statement
            return {
                "type": "true_false",
                "question": f"True or False: {sentence}",
                "answer": True
            }
    
    def _generate_fill_in_blank_question(self, sentence):
        """Generate a fill-in-the-blank question from a sentence."""
        try:
            words = word_tokenize(sentence)
            tagged = pos_tag(words)
            
            # Find important words (nouns, verbs, adjectives)
            candidates = [(word, i) for i, (word, tag) in enumerate(tagged) 
                         if (tag.startswith('NN') or tag.startswith('VB') or tag.startswith('JJ'))
                         and len(word) > 3]
            
            if not candidates:
                return self._generate_simple_fill_in_blank(sentence)
            
            # Select a word to blank out
            word_to_blank, pos = random.choice(candidates)
            
            # Create the question by replacing the word with a blank
            question_text = ' '.join(
                words[:pos] + 
                ['_____'] + 
                words[pos + 1:]
            )
        except Exception as e:
            logger.debug(f"Error in fill-in-blank generation: {e}")
            return self._generate_simple_fill_in_blank(sentence)
        
        return {
            "type": "fill_in_blank",
            "question": question_text,
            "answer": word_to_blank
        }
        
    def _generate_simple_questions(self, content, count):
        """Generate simple questions when NLTK processing fails."""
        logger.info("Attempting simple question generation without NLTK")
        questions = []
        
        # Split the content into paragraphs
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
        
        if not paragraphs:
            logger.warning("No paragraphs found for simple question generation")
            return questions
        
        # Shuffle paragraphs to get different results each time
        random.shuffle(paragraphs)
        
        # Take up to 'count' paragraphs
        selected_paragraphs = paragraphs[:min(count, len(paragraphs))]
        
        for i, paragraph in enumerate(selected_paragraphs):
            if len(paragraph) < 20:  # Skip very short paragraphs
                continue
                
            # For simple questions, we'll create true/false questions
            question_text = paragraph[:100] + "..."  # Use first 100 chars
            
            try:
                # Randomly decide if true or false
                is_true = random.choice([True, False])
                
                if is_true:
                    # True statement
                    questions.append({
                        "type": "true_false",
                        "question": f"True or False: {question_text}",
                        "answer": True
                    })
                else:
                    # False statement (just negate it)
                    questions.append({
                        "type": "true_false",
                        "question": f"True or False: It is NOT the case that {question_text}",
                        "answer": False
                    })
            except Exception as e:
                logger.error(f"Error creating simple question: {e}")
                continue
                
            # Stop if we have enough questions
            if len(questions) >= count:
                break
                
        logger.info(f"Generated {len(questions)} simple questions")
        return questions
    
    def _generate_simple_fill_in_blank(self, sentence):
        """Generate a simple fill-in-the-blank question when NLP processing fails."""
        words = sentence.split()
        
        # Only proceed if we have enough words
        if len(words) < 5:
            return None
            
        # Find words that are longer than 4 characters
        candidates = [(word, i) for i, word in enumerate(words) if len(word) > 4]
        
        if not candidates:
            # If no good candidates, just pick any word that's not too short
            candidates = [(word, i) for i, word in enumerate(words) if len(word) > 3]
            
        if not candidates:
            return None
            
        # Select a word to blank out
        selection = random.choice(candidates)
        word_to_blank = selection[0]
        pos = selection[1]
        
        # Clean up the word (remove punctuation)
        clean_word = word_to_blank.strip('.,;:?!"\'()')
        
        # Create the question by replacing the word with a blank
        modified_words = words.copy()
        modified_words[pos] = "_____"
        question_text = ' '.join(modified_words)
        
        return {
            "type": "fill_in_blank",
            "question": question_text,
            "answer": clean_word
        }
        
    def save_quiz(self, quiz, output_path):
        """
        Save the generated quiz to a file.
        
        Args:
            quiz (list): The quiz questions to save.
            output_path (str): Path to save the quiz file.
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(quiz, f, indent=2, ensure_ascii=False)
            logger.info(f"Quiz saved to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save quiz: {e}")
            return False
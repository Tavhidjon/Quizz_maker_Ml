#!/usr/bin/env python
"""
Download the missing NLTK resources for the Book Quiz Generator
"""

import nltk

print("Downloading required NLTK resources...")

resources = [
    'punkt',
    'punkt_tab', 
    'averaged_perceptron_tagger',
    'stopwords',
    'vader_lexicon'
]

for resource in resources:
    print(f"Downloading {resource}...")
    try:
        nltk.download(resource)
        print(f"Successfully downloaded {resource}")
    except Exception as e:
        print(f"Error downloading {resource}: {e}")

print("Download complete!")

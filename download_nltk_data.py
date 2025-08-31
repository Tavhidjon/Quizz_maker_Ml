import nltk
import sys

def download_nltk_data():
    """Download required NLTK data packages."""
    packages = [
        'punkt',
        'averaged_perceptron_tagger',
        'stopwords',
        'vader_lexicon'
    ]
    
    for package in packages:
        print(f"Downloading {package}...")
        try:
            nltk.download(package, quiet=False)
            print(f"Successfully downloaded {package}")
        except Exception as e:
            print(f"Error downloading {package}: {e}")
            return False
    
    return True

if __name__ == "__main__":
    success = download_nltk_data()
    if success:
        print("All NLTK data packages successfully downloaded")
        sys.exit(0)
    else:
        print("Failed to download some NLTK data packages")
        sys.exit(1)

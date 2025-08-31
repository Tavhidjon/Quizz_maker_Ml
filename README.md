# Book Quiz Generator

A Python application that uses natural language processing and machine learning to automatically generate quizzes and analyze books. 

## Features

- **Book Processing**: Extract content from various book formats (PDF, EPUB, TXT)
- **Quiz Generation**: Automatically create multiple-choice, true/false, and fill-in-the-blank questions
- **Book Analysis**: Analyze text statistics, readability, sentiment, and key topics
- **Book Opinion**: Generate opinions and insights about books
- **Web Interface**: Simple, user-friendly web application for uploading books and generating quizzes

## Installation

1. Clone the repository:
```
git clone https://github.com/yourusername/book-quiz-generator.git
cd book_quiz_generator
```

2. Create a virtual environment and activate it:
```
python -m venv venv
venv\Scripts\activate  # Windows
# OR
source venv/bin/activate  # MacOS/Linux
```

3. Install the required packages:
```
pip install -r requirements.txt
```

## Usage

### Command-Line Interface

You can generate quizzes or analyze books using the command-line interface:

```
python -m src.main --book path/to/your/book.pdf --quiz-count 10 --difficulty medium --output quiz.json
```

Options:
- `--book`, `-b`: Path to the book file (required)
- `--output`, `-o`: Output file to save the quiz (default: quiz.json)
- `--quiz-count`, `-n`: Number of questions to generate (default: 10)
- `--difficulty`, `-d`: Question difficulty (easy, medium, hard) (default: medium)
- `--analyze`, `-a`: Generate a book analysis report

### Web Interface

You can also use the web interface:

```
python -m src.web.app
```

Then open your browser and navigate to http://localhost:5000/

## Examples

### Generate a quiz from a PDF book:
```
python -m src.main --book books/example.pdf --quiz-count 15 --difficulty hard
```

### Analyze a book:
```
python -m src.main --book books/example.epub --analyze
```

## Machine Learning Features

The application is designed to work with Core ML models for enhanced features:

1. **Quiz Generation**: More sophisticated question generation based on content understanding
2. **Book Analysis**: Advanced text analysis and insight extraction
3. **Book Opinion**: Generate intelligent opinions about the book's content, style, and themes

Note: The current implementation includes a placeholder ML model manager that can be extended with actual Core ML models.

## Project Structure

- `src/`: Source code
  - `core/`: Core modules
    - `book_processor.py`: Extract content from books
    - `quiz_generator.py`: Generate quiz questions
    - `book_analyzer.py`: Analyze book content
    - `ml_manager.py`: Manage ML models
  - `web/`: Web application
    - `app.py`: Flask web server
    - `templates/`: HTML templates
    - `static/`: Static assets
  - `main.py`: Command-line interface
- `models/`: Directory for storing ML models
- `requirements.txt`: Required Python packages

## Requirements

- Python 3.7+
- Dependencies listed in `requirements.txt`

## License

MIT

## Future Improvements

- Add support for more book formats
- Improve question generation quality
- Implement actual Core ML models
- Add user accounts and quiz history
- Export quizzes in different formats

# SpamSnap 📩

A machine learning-powered spam message detector built with Streamlit. This application uses Natural Language Processing (NLP) techniques to classify messages as spam or legitimate (ham) with confidence scores.

## Features

- **Real-time Classification**: Instantly analyze messages for spam content
- **Confidence Scoring**: Get probability scores for predictions
- **Clean UI**: Modern, responsive interface with gradient styling
- **Multi-format Support**: Works with SMS, email, WhatsApp, and other text messages
- **NLP Pipeline**: Text preprocessing with stemming and stopword removal

## Tech Stack

- **Frontend**: Streamlit
- **Machine Learning**: Scikit-learn
- **NLP**: NLTK (Natural Language Toolkit)
- **Text Processing**: TF-IDF Vectorization
- **Model Persistence**: Joblib

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd SpamSnap
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

## Project Structure

```
SpamSnap/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── spam_model.pkl        # Trained machine learning model
├── tfidf_vectorizer.pkl  # Text vectorizer
├── notebook/
│   └── SpamSnap.ipynb    # Jupyter notebook for model development
└── README.md             # This file
```

## How It Works

1. **Text Preprocessing**: 
   - Converts text to lowercase
   - Removes non-alphabetic characters
   - Applies stemming using Porter Stemmer
   - Removes English stopwords

2. **Feature Extraction**: 
   - Uses TF-IDF vectorization to convert text to numerical features

3. **Classification**: 
   - Applies trained machine learning model
   - Returns prediction with confidence score

## Usage

1. Open the application in your browser (usually `http://localhost:8501`)
2. Paste any message text in the text area
3. Click "Analyze Message" to get instant classification
4. View results with confidence percentages

## Model Details

The application uses a pre-trained model that has been trained on SMS spam datasets. The model achieves high accuracy in distinguishing between spam and legitimate messages through advanced NLP techniques.

## Dependencies

- `streamlit`: Web application framework
- `scikit-learn`: Machine learning library
- `nltk`: Natural language processing
- `joblib`: Model serialization
- `wordcloud`: Text visualization (for development)

## Contributing

Feel free to submit issues and enhancement requests to improve the spam detection capabilities.

## License

This project is open source and available under the MIT License.

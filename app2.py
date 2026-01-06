from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Initialize Flask app
app = Flask(__name__, template_folder='template')

# Load and preprocess dataset
try:
    fake = pd.read_csv('Fake.csv.zip')
    true = pd.read_csv('True.csv.zip')
    both = pd.read_csv('scrape.csv')
   
except FileNotFoundError:
    raise RuntimeError("Dataset files not found.")
except pd.errors.ParserError:
    raise RuntimeError("Error reading dataset files.")

# Assign labels and combine datasets
true['label'] = 1
fake['label'] = 0
new =pd.concat([fake,true],axis=0)
new = new.drop(['subject','date'],axis=1)
new = new.sample(frac=1)
new.reset_index(inplace=True)
new.drop(['index'],axis=1,inplace=True)
new['content'] = new['title']+" "+new['text']
new = new.drop(['title','text'],axis=1)
both = both.drop(['author','source','target','date'],axis=1)
both = both.drop(columns=['Unnamed: 0'])
both = both.rename(columns={'statement': 'content'})
news = pd.concat([new,both],axis=0)

nltk.download('punkt')
nltk.download('stopwords')
# Text preprocessing function
def preprocess_text(content):
    content = content.lower()
    content = re.sub(r'https?://\S+|www\.\S+', ' ', content)  # Remove URLs
    content = re.sub(r'<.*?>', '', content)  # Remove HTML tags
    content = re.sub(r'[^\w\s]', '', content)  # Remove punctuation
    content = re.sub(r'\d', '', content)  # Remove digits
    content = re.sub(r'\n', '', content)  # Remove newline characters

    # Tokenization
    tokens = word_tokenize(content)
    
    # Stopword removal
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]
    
    return ' '.join(tokens)
news['content'] = news['content'].apply(preprocess_text)

# Vectorize text
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(news['content'])
y = news['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Train logistic regression model
model = LogisticRegression(max_iter=100000)
model.fit(X_train, y_train)

# Evaluate the model (optional, for debugging)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Title extraction function
def extract_title(content):
    words = content.split()
    return " ".join(words[:7])  # First 7 words as title (for demonstration)

# Function to highlight fake-news words
def get_fake_news_words(text, top_n=5):
    vec = vectorizer.transform([text])
    scores = vec.toarray().flatten()
    feature_names = np.array(vectorizer.get_feature_names_out())
    importance_scores = np.abs(model.coef_[0])
    top_indices = np.argsort(scores * importance_scores)[-top_n:]
    return feature_names[top_indices]

# Routes
@app.route('/')
def home():
    return render_template('html.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')


@app.route('/predict', methods=['POST'])
def predict_news():
    try:
        data = request.json
        input_text = data.get('content', '')

        if not input_text.strip():
            return jsonify({'error': 'No content provided.'}), 400

        # Preprocess and predict
        processed_text = preprocess_text(input_text)
        vectorized_input = vectorizer.transform([processed_text])
        prediction = model.predict(vectorized_input)
        is_fake = prediction[0] == 0  # Fake news label is 0

        result = "IT IS A TRUE NEWS" if not is_fake else "IT IS A FAKE NEWS"
        
        # Title extraction
        title = extract_title(processed_text)

        # Get fake-news indicator words
        fake_words = get_fake_news_words(processed_text) if is_fake else []
        
        return jsonify({'result': result, 'title': title, 'fake_words': list(fake_words)})

    except Exception as e:
        print(f"Error: {e}")  # Print error details to the console
        return jsonify({'error': f"An unexpected error occurred: {str(e)}"}), 500
    
if __name__ == "__main__":
    app.run(debug=True)

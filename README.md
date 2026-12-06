# Data Science, AI & ML FAQ Chatbot

An interactive FAQ Chatbot web application built with **Python**, **Streamlit**, **NLTK**, **Scikit-Learn**, and **Wikipedia** for **CodeAlpha AI Internship - Task 2**. It answers frequently asked questions on Data Science, Artificial Intelligence, Machine Learning, Deep Learning, Python, and SQL using NLP text preprocessing, TF-IDF vectorization, and cosine similarity matching, with a Wikipedia summary fallback for unmatched queries.

## Features
- Domain-specific knowledge base of 30 FAQs covering Data Science, AI, Machine Learning, Deep Learning, Python, and SQL
- Text preprocessing using NLTK tokenization and lemmatization (`WordNetLemmatizer`)
- Question matching powered by `TfidfVectorizer` and `cosine_similarity`
- Automatic Wikipedia summary fallback when a query does not closely match the FAQ dataset
- Interactive Streamlit chat interface with sidebar sample question buttons and similarity/source indicators

## Project Structure
```text
CodeAlpha_FAQ_Chatbot/
├── app.py
├── requirements.txt
└── README.md
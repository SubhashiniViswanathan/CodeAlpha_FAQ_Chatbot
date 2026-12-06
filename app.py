import re
import nltk
import streamlit as st
import wikipedia
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

wikipedia.set_lang("en")


@st.cache_resource
def setup_nltk():
    for resource, path in [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)
    return WordNetLemmatizer()


lemmatizer = setup_nltk()

st.set_page_config(
    page_title="DS, AI, ML, DL, Python & SQL FAQ Chatbot",
    page_icon="🤖",
    layout="wide",
)
st.title("🤖 Data Science, AI & ML FAQ Chatbot")
st.caption("CodeAlpha AI Internship - Task 2 (NLTK + TF-IDF + Detailed Answers + Recommended Links)")

recommended_links = {
    "data_science": [
        ("[Kaggle Learn - Intro to Data Science](https://www.kaggle.com/learn)", "Hands-on notebooks and practice datasets."),
        ("[Pandas Official Documentation](https://pandas.pydata.org/docs/)", "Data cleaning, filtering, and DataFrame operations."),
    ],
    "ai_ml": [
        ("[Scikit-Learn User Guide](https://scikit-learn.org/stable/user_guide.html)", "Supervised/unsupervised algorithms, cross-validation, and metrics."),
        ("[Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)", "Core ML concepts, overfitting, and bias-variance explanations."),
    ],
    "deep_learning": [
        ("[PyTorch Tutorials](https://pytorch.org/tutorials/)", "Neural networks, CNNs, RNNs/LSTMs, and transfer learning guides."),
        ("[TensorFlow Guide](https://www.tensorflow.org/learn)", "Deep learning workflows and model training documentation."),
    ],
    "python": [
        ("[Official Python Tutorial](https://docs.python.org/3/tutorial/)", "Data structures, functions, comprehensions, and core syntax."),
        ("[Real Python Tutorials](https://realpython.com/)", "Practical guides on Python collections and best practices."),
    ],
    "sql": [
        ("[PostgreSQL SQL Tutorial](https://www.postgresql.org/docs/current/tutorial.html)", "Relational queries, joins, grouping, and DDL/DML commands."),
        ("[SQLBolt Interactive Lessons](https://sqlbolt.com/)", "Step-by-step practice for SELECT, WHERE, GROUP BY/HAVING, and JOINs."),
    ],
}

# Each entry: (answer_text, topic_key)
faq_items = [
    (
        "What is Data Science?",
        (
            "**Data Science** combines statistics, programming, domain expertise, and machine learning to turn raw structured "
            "(tables, databases) and unstructured (text, images, logs) data into actionable decisions.\n\n"
            "* **Key stages:** Data collection -> cleaning & EDA -> feature engineering -> modeling -> evaluation & deployment.\n"
            "* **Example:** Analyzing customer churn and purchase frequency to retain high-value users.",
            "data_science",
        ),
    ),
    (
        "What is Artificial Intelligence (AI)?",
        (
            "**Artificial Intelligence (AI)** focuses on building software and systems that perform tasks requiring human-like "
            "intelligence—such as reasoning, perception, planning, decision-making, and natural language understanding.\n\n"
            "* **Types:** Narrow AI (task-specific systems like recommendation engines) and General AI (broad human-level adaptability).\n"
            "* **Example:** Fraud detection systems that flag unusual transactions in real time.",
            "ai_ml",
        ),
    ),
    (
        "What is Machine Learning (ML)?",
        (
            "**Machine Learning (ML)** is a branch of AI where statistical algorithms learn patterns from historical data rather than "
            "relying solely on rigid hand-written `if-else` rules.\n\n"
            "* **Workflow:** Split data into train/test sets -> fit model -> tune hyperparameters -> evaluate accuracy/precision/recall.\n"
            "* **Example:** Predicting house prices from area, location, and number of rooms.",
            "ai_ml",
        ),
    ),
    (
        "What is the difference between AI, Machine Learning, and Deep Learning?",
        (
            "These three terms form nested layers from broadest to most specialized:\n\n"
            "* **AI:** The overarching goal of smart systems.\n"
            "* **Machine Learning:** A subset of AI that learns from data using models like linear regression, decision trees, or SVMs.\n"
            "* **Deep Learning:** A subset of ML using multi-layer neural networks that automatically learn hierarchical features from large datasets.",
            "deep_learning",
        ),
    ),
    (
        "What is Supervised Learning?",
        (
            "**Supervised Learning** trains a model on labeled examples (`X` inputs paired with known `y` outputs) so it can predict "
            "labels or values on unseen data.\n\n"
            "* **Classification:** Predicting discrete categories (spam vs. not spam).\n"
            "* **Regression:** Predicting continuous numbers (sales revenue, delivery time).",
            "ai_ml",
        ),
    ),
    (
        "What is Unsupervised Learning?",
        (
            "**Unsupervised Learning** works with unlabeled data to uncover hidden structure, clusters, or lower-dimensional representations.\n\n"
            "* **Clustering:** Grouping similar customers or documents together (e.g., K-Means).\n"
            "* **Dimensionality Reduction:** Compressing many features into fewer informative components (e.g., PCA).",
            "ai_ml",
        ),
    ),
    (
        "What is Reinforcement Learning?",
        (
            "**Reinforcement Learning (RL)** trains an **agent** to interact with an **environment** by taking **actions** and receiving "
            "**rewards** or penalties over time to maximize cumulative reward.\n\n"
            "* **Example:** Training game-playing agents or robot control policies through trial and feedback.",
            "ai_ml",
        ),
    ),
    (
        "What is Overfitting in Machine Learning?",
        (
            "**Overfitting** happens when a model memorizes training data—including noise and quirks—so training accuracy is very high "
            "but test/real-world accuracy drops.\n\n"
            "* **How to reduce it:** Use more/cleaner training data, cross-validation, regularization (L1/L2), simpler models, or dropout in neural nets.",
            "ai_ml",
        ),
    ),
    (
        "What is Underfitting?",
        (
            "**Underfitting** occurs when a model is too simple or under-trained to capture real patterns in the data, leading to poor "
            "accuracy on both training and test sets.\n\n"
            "* **How to fix it:** Add relevant features, use a more expressive model, or train longer with proper feature scaling.",
            "ai_ml",
        ),
    ),
    (
        "What is the Bias-Variance Tradeoff?",
        (
            "Total prediction error balances two competing sources:\n\n"
            "* **Bias:** Error from overly simple assumptions (causes underfitting).\n"
            "* **Variance:** Error from high sensitivity to small changes in training data (causes overfitting).\n"
            "* **Goal:** Find a model complexity that keeps both bias and variance low on unseen data.",
            "ai_ml",
        ),
    ),
    (
        "What is Cross-Validation?",
        (
            "**Cross-Validation** (such as K-Fold CV) divides the dataset into `K` parts and trains/evaluates the model across multiple "
            "rotations so every sample gets tested.\n\n"
            "* **Why it matters:** Gives a more reliable performance estimate than a single train/test split and helps detect overfitting early.",
            "ai_ml",
        ),
    ),
    (
        "What is Feature Engineering?",
        (
            "**Feature Engineering** is creating, transforming, encoding, or selecting input variables that make patterns clearer for ML models.\n\n"
            "* **Examples:** Extracting day-of-week from a timestamp, one-hot encoding categories, or scaling numeric ranges.",
            "data_science",
        ),
    ),
    (
        "What is Natural Language Processing (NLP)?",
        (
            "**Natural Language Processing (NLP)** enables computers to process, analyze, understand, and generate human text or speech.\n\n"
            "* **Common tasks:** Tokenization, lemmatization, sentiment analysis, text classification, translation, and FAQ matching.",
            "ai_ml",
        ),
    ),
    (
        "What is TF-IDF and Cosine Similarity?",
        (
            "**TF-IDF** (Term Frequency - Inverse Document Frequency) scores words higher when frequent in a document/question and rarer across "
            "the whole collection. **Cosine Similarity** measures the angle between two TF-IDF vectors (`0` to `1`) to rank similarity.\n\n"
            "* **Why it works well for FAQs:** Matches user phrasing to the closest stored question even with slightly different words.",
            "ai_ml",
        ),
    ),
    (
        "Which Python libraries are most used in Data Science and ML?",
        (
            "Core libraries in the Python data/ML stack include:\n\n"
            "* **Data & Math:** `NumPy`, `Pandas`\n"
            "* **Visualization:** `Matplotlib`, `Seaborn`, `Plotly`\n"
            "* **Classical ML:** `Scikit-Learn`\n"
            "* **NLP & Deep Learning:** `NLTK`, `spaCy`, `PyTorch`, `TensorFlow`",
            "python",
        ),
    ),
    (
        "What is Exploratory Data Analysis (EDA)?",
        (
            "**Exploratory Data Analysis (EDA)** is inspecting data using summary statistics and plots before modeling.\n\n"
            "* **What you check:** Missing values, data types, distributions, skewed features, class imbalance, and outliers.",
            "data_science",
        ),
    ),
    (
        "What is Data Preprocessing and Cleaning?",
        (
            "**Data Preprocessing** prepares raw data so algorithms can learn cleanly without errors or distortion.\n\n"
            "* **Steps:** Fix missing values, remove duplicate rows, standardize formats, encode categorical columns, and scale features.",
            "data_science",
        ),
    ),
    (
        "What is Dimensionality Reduction and PCA?",
        (
            "**Dimensionality Reduction** lowers the number of features while retaining essential information.\n\n"
            "* **PCA (Principal Component Analysis):** Finds orthogonal axes (principal components) capturing the highest variance, "
            "helping speed up training and visualize high-dimensional data.",
            "data_science",
        ),
    ),
    (
        "What is a Neural Network and Perceptron?",
        (
            "A **Perceptron** computes a weighted sum of inputs plus a bias and passes it through an activation function. "
            "A **Neural Network** stacks layers of connected neurons (input, hidden, output) to model non-linear relationships.",
            "deep_learning",
        ),
    ),
    (
        "What are Activation Functions in Deep Learning?",
        (
            "**Activation functions** introduce non-linearity so neural networks can learn complex boundaries rather than just straight lines.\n\n"
            "* **Common choices:** `ReLU` (hidden layers), `Sigmoid` (binary probability), `Tanh` (centered `[-1, 1]`), and `Softmax` (multi-class probabilities).",
            "deep_learning",
        ),
    ),
    (
        "What is Backpropagation and Gradient Descent?",
        (
            "**Backpropagation** uses the chain rule to calculate how much each weight contributes to prediction loss from output back to input. "
            "**Gradient Descent** then updates weights step-by-step in the direction that reduces loss.",
            "deep_learning",
        ),
    ),
    (
        "What is a Convolutional Neural Network (CNN)?",
        (
            "**CNNs** specialize in spatial/grid data like images using learnable filters (convolutional layers) and pooling layers.\n\n"
            "* **How it builds understanding:** Early layers detect edges/textures; deeper layers detect shapes, parts, and objects.",
            "deep_learning",
        ),
    ),
    (
        "What is an RNN and LSTM in Deep Learning?",
        (
            "**RNNs** process sequential data step-by-step by passing a hidden state forward. **LSTMs** add memory cells and gates "
            "(forget, input, output) to retain important context over longer sequences without standard vanishing-gradient decay.",
            "deep_learning",
        ),
    ),
    (
        "What is Transfer Learning in Deep Learning?",
        (
            "**Transfer Learning** takes a model already trained on a large dataset and adapts it to a new, smaller task.\n\n"
            "* **Benefit:** Cuts training time and data requirements while achieving strong accuracy on specialized tasks.",
            "deep_learning",
        ),
    ),
    (
        "What is the difference between list, tuple, set, and dictionary in Python?",
        (
            "* **List (`[1, 2]`):** Ordered and mutable—supports indexing, appending, and editing.\n"
            "* **Tuple (`(1, 2)`):** Ordered and immutable—safer for fixed records or dictionary keys (when elements are hashable).\n"
            "* **Set (`{1, 2}`):** Unordered collection of unique items—fast membership checks and set operations.\n"
            "* **Dictionary (`{'k': 'v'}`):** Key-value pairs for fast lookup by key.",
            "python",
        ),
    ),
    (
        "What are list comprehensions and lambda functions in Python?",
        (
            "* **List comprehension:** Concise syntax to build/filter lists in one expression, e.g., `[x * 2 for x in nums if x > 0]`.\n"
            "* **Lambda function:** Small unnamed single-expression function, e.g., `lambda x: x + 10`, often passed to `map()`, `filter()`, or `sorted()`.",
            "python",
        ),
    ),
    (
        "How do Pandas DataFrames handle missing values?",
        (
            "In **Pandas**, missing entries typically appear as `NaN`, `None`, or `pd.NA`:\n\n"
            "* **Inspect:** `df.isna().sum()`\n"
            "* **Remove:** `df.dropna()`\n"
            "* **Impute/Fill:** `df.fillna(df['col'].median())` or forward/backward fill.",
            "python",
        ),
    ),
    (
        "What is SQL and what are DDL, DML, and DCL commands?",
        (
            "**SQL** is the standard language for querying and managing relational databases:\n\n"
            "* **DDL:** `CREATE`, `ALTER`, `DROP` (schema/table structure)\n"
            "* **DML:** `SELECT`, `INSERT`, `UPDATE`, `DELETE` (table rows/data)\n"
            "* **DCL:** `GRANT`, `REVOKE` (user access permissions)",
            "sql",
        ),
    ),
    (
        "What is the difference between WHERE and HAVING in SQL?",
        (
            "* **`WHERE`:** Filters individual rows **before** `GROUP BY` and aggregate functions run.\n"
            "* **`HAVING`:** Filters grouped rows **after** `GROUP BY` and aggregations (like `COUNT(*) > 5` or `SUM(amount) > 1000`).",
            "sql",
        ),
    ),
    (
        "What are the types of SQL JOINs?",
        (
            "SQL joins combine rows across tables using a matching condition (`ON`):\n\n"
            "* **INNER JOIN:** Only matching rows in both tables.\n"
            "* **LEFT JOIN:** All rows from left table + matching rows from right (`NULL` if no match).\n"
            "* **RIGHT JOIN:** All rows from right table + matching rows from left.\n"
            "* **FULL JOIN:** All rows from both tables regardless of match.",
            "sql",
        ),
    ),
]

def format_links(topic_key: str) -> str:
    links = recommended_links.get(topic_key, [])
    if not links:
        return ""
    lines = ["\n\n**Recommended Resources:**"]
    for md_link, desc in links:
        lines.append(f"* {md_link} — {desc}")
    return "\n".join(lines)


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = word_tokenize(text)
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return " ".join(lemmatized_tokens).strip()


questions = [item[0] for item in faq_items]
answers = [f"{item[1][0]}{format_links(item[1][1])}" for item in faq_items]
processed_questions = [preprocess_text(q) for q in questions]

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(processed_questions)


def search_wikipedia(query: str):
    try:
        search_results = wikipedia.search(query, results=1)
        if not search_results:
            return None
        title = search_results[0]
        summary = wikipedia.summary(title, sentences=15, auto_suggest=False)
        wiki_url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
        return (
            f"**From Wikipedia ({title}):**\n\n{summary}\n\n"
            f"**Recommended Reference:**\n* [{title} on Wikipedia]({wiki_url}) — Full encyclopedic overview and references."
        )
    except wikipedia.exceptions.DisambiguationError as e:
        if e.options:
            try:
                chosen = e.options[0]
                summary = wikipedia.summary(chosen, sentences=4, auto_suggest=False)
                wiki_url = f"https://en.wikipedia.org/wiki/{chosen.replace(' ', '_')}"
                return (
                    f"**From Wikipedia ({chosen}):**\n\n{summary}\n\n"
                    f"**Recommended Reference:**\n* [{chosen} on Wikipedia]({wiki_url}) — Full encyclopedic overview and references."
                )
            except Exception:
                return None
        return None
    except Exception:
        return None


def get_bot_response(user_query: str):
    cleaned_query = preprocess_text(user_query)
    if not cleaned_query:
        return "Please enter a valid question.", 0.0, None

    if cleaned_query in {"hi", "hello", "hey", "good morning", "good evening"}:
        return (
            "Hello! Ask me detailed questions about **Data Science, AI, Machine Learning, Deep Learning, "
            "Python, SQL**, or any general topic."
            + format_links("data_science")
        ), 1.0, "FAQ"

    query_vec = vectorizer.transform([cleaned_query])
    similarities = cosine_similarity(query_vec, tfidf_matrix)[0]
    best_idx = similarities.argmax()
    best_score = float(similarities[best_idx])

    if best_score >= 0.2:
        return answers[best_idx], best_score, "FAQ"

    wiki_answer = search_wikipedia(user_query)
    if wiki_answer:
        return wiki_answer, best_score, "Wikipedia"

    return (
        "Sorry, I couldn't find an answer in my FAQ knowledge base or on Wikipedia for that query."
        + format_links("ai_ml")
    ), best_score, "None"


with st.sidebar:
    st.header("💡 Sample Questions")
    st.write("Click any question to test:")
    for sample_q in questions[:8]:
        if st.button(sample_q, key=sample_q):
            st.session_state["selected_question"] = sample_q

    st.divider()
    st.header("🔗 Quick Learning Links")
    for key, label in [
        ("data_science", "Data Science"),
        ("ai_ml", "AI & Machine Learning"),
        ("deep_learning", "Deep Learning"),
        ("python", "Python"),
        ("sql", "SQL"),
    ]:
        st.markdown(f"**{label}**")
        for md_link, _ in recommended_links[key]:
            st.markdown(f"- {md_link}")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! 👋 Ask me detailed questions from the **DS, AI, ML, Deep Learning, Python & SQL FAQ** "
                "or any general topic (with **Wikipedia fallback** and **recommended learning links**)."
            ),
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask a detailed question...")
if "selected_question" in st.session_state:
    prompt = st.session_state.pop("selected_question")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    reply, score, source = get_bot_response(prompt)
    if source == "FAQ" and 0 < score < 1.0:
        footer = f"\n\n*(Source: FAQ Knowledge Base | Similarity Score: {score:.2f})*"
    elif source == "Wikipedia":
        footer = f"\n\n*(Source: Wikipedia Fallback | FAQ Score: {score:.2f})*"
    else:
        footer = ""

    full_reply = reply + footer
    st.session_state.messages.append({"role": "assistant", "content": full_reply})
    with st.chat_message("assistant"):
        st.markdown(full_reply)

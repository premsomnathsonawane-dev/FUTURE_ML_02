# FUTURE_ML_02
Author- Prem Somnath Sonawane

Support Ticket Classification

🔹 Task: Build a system to automatically classify customer support tickets and assign priority levels.
🔹 Tools: Python (NLTK / spaCy), Scikit-learn, Jupyter Notebook
🔹 Skills Gained: Text preprocessing, NLP classification, priority logic, support analytics
🔹 Key Features:
✔ Text cleaning & tokenization
✔ Ticket category classification
✔ Priority tagging (high / medium / low)
✔ Model performance evaluation
🔹 Deliverable: A ticket classification system that helps support teams respond faster and smarter.

Task 2

🔗 Full Task Details

#!/usr/bin/env python3
"""
Support Ticket Classification & Priority Tagging System
Author: Expert NLP & Data Scientist
Description: A production-ready pipeline that utilizes TF-IDF Vectorization,
             Scikit-Learn Classifiers, and Rule-Based NLP overrides to classify 
             customer support tickets and tag urgency priority levels.
"""

import re
import string
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ML & NLP Imports
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression  # Or LinearSVC
from sklearn.metrics import classification_report, confusion_matrix

# Fallback Tokenizer/Stopword approach if NLTK/spaCy is not installed
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    # Ensure resources are downloaded
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    USE_NLTK = True
    stop_words_set = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
except Exception as e:
    print("[WARNING] NLTK could not be initialized. Falling back to built-in basic preprocessing.")
    print("To install NLTK, run: pip install nltk")
    USE_NLTK = False
    # Standard English stopwords fallback
    stop_words_set = {
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
        'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'the', 'a', 'an', 'and', 'but',
        'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with',
        'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after',
        'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over',
        'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where',
        'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
        'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
        'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now', 'is', 'am',
        'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having',
        'do', 'does', 'did', 'doing'
    }

# ==========================================
# 1. SYNTHETIC DATASET GENERATION
# ==========================================
def generate_synthetic_dataset(num_rows=150, seed=42):
    """
    Generates a realistic support ticket DataFrame for training and evaluation.
    """
    np.random.seed(seed)
    
    categories = ['Technical Issue', 'Billing/Invoicing', 'Account Access', 'Feature Request']
    
    subjects = {
        'Technical Issue': [
            'API integration endpoints', 'production PostgreSQL database', 'reports builder module',
            'Stripe payment gateway', 'SAML SSO auth service', 'AWS cluster pod instances'
        ],
        'Billing/Invoicing': [
            'monthly enterprise subscription', 'charge on credit card', 'annual license fee',
            'VAT invoice adjustments', 'duplicate renewal transaction', 'wire receipt record'
        ],
        'Account Access': [
            'user settings portal', 'SAML sign-in dashboard', 'organization admin console',
            'two-factor authenticator device', 'MFA security passcode', 'forgot password recovery link'
        ],
        'Feature Request': [
            'advanced telemetry dashboard', 'bulk CSV data exporter', 'automated PDF scheduler',
            'dark mode toggle theme', 'Slack alerting channel', 'drag-and-drop workspace uploader'
        ]
    }
    
    actions = {
        'Technical Issue': [
            'keeps throwing error 500', 'is extremely slow causing timeouts', 'crashed suddenly',
            'is down and refusing connection handshakes', 'has a severe memory leak', 'is failing core health checks'
        ],
        'Billing/Invoicing': [
            'was charged twice', 'shows incorrect line items', 'was declined by bank with error',
            'needs billing address corrections', 'shows overdue invoice even though paid', 'applied an incorrect renewal rate'
        ],
        'Account Access': [
            'is locked due to suspicious logins', 'fails to deliver security confirmation email',
            'notifies that password has expired', 'keeps forcing re-authentications', 'is throwing "Account Suspended"',
            'is completely inaccessible due to locked 2FA token'
        ],
        'Feature Request': [
            'would be a fantastic addition to our workflow', 'should support direct PDF downloads',
            'needs granular row filtering capability', 'would save our operations team 10+ hours weekly',
            'is highly requested by our customer success agents', 'should support custom field mappings'
        ]
    }

    urgent_triggers = [
        "Major outage, operations are blocked!",
        "Urgent assistance needed immediately.",
        "Security warning is triggered.",
        "This is an emergency.",
        "Critical dependency is completely broken."
    ]
    
    fillers = [
        "We cleared the browser cache and cookies, but the issue persists.",
        "Please look into this as soon as you can.",
        "Let us know if you require specific system log dumps or screenshots.",
        "This is impacting our main production workspace.",
        "Any update on this would be appreciated."
    ]

    records = []
    
    for i in range(1, num_rows + 1):
        ticket_id = f"TCK-{1000 + i}"
        category = np.random.choice(categories)
        
        # Build sentences
        subj = np.random.choice(subjects[category])
        act = np.random.choice(actions[category])
        
        text = f"The {subj} {act}."
        
        urgency_keywords = []
        is_urgent = np.random.rand() < 0.35
        if is_urgent:
            urg_sentence = np.random.choice(urgent_triggers)
            text += f" {urg_sentence}"
            urgency_keywords = [w.strip(string.punctuation).lower() for w in urg_sentence.split() if len(w) > 3]
        
        if np.random.rand() < 0.7:
            text += f" {np.random.choice(fillers)}"
            
        records.append({
            'ticket_id': ticket_id,
            'customer_text': text,
            'category': category,
            'urgency_keywords': ", ".join(urgency_keywords) if urgency_keywords else "none"
        })
        
    return pd.DataFrame(records)

# ==========================================
# 2. TEXT PREPROCESSING PIPELINE
# ==========================================
def preprocess_text(text):
    """
    Cleans raw customer text through:
    - Lowercasing and striping HTML/special characters.
    - Word tokenization.
    - Stopword removal.
    - Lemmatization (using NLTK WordNet or native morphological rules).
    """
    if not isinstance(text, str):
        return ""
        
    # Remove HTML tags using regex
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Lowercase and replace special characters/punctuation with spacing
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    
    # Simple whitespace tokenization
    tokens = text.split()
    
    cleaned_tokens = []
    for token in tokens:
        # Stopword removal
        if token in stop_words_set or len(token) <= 1:
            continue
            
        # Lemmatization
        if USE_NLTK:
            # WordNet lemmatization
            lemma = lemmatizer.lemmatize(token, pos='v') # verb focus
            lemma = lemmatizer.lemmatize(lemma, pos='n') # noun fallback
        else:
            # Basic suffix strip rules (morphological fallback)
            lemma = token
            if token.endswith('ing') and len(token) > 5:
                lemma = token[:-3]
                if lemma.endswith('charg'): lemma = 'charge'
            elif token.endswith('ed') and len(token) > 4:
                lemma = token[:-2]
                if lemma.endswith('v'): lemma = 'receive'
            elif token.endswith('es') and not token.endswith('ss'):
                lemma = token[:-2]
            elif token.endswith('s') and not token.endswith('ss') and len(token) > 3:
                lemma = token[:-1]
                
            # Dictionary overrides for common support vocab
            overrides = {
                'crashed': 'crash', 'crashing': 'crash',
                'charged': 'charge', 'charges': 'charge', 'charging': 'charge',
                'billed': 'bill', 'billing': 'bill', 'bills': 'bill',
                'locked': 'lock', 'locking': 'lock', 'locks': 'lock',
                'resetting': 'reset', 'resets': 'reset'
            }
            if lemma in overrides:
                lemma = overrides[lemma]
                
        cleaned_tokens.append(lemma)
        
    return " ".join(cleaned_tokens)

# ==========================================
# 3. MACHINE LEARNING MODEL PIPELINE
# ==========================================
class TicketClassifier:
    """
    Handles TF-IDF Vectorization, Classifier Training, scoring and pipeline storage.
    """
    def __init__(self):
        # We use standard Logistic Regression (works extremely well with TF-IDF and multi-class)
        # For small-medium NLP text, Logistic Regression or LinearSVC is standard, robust, and fast.
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1000, sublinear_tf=True)
        self.model = LogisticRegression(C=1.0, class_weight='balanced', random_state=42, max_iter=1000)
        self.is_trained = False
        
    def fit(self, X, y):
        print("Vectorizing support tickets using TF-IDF (Unigrams & Bigrams)...")
        X_vectors = self.vectorizer.fit_transform(X)
        
        print("Fitting Multinomial Logistic Regression model...")
        self.model.fit(X_vectors, y)
        self.is_trained = True
        return self
        
    def predict(self, X):
        if not self.is_trained:
            raise ValueError("Model is not trained yet! Fit the classifier first.")
        X_vectors = self.vectorizer.transform(X)
        return self.model.predict(X_vectors)
        
    def predict_proba(self, X):
        if not self.is_trained:
            raise ValueError("Model is not trained yet!")
        X_vectors = self.vectorizer.transform(X)
        return self.model.predict_proba(X_vectors)

# ==========================================
# 4. PRIORITY TAGGING LOGIC (RULE-BASED + NLP)
# ==========================================
def determine_priority_and_action(text, predicted_category):
    """
    Rule-based prioritization engine:
    1. Scan text for high-severity emergency keywords (outages, security, financial errors).
    2. Assess standard category SLA baseline.
    3. Output custom Action required triggers.
    """
    text_lower = text.lower()
    
    # Critical High-Urgency Keywords
    critical_triggers = [
        'broken', 'down', 'security', 'leak', 'urgent', 'outage',
        'cannot access', 'charging me twice', 'hack', 'compromised',
        'emergency', 'asap', 'double billing', 'suspended'
    ]
    
    # Flag checks
    has_critical_keyword = any(trigger in text_lower for trigger in critical_triggers)
    
    # Core Logic Table
    if has_critical_keyword:
        priority = "High"
        if predicted_category == "Technical Issue":
            action = "Route to DevOps/SysAdmin Team for immediate production hotfix."
        elif predicted_category == "Billing/Invoicing":
            action = "Route to Billing escalations team for immediate ledger adjustment and refund."
        elif predicted_category == "Account Access":
            action = "Escalate to Customer Trust & Safety for manual multi-factor verification."
        else:
            action = "Route to Tier-2 Customer Success team for expedited scoping."
            
    elif predicted_category == "Technical Issue":
        priority = "Medium"
        action = "Assign to Technical Support Queue (Standard SLA: 12 Hours)."
        
    elif predicted_category == "Billing/Invoicing":
        priority = "Medium"
        action = "Assign to Finance Support Queue (Standard SLA: 24 Hours)."
        
    elif predicted_category == "Account Access":
        priority = "Medium"
        action = "Assign to Identity Verification Queue (Standard SLA: 4 Hours)."
        
    else: # Feature Request & general inquiry
        priority = "Low"
        action = "File under Product Roadmap backlog for next monthly sprint scoping."
        
    return priority, action

# ==========================================
# 5. CORE INFERENCE INTERFACE
# ==========================================
class SupportTicketPipeline:
    def __init__(self, classifier):
        self.classifier = classifier
        
    def classify_new_ticket(self, raw_ticket_text):
        """
        Main client entry point:
        1. Preprocess raw text.
        2. Vectorize and Predict Category (with ML confidence).
        3. Assign Priority and Action Workflow.
        4. Package into structured dictionary response.
        """
        # Step 1: Preprocess text
        cleaned = preprocess_text(raw_ticket_text)
        
        # Edge case: If ticket is empty or contains no valid tokens
        if not cleaned.strip():
            return {
                "Category": "Technical Issue",
                "Priority": "Low",
                "Action_Required": "Prompt customer for additional ticket detail.",
                "Confidence_Scores": {},
                "Cleaned_Text": ""
            }
            
        # Step 2: ML Inference
        pred_category = self.classifier.predict([cleaned])[0]
        prob_scores = self.classifier.predict_proba([cleaned])[0]
        
        # Package confidence scores
        classes = self.classifier.model.classes_
        confidence_dict = {classes[i]: round(float(prob_scores[i]), 4) for i in range(len(classes))}
        
        # Step 3: Priority & Workflow Matching
        priority, action = determine_priority_and_action(raw_ticket_text, pred_category)
        
        # Detect which keywords triggered priority if High
        detected_keywords = []
        if priority == "High":
            critical_triggers = [
                'broken', 'down', 'security', 'leak', 'urgent', 'outage',
                'cannot access', 'charging me twice', 'hack', 'compromised',
                'emergency', 'asap', 'double billing'
            ]
            detected_keywords = [w for w in critical_triggers if w in raw_ticket_text.lower()]
            
        return {
            "Category": pred_category,
            "Priority": priority,
            "Action_Required": action,
            "Confidence_Scores": confidence_dict,
            "Cleaned_Text": cleaned,
            "Detected_Urgency_Keywords": detected_keywords
        }

# ==========================================
# EVALUATION & CHART VISUALIZATIONS (FOR JUPYTER)
# ==========================================
def plot_evaluation_charts(y_test, y_pred, df_data):
    """
    Renders Seaborn and Matplotlib visualization grids for NLP diagnosis.
    """
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Chart 1: Category Distribution in Synthetic Dataset
    sns.countplot(data=df_data, x='category', hue='category', ax=axes[0], 
                  palette='viridis', legend=False)
    axes[0].set_title("Dataset Distribution by Ticket Category", fontsize=14, pad=10)
    axes[0].set_xlabel("Support Ticket Categories", fontsize=12)
    axes[0].set_ylabel("Record Count", fontsize=12)
    axes[0].tick_params(axis='x', rotation=15)
    
    # Chart 2: Model Performance Confusion Matrix Heatmap
    labels = sorted(list(set(y_test)))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, 
                ax=axes[1], cbar=False, annot_kws={"size": 14})
    axes[1].set_title("Classifier Confusion Matrix", fontsize=14, pad=10)
    axes[1].set_xlabel("Predicted Categories", fontsize=12)
    axes[1].set_ylabel("True Ground-Truth Categories", fontsize=12)
    
    plt.tight_layout()
    plt.show()

# ==========================================
# MAIN EXECUTION ENTRY POINT
# ==========================================
if __name__ == "__main__":
    print("="*60)
    print("STARTING SUPPORT TICKET CLASSIFICATION MACHINE LEARNING PIPELINE")
    print("="*60)
    
    # 1. Generate Synthetic Dataset (150 tickets)
    print("Generating Synthetic Support Ticket Dataset (150 sample tickets)...")
    df = generate_synthetic_dataset(num_rows=150, seed=42)
    print(f"Dataset successfully created. Shape: {df.shape}")
    print(df.head(3))
    print("-" * 50)
    
    # 2. Run Preprocessing on all tickets
    print("Applying token preprocessing & lemmatization on datasets...")
    df['cleaned_text'] = df['customer_text'].apply(preprocess_text)
    print("Example raw text: ", df['customer_text'].iloc[0])
    print("Example cleaned text: ", df['cleaned_text'].iloc[0])
    print("-" * 50)
    
    # 3. Model Training (80/20 Train-Test split)
    X = df['cleaned_text']
    y = df['category']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    # Fit classifier
    classifier = TicketClassifier()
    classifier.fit(X_train, y_train)
    print("-" * 50)
    
    # 4. Model Evaluation
    y_pred = classifier.predict(X_test)
    print("\nMODEL PERFORMANCE EVALUATION REPORT:")
    print(classification_report(y_test, y_pred))
    
    # 5. Build full support pipeline
    pipeline = SupportTicketPipeline(classifier)
    
    # 6. Test on custom complex inference tickets
    test_tickets = [
        "URGENT REQUEST: Our central production AWS database crashed with a fatal code 500 error! Our customers can not access their accounts! Please look into this ASAP.",
        "Hi, can someone help me reset my account password? I was locked out after typing the wrong password too many times.",
        "Hi customer success, I would love to request a dark mode theme for our analytics reporting layout so it is easier on my eyes.",
        "Hello, I was charged twice for invoice #1024-C this morning. Can you please check the transactions and issue a double billing refund? Thank you!"
    ]
    
    print("\n" + "="*50)
    print("RUNNING LIVE CLIENT INFERENCE DEMO")
    print("="*50)
    for idx, t_text in enumerate(test_tickets):
        result = pipeline.classify_new_ticket(t_text)
        print(f"\n[Ticket {idx+1} Raw Input]: {t_text}")
        print(f" -> Predicted Category:  \033[94m{result['Category']}\033[0m")
        print(f" -> Assigned Priority:   \033[91m{result['Priority']}\033[0m")
        print(f" -> Action Required:     {result['Action_Required']}")
        print(f" -> Confidence Scores:   {result['Confidence_Scores']}")
        if result['Detected_Urgency_Keywords']:
            print(f" -> Urgency Keywords:   {result['Detected_Urgency_Keywords']}")
            
    print("\n" + "="*50)
    print("Pipeline compilation completed successfully! Run in Jupyter to see plots.")
    print("="*60)
    
    # Uncomment when running inside active notebook to display charts
    # plot_evaluation_charts(y_test, y_pred, df)

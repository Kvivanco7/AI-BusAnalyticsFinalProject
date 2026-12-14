# NLP In Manufacturing Setting
Uses Natural Language Processing (NLP) and machine learning to classify enterprise documents into their originating platform (Slack, Gmail, Jira, GitHub, Confluence, etc.) using textual content. The project is inspired by Toyota's GearPull knowledge management concept, where quickly organizing and locating enterprise documentation can improve operational efficiency and reduce time spent searching for information.

Business Goal: Improve enterprise knowledge organization by automatically classifying documents according to their source. Better document organization can support future knowledge retrieval systems and help employees locate relevant information more efficiently during troubleshooting and operational incidents.

# Dataset Used
Hugging Face: EnterpriseRAG-Bench

Dataset: onyx-dot-app/EnterpriseRAG-Bench

- Contains Over 500,000 enterprise documents from multiple internal business systems.
- Documents originate from email systems, collaboration platforms, project management tools, and knowledge bases.
- A random sample of 50,000 records was used for model training and evaluation to reduce processing time.
- Classification Target: source_type

# Source Types
| Source | Descripation |
|---|---|
| Slack | Internal communication messages |
| Gmail | Email communications |
| Linear | Project management records |
| Google_drive | Shared documentation and files |
| hubspot | CRM and customer records |
| firefiles | Meeting transcripts |
| github | Development repositories and code discussions |
| jira | Support tickets and issue tracking |
| confluence | Knowledge base and documentation articles |

# Features Used
| Feature | Descripation |
|---|---|
| title | Document title |
| content | Main document text |
| source_type | Target classification label |

# Method
1) Data Inspection: Examined dataset dimensions, missing values, and source-type distributions before preprocessing.
2) Missing Value Handling: Missing values in title and content were replaced with empty strings.
3) Text Preprocessing: Documents were converted to lowercase, punctuation and numerical values were removed, stopwords were removed, tokenization was performed using NLTK, and words were lemmatized to their root forms.
4) Feature Engineering: Document titles and content were combined into a single text feature and transformed using TF-IDF vectorization with unigrams and bigrams (max_features=10,000).
5) Train/Test Split: Stratified 80/20 split using random state 42 while preserving class distributions.
6) Classification Models: Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Machine (SVM).
7) Evaluation Metrics: Accuracy, Precision, Recall, and F1 Score.
8) Visualization: Class distribution chart showing document counts by source type.

# Results based on 10% of dataset
The reason I used only 10% of 500k is because it would take too long to run the script and it would break my laptop.

| Model | Accuracy | Precision | Recall | F1 Score|*
|---|---|---|---|---|---|
| Logistic Regression | .9396 | .9438 | .9396 | .9301 |
| Naive Bayes | .9930 | .9930 | .9930 | .9927 |
| **Linear SVM** | **.9980** | **.9980** | **.9980** | **.9980** |

# Future Archietecture
- Implement a Retrieval-Augmented Generation (RAG) architecture.
- Compare semantic embeddings against TF-IDF features.
- Evaluate retrieval-based metrics such as Recall@K and Mean Reciprocal Rank (MRR).
- Integrate large language models (LLMs) to provide summarized answers from enterprise documents.
- Build an end-to-end knowledge retrieval system similar to Toyota's GearPull platform.
- Measure the impact of NLP retrieval systems on incident resolution time and manufacturing downtime.

# Imports used
- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Hugging Face Datasets
# Machine Learning Models
- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

# Adding AI to a Restaurant (Multilingual NLP, FAISS Chatbot & Recommender)

A three-module **Multilingual (Arabic & English) Restaurant AI Suite** built with **FAISS**, **Sentence-Transformers**, and **Fine-Tuned GPT-2**, featuring an **Arabic FAQ Chatbot**, an **Order-History Meal Recommendation Engine**, and a **Creative Menu-Name Generator**.

---

## Suite Architecture

```mermaid
flowchart TD
    RES[Multilingual Restaurant AI Suite]

    RES --> M1[1. Arabic Restaurant Q&A Chatbot]
    M1 --> M1A[AR_QA.csv -> Multilingual Embeddings<br/>distiluse-base-multilingual-cased-v1]
    M1A --> M1B[(FAISS IndexFlatIP + L2 Norm)]
    M1B --> M1C[Nearest-Match Arabic Query Retrieval]

    RES --> M2[2. Meal Recommendation Engine]
    M2 --> M2A[Arabic Ingredients -> Multilingual Embeddings]
    M2A --> M2B[Precomputed Cosine Similarity Matrix]
    M2B --> M2C[Order-History Recommendations + Arabic RTL Plots]

    RES --> M3[3. Creative Meal Name Generator]
    M3 --> M3A[meals_names.txt -> Fine-Tuned GPT-2 - 32 Epochs]
    M3A --> M3B[Generative Menu Item Naming]
```

---

## Modules Included

### 1. Arabic Restaurant Q&A Chatbot (`chatbot/`)
- **Notebooks:** `0306.ipynb` (Vector Index Builder), `0307.ipynb` (Live Q&A Retrieval)
- **Datasets:** `AR_QA.csv`, `indian_food.csv`
- **Highlights:**
  - Encodes Arabic customer questions with **`sentence-transformers/distiluse-base-multilingual-cased-v1`**.
  - Normalizes vectors (`faiss.normalize_L2`) and builds a persistent **FAISS `IndexFlatIP`** inner-product index (`QA_faiss_index.bin`) for fast cosine-equivalent semantic search.

### 2. Personalized Meal Recommendation System (`Find_meals/`)
- **Notebooks:** `Similarity matrix.ipynb` (Matrix Builder), `Find_right_meals.ipynb` (Recommender & Visualization)
- **Dataset:** `indian_food.zip`
- **Highlights:**
  - Encodes Arabic meal ingredients (`ARingredients`) using multilingual sentence embeddings and precomputes `cosine_similarity_matrix.npy`.
  - Recommends dishes tailored to a customer's `previous_orders` (`get_recipe_recommendations_from_previous_orders`) and renders properly shaped Arabic RTL charts using `arabic_reshaper` and `python-bidi`.

### 3. Creative Meal Name Generator (`Meal_names/`)
- **Notebooks:** `FineTune-GPT-2.ipynb` (Training), `Meal_names_generate.ipynb` (Generation)
- **Dataset:** `meals_names.txt`
- **Highlights:**
  - Fine-tunes **`gpt2`** (`GPT2LMHeadModel`) for 32 epochs with `DataCollatorForLanguageModeling` (`mlm=False`) on curated meal names.
  - Generates creative and fun menu item names on demand from seed prompts.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Multilingual Embeddings & Vector Search** | `sentence-transformers` (`distiluse-base-multilingual-cased-v1`), **FAISS** (`faiss-cpu`) |
| **Generative Language Modeling** | Hugging Face `transformers` (`GPT2LMHeadModel`, `Trainer`), PyTorch |
| **Data & Arabic Visualization** | `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `arabic-reshaper`, `python-bidi` |

---

## Project Structure

```text
Adding-artificial-intelligence-to-a-restaurant/
├── chatbot/
│   ├── 0306.ipynb                    # Build multilingual FAISS index from AR_QA.csv
│   ├── 0307.ipynb                    # Query FAISS index for Arabic Q&A retrieval
│   ├── AR_QA.csv
│   └── indian_food.csv
├── Find_meals/
│   ├── Similarity matrix.ipynb       # Compute ingredient embeddings & cosine similarity matrix
│   ├── Find_right_meals.ipynb        # Order-history meal recommendations & Arabic plots
│   └── indian_food.zip
├── Meal_names/
│   ├── FineTune-GPT-2.ipynb          # Fine-tune GPT-2 (32 epochs) on meals_names.txt
│   ├── Meal_names_generate.ipynb     # Generate creative menu names from fine-tuned GPT-2
│   └── meals_names.txt
└── README.md
```

---

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/ZiadAdelKhalifa/Adding-artificial-intelligence-to-a-restaurant.git
cd Adding-artificial-intelligence-to-a-restaurant
```

### 2. Install Dependencies

```bash
pip install torch transformers sentence-transformers faiss-cpu scikit-learn pandas numpy matplotlib arabic-reshaper python-bidi jupyter
```

### 3. Run Any Module

Open the notebooks in **Google Colab** (GPU recommended for GPT-2 fine-tuning) or **Jupyter Lab**, update `working_folder` to your local or Google Drive directory, and run the index-building/training notebook before the inference notebook.

# Vibe Matcher

Vibe Matcher is a small AI project that matches your outfits to your mood, or vibe; you just type something like "urban chic" or "cozy winter," and it uses an AI embedding to find similar fashion items.

---

## Project Files

```
.
├── app.py                  # Main Streamlit app
├── notebook/notebook.ipynb # Notebook version for testing
├── requirements.txt        # All dependencies
├── .env                    # Your OpenAI API key
├── .gitignore              # Files to ignore in git
└── README.md               # This file
```

---

## Setup

1. **Clone the project**
   ```bash
   git clone https://github.com/iamdivyanshukumar/Vibe_Matcher.git
   cd vibe-matcher
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your API key**
   Create a `.env` file in the main folder and add:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   ```

---

## Run the App

### Option 1: Streamlit (main app)
```bash
streamlit run app.py
```

---

## Example Inputs
Try vibes like:
- urban chic
- cozy warm winter
- soft pastel romantic

---

## Tech Used
- Python  
- Streamlit  
- OpenAI Embeddings (text-embedding-ada-002)  
- scikit-learn  
- pandas, numpy  

---

## Note
You can modify the product list by editing the code to include additional products or new vibes.
It's great for experimenting with AI-based recommendations.

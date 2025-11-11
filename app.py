import pandas as pd
import numpy as np
import time
import os
import streamlit as st
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

# Page Configuration 
st.set_page_config(
    page_title="Vibe Matcher",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Loading and API Key
load_dotenv()
try:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
except KeyError:
    st.error("Error: OPENAI_API_KEY not found. Please set it in your .env file.")
    st.stop()

# Constants
MODEL = "text-embedding-ada-002"
N_RECOMMENDATIONS = 3
MIN_MATCH_THRESHOLD = 0.3

# Caching the Data and Embeddings
@st.cache_data
def load_data_and_embeddings():
    """
    Loads product data and generates embeddings.
    This function runs only once and its result is cached.
    """
    data = [
        ["Boho Dress", "Flowy earthy tones perfect for festivals and summer days", "boho, free-spirited, festival"],
        ["Cozy Knit Cardigan", "Soft wool cardigan for chilly evenings and winter comfort", "cozy, warm, winter"],
        ["Urban Bomber Jacket", "Sleek black bomber jacket for energetic city vibes", "urban, chic, streetwear"],
        ["Romantic Ruffle Blouse", "Pastel ruffle blouse with soft fabric for date nights", "romantic, soft, feminine"],
        ["Minimalist White Sneakers", "Classic clean design great for everyday casual style", "minimal, casual, comfort"],
        ["Vintage Denim Jeans", "High-waist retro jeans with a relaxed fit", "vintage, retro, casual"],
        ["Athleisure Hoodie", "Comfortable sporty hoodie for active lifestyle", "sporty, casual, energetic"]
    ]
    df = pd.DataFrame(data, columns=["name", "desc", "tags"])
    df["text"] = df["desc"] + " " + df["tags"]

    try:
        texts = df["text"].tolist()
        response = client.embeddings.create(model=MODEL, input=texts)
        embeddings = [d.embedding for d in response.data]
        df["embedding"] = embeddings
        product_embeddings_matrix = np.array(df["embedding"].tolist())
        return df, product_embeddings_matrix
    except Exception as e:
        st.error(f"Error creating embeddings: {e}")
        return None, None

# Enhanced Recommendation Function
def get_recommendations(query, product_embeddings_matrix, dataframe, n=N_RECOMMENDATIONS):
    """
    Finds the top N most similar products for a given query.
    Returns (top_matches, latency, error_message)
    """
    try:
        start_time = time.time()
        q_emb = client.embeddings.create(model=MODEL, input=[query]).data[0].embedding
        sim_scores = cosine_similarity([q_emb], product_embeddings_matrix)[0]
        
        temp_df = dataframe.copy()
        temp_df["similarity"] = sim_scores
        top_n = temp_df.sort_values("similarity", ascending=False).head(n)
        
        latency = time.time() - start_time
        return top_n, latency, None  # Return None for the error message
    
    except Exception as e:
        error_message = f"Error processing query: {e}"
        print(error_message) # Good to log to console for debugging
        return None, 0, error_message # Return the error message to the UI

# Load Data (from cache)
df, product_embeddings = load_data_and_embeddings()

# Build the Streamlit UI
if df is not None:
    st.title("Vibe Matcher Prototype")
    st.write("Enter a 'vibe' (e.g., 'energetic urban chic' or 'cozy winter') to find matching products.")

    # Interactive "Example Vibe" Buttons
    st.write("Need inspiration? Try one of these:")
    
    def set_vibe(vibe):
        """Callback function to update the text input's state."""
        st.session_state.query_input = vibe

    cols = st.columns(3)
    with cols[0]:
        st.button("Urban & Energetic", on_click=set_vibe, args=("energetic urban chic",), use_container_width=True)
    with cols[1]:
        st.button("Soft & Romantic", on_click=set_vibe, args=("soft pastel romantic",), use_container_width=True)
    with cols[2]:
        st.button("Cozy Winter", on_click=set_vibe, args=("cozy warm winter cardigan",), use_container_width=True)

    # Search Input and Button
    # We use a 'key' to allow the buttons to set the value of this text_input
    user_query = st.text_input("Enter your vibe:", key="query_input")

    if st.button("Find My Vibe"):
        query = st.session_state.query_input
        if query:
            with st.spinner("Finding recommendations..."):
                top_matches, latency, error = get_recommendations(user_query, product_embeddings, df)
            
            if error:
                st.error(error) # Display the error from the function
            elif top_matches is not None:
                st.success(f"Found {len(top_matches)} matches in {latency:.2f} seconds.")
                
                best_score = top_matches["similarity"].iloc[0]
                
                # New "Card" Display for Results
                cols = st.columns(N_RECOMMENDATIONS)
                for i, (index, row) in enumerate(top_matches.iterrows()):
                    with cols[i]:
                        with st.container(border=True):
                            st.subheader(f"{i+1}. {row['name']}")
                            st.write(row['desc'])
                            # Use st.metric for a nice visual of the score
                            st.metric(label="Match Quality", 
                                      value=f"{row['similarity']*100:.0f}%",
                                      delta=None) # 'delta' is for changes, 'None' just shows the value

                if best_score < MIN_MATCH_THRESHOLD:
                    st.warning("No strong matches found. Try describing color, mood, or style better.")
        else:
            st.warning("Please enter a vibe to search.")
else:
    st.error("Failed to load data and embeddings. The app cannot start.")
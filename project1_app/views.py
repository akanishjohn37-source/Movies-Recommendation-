import os
import difflib
import pandas as pd
from django.conf import settings
from django.shortcuts import render
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CSV_PATH = os.path.join(settings.BASE_DIR, 'Netflix_Data_new.csv')

df = pd.read_csv(CSV_PATH)
df['Genres'] = df['Main Genre'].fillna('') + ' ' + df['Sub Genres'].fillna('')
df = df[df['Title'].notna()].reset_index(drop=True)

vectorizer = CountVectorizer(stop_words='english')
genre_matrix = vectorizer.fit_transform(df['Genres'])


def index(request):
    return render(request, 'index.html')


def recommend_movie(title, top_n=5):
    title = title.strip().lower()
    all_titles = df['Title'].str.lower().tolist()

    match = difflib.get_close_matches(title, all_titles, n=1, cutoff=0.6)
    if not match:
        return None, []

    matched_title = match[0]
    idx = df[df['Title'].str.lower() == matched_title].index[0]

    # Compute similarity on demand for the matched row to keep memory usage low
    sim_scores = cosine_similarity(genre_matrix[idx], genre_matrix).flatten()
    sorted_indices = sim_scores.argsort()[::-1]
    recommended_titles = [
        df.iloc[i]['Title'] for i in sorted_indices if i != idx
    ][:top_n]
    return df.loc[idx, 'Title'], recommended_titles


def search(request):
    selected_movie = ""
    matched_movie = ""
    recommendations = []

    if request.method == 'POST':
        selected_movie = request.POST.get('query', '').strip()
        if selected_movie:
            matched_movie, recommendations = recommend_movie(selected_movie)

    return render(request, 'search.html', {
        'selected_movie': selected_movie,
        'matched_movie': matched_movie,
        'recommendations': recommendations,
    })

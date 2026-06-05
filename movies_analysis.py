import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("movies.csv")

print("Dataset Shape:", df.shape)

# Keep required columns
df = df[['Movie', 'Overview']]

# Fill missing values
df['Overview'] = df['Overview'].fillna('')

# Convert text to vectors
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['Overview'])

# Calculate similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Create movie index
indices = pd.Series(df.index, index=df['Movie']).drop_duplicates()

# Recommendation Function
def recommend_movies(movie_name, top_n=10):

    if movie_name not in indices:
        print("Movie not found in dataset!")
        return

    idx = indices[movie_name]

    sim_scores = list(enumerate(cosine_sim[idx]))

    sim_scores = sorted(
        sim_scores,
        key=lambda x: x[1],
        reverse=True
    )

    sim_scores = sim_scores[1:top_n+1]

    movie_indices = [i[0] for i in sim_scores]

    recommended_movies = df['Movie'].iloc[movie_indices]
    similarity_scores = [i[1] for i in sim_scores]

    print(f"\nMovies similar to '{movie_name}':\n")

    for movie, score in zip(recommended_movies, similarity_scores):
        print(f"{movie} --> Similarity: {score:.3f}")

    # Visualization
    plt.figure(figsize=(10, 6))
    plt.barh(recommended_movies[::-1], similarity_scores[::-1])

    plt.xlabel("Similarity Score")
    plt.ylabel("Movies")
    plt.title(f"Movies Similar To {movie_name}")

    plt.tight_layout()
    plt.show()


# User Input
movie_name = input("Enter Telugu Movie Name: ")
recommend_movies(movie_name)
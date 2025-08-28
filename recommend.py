import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample dataset
data = {
    "title": ["Avatar", "Titanic", "The Avengers", "Inception", "The Dark Knight"],
    "genre": ["Action Sci-Fi", "Romance Drama", "Action Superhero", "Sci-Fi Thriller", "Action Crime"]
}
df = pd.DataFrame(data)

# Convert genres to vectors
cv = CountVectorizer()
count_matrix = cv.fit_transform(df['genre'])

cosine_sim = cosine_similarity(count_matrix)

def recommend(movie):
    idx = df[df['title'] == movie].index[0]
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    recs = [df.iloc[i[0]].title for i in scores[1:4]]
    return recs

print("Recommendations for Avatar:", recommend("Avatar"))

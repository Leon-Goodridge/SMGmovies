import pandas as pd

ratings = pd.read_csv(
    "data/ratings.csv",
    dtype={
        "userId": "int32",
        "movieId": "int32",
        "rating": "float32",
        "timestamp": "int64"
    }
)

movies = pd.read_csv("data/movies.csv")

print("Ratings shape:", ratings.shape)
print("Movies shape:", movies.shape)

print("\nRatings preview:")
print(ratings.head())

print("\nMovies preview:")
print(movies.head())
import pandas as pd

ratings = pd.read_csv("data/ratings.csv")

# Remove inactive users
user_counts = ratings["userId"].value_counts()
ratings = ratings[ratings["userId"].isin(user_counts[user_counts >= 20].index)]

# Remove unpopular movies
movie_counts = ratings["movieId"].value_counts()
ratings = ratings[ratings["movieId"].isin(movie_counts[movie_counts >= 50].index)]

print("Filtered shape:", ratings.shape)

# Save cleaned data
ratings.to_parquet("data/filtered_ratings.parquet", index=False)

print("Saved filtered data!")
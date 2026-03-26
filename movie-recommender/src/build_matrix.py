import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix

#Load filtered data
ratings = pd.read_parquet("data/filtered_ratings.parquet")

#create mappings (IDs -> index positions)
user_ids = ratings["userId"].unique()
movie_ids = ratings["movieId"].unique()

user_to_idx = {user_id: i for i, user_id in enumerate(user_ids)}
movie_to_idx = {movie_id: i for i, movie_id in enumerate(movie_ids)}

#Convert to indices
user_idx = ratings["userId"].map(user_to_idx)
movie_idx = ratings["movieId"].map(movie_to_idx)

#Build sparse matrix
matrix = csr_matrix(
    (ratings["rating"], (user_idx, movie_idx)),
    shape=(len(user_ids), len(movie_ids))
)

print("Matrix shape:", matrix.shape)
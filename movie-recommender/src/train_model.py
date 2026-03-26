import pandas as pd
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares

#Load filtered ratings
ratings = pd.read_parquet("data/filtered_ratings.parquet")

#Map original IDs to matrix row/column positions
user_ids = ratings["userId"].unique()
movie_ids = ratings["movieId"].unique()

user_to_idx = {user_id: i for i, user_id in enumerate(user_ids)}
movie_to_idx = {movie_id: i for i, movie_id in enumerate(movie_ids)}

#Convert user/movie IDs into matrix indices
user_idx = ratings["userId"].map(user_to_idx)
movie_idx = ratings["movieId"].map(movie_to_idx)

#Build sparse user-item matrix
user_item_matrix = csr_matrix(
    (ratings["rating"], (user_idx, movie_idx)),
    shape=(len(user_ids), len(movie_ids))
)

#ALS expects item-user matrix
item_user_matrix = user_item_matrix.T

#Create and Train model
model = AlternatingLeastSquares(
    factors=20,
    iterations= 15,
    regularization=0.1,
    random_state=42
)

model.fit(item_user_matrix)

print("Model trained!")
print("User factors shape:", model.user_factors.shape)
print("Item factors shape:", model.item_factors.shape)
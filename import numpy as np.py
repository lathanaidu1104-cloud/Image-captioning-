import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------------------------
# 1. Collaborative Filtering (User-based)
# ------------------------------------------------------------
class CollaborativeRecommender:
    """
    User-based collaborative filtering using cosine similarity.
    Recommends items that similar users liked.
    """
    
    def __init__(self):
        # ratings[user_id][item_id] = rating
        self.ratings = defaultdict(dict)
        self.users = set()
        self.items = set()
    
    def add_rating(self, user, item, rating):
        """Add or update a user's rating for an item."""
        self.ratings[user][item] = rating
        self.users.add(user)
        self.items.add(item)
    
    def _cosine_similarity(self, user1, user2):
        """Compute cosine similarity between two users based on items both rated."""
        common_items = set(self.ratings[user1].keys()) & set(self.ratings[user2].keys())
        if not common_items:
            return 0.0
        
        # Extract ratings for common items in same order
        r1 = np.array([self.ratings[user1][item] for item in common_items])
        r2 = np.array([self.ratings[user2][item] for item in common_items])
        
        # Cosine similarity
        dot = np.dot(r1, r2)
        norm1 = np.linalg.norm(r1)
        norm2 = np.linalg.norm(r2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)
    
    def recommend(self, target_user, top_n=3):
        """
        Recommend top_n items for target_user using user-based collaborative filtering.
        Returns list of (item, predicted_score) tuples.
        """
        if target_user not in self.ratings:
            print(f"User '{target_user}' has no ratings yet. Cannot recommend.")
            return []
        
        # Calculate similarity between target user and all other users
        similarities = {}
        for other_user in self.users:
            if other_user == target_user:
                continue
            sim = self._cosine_similarity(target_user, other_user)
            if sim > 0:
                similarities[other_user] = sim
        
        if not similarities:
            print("No similar users found. Try adding more ratings.")
            return []
        
        # Items the target user has already rated
        rated_items = set(self.ratings[target_user].keys())
        
        # Predict scores for unrated items
        scores = defaultdict(float)
        total_sim = defaultdict(float)
        
        for other_user, sim in similarities.items():
            for item, rating in self.ratings[other_user].items():
                if item not in rated_items:
                    scores[item] += sim * rating
                    total_sim[item] += sim
        
        # Normalize and sort
        predictions = []
        for item, score in scores.items():
            if total_sim[item] > 0:
                predictions.append((item, score / total_sim[item]))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_n]


# ------------------------------------------------------------
# 2. Content-Based Filtering (using genres)
# ------------------------------------------------------------
class ContentBasedRecommender:
    """
    Content-based recommender using item features (genres).
    Builds a user profile from rated items and suggests similar items.
    """
    
    def __init__(self, item_features):
        """
        item_features: dict {item_id: set_of_genres_or_keywords}
        """
        self.item_features = item_features
        self.user_ratings = defaultdict(dict)  # user -> {item: rating}
    
    def add_rating(self, user, item, rating):
        """Record a user's rating for an item."""
        self.user_ratings[user][item] = rating
    
    def _build_user_profile(self, user, min_rating=3):
        """
        Build a weighted genre profile for the user based on items they rated >= min_rating.
        Returns a dict {genre: total_weight}
        """
        profile = defaultdict(float)
        for item, rating in self.user_ratings[user].items():
            if rating >= min_rating and item in self.item_features:
                weight = rating  # higher rating -> more important
                for genre in self.item_features[item]:
                    profile[genre] += weight
        return profile
    
    def _cosine_similarity_genre(self, profile, item_genres):
        """Compute cosine similarity between a user profile (vector) and an item's genre set."""
        if not profile or not item_genres:
            return 0.0
        
        # Create vectors for common genres
        all_genres = set(profile.keys()) | set(item_genres)
        vec_profile = np.array([profile.get(g, 0) for g in all_genres])
        vec_item = np.array([1 if g in item_genres else 0 for g in all_genres])
        
        # Cosine similarity
        dot = np.dot(vec_profile, vec_item)
        norm_p = np.linalg.norm(vec_profile)
        norm_i = np.linalg.norm(vec_item)
        if norm_p == 0 or norm_i == 0:
            return 0.0
        return dot / (norm_p * norm_i)
    
    def recommend(self, user, top_n=3, min_rating=3):
        """
        Recommend items for a user based on genre similarity to their profile.
        Excludes items the user has already rated.
        """
        if user not in self.user_ratings:
            print(f"User '{user}' has no ratings. Cannot recommend.")
            return []
        
        profile = self._build_user_profile(user, min_rating)
        if not profile:
            print(f"User '{user}' has no highly rated items (>= {min_rating}) to build a profile.")
            return []
        
        rated_items = set(self.user_ratings[user].keys())
        candidates = [item for item in self.item_features if item not in rated_items]
        
        scores = []
        for item in candidates:
            sim = self._cosine_similarity_genre(profile, self.item_features[item])
            scores.append((item, sim))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]


# ------------------------------------------------------------
# DEMO: Movies dataset with genres and user ratings
# ------------------------------------------------------------
if __name__ == "__main__":
    print("=== SIMPLE RECOMMENDATION SYSTEM DEMO ===\n")
    
    # -------------------------
    # Data: Movies and their genres
    # -------------------------
    movies = {
        "The Dark Knight":     {"Action", "Crime", "Drama"},
        "Inception":           {"Action", "Sci-Fi", "Thriller"},
        "The Godfather":       {"Crime", "Drama"},
        "Pulp Fiction":        {"Crime", "Drama"},
        "Forrest Gump":        {"Drama", "Romance"},
        "The Matrix":          {"Action", "Sci-Fi"},
        "Titanic":             {"Romance", "Drama"},
        "The Hangover":        {"Comedy"},
        "Superbad":            {"Comedy"},
        "Avengers: Endgame":   {"Action", "Sci-Fi", "Adventure"},
    }
    
    # User ratings (user -> movie -> rating 1-5)
    ratings_data = {
        "Alice": {
            "The Dark Knight": 5,
            "Inception": 4,
            "The Godfather": 5,
            "Titanic": 2,
        },
        "Bob": {
            "The Dark Knight": 4,
            "Inception": 5,
            "The Matrix": 5,
            "Avengers: Endgame": 4,
            "The Hangover": 3,
        },
        "Charlie": {
            "Pulp Fiction": 5,
            "The Godfather": 4,
            "Forrest Gump": 4,
            "Titanic": 1,
        },
        "Diana": {
            "Superbad": 5,
            "The Hangover": 4,
            "Avengers: Endgame": 3,
        }
    }
    
    # -------------------------
    # Collaborative Filtering Demo
    # -------------------------
    print("1. COLLABORATIVE FILTERING (User-based)")
    collab = CollaborativeRecommender()
    for user, items in ratings_data.items():
        for movie, rating in items.items():
            collab.add_rating(user, movie, rating)
    
    # Recommend for a user
    test_user = "Alice"
    recs = collab.recommend(test_user, top_n=3)
    print(f"\nRecommendations for {test_user}:")
    if recs:
        for movie, score in recs:
            print(f"   - {movie} (predicted rating: {score:.2f})")
    else:
        print("   No recommendations available.")
    
    # -------------------------
    # Content-Based Filtering Demo
    # -------------------------
    print("\n2. CONTENT-BASED FILTERING (using genres)")
    content = ContentBasedRecommender(movies)
    for user, items in ratings_data.items():
        for movie, rating in items.items():
            content.add_rating(user, movie, rating)
    
    # Recommend for the same user
    recs_cb = content.recommend(test_user, top_n=3, min_rating=3)
    print(f"\nRecommendations for {test_user} (based on genres she likes):")
    if recs_cb:
        for movie, score in recs_cb:
            print(f"   - {movie} (genre similarity: {score:.2f})")
    else:
        print("   No recommendations available.")
    
    # -------------------------
    # Additional: what if a new user only rates one movie?
    # -------------------------
    print("\n--- Additional test: New user 'Eve' rates only 'The Matrix' (5 stars) ---")
    content.add_rating("Eve", "The Matrix", 5)
    recs_eve = content.recommend("Eve", top_n=3)
    if recs_eve:
        print(f"Recommendations for Eve (content-based):")
        for movie, score in recs_eve:
            print(f"   - {movie} (similarity: {score:.2f})")
    else:
        print("   Not enough data.")
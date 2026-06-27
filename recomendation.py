"""
Hybrid Recommendation System
Combines Collaborative Filtering + Content-Based Filtering for movies, books, and products.
"""

import numpy as np
from collections import defaultdict
import math


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────

ITEMS = {
    # Movies
    "Inception":        {"type": "movie", "genres": ["sci-fi", "thriller", "mystery"], "year": 2010, "rating": 8.8},
    "The Matrix":       {"type": "movie", "genres": ["sci-fi", "action"],              "year": 1999, "rating": 8.7},
    "Interstellar":     {"type": "movie", "genres": ["sci-fi", "drama"],               "year": 2014, "rating": 8.6},
    "The Dark Knight":  {"type": "movie", "genres": ["action", "thriller"],            "year": 2008, "rating": 9.0},
    "Parasite":         {"type": "movie", "genres": ["thriller", "drama"],             "year": 2019, "rating": 8.6},
    "Toy Story":        {"type": "movie", "genres": ["animation", "family"],           "year": 1995, "rating": 8.3},
    "The Godfather":    {"type": "movie", "genres": ["drama", "crime"],                "year": 1972, "rating": 9.2},
    "Avengers":         {"type": "movie", "genres": ["action", "sci-fi"],              "year": 2012, "rating": 8.0},

    # Books
    "Dune":             {"type": "book", "genres": ["sci-fi", "adventure"],            "year": 1965, "rating": 8.7},
    "1984":             {"type": "book", "genres": ["sci-fi", "dystopia"],             "year": 1949, "rating": 8.8},
    "Atomic Habits":    {"type": "book", "genres": ["self-help", "productivity"],      "year": 2018, "rating": 8.5},
    "The Alchemist":    {"type": "book", "genres": ["adventure", "philosophy"],        "year": 1988, "rating": 8.4},
    "Sapiens":          {"type": "book", "genres": ["history", "non-fiction"],         "year": 2011, "rating": 8.6},
    "Harry Potter":     {"type": "book", "genres": ["fantasy", "adventure"],           "year": 1997, "rating": 8.9},
    "Rich Dad Poor Dad":{"type": "book", "genres": ["finance", "self-help"],           "year": 1997, "rating": 8.1},

    # Products
    "MacBook Pro":      {"type": "product", "genres": ["tech", "laptop"],              "year": 2023, "rating": 9.0},
    "AirPods Pro":      {"type": "product", "genres": ["tech", "audio"],               "year": 2022, "rating": 8.8},
    "Kindle Paperwhite":{"type": "product", "genres": ["tech", "reading"],             "year": 2022, "rating": 8.7},
    "Nike Air Max":     {"type": "product", "genres": ["fashion", "sports"],           "year": 2023, "rating": 8.5},
    "Yoga Mat":         {"type": "product", "genres": ["fitness", "sports"],           "year": 2023, "rating": 8.3},
    "Coffee Maker":     {"type": "product", "genres": ["kitchen", "lifestyle"],        "year": 2022, "rating": 8.4},
}

# User ratings: {user: {item: rating (1-5)}}
USER_RATINGS = {
    "Alice":   {"Inception": 5, "The Matrix": 4, "Interstellar": 5, "Dune": 4, "1984": 3, "MacBook Pro": 5},
    "Bob":     {"The Dark Knight": 5, "Avengers": 4, "The Godfather": 5, "Parasite": 4, "Nike Air Max": 3},
    "Carol":   {"Atomic Habits": 5, "Sapiens": 4, "Rich Dad Poor Dad": 5, "Kindle Paperwhite": 4, "Coffee Maker": 3},
    "Dave":    {"Harry Potter": 5, "The Alchemist": 4, "Toy Story": 5, "Yoga Mat": 4, "AirPods Pro": 4},
    "Eve":     {"Inception": 4, "Dune": 5, "1984": 5, "The Matrix": 3, "Interstellar": 4, "AirPods Pro": 5},
    "Frank":   {"The Dark Knight": 4, "Avengers": 5, "MacBook Pro": 4, "AirPods Pro": 5, "The Matrix": 4},
    "Grace":   {"Parasite": 5, "The Godfather": 4, "Sapiens": 5, "Atomic Habits": 4, "1984": 4},
    "Henry":   {"Harry Potter": 4, "The Alchemist": 5, "Dune": 4, "Coffee Maker": 3, "Yoga Mat": 5},
}


# ─────────────────────────────────────────────
# COLLABORATIVE FILTERING  (User-User)
# ─────────────────────────────────────────────

def pearson_correlation(user1_ratings: dict, user2_ratings: dict) -> float:
    """Pearson correlation between two users based on commonly rated items."""
    common = set(user1_ratings) & set(user2_ratings)
    if len(common) < 2:
        return 0.0

    n = len(common)
    u1 = [user1_ratings[i] for i in common]
    u2 = [user2_ratings[i] for i in common]

    mean1, mean2 = sum(u1) / n, sum(u2) / n
    diff1 = [x - mean1 for x in u1]
    diff2 = [x - mean2 for x in u2]

    num   = sum(a * b for a, b in zip(diff1, diff2))
    denom = math.sqrt(sum(a**2 for a in diff1)) * math.sqrt(sum(b**2 for b in diff2))
    return num / denom if denom else 0.0


def collaborative_recommendations(target_user: str, user_ratings: dict,
                                   top_n: int = 5, n_neighbors: int = 3) -> list:
    """
    User-user collaborative filtering.
    Finds similar users and predicts ratings for unseen items.
    """
    if target_user not in user_ratings:
        return []

    target = user_ratings[target_user]

    # Compute similarity to all other users
    similarities = {}
    for user, ratings in user_ratings.items():
        if user != target_user:
            similarities[user] = pearson_correlation(target, ratings)

    # Pick top-N neighbors (positive similarity only)
    neighbors = sorted(
        [(u, s) for u, s in similarities.items() if s > 0],
        key=lambda x: x[1], reverse=True
    )[:n_neighbors]

    if not neighbors:
        return []

    # Predict scores for items the target hasn't rated
    scores = defaultdict(float)
    sim_sums = defaultdict(float)

    for neighbor, sim in neighbors:
        for item, rating in user_ratings[neighbor].items():
            if item not in target:          # only unseen items
                scores[item]    += sim * rating
                sim_sums[item]  += abs(sim)

    predicted = {
        item: score / sim_sums[item]
        for item, score in scores.items()
        if sim_sums[item] > 0
    }

    ranked = sorted(predicted.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [(item, round(score, 2), "Collaborative") for item, score in ranked]


# ─────────────────────────────────────────────
# CONTENT-BASED FILTERING
# ─────────────────────────────────────────────

def build_user_profile(username: str, user_ratings: dict, items: dict) -> dict:
    """
    Builds a genre-preference profile from the user's rated items.
    Weighted by their given rating.
    """
    profile = defaultdict(float)
    total_weight = 0.0

    for item, rating in user_ratings.get(username, {}).items():
        if item in items:
            weight = rating / 5.0            # normalise to [0,1]
            for genre in items[item]["genres"]:
                profile[genre] += weight
            total_weight += weight

    if total_weight:
        for genre in profile:
            profile[genre] /= total_weight   # normalise profile
    return dict(profile)


def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """Cosine similarity between two sparse genre vectors."""
    keys = set(vec_a) | set(vec_b)
    dot   = sum(vec_a.get(k, 0) * vec_b.get(k, 0) for k in keys)
    norm_a = math.sqrt(sum(v**2 for v in vec_a.values()))
    norm_b = math.sqrt(sum(v**2 for v in vec_b.values()))
    return dot / (norm_a * norm_b) if (norm_a and norm_b) else 0.0


def content_based_recommendations(username: str, user_ratings: dict,
                                   items: dict, top_n: int = 5) -> list:
    """
    Content-based filtering.
    Matches unseen items to the user's genre profile.
    """
    profile = build_user_profile(username, user_ratings, items)
    if not profile:
        return []

    seen = set(user_ratings.get(username, {}))
    scores = {}

    for item, meta in items.items():
        if item in seen:
            continue
        # Build item genre vector (equal weight per genre)
        item_vec = {g: 1.0 for g in meta["genres"]}
        sim = cosine_similarity(profile, item_vec)
        # Blend in global rating as a small quality boost
        quality_boost = meta["rating"] / 10.0
        scores[item] = 0.8 * sim + 0.2 * quality_boost

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [(item, round(score, 2), "Content-Based") for item, score in ranked]


# ─────────────────────────────────────────────
# HYBRID RECOMMENDER
# ─────────────────────────────────────────────

def hybrid_recommendations(username: str, user_ratings: dict, items: dict,
                            top_n: int = 5,
                            collab_weight: float = 0.6,
                            content_weight: float = 0.4) -> list:
    """
    Weighted hybrid of collaborative + content-based scores.
    """
    collab  = {item: score for item, score, _ in
               collaborative_recommendations(username, user_ratings, top_n=20)}
    content = {item: score for item, score, _ in
               content_based_recommendations(username, user_ratings, items, top_n=20)}

    all_items = set(collab) | set(content)

    # Normalise each set to [0,1] before blending
    def normalise(d: dict) -> dict:
        if not d:
            return {}
        mn, mx = min(d.values()), max(d.values())
        rng = mx - mn or 1e-9
        return {k: (v - mn) / rng for k, v in d.items()}

    collab_norm  = normalise(collab)
    content_norm = normalise(content)

    hybrid = {}
    for item in all_items:
        c_score = collab_norm.get(item,  0) * collab_weight
        b_score = content_norm.get(item, 0) * content_weight
        hybrid[item] = c_score + b_score

    ranked = sorted(hybrid.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [(item, round(score, 2), "Hybrid") for item, score in ranked]


# ─────────────────────────────────────────────
# ITEM-BASED COLLABORATIVE FILTERING (bonus)
# ─────────────────────────────────────────────

def item_similarity_matrix(user_ratings: dict) -> dict:
    """Pre-compute item–item cosine similarities from all user ratings."""
    # Build item→user rating dict
    item_vectors = defaultdict(dict)
    for user, ratings in user_ratings.items():
        for item, rating in ratings.items():
            item_vectors[item][user] = rating

    items_list = list(item_vectors.keys())
    matrix = {}

    for i, item_a in enumerate(items_list):
        for item_b in items_list[i+1:]:
            sim = cosine_similarity(item_vectors[item_a], item_vectors[item_b])
            matrix[(item_a, item_b)] = sim
            matrix[(item_b, item_a)] = sim

    return matrix, item_vectors


def item_based_recommendations(username: str, user_ratings: dict,
                                top_n: int = 5) -> list:
    """Item-item collaborative filtering."""
    sim_matrix, item_vectors = item_similarity_matrix(user_ratings)
    liked = {item: r for item, r in user_ratings.get(username, {}).items() if r >= 4}
    seen  = set(user_ratings.get(username, {}))

    scores = defaultdict(float)
    sim_sums = defaultdict(float)

    for liked_item, liked_rating in liked.items():
        for (a, b), sim in sim_matrix.items():
            if a == liked_item and b not in seen and sim > 0:
                scores[b]    += sim * liked_rating
                sim_sums[b]  += sim

    predicted = {
        item: scores[item] / sim_sums[item]
        for item in scores if sim_sums[item] > 0
    }
    ranked = sorted(predicted.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [(item, round(score, 2), "Item-Based CF") for item, score in ranked]


# ─────────────────────────────────────────────
# POPULAR ITEMS FALLBACK
# ─────────────────────────────────────────────

def popular_items(items: dict, user_ratings: dict, seen: set, top_n: int = 5) -> list:
    """Return top-rated unseen items as a cold-start fallback."""
    counts = defaultdict(int)
    total  = defaultdict(float)
    for ratings in user_ratings.values():
        for item, r in ratings.items():
            counts[item] += 1
            total[item]  += r

    popularity = {
        item: (total[item] / counts[item]) * math.log1p(counts[item])
        for item in items if item not in seen and counts[item] > 0
    }
    ranked = sorted(popularity.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [(item, round(score, 2), "Popular") for item, score in ranked]


# ─────────────────────────────────────────────
# PRETTY PRINTER
# ─────────────────────────────────────────────

def print_recommendations(title: str, recs: list, items: dict):
    WIDTH = 68
    print(f"\n{'─'*WIDTH}")
    print(f"  {title}")
    print(f"{'─'*WIDTH}")
    if not recs:
        print("  No recommendations available.")
        return
    print(f"  {'#':<4} {'Item':<22} {'Type':<10} {'Score':<7} {'Genres'}")
    print(f"  {'─'*4} {'─'*22} {'─'*10} {'─'*7} {'─'*20}")
    for idx, (item, score, method) in enumerate(recs, 1):
        meta   = items.get(item, {})
        genres = ", ".join(meta.get("genres", []))
        itype  = meta.get("type", "?")
        print(f"  {idx:<4} {item:<22} {itype:<10} {score:<7.2f} {genres}")
    print(f"{'─'*WIDTH}")


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────

def run_demo():
    print("\n" + "═"*68)
    print("  🎯  HYBRID RECOMMENDATION SYSTEM  —  Demo")
    print("═"*68)

    demo_users = ["Alice", "Bob", "Carol", "NewUser"]

    for user in demo_users:
        print(f"\n\n{'━'*68}")
        print(f"  👤  User: {user}")

        if user in USER_RATINGS:
            rated = USER_RATINGS[user]
            print(f"  📋  Already rated ({len(rated)} items): {', '.join(rated.keys())}")
        else:
            print("  📋  New user — cold start, using popularity fallback")

        # 1. Collaborative filtering (user-user)
        cf_recs = collaborative_recommendations(user, USER_RATINGS, top_n=5)
        print_recommendations(f"[1] User-User Collaborative Filtering → {user}", cf_recs, ITEMS)

        # 2. Item-based collaborative filtering
        ib_recs = item_based_recommendations(user, USER_RATINGS, top_n=5)
        print_recommendations(f"[2] Item-Item Collaborative Filtering → {user}", ib_recs, ITEMS)

        # 3. Content-based filtering
        cb_recs = content_based_recommendations(user, USER_RATINGS, ITEMS, top_n=5)
        print_recommendations(f"[3] Content-Based Filtering → {user}", cb_recs, ITEMS)

        # 4. Hybrid
        if user in USER_RATINGS:
            hy_recs = hybrid_recommendations(user, USER_RATINGS, ITEMS, top_n=5)
            print_recommendations(f"[4] Hybrid (60% CF + 40% CB) → {user}", hy_recs, ITEMS)
        else:
            # Cold-start: fall back to popularity
            seen    = set(USER_RATINGS.get(user, {}))
            pop_recs = popular_items(ITEMS, USER_RATINGS, seen, top_n=5)
            print_recommendations(f"[4] Cold-Start Popularity Fallback → {user}", pop_recs, ITEMS)

    # ── Genre exploration ──
    print("\n\n" + "═"*68)
    print("  🔍  GENRE PROFILES  (what each user likes most)")
    print("═"*68)
    for user in list(USER_RATINGS.keys())[:4]:
        profile = build_user_profile(user, USER_RATINGS, ITEMS)
        top_genres = sorted(profile.items(), key=lambda x: x[1], reverse=True)[:3]
        genre_str  = ", ".join(f"{g} ({v:.2f})" for g, v in top_genres)
        print(f"  {user:<8}: {genre_str}")

    print("\n" + "═"*68)
    print("  ✅  Done!")
    print("═"*68 + "\n")


if __name__ == "__main__":
    run_demo()
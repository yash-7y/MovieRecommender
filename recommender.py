import ast
import difflib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def _safe_parse_list(text):
    if pd.isna(text) or not isinstance(text, str) or text.strip() == '':
        return []
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return []
    if isinstance(parsed, list):
        return parsed
    return []


def _clean_names(items):
    return [item['name'].replace(' ', '') for item in items if isinstance(item, dict) and item.get('name')]


def _extract_director(crew):
    if not isinstance(crew, list):
        return []
    return [member['name'].replace(' ', '') for member in crew if member.get('job') == 'Director']


def _get_top_cast(cast, top_n=5):
    if not isinstance(cast, list):
        return []
    return [member['name'].replace(' ', '') for member in cast[:top_n] if member.get('name')]


class MovieRecommender:
    def __init__(self):
        self.metadata = None
        self.tfidf = None
        self.movie_matrix = None
        self.indices = {}

    def load_data(self, metadata_path, credits_path=None):
        metadata = pd.read_csv(metadata_path, low_memory=False)
        if credits_path:
            credits = pd.read_csv(credits_path, low_memory=False)
            id_col = 'id' if 'id' in credits.columns else 'movie_id' if 'movie_id' in credits.columns else None
            if id_col is None:
                raise ValueError('Credits file must contain either "id" or "movie_id" column.')
            credits = credits[[id_col, 'cast', 'crew']].copy()
            if id_col != 'id':
                credits.rename(columns={id_col: 'id'}, inplace=True)
            credits['cast'] = credits['cast'].apply(_safe_parse_list)
            credits['crew'] = credits['crew'].apply(_safe_parse_list)
            metadata = metadata.merge(credits, on='id', how='left')
        else:
            metadata['cast'] = [[] for _ in range(len(metadata))]
            metadata['crew'] = [[] for _ in range(len(metadata))]

        metadata['title'] = metadata['title'].fillna('').astype(str)
        metadata['overview'] = metadata['overview'].fillna('').astype(str)
        metadata['tagline'] = metadata.get('tagline', pd.Series([''] * len(metadata))).fillna('').astype(str)
        metadata['genres'] = metadata['genres'].apply(_safe_parse_list)
        metadata['keywords'] = metadata.get('keywords', pd.Series([''] * len(metadata))).apply(_safe_parse_list)
        metadata['genres'] = metadata['genres'].apply(_clean_names)
        metadata['keywords'] = metadata['keywords'].apply(_clean_names)
        metadata['cast'] = metadata['cast'].apply(_get_top_cast)
        metadata['director'] = metadata['crew'].apply(_extract_director)

        metadata['combined_features'] = (
            metadata['overview'].fillna('') + ' ' +
            metadata['tagline'].fillna('') + ' ' +
            metadata['genres'].apply(lambda x: ' '.join(x)) + ' ' +
            metadata['keywords'].apply(lambda x: ' '.join(x)) + ' ' +
            metadata['cast'].apply(lambda x: ' '.join(x)) + ' ' +
            metadata['director'].apply(lambda x: ' '.join(x))
        )

        metadata = metadata.reset_index(drop=True)
        self.metadata = metadata
        self.indices = {title.lower(): idx for idx, title in enumerate(metadata['title']) if isinstance(title, str)}

    def fit(self):
        if self.metadata is None:
            raise ValueError('Load data before fitting the model.')

        self.tfidf = TfidfVectorizer(stop_words='english', max_df=0.7, ngram_range=(1, 2))
        self.movie_matrix = self.tfidf.fit_transform(self.metadata['combined_features'])

    def _find_title_index(self, title):
        lower_title = title.lower().strip()
        if lower_title in self.indices:
            return self.indices[lower_title]
        close_matches = difflib.get_close_matches(lower_title, list(self.indices.keys()), n=1, cutoff=0.6)
        if close_matches:
            return self.indices[close_matches[0]]
        raise ValueError(f'Movie title not found: {title}')

    def recommend(self, title, top_n=10):
        if self.movie_matrix is None:
            raise ValueError('Model not fitted. Call fit() first.')
        movie_idx = self._find_title_index(title)
        cosine_similarities = linear_kernel(self.movie_matrix[movie_idx:movie_idx+1], self.movie_matrix).flatten()
        similar_indices = cosine_similarities.argsort()[-top_n-1:-1][::-1]
        recommendations = self.metadata.iloc[similar_indices][['title', 'release_date', 'vote_average']].copy()
        recommendations['score'] = cosine_similarities[similar_indices]
        return recommendations.reset_index(drop=True)

    def get_titles(self):
        return list(self.metadata['title'].astype(str).tolist())

import argparse
from recommender import MovieRecommender


def parse_args():
    parser = argparse.ArgumentParser(description='Content-based movie recommender using TMDB data.')
    parser.add_argument('--metadata', required=True, help='Path to movies_metadata.csv')
    parser.add_argument('--credits', required=False, help='Optional path to credits.csv')
    parser.add_argument('--movie', required=True, help='Movie title for recommendations')
    parser.add_argument('--top_n', type=int, default=10, help='Number of recommendations to return')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    recommender = MovieRecommender()
    recommender.load_data(args.metadata, args.credits)
    recommender.fit()

    try:
        recommendations = recommender.recommend(args.movie, top_n=args.top_n)
    except ValueError as error:
        print(f'Error: {error}')
        titles = recommender.get_titles()
        print('\nAvailable titles (sample):')
        for title in titles[:20]:
            print(f'- {title}')
        raise

    print(f'Recommendations for "{args.movie}":\n')
    for idx, row in recommendations.iterrows():
        print(f'{idx + 1}. {row.title} ({row.release_date}) — score: {row.score:.4f}, vote: {row.vote_average}')

import streamlit as st
from recommender import MovieRecommender


@st.cache_resource
def load_recommender(metadata_path="data/movies_metadata.csv", credits_path="data/credits.csv"):
    recommender = MovieRecommender()
    recommender.load_data(metadata_path, credits_path)
    recommender.fit()
    return recommender


st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

st.title("Movie Recommender")
st.write("Enter a movie title below and get recommendations for similar movies.")

recommender = load_recommender()

movie_title = st.text_input("Movie title", value="The Dark Knight")
top_n = st.slider("How many recommendations to show", min_value=5, max_value=20, value=10)

if st.button("Recommend"):
    if not movie_title.strip():
        st.error("Please enter a movie title.")
    else:
        try:
            recommendations = recommender.recommend(movie_title, top_n=top_n)
            st.success(f"Recommendations for \"{movie_title}\"")
            st.table(
                recommendations[['title', 'release_date', 'vote_average', 'score']]
                .rename(columns={
                    'title': 'Title',
                    'release_date': 'Release Date',
                    'vote_average': 'Vote Average',
                    'score': 'Score'
                })
            )
        except ValueError as error:
            st.error(str(error))
            titles = recommender.get_titles()
            close_matches = [t for t in titles if movie_title.lower() in t.lower()][:10]
            if close_matches:
                st.write("Did you mean:")
                for title in close_matches:
                    st.write(f"- {title}")
            else:
                st.write("No close title matches found. Try another title.")

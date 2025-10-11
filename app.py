from flask import Flask, request, render_template
import requests
import pandas as pd
import pickle
app = Flask(__name__)

# Load in data
movies = pd.read_csv("data_flask/movies.csv")
rated_movies = pd.read_csv(r"data_flask\rated_movies.csv")

mov_rating = pd.read_csv("data/Netflix_Dataset_Rating.csv")
mov_rating_ids = pd.read_csv("data/Netflix_Dataset_Movie.csv")
user_ratings = mov_rating.merge(mov_rating_ids, on="Movie_ID")

movies = pickle.load(open('model.pkl', 'rb'))
similarity = pickle.load(open('similarity.pkl', 'rb'))

# function to fetch movie poster
def fetch_poster_from_title(movie_title):
    api_key = "390e76286265f7638bb6b19d86474639"
    search_url = f"https://api.themoviedb.org/3/search/movie?api_key={api_key}&query={movie_title}"

    try:
        response = requests.get(search_url)
        data = response.json()

        if data.get("results"):
            poster_path = data["results"][0].get("poster_path")
            if poster_path:
                return f"https://image.tmdb.org/t/p/w500/{poster_path}"
        
        # fallback: if no poster found
        return "/static/no-poster.jpg"  # ← make sure you have a default placeholder image in your /static folder
    except Exception as e:
        print(f"Error fetching poster for {movie_title}: {e}")
        return "/static/no-poster.jpg"


# function to get recommended movies
def Recommendation_system(movie_title):
    movie_index = movies[movies['title'] == movie_title].index[0]
    distances = sorted(list(enumerate(similarity[movie_index])), reverse=True, key=lambda x: x[1])
    
    movie_recs = []
    for i in distances[1:20]:
        m = movies.iloc[i[0]].title
        movie_recs.append(m)

    return movie_recs

def Recommendation_system2(movie_title, user_data):
    matches = user_data[user_data["Name"] == movie_title]
    
    if matches.empty:
        print(f"⚠️ No movie found in user_data matching '{movie_title}'")
        return []

    movie_id = matches["Movie_ID"].iloc[0]

    # Find users who rated this movie highly
    good_users = user_data[
        (user_data["Movie_ID"] == movie_id) &
        (user_data["Rating"] >= 4)
    ]["User_ID"].unique()

    if len(good_users) == 0:
        return f"No users rated '{movie_title}' above {4}."
    
    similar_users_ratings = user_data[user_data["User_ID"].isin(good_users)]

    similar_users_ratings = similar_users_ratings[similar_users_ratings["Movie_ID"] != movie_id]
    
    return similar_users_ratings

# Combine predictions from title function and user movie rating matrix
def combined_pred(movie_title, rating_averages, user_data):
    """
    This function prints 19 recommended movies based on calculated similarities using directors, overview, casts and keywords. 
    If the recommended movies are in the user rating database, then the function will sort the recommendations by rating.
    
    Parameters:
    movie_title(str): Movie title
    user_rating(DataFrame): DataFrame with movie ratings and titles included
    
    Returns: None
    
    """
    
    Title_recs = Recommendation_system(movie_title)
    User_recs = Recommendation_system2(movie_title, user_data)
    
    # Filter only movies that exist in the rating_averages
    combined_list = list(set(Title_recs + User_recs))
    matches = rating_averages[rating_averages["Movie_Title"].isin(combined_list)].copy()
    
    if matches.empty:
        no_rating_recs = pd.DataFrame(combined_list, columns=["Movies"])
        no_rating_recs = no_rating_recs.drop_duplicates()
        print("Note: No ratings exist in this database for the recommended movies\n", no_rating_recs)

    else:
        # Sort by average rating descending
        matches = matches.sort_values(by = "Avg_Rating", ascending = False)
        
        # Reorder movies according to sorted ratings
        Rated_recs = matches[["Movie_Title", "Avg_Rating", "Year"]].rename(
            columns={"Movie_Title": "Movies", "Avg_Rating": "Ratings", "Year": "Release Year"}
        )
        
        # Unrated movies
        rated_titles = Rated_recs["Movies"].tolist()
        unrated_titles = [movie for movie in Title_recs if movie not in rated_titles]
        
        Unrated_recs = pd.DataFrame({
            "Movies": unrated_titles,
            "Ratings": [None]*len(unrated_titles),   
        })

        # Combine rated + unrated recommendations
        Final_recs = pd.concat([Rated_recs, Unrated_recs], ignore_index=True)
        Final_recs["Poster"] = Final_recs["Movies"].apply(fetch_poster_from_title)
    
    return Final_recs["Movies"], Final_recs["Poster"]

# home page
@app.route('/')
def home():
    movie_list = movies['title'].tolist()
    return render_template('index.html', movie_list=movie_list)
# recommendation page
@app.route('/recommend', methods=['POST'])
def recommend():
    movie_title = request.form['selected_movie']
    recommended_movie_titles, recommended_movie_posters = combined_pred(movie_title, rated_movies, user_ratings)
    return render_template('index.html', movie_list=movies['title'].tolist(),
                           recommended_movie_titles=recommended_movie_titles,
                           recommended_movie_posters=recommended_movie_posters)

if __name__ == '__main__':
    app.run(debug=True)
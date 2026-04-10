import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Spotify AI", page_icon="🎧", layout="wide")

# ---------------- STYLING ----------------
st.markdown("""
<style>

/* REMOVE DEFAULT TOP SPACE */
.block-container {
    padding-top: 0rem !important;
    padding-bottom: 1rem;
}

/* REMOVE HEADER GAP */
h1, h2, h3 {
    margin-top: 0px !important;
    margin-bottom: 5px !important;
}

/* REMOVE EXTRA SPACE ABOVE MAIN */
[data-testid="stAppViewContainer"] {
    padding-top: 0rem !important;
}

/* SIDEBAR ALIGN FIX */
section[data-testid="stSidebar"] > div {
    padding-top: 0rem !important;
}

/* BODY BACKGROUND */
.main {
    background-color: #0E1117;
}

/* FOOTER */
.footer {
    position: fixed;
    bottom: 0;
    right: 20px;
    color: #B3B3B3;
}

</style>
""", unsafe_allow_html=True)

st.markdown("<div style='margin-top:-20px'></div>", unsafe_allow_html=True)
# ---------------- HEADER ----------------
st.markdown("""
<h1 style="
    text-align:center;
    font-size:55px;
    color:#1DB954;
    margin-top:0px;
    margin-bottom:5px;">
🎧 Spotify AI Recommender
</h1>

<p style="
    text-align:center;
    color:#B3B3B3;
    margin-top:0px;">
Discover music like never before
</p>
""", unsafe_allow_html=True)
# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return pd.read_csv("spotify.csv").dropna()

df = load_data()
filtered_df = df.copy()
# ---------------- HELPER FUNCTION ----------------
def get_initials(name):
    words = name.split()
    return "".join([w[0] for w in words[:2]]).upper()

# ---------------- MODEL ----------------
features = df[['danceability','energy','loudness','speechiness',
               'acousticness','instrumentalness','liveness',
               'valence','tempo','duration_ms']]

scaled = StandardScaler().fit_transform(features)

kmeans = KMeans(n_clusters=5, random_state=42)
df['cluster'] = kmeans.fit_predict(scaled)

# ---------------- SIDEBAR ----------------
# ---------------- SIDEBAR ----------------

st.sidebar.markdown("## 🎧 Spotify Controls")

with st.sidebar.expander("🎵 Genre", expanded=True):
    genre = st.selectbox("Select Genre", ["All"] + list(df['playlist_genre'].unique()))

with st.sidebar.expander("🔥 Popularity"):
    popularity = st.slider("Range", 0, 100, (20, 80))

with st.sidebar.expander("⚡ Audio Features"):
    tempo = st.slider("Tempo (BPM)", 50, 200, (80, 150))
    energy = st.slider("Energy", 0.0, 1.0, (0.3, 0.9))

st.sidebar.divider()

st.sidebar.metric("🎵 Songs", len(filtered_df))

st.sidebar.markdown(f"""
**Current Filters**
- Genre: {genre}
- Popularity: {popularity}
- Tempo: {tempo}
- Energy: {energy}
""")

if st.sidebar.button("🔄 Reset Filters"):
    st.session_state.clear()
    st.rerun()

# ---------------- APPLY FILTERS ----------------

if genre != "All":
    filtered_df = filtered_df[filtered_df['playlist_genre'] == genre]

filtered_df = filtered_df[
    (filtered_df['track_popularity'] >= popularity[0]) &
    (filtered_df['track_popularity'] <= popularity[1]) &
    (filtered_df['tempo'] >= tempo[0]) &
    (filtered_df['tempo'] <= tempo[1]) &
    (filtered_df['energy'] >= energy[0]) &
    (filtered_df['energy'] <= energy[1])
]
# ---------------- STATS ----------------
st.markdown("### 👋 Welcome to Spotify AI")

col1, col2, col3 = st.columns(3)
col1.metric("🎵 Songs", len(df))
col2.metric("🎤 Artists", df['track_artist'].nunique())
col3.metric("🎼 Genres", df['playlist_genre'].nunique())

st.divider()

# ---------------- TRENDING ----------------
st.subheader("🔥 Trending Now")

trending = df.sort_values(by='track_popularity', ascending=False)
trending = trending.drop_duplicates(subset='track_name').head(6)

cols = st.columns(6)

for i, col in enumerate(cols):
    with col:
        song = trending.iloc[i]['track_name']
        initials = get_initials(song)

        st.markdown(f"""
        <div style="
            width:80px;height:80px;
            background:#1DB954;
            border-radius:50%;
            display:flex;
            align-items:center;
            justify-content:center;
            font-size:22px;
            color:white;margin:auto;">
            {initials}
        </div>
        <p style="text-align:center;">{song[:12]}</p>
        """, unsafe_allow_html=True)

# ---------------- SEARCH (INSTANT AUTOCOMPLETE FIX) ----------------

st.markdown("### 🎧 Search & Discover")

search = st.text_input(
    "🔍 Search Song",
    placeholder="Start typing a song name...",
    key="search_box"
)

# 👇 FORCE REAL-TIME UPDATE
search = st.session_state.search_box

if search:
    # Prefix match
    matches = filtered_df[
        filtered_df['track_name'].str.lower().str.startswith(search.lower())
    ]['track_name'].drop_duplicates()

    # Fallback
    if matches.empty:
        matches = filtered_df[
            filtered_df['track_name'].str.lower().str.contains(search.lower())
        ]['track_name'].drop_duplicates()

    matches = matches.head(10)

    if len(matches) > 0:
        selected_song = st.selectbox(
            f"🎯 Suggestions for '{search}'",
            matches,
            key="suggestions_box"
        )
    else:
        st.warning("No matching songs found")
        selected_song = None

else:
    selected_song = st.selectbox(
        "🎵 Select Song",
        filtered_df['track_name'].drop_duplicates().head(100),
        key="default_box"
    )
# ---------------- RECOMMEND FUNCTION ----------------
def recommend(song_name):
    song = df[df['track_name'] == song_name]
    if song.empty:
        return pd.DataFrame()

    cluster = song['cluster'].values[0]

    recs = df[df['cluster'] == cluster][['track_name','track_artist']]
    recs = recs[recs['track_name'] != song_name]

    return recs.drop_duplicates(subset='track_name').head(10)

# ---------------- BUTTON ----------------
if st.button("🚀 Recommend"):
    results = recommend(selected_song)

    st.subheader("🎶 Recommended Songs")

    col1, col2 = st.columns(2)

    for i, row in results.iterrows():
        with col1 if i % 2 == 0 else col2:

            initials = get_initials(row['track_name'])

            # Create card-like layout
            with st.container():

                colA, colB = st.columns([1, 4])

                # Circle initials
                with colA:
                    st.markdown(f"""
                    <div style="
                        width:55px;height:55px;
                        background:#1DB954;
                        border-radius:50%;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        color:white;
                        font-weight:bold;
                        font-size:16px;">
                        {initials}
                    </div>
                    """, unsafe_allow_html=True)

                # Song info
                with colB:
                    st.markdown(f"**🎵 {row['track_name']}**")
                    st.caption(f"👤 {row['track_artist']}")

            st.progress(min((i+1)*10, 100))
            st.markdown("---")
# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
Made with ❤️ by Om
</div>
""", unsafe_allow_html=True)
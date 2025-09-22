# CORD-19 Metadata Analysis

# --- Part 1: Data Loading and Basic Exploration ---

import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import re
from wordcloud import WordCloud

# Load the dataset
# Make sure metadata.csv is in the same folder as this notebook
df = pd.read_csv("metadata.csv", low_memory=False)

# Check dimensions and info
print("Data dimensions (rows, columns):", df.shape)
print("\nData info:")
print(df.info())

# Preview the first 5 rows
df.head()

# Check missing values
print("\nMissing values per column:")
print(df.isnull().sum().sort_values(ascending=False).head(10))

# Summary statistics
print("\nSummary statistics:")
print(df.describe(include="all"))


# --- Part 2: Data Cleaning and Preparation ---

# Convert publish_time to datetime
df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')

# Extract year
df['year'] = df['publish_time'].dt.year

# Create abstract word count
df['abstract_word_count'] = df['abstract'].fillna("").apply(lambda x: len(x.split()))

# Drop rows with missing publish_time if necessary
df_clean = df.dropna(subset=['publish_time'])


# --- Part 3: Data Analysis and Visualization ---

# Publications by year
year_counts = df_clean['year'].value_counts().sort_index()
plt.figure(figsize=(8,5))
plt.bar(year_counts.index, year_counts.values)
plt.title("Publications by Year")
plt.xlabel("Year")
plt.ylabel("Number of Publications")
plt.show()

# Top journals
top_journals = df_clean['journal'].value_counts().head(10)
plt.figure(figsize=(10,5))
top_journals.plot(kind="bar")
plt.title("Top Journals Publishing COVID-19 Research")
plt.xlabel("Journal")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.show()

# Word frequency in titles
titles = " ".join(df_clean['title'].dropna()).lower()
words = re.findall(r'\b[a-z]{4,}\b', titles)
word_freq = Counter(words).most_common(20)
print("Most common words in titles:")
print(word_freq)

# Word cloud
wc = WordCloud(width=800, height=400, background_color="white").generate(" ".join(words))
plt.figure(figsize=(10,6))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.show()

# Distribution by source_x (if available)
if 'source_x' in df_clean.columns:
    source_counts = df_clean['source_x'].value_counts().head(10)
    plt.figure(figsize=(10,5))
    source_counts.plot(kind="bar")
    plt.title("Distribution of Paper Counts by Source")
    plt.xlabel("Source")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.show()


# --- Part 4: Streamlit Application ---

# Save a separate Python file for Streamlit (app.py)
with open("app.py", "w") as f:
    f.write("""import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('metadata.csv', low_memory=False)
df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
df['year'] = df['publish_time'].dt.year

st.title('CORD-19 Data Explorer')
st.write('Simple exploration of COVID-19 research papers')

# Year filter
year_range = st.slider('Select year range', 2015, 2025, (2019, 2021))
filtered = df[df['year'].between(year_range[0], year_range[1])]

# Publications by year
year_counts = filtered['year'].value_counts().sort_index()
fig, ax = plt.subplots()
ax.bar(year_counts.index, year_counts.values)
ax.set_title('Publications by Year')
st.pyplot(fig)

# Show sample data
st.write(filtered.head(10))
""")

print("Notebook analysis complete. A Streamlit app file (app.py) has also been generated. Run it with: streamlit run app.py")

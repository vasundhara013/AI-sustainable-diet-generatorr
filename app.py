import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="EcoBite - Sustainable Food Recommendations",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for futuristic styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Space Grotesk', sans-serif;
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00c6ff, #0072ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        font-size: 1.5rem;
        color: #636e72;
        margin-bottom: 2rem;
    }
    
    .card {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.3);
        margin-bottom: 1.5rem;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #00c6ff, #0072ff);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0, 114, 255, 0.3);
    }
    
    .recommendation-card {
        background: linear-gradient(135deg, #f5f7fa, #c3cfe2);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border-left: 5px solid #0072ff;
        transition: all 0.3s ease;
    }
    
    .recommendation-card:hover {
        transform: translateX(5px);
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #00c6ff, #0072ff);
        color: white;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    
    .footer {
        text-align: center;
        margin-top: 3rem;
        padding: 1.5rem;
        color: #636e72;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# Load data and models
@st.cache_resource
def load_data():
    df = pd.read_csv('cleaned_nutrition.csv')
    df.columns = df.columns.str.strip()
    df = df.dropna()
    
    categorical_cols = ['Region', 'Type', 'Category', 'Allergy']
    for col in categorical_cols:
        df[col] = df[col].astype('category')
    
    numerical_cols = ['Total Weight (gms)', 'Energy(kcal)', 'Proteins', 'Carbohydrates', 
                     'Fats', 'Fiber', 'Carbon Footprint(kg CO2e)']
    for col in numerical_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna(subset=numerical_cols)
    return df

@st.cache_resource
def load_models():
    try:
        rf_model = joblib.load('model.pkl')
        scaler = joblib.load('scaler.pkl')
        feature_columns = joblib.load('feature_columns.pkl')
        return rf_model, scaler, feature_columns
    except:
        st.error("Model files not found. Please make sure model.pkl, scaler.pkl, and feature_columns.pkl are in the same directory.")
        return None, None, None

df = load_data()
rf_model, scaler, feature_columns = load_models()

# Recommendation function
def recommend_food(user_input, top_n=5):
    categorical_features = ['Region', 'Type', 'Category', 'Allergy']
    
    user_df = pd.DataFrame([user_input])    
    user_encoded = pd.get_dummies(user_df, columns=categorical_features, drop_first=True)
        
    for col in feature_columns:
        if col not in user_encoded.columns:
            user_encoded[col] = 0
        
    user_encoded = user_encoded[feature_columns]    
    user_scaled = scaler.transform(user_encoded)        
    predicted_carbon = rf_model.predict(user_scaled)[0]    
    nutritional_cols = ['Total Weight (gms)', 'Energy(kcal)', 'Proteins', 'Carbohydrates', 'Fats', 'Fiber']        
    similarities = []
    
    for idx, row in df.iterrows():        
        region_match = user_input['Region'] in row['Region'] if user_input['Region'] else True
        type_match = user_input['Type'] in row['Type'] if user_input['Type'] else True
        category_match = row['Category'] == user_input['Category'] if user_input['Category'] else True
        allergy_match = user_input['Allergy'] not in row['Allergy'] if user_input['Allergy'] != 'no-allergies' else True
        
        if region_match and type_match and category_match and allergy_match:            
            nutritional_similarity = 0
            for col in nutritional_cols:
                nutritional_similarity += abs(row[col] - user_input[col]) / user_input[col] if user_input[col] != 0 else 0                        
            overall_score = nutritional_similarity + abs(row['Carbon Footprint(kg CO2e)'] - predicted_carbon)
            
            similarities.append((idx, overall_score))
        
    similarities.sort(key=lambda x: x[1])
    top_recommendations = similarities[:top_n]
    
    return top_recommendations, predicted_carbon

# Main app
def main():
    # Header section
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<h1 class="main-header">EcoBite</h1>', unsafe_allow_html=True)
        st.markdown('<p class="sub-header">Discover sustainable food choices that match your preferences and reduce your carbon footprint</p>', unsafe_allow_html=True)
    with col2:
        st.image("https://cdn.pixabay.com/photo/2020/06/12/00/11/ecology-5288872_960_720.png", width=150)
    
    # Navigation
    page = st.sidebar.radio("Navigate", ["🍽️ Get Recommendations", "📊 Explore Data", "🌍 About"])
    
    if page == "🍽️ Get Recommendations":
        get_recommendations()
    elif page == "📊 Explore Data":
        explore_data()
    else:
        about_page()

def get_recommendations():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Your Food Preferences")
    
    col1, col2 = st.columns(2)
    
    with col1:
        region = st.selectbox("🌍 Region", options=["North", "South", "East", "West", "Continental"])
        food_type = st.selectbox("🍽️ Type", options=["Appetizer", "Beverages", "Snacks", "Lunch", "Dinner", "Dry Curry", "Gravy"])
        category = st.radio("🥬 Category", options=["Veg", "Non-veg"])
        allergy = st.selectbox("⚠️ Allergy", options=["no-allergies", "dairy", "gluten", "peanut", "mushroom", "onion", "nightshade"])
    
    with col2:
        total_weight = st.slider("⚖️ Total Weight (gms)", min_value=100, max_value=1000, value=500, step=50)
        energy = st.slider("🔥 Energy (kcal)", min_value=100, max_value=1000, value=300, step=50)
        proteins = st.slider("💪 Proteins (g)", min_value=5, max_value=50, value=15, step=5)
        carbs = st.slider("🍞 Carbohydrates (g)", min_value=10, max_value=100, value=40, step=5)
        fats = st.slider("🥑 Fats (g)", min_value=5, max_value=50, value=10, step=5)
        fiber = st.slider("🌾 Fiber (g)", min_value=0, max_value=20, value=5, step=1)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    if st.button("🌱 Get Sustainable Recommendations", use_container_width=True):
        if rf_model is None:
            st.error("Model not loaded. Please check if model files are available.")
            return
            
        with st.spinner("Finding the most sustainable options for you..."):
            user_input = {
                'Region': region,
                'Type': food_type,
                'Category': category,
                'Allergy': allergy,
                'Total Weight (gms)': total_weight,
                'Energy(kcal)': energy,
                'Proteins': proteins,
                'Carbohydrates': carbs,
                'Fats': fats,
                'Fiber': fiber
            }
            
            recommendations, predicted_carbon = recommend_food(user_input, top_n=5)
            
            # Display predicted carbon footprint
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Predicted Carbon Footprint", f"{predicted_carbon:.2f} kg CO₂e")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Display recommendations
            st.header("🥗 Top Recommendations")
            
            for i, (idx, score) in enumerate(recommendations, 1):
                food = df.iloc[idx]
                
                with st.expander(f"{i}. {food['Food']} | Similarity Score: {score:.4f}"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.write("**Details**")
                        st.write(f"🌍 Region: {food['Region']}")
                        st.write(f"🍽️ Type: {food['Type']}")
                        st.write(f"🥬 Category: {food['Category']}")
                        st.write(f"⚠️ Allergy Info: {food['Allergy']}")
                    
                    with col2:
                        st.write("**Nutrition**")
                        st.write(f"⚖️ Total Weight: {food['Total Weight (gms)']}g")
                        st.write(f"🔥 Energy: {food['Energy(kcal)']} kcal")
                        st.write(f"💪 Proteins: {food['Proteins']}g")
                        st.write(f"🍞 Carbs: {food['Carbohydrates']}g")
                        st.write(f"🥑 Fats: {food['Fats']}g")
                        st.write(f"🌾 Fiber: {food['Fiber']}g")
                    
                    with col3:
                        st.write("**Sustainability**")
                        st.metric("Carbon Footprint", f"{food['Carbon Footprint(kg CO2e)']} kg CO₂e")
                        
                        # Compare with predicted
                        diff = food['Carbon Footprint(kg CO2e)'] - predicted_carbon
                        if diff < 0:
                            st.success(f"{(abs(diff)):.2f} kg CO₂e lower than predicted")
                        else:
                            st.warning(f"{diff:.2f} kg CO₂e higher than predicted")
                    
                    st.write(f"**Ingredients**: {food['Ingredients']}")

def explore_data():
    st.header("📊 Explore Food Sustainability Data")
    
    # Summary statistics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Foods", len(df))
    with col2:
        avg_carbon = df['Carbon Footprint(kg CO2e)'].mean()
        st.metric("Average Carbon Footprint", f"{avg_carbon:.2f} kg CO₂e")
    with col3:
        min_carbon = df['Carbon Footprint(kg CO2e)'].min()
        st.metric("Lowest Carbon Footprint", f"{min_carbon:.2f} kg CO₂e")
    
    # Interactive filters
    st.subheader("Filter Data")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Convert numpy array to list for Streamlit compatibility
        region_options = list(df['Region'].unique())
        regions = st.multiselect("Select Regions", options=region_options, default=region_options)
    
    with col2:
        # Convert numpy array to list for Streamlit compatibility
        category_options = list(df['Category'].unique())
        categories = st.multiselect("Select Categories", options=category_options, default=category_options)
    
    with col3:
        min_carbon_val = float(df['Carbon Footprint(kg CO2e)'].min())
        max_carbon_val = float(df['Carbon Footprint(kg CO2e)'].max())
        min_carbon, max_carbon = st.slider(
            "Carbon Footprint Range (kg CO₂e)",
            min_value=min_carbon_val,
            max_value=max_carbon_val,
            value=(min_carbon_val, max_carbon_val))
    
    # Filter data
    filtered_df = df[
        (df['Region'].isin(regions)) &
        (df['Category'].isin(categories)) &
        (df['Carbon Footprint(kg CO2e)'] >= min_carbon) &
        (df['Carbon Footprint(kg CO2e)'] <= max_carbon)
    ]
    
    # Check if filtered data is empty
    if filtered_df.empty:
        st.warning("No data matches your filters. Please try different filter criteria.")
        return
    
    # Visualizations
    tab1, tab2, tab3 = st.tabs(["Carbon Distribution", "Nutrition Comparison", "Regional Analysis"])
    
    with tab1:
        fig = px.histogram(filtered_df, x='Carbon Footprint(kg CO2e)', 
                          title='Distribution of Carbon Footprint',
                          color='Category',
                          marginal='box')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        nutritional_vars = st.selectbox("Select Nutrient", 
                                       options=['Energy(kcal)', 'Proteins', 'Carbohydrates', 'Fats', 'Fiber'])
        
        fig = px.scatter(filtered_df, x=nutritional_vars, y='Carbon Footprint(kg CO2e)',
                        color='Category', hover_data=['Food'],
                        title=f'Carbon Footprint vs {nutritional_vars}')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        regional_avg = filtered_df.groupby('Region')['Carbon Footprint(kg CO2e)'].mean().reset_index()
        fig = px.bar(regional_avg, x='Region', y='Carbon Footprint(kg CO2e)',
                    title='Average Carbon Footprint by Region',
                    color='Carbon Footprint(kg CO2e)',
                    color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)
    
    # Data table
    st.subheader("Filtered Food Data")
    st.dataframe(filtered_df[['Food', 'Region', 'Category', 'Carbon Footprint(kg CO2e)', 
                             'Energy(kcal)', 'Proteins', 'Carbohydrates', 'Fats', 'Fiber']],
                use_container_width=True)

def about_page():
    st.header("🌍 About EcoBite")
    
    st.markdown("""
    <div class="card">
    <h3>Making Sustainable Food Choices Easy</h3>
    
    EcoBite is an AI-powered platform that helps you discover food options that match your 
    preferences while minimizing your environmental impact. Our recommendation system considers:
    
    - Your nutritional needs and preferences
    - Regional cuisine preferences
    - Dietary restrictions and allergies
    - Environmental impact measured by carbon footprint
    
    <h3>How It Works</h3>
    
    Our machine learning model was trained on a comprehensive dataset of foods with their 
    nutritional information and carbon footprint data. The model predicts the environmental 
    impact of your food preferences and recommends similar options with lower carbon footprints.
    
    <h3>Why It Matters</h3>
    
    Food production accounts for approximately 26% of global greenhouse gas emissions. 
    By making informed choices, we can collectively reduce our environmental impact while 
    still enjoying delicious, nutritious meals.
    
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Key Features")
        st.info("""
        🌱 Personalized food recommendations
        📊 Carbon footprint visualization
        🍽️ Filter by cuisine type and region
        ⚠️ Allergy and dietary restriction filters
        📈 Nutritional information comparison
        """)
    
    with col2:
        st.subheader("Did You Know?")
        st.success("""
        Choosing plant-based options just one day a week can save the equivalent of 
        driving 1,160 miles in carbon emissions per year!
        
        Food transportation accounts for only about 11% of food's carbon footprint - 
        what you eat is more important than where it comes from.
        """)
    
    st.markdown("""
    <div class="footer">
    <p>EcoBite - Making sustainable eating simple and delicious</p>
    <p>Data sourced from comprehensive nutritional databases and carbon footprint studies</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
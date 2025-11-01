import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io


st.set_page_config(
    page_title="Pro Data Analyzer", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    # /* Main Streamlit container */
    .main .block-container {
        padding-top: 2rem;
        padding-right: 5rem;
        padding-left: 5rem;
        padding-bottom: 2rem;
    }
    /* Sidebar header styling */
    .css-1d37eif, .css-1y4p8ic {
        padding: 1rem;
    }
    /* Enhance the overall title */
    .st-emotion-cache-10trblm {
        text-align: center;
        font-size: 2.5rem;
        color: #1f77b4; /* A nice blue color */
    }
    /* Streamlit expander styling */
    .streamlit-expanderHeader {
        font-weight: bold;
        color: #4a4a4a;
    }
    /* Remove default Matplotlib/Seaborn warnings */
    .stAlert {
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.title("💡 Pro Data Analyzer Dashboard")
st.caption("Advanced Data Exploration, Visualization, and Cleaning Tool")



def get_data_from_session():
    """Retrieves the DataFrame or returns None."""
    if "df" not in st.session_state or st.session_state["df"] is None:
        return None
    return st.session_state["df"]

def update_data_in_session(df):
    """Updates the DataFrame in the session state."""
    st.session_state["df"] = df
    return True

def get_column_types(df):
    """Returns lists of numeric and categorical column names."""
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    return numeric_cols, categorical_cols


def render_upload():
    """Handles file upload and basic validation."""
    st.subheader("📁 1. Load Your Dataset")
    st.markdown("Please upload your **CSV** file to begin analysis.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file:
        if uploaded_file.size == 0:
            st.error("❌ Error: The uploaded file is empty. Please upload a non-empty CSV.")
            update_data_in_session(None)
            return

        try:
            df = pd.read_csv(uploaded_file)
            update_data_in_session(df)
            st.success("✅ File uploaded and loaded successfully!")

            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Rows", f"{df.shape[0]:,}")
            col2.metric("Total Columns", df.shape[1])
            col3.metric("Data Size", f"{uploaded_file.size / (1024*1024):.2f} MB")

            with st.expander("🔍 Data Structure and Preview", expanded=True):
                st.write("**First 5 Rows:**")
                st.dataframe(df.head())
                
                st.write("**Column Data Types (Dtypes):**")
                dtypes_df = pd.DataFrame(df.dtypes, columns=['Data Type'])
                dtypes_df.index.name = 'Column Name'
                st.dataframe(dtypes_df)

        except Exception as e:
            st.error(f"❌ Error reading the file: {e}. Please check the file format or corruption.")
            update_data_in_session(None)
    else:
        update_data_in_session(None)
        st.info("Waiting for a CSV file upload...")


def render_summary(df):
    """Displays comprehensive data summary."""
    st.subheader("📊 2. Comprehensive Data Summary")

    with st.expander("📈 Descriptive Statistics (Numeric & Categorical)", expanded=True):
        st.write("Pandas `df.describe()` output:")
        st.dataframe(df.describe(include='all').fillna('-'))

    numeric_cols, _ = get_column_types(df)

    if not numeric_cols:
        st.warning("⚠️ No numeric columns found for Mean, Median, Std Dev calculation.")
        return

    st.markdown("### Key Metrics")
    col1, col2, col3 = st.columns(3)
    
    selected_col = st.sidebar.selectbox("Select Column for Focused Stats:", numeric_cols)
    
    data = df[selected_col].dropna()
    
    if not data.empty:
        mean_val = data.mean() 
        median_val = data.median()
        std_val = data.std()

        col1.metric(f"Mean ({selected_col})", f"{mean_val:.2f}", delta=f"Total: {len(data)} observations")
        col2.metric(f"Median ({selected_col})", f"{median_val:.2f}")
        col3.metric(f"Std Dev ({selected_col})", f"{std_val:.2f}")
    else:
        st.info(f"The column '{selected_col}' is empty or contains only missing values.")


def render_visualization(df):
    """Handles all visualization plots."""
    st.subheader("🖼️ 3. Visual Data Exploration")
    
    numeric_cols, categorical_cols = get_column_types(df)
    
    if not numeric_cols and not categorical_cols:
        st.warning("⚠️ The dataset contains no numeric or categorical columns to plot.")
        return

    col_controls, col_plot = st.columns([1, 3])

    with col_controls:
        plot_type = st.selectbox(
            "Select Plot Type",
            ["Histogram (Distribution)", "Bar Chart (Frequency)", "Box Plot (Outliers)", "Scatter Plot (Relationship)", "Heatmap (Correlation)", "Pairplot (Multi-Variable)"]
        )

        col_to_plot = None
        x_col = None
        y_col = None

        if plot_type in ["Histogram (Distribution)", "Box Plot (Outliers)"]:
            if numeric_cols:
                col_to_plot = st.selectbox("Select Column:", numeric_cols)
            else:
                st.info("No numeric columns available for this plot.")
                return
        
        elif plot_type == "Bar Chart (Frequency)":
            if categorical_cols:
                col_to_plot = st.selectbox("Select Column:", categorical_cols)
            else:
                st.info("No categorical columns available for this plot.")
                return
        
        elif plot_type == "Scatter Plot (Relationship)":
            if len(numeric_cols) >= 2:
                x_col = st.selectbox("Select X-axis:", numeric_cols, index=0)
                y_col_options = [c for c in numeric_cols if c != x_col]
                y_col = st.selectbox("Select Y-axis:", y_col_options, index=0)
            else:
                st.info("Need at least two numeric columns for a Scatter Plot.")
                return

        generate_button = st.button("Generate Plot", key="plot_gen_button")

    with col_plot:
        if generate_button:
            try:
                fig, ax = plt.subplots(figsize=(10, 6))
                
                if plot_type == "Histogram (Distribution)" and col_to_plot:
                    sns.histplot(df[col_to_plot].dropna(), bins=20, kde=True, ax=ax)
                    ax.set_title(f'Distribution of {col_to_plot}')
                
                elif plot_type == "Bar Chart (Frequency)" and col_to_plot:
                    top_n = df[col_to_plot].value_counts().head(20)
                    sns.barplot(x=top_n.index, y=top_n.values, ax=ax, palette="viridis")
                    ax.set_title(f'Frequency of {col_to_plot} (Top 20 Categories)')
                    ax.tick_params(axis='x', rotation=45)
                    ax.set_xlabel(col_to_plot)
                    ax.set_ylabel('Count')

                elif plot_type == "Scatter Plot (Relationship)" and x_col and y_col:
                    sns.scatterplot(data=df, x=x_col, y=y_col, ax=ax)
                    ax.set_title(f'Relationship between {x_col} and {y_col}')

                elif plot_type == "Box Plot (Outliers)" and col_to_plot:
                    sns.boxplot(y=df[col_to_plot], ax=ax, color='skyblue')
                    ax.set_title(f'Box Plot of {col_to_plot} (Outlier Detection)')

                elif plot_type == "Heatmap (Correlation)":
                    corr_matrix = df.corr(numeric_only=True)
                    if corr_matrix.empty:
                        st.warning("No numeric columns to compute correlation.")
                        return
                    fig.set_size_inches(8, 7) 
                    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5, ax=ax)
                    ax.set_title('Correlation Matrix Heatmap')
                    
                elif plot_type == "Pairplot (Multi-Variable)":
                    st.pyplot(sns.pairplot(df[numeric_cols].sample(n=min(500, len(df)), random_state=42), height=2))
                    st.stop() 

                st.pyplot(fig)
                plt.close(fig) 

            except Exception as e:
                st.error(f"❌ Could not generate plot: {e}")
        else:
            st.info(f"Select a plot type and column(s) then click 'Generate Plot' to visualize.")


def render_missing_data(df):
    """Analyzes and cleans missing data."""
    st.subheader("🧹 4. Missing Data Management")
    
    missing_sum = df.isnull().sum()
    total_cells = df.shape[0]
    missing_percentage = (missing_sum / total_cells) * 100
    missing_info_df = pd.DataFrame({
        'Missing Count': missing_sum,
        'Percentage': missing_percentage.round(2)
    }).sort_values(by='Missing Count', ascending=False)
    
    missing_cols = missing_info_df[missing_info_df['Missing Count'] > 0]

    if missing_cols.empty:
        st.success("🎉 Great! Your dataset has no missing values.")
        return

    st.markdown("### Missing Data Overview")
    st.warning(f"Total columns with missing data: **{len(missing_cols)}**")
    st.dataframe(missing_cols)

    with st.expander("👁️ Visualize Missing Data (Heatmap)", expanded=False):
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.heatmap(df.isnull(), cbar=False, cmap='viridis', ax=ax)
        ax.set_title("Visual Representation of Missing Data (White lines = Missing)")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("### Data Cleaning Options")
    
    action = st.radio(
        "Select your cleaning action:", 
        ["Do Nothing", "Drop all rows with any missing value (Default)", "Fill missing numeric values with Mean"],
        index=0
    )

    if action != "Do Nothing":
        st.markdown("---")
        if st.button(f"Confirm & Apply: **{action}**"):
            
            new_df = df.copy() 
            
            if action == "Drop all rows with any missing value (Default)":
                rows_before = len(new_df)
                new_df.dropna(inplace=True)
                rows_after = len(new_df)
                st.success(f"✅ Applied! Dropped **{rows_before - rows_after}** rows.")
            
            elif action == "Fill missing numeric values with Mean":
                numeric_cols, _ = get_column_types(new_df)
                new_df[numeric_cols] = new_df[numeric_cols].fillna(new_df[numeric_cols].mean())
                st.success("✅ Applied! Missing values in numeric columns filled with their respective means.")
                
            update_data_in_session(new_df)
            st.write("---")
            st.markdown(f"**Updated Dataset Preview (after {action}):**")
            st.dataframe(new_df.head())
            st.info("The changes have been saved and applied to the current session.")


def render_download(df):
    """Generates and provides downloadable reports."""
    st.subheader("📥 5. Download Analytical Reports")
    st.info("You can download the full Descriptive Statistics Report or the current cleaned dataset.")

    summary_df = df.describe(include='all').fillna('')
    csv_report = summary_df.to_csv(index=True).encode('utf-8')
    
    st.download_button(
        label="⬇️ Download Descriptive Statistics Report (CSV)",
        data=csv_report,
        file_name="descriptive_report.csv",
        mime="text/csv",
        key="download_summary"
    )

    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    csv_cleaned = buffer.getvalue().encode('utf-8')

    st.download_button(
        label="⬇️ Download Current Dataset (CSV)",
        data=csv_cleaned,
        file_name="cleaned_dataset.csv",
        mime="text/csv",
        key="download_cleaned"
    )
    
    st.markdown("---")
    st.write("The Descriptive Statistics Report includes count, mean, std, min, max for numeric columns, and unique count and top values for categorical columns.")


def render_about():
    """Displays the about section."""
    st.subheader("📖 6. Project Details and Concepts")
    st.markdown("""
    This dashboard is developed as a mini-project to demonstrate end-to-end data analysis workflows.

    ### 🛠️ Core Technologies Used
    | Technology | Role |
    | :--- | :--- |
    | **Streamlit** | Interactive Dashboard and UI creation |
    | **Pandas** | Data structuring, cleaning, and manipulation |
    | **NumPy** | High-performance numerical computations (like Mean, Median) |
    | **Seaborn/Matplotlib** | Advanced statistical visualization and plotting |

    ### ✨ Key Features Implemented
    - Robust CSV File Upload with Validation.
    - Comprehensive Data Summary generation.
    - Interactive Visualization panel covering 6 major plot types.
    - Visual Missing Data Analysis and cleaning options with confirmation.
    - One-click Downloadable Reports.
    
    """)



st.sidebar.title("⚙️ Navigation Panel")

menu_options = {
    "Upload Data": "📁",
    "Data Summary": "📊",
    "Visualization": "🖼️",
    "Missing Data": "🧹",
    "Download Report": "📥",
    "About": "📖"
}

menu_display = [f"{icon} {name}" for name, icon in menu_options.items()]
selected_menu_display = st.sidebar.radio("Select an Analysis Stage:", menu_display)
selected_menu = selected_menu_display.split(' ', 1)[1] 

current_df = get_data_from_session()

if selected_menu == "Upload Data":
    render_upload()

elif current_df is None:
    st.warning("⚠️ Please navigate to **'📁 Upload Data'** and upload a valid CSV file to proceed.")

elif selected_menu == "Data Summary":
    render_summary(current_df)

elif selected_menu == "Visualization":
    render_visualization(current_df)

elif selected_menu == "Missing Data":
    render_missing_data(current_df)

elif selected_menu == "Download Report":
    render_download(current_df)

elif selected_menu == "About":
    render_about()

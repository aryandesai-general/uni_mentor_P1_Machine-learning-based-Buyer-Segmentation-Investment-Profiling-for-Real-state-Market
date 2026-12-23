"""Interactive views of the buyer segmentation pipeline."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.step3_to_6_clustering import fit_segments

DATA = Path(__file__).resolve().parent / 'data'
st.set_page_config(page_title='Real estate buyer profiles', layout='wide')
st.title('Real estate buyer profiles')
st.caption('Aryan Desai · Unified Mentor internship')


@st.cache_data
def get_labels(matrix, k, algorithm):
    return fit_segments(matrix, k, algorithm)[1]


profiles = pd.read_csv(DATA / 'clustered_buyer_profiles.csv').set_index('client_id')
clients = pd.read_csv(DATA / 'cleaned_clients.csv', index_col='client_id')
matrix = pd.read_csv(DATA / 'scaled_features.csv', index_col='client_id').loc[profiles.index]
fields = ['country', 'region', 'client_type', 'acquisition_purpose', 'referral_channel']
frame = profiles.join(clients[fields], validate='one_to_one')
algorithm = st.sidebar.selectbox('Clustering method', ['K-Means', 'Ward'])
k = st.sidebar.slider('Number of groups', 2, 8, 4)
if k == 4:
    column = 'kmeans_cluster' if algorithm == 'K-Means' else 'hierarchical_cluster'
    labels = frame[column]
else:
    labels = get_labels(matrix, k, algorithm)
frame['Group'] = ['Group ' + str(label + 1) for label in labels]
for field in fields[:4]:
    choices = sorted(frame[field].unique())
    selected = st.sidebar.multiselect(field.replace('_', ' ').title(), choices, default=choices)
    frame = frame[frame[field].isin(selected)]
if frame.empty:
    st.info('No buyers match these filters. Select a country, region, client type and purchase purpose to see results.')
    st.stop()

a, b, c, d, e = st.columns(5)
a.metric('Buyers', f'{len(frame):,}')
b.metric('Mean spend per buyer', f"${frame.total_investment.mean():,.0f}")
c.metric('Units per buyer', f'{frame.units_purchased.mean():.2f}')
d.metric('Applied for a loan', f'{frame.loan_applied_encoded.mean():.1%}')
e.metric('Mean satisfaction', f'{frame.satisfaction_score.mean():.2f} / 5')

overview, behavior, geography, summary = st.tabs(['Groups', 'Purchases', 'Geography', 'Group profiles'])
with overview:
    st.caption('Each point represents a buyer. The two axes capture about 20% of variation in the full dataset. Filters change the view while keeping group assignments fixed.')
    st.plotly_chart(px.scatter(frame, x='pca1', y='pca2', color='Group', opacity=0.6,
                               hover_data=['country', 'units_purchased', 'total_investment'],
                               labels={'pca1': 'Principal component 1', 'pca2': 'Principal component 2'}))
    st.bar_chart(frame.Group.value_counts().sort_index(), y_label='Buyers')
with behavior:
    for field in ['acquisition_purpose', 'referral_channel', 'loan_applied_encoded']:
        categories = frame[field]
        if field == 'loan_applied_encoded':
            categories = categories.map({0: 'No', 1: 'Yes'})
        st.subheader({'acquisition_purpose': 'Purchase purpose', 'referral_channel': 'Referral channel',
                      'loan_applied_encoded': 'Loan application'}[field])
        st.bar_chart(pd.crosstab(frame.Group, categories), y_label='Buyers')
with geography:
    for field in ['country', 'region']:
        spending = frame.groupby(field).total_investment.sum().nlargest(10)
        st.plotly_chart(px.bar(spending.reset_index(), x=field, y='total_investment',
                               title=f'Recorded spend by {field} (top 10)',
                               labels={'total_investment': 'Total sale price ($)'}))
with summary:
    st.dataframe(frame.groupby('Group').agg(buyers=('country', 'size'),
                 mean_spend=('total_investment', 'mean'), mean_units=('units_purchased', 'mean'),
                 mean_age=('age', 'mean'), mean_satisfaction=('satisfaction_score', 'mean'),
                 loan_application_share=('loan_applied_encoded', 'mean')).round(3))
    st.caption('Group numbers identify a partition within the selected model. Compare country mix, unit count and spending before interpreting a group.')

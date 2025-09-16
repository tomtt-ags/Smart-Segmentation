# Smart Segmentation: Unlocking Customer Personas with AI

A comprehensive customer segmentation analysis project that uses machine learning to identify distinct customer personas based on shopping behavior, demographics, and spending patterns.

## Overview

This project analyzes customer data from a shopping mall to identify different customer segments using K-Means clustering. The analysis reveals valuable insights about customer behavior that can be used for targeted marketing strategies.

## Features

- **Exploratory Data Analysis (EDA)**: Comprehensive analysis of customer demographics and spending patterns
- **Multiple Segmentation Approaches**: 
  - Income-based segmentation (Annual Income vs Spending Score)
  - Age-based segmentation (Age vs Spending Score)
  - Gender-based segmentation (Gender vs Spending Score)
- **Interactive Visualizations**: 3D scatter plots and detailed cluster visualizations
- **Customer Persona Identification**: Clear profiling of each customer segment

## Customer Segments Identified

### Income-Based Segments (5 clusters)
- **Cluster 0 (Careful High-Earners)**: High income (~88k) but low spending (~17). Cautious, value-driven buyers.
- **Cluster 1 (Standard)**: Average income (~55k) and spending (~50). This is the largest, core customer group.
- **Cluster 2 (Budget Shoppers)**: Low income (~26k) and low spending (~21). Highly price-sensitive.
- **Cluster 3 (Target - High Value)**: High income (~87k) and high spending (~82). The mall's prime target.
- **Cluster 4 (Enthusiasts)**: Low income (~26k) but high spending (~79). Likely young, trend-focused shoppers.

## Dataset

The project uses the Mall Customers dataset which includes:
- Customer ID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

## Requirements

```bash
pandas
numpy
matplotlib
seaborn
plotly
scikit-learn
scipy
```

## Usage

Run the main analysis script:

```bash
python segmentation.py
```

## Results

The analysis provides:
1. Statistical summaries of customer demographics
2. Visual distribution analysis
3. Optimal cluster identification using the Elbow Method
4. Customer segment profiles with actionable insights
5. Interactive 3D visualizations

## Business Applications

- **Targeted Marketing**: Develop specific campaigns for each customer segment
- **Product Placement**: Optimize store layouts based on customer behavior
- **Pricing Strategies**: Implement segment-specific pricing
- **Customer Retention**: Focus on high-value segments
- **Growth Opportunities**: Identify potential in underperforming segments

## Author

Tom - Customer Segmentation Analysis Project

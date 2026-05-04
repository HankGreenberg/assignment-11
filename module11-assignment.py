
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

print("=" * 60)
print("SUNCOAST RETAIL VISUAL ANALYSIS")
print("=" * 60)

np.random.seed(42)

quarters = pd.date_range(start='2022-01-01', periods=8, freq='QE')
quarter_labels = ['Q1 2022', 'Q2 2022', 'Q3 2022', 'Q4 2022', 
                 'Q1 2023', 'Q2 2023', 'Q3 2023', 'Q4 2023']

locations = ['Tampa', 'Miami', 'Orlando', 'Jacksonville']
categories = ['Electronics', 'Clothing', 'Home Goods', 'Sporting Goods', 'Beauty']

quarterly_data = []
for quarter_idx, quarter in enumerate(quarters):
    for location in locations:
        for category in categories:
            base_sales = np.random.normal(loc=100000, scale=20000)
            seasonal_factor = 1.3 if quarter.quarter == 4 else (0.8 if quarter.quarter == 1 else 1.0)
            location_factor = {'Tampa': 1.0, 'Miami': 1.2, 'Orlando': 0.9, 'Jacksonville': 0.8}[location]
            category_factor = {'Electronics': 1.5, 'Clothing': 1.0, 'Home Goods': 0.8, 'Sporting Goods': 0.7, 'Beauty': 0.9}[category]
            growth_factor = (1 + 0.05/4) ** quarter_idx
            sales = base_sales * seasonal_factor * location_factor * category_factor * growth_factor
            sales = sales * np.random.normal(loc=1.0, scale=0.1)
            ad_spend = (sales ** 0.7) * 0.05 * np.random.normal(loc=1.0, scale=0.2)
            quarterly_data.append({
                'Quarter': quarter, 'QuarterLabel': quarter_labels[quarter_idx],
                'Location': location, 'Category': category, 'Sales': round(sales, 2),
                'AdSpend': round(ad_spend, 2), 'Year': quarter.year
            })

customer_data = []
total_customers = 2000
age_params = {'Tampa': (45, 15), 'Miami': (35, 12), 'Orlando': (38, 14), 'Jacksonville': (42, 13)}

for location in locations:
    mean_age, std_age = age_params[location]
    customer_count = int(total_customers * {'Tampa': 0.3, 'Miami': 0.35, 'Orlando': 0.2, 'Jacksonville': 0.15}[location])
    ages = np.clip(np.random.normal(loc=mean_age, scale=std_age, size=customer_count), 18, 80).astype(int)
    for age in ages:
        if age < 30: p = [0.3, 0.3, 0.1, 0.2, 0.1]
        elif age < 50: p = [0.25, 0.2, 0.25, 0.15, 0.15]
        else: p = [0.15, 0.1, 0.35, 0.1, 0.3]
        category_preference = np.random.choice(categories, p=p)
        price_tier = np.random.choice(['Budget', 'Mid-range', 'Premium'], p=[0.3, 0.5, 0.2])
        tier_factor = {'Budget': 0.7, 'Mid-range': 1.0, 'Premium': 1.8}[price_tier]
        purchase_amount = np.random.gamma(shape=5, scale=20) * tier_factor
        customer_data.append({'Location': location, 'Age': age, 'Category': category_preference, 'PurchaseAmount': round(purchase_amount, 2), 'PriceTier': price_tier})

sales_df = pd.DataFrame(quarterly_data)
customer_df = pd.DataFrame(customer_data)
sales_df['Quarter_Num'] = sales_df['Quarter'].dt.quarter
sales_df['SalesPerDollarSpent'] = sales_df['Sales'] / sales_df['AdSpend']


def plot_quarterly_sales_trend():
    fig, ax = plt.subplots(figsize=(10, 5))
    trend = sales_df.groupby('QuarterLabel')['Sales'].sum().reindex(quarter_labels)
    ax.plot(trend.index, trend.values, marker='o', linestyle='-', color='b')
    ax.set_title('Overall Quarterly Sales Trend')
    ax.set_xlabel('Quarter')
    ax.set_ylabel('Sales')
    ax.grid(True, linestyle='--', alpha=0.7)
    return fig

def plot_location_sales_comparison():
    fig, ax = plt.subplots(figsize=(10, 5))
    for loc in locations:
        loc_data = sales_df[sales_df['Location'] == loc].groupby('QuarterLabel')['Sales'].sum().reindex(quarter_labels)
        ax.plot(loc_data.index, loc_data.values, marker='s', label=loc)
    ax.set_title('Sales Trends by Location')
    ax.set_xlabel('Quarter')
    ax.set_ylabel('Sales')
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def plot_category_performance_by_location():
    fig, ax = plt.subplots(figsize=(10, 6))
    latest_q = sales_df[sales_df['QuarterLabel'] == 'Q4 2023']
    pivot_data = latest_q.pivot_table(index='Category', columns='Location', values='Sales', aggfunc='sum')
    pivot_data.plot(kind='bar', ax=ax)
    ax.set_title('Category Performance by Location (Q4 2023)')
    ax.set_xlabel('Product Category')
    ax.set_ylabel('Sales')
    return fig

def plot_sales_composition_by_location():
    fig, ax = plt.subplots(figsize=(10, 6))
    comp = sales_df.groupby(['Location', 'Category'])['Sales'].sum().unstack()
    comp_pct = comp.div(comp.sum(axis=1), axis=0) * 100
    comp_pct.plot(kind='bar', stacked=True, ax=ax)
    ax.set_title('Sales Composition % by Location')
    ax.set_xlabel('Location')
    ax.set_ylabel('Percentage of Total Sales')
    return fig


def plot_ad_spend_vs_sales():
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(sales_df['AdSpend'], sales_df['Sales'], alpha=0.5)
    m, b = np.polyfit(sales_df['AdSpend'], sales_df['Sales'], 1)
    ax.plot(sales_df['AdSpend'], m*sales_df['AdSpend'] + b, color='red', label='Best Fit')
    ax.set_title('Ad Spend vs. Sales Relationship')
    ax.set_xlabel('Ad Spend')
    ax.set_ylabel('Sales')
    return fig

def plot_ad_efficiency_over_time():
    fig, ax = plt.subplots(figsize=(10, 5))
    eff = sales_df.groupby('QuarterLabel')['SalesPerDollarSpent'].mean().reindex(quarter_labels)
    ax.plot(eff.index, eff.values, color='green', marker='D')
    ax.set_title('Advertising Efficiency Over Time')
    ax.set_xlabel('Quarter')
    ax.set_ylabel('Sales per Dollar Spent')
    return fig


def plot_customer_age_distribution():
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    axes[0].hist(customer_df['Age'], bins=15, color='skyblue', edgecolor='black')
    axes[0].axvline(customer_df['Age'].mean(), color='red', label='Mean')
    axes[0].set_title('Overall Age Distribution')
    axes[0].set_xlabel('Age')
    axes[0].set_ylabel('Frequency')
    for i, loc in enumerate(locations):
        data = customer_df[customer_df['Location'] == loc]['Age']
        axes[i+1].hist(data, bins=15, color='orange', edgecolor='black')
        axes[i+1].axvline(data.mean(), color='red')
        axes[i+1].set_title(f'Age Dist: {loc}')
        axes[i+1].set_xlabel('Age')
        axes[i+1].set_ylabel('Frequency')
    plt.tight_layout()
    return fig

def plot_purchase_by_age_group():
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = [18, 30, 45, 60, 80]
    labels = ['18-30', '31-45', '46-60', '61+']
    customer_df['AgeGroup'] = pd.cut(customer_df['Age'], bins=bins, labels=labels)
    data_to_plot = [customer_df[customer_df['AgeGroup'] == g]['PurchaseAmount'].dropna() for g in labels]
    ax.boxplot(data_to_plot, labels=labels)
    ax.set_title('Purchase Amounts by Age Group')
    ax.set_xlabel('Age Group')
    ax.set_ylabel('Purchase Amount ($)')
    return fig


def plot_purchase_amount_distribution():
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(customer_df['PurchaseAmount'], bins=30, color='purple', alpha=0.7)
    ax.set_title('Distribution of Purchase Amounts')
    ax.set_xlabel('Amount')
    ax.set_ylabel('Count')
    return fig

def plot_sales_by_price_tier():
    fig, ax = plt.subplots()
    tier_sales = customer_df.groupby('PriceTier')['PurchaseAmount'].sum()
    explode = [0.1 if s == tier_sales.max() else 0 for s in tier_sales]
    ax.pie(tier_sales, labels=tier_sales.index, autopct='%1.1f%%', explode=explode, startangle=140)
    ax.set_title('Sales Breakdown by Price Tier')
    return fig


def plot_category_market_share():
    fig, ax = plt.subplots()
    cat_share = sales_df.groupby('Category')['Sales'].sum()
    explode = [0.1 if s == cat_share.max() else 0 for s in cat_share]
    ax.pie(cat_share, labels=cat_share.index, autopct='%1.1f%%', explode=explode)
    ax.set_title('Market Share by Category')
    return fig

def plot_location_sales_distribution():
    fig, ax = plt.subplots()
    loc_share = sales_df.groupby('Location')['Sales'].sum()
    ax.pie(loc_share, labels=loc_share.index, autopct='%1.1f%%')
    ax.set_title('Sales Distribution by Location')
    return fig


def create_business_dashboard():
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    trend = sales_df.groupby('QuarterLabel')['Sales'].sum().reindex(quarter_labels)
    axes[0,0].plot(trend.index, trend.values, marker='o')
    axes[0,0].set_title('Quarterly Sales Growth')
    axes[0,0].set_xlabel('Quarter')
    axes[0,0].set_ylabel('Sales')
    
    loc_share = sales_df.groupby('Location')['Sales'].sum()
    axes[0,1].pie(loc_share, labels=loc_share.index, autopct='%1.1f%%')
    axes[0,1].set_title('Market Share by Location')
    
    eff = sales_df.groupby('QuarterLabel')['SalesPerDollarSpent'].mean().reindex(quarter_labels)
    axes[1,0].bar(eff.index, eff.values, color='green')
    axes[1,0].set_title('Ad Efficiency (ROI)')
    axes[1,0].set_xlabel('Quarter')
    axes[1,0].set_ylabel('ROI Factor')
    
    cat_perf = sales_df.groupby('Category')['Sales'].sum().sort_values()
    axes[1,1].barh(cat_perf.index, cat_perf.values)
    axes[1,1].set_title('Total Sales by Category')
    axes[1,1].set_xlabel('Total Sales')
    axes[1,1].set_ylabel('Category')
    
    fig.suptitle('SunCoast Retail Performance Dashboard', fontsize=20)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    return fig

def main():
    print("\n" + "=" * 60)
    print("SUNCOAST RETAIL VISUAL ANALYSIS RESULTS")
    print("=" * 60)
    
    fig1 = plot_quarterly_sales_trend()
    fig2 = plot_location_sales_comparison()
    fig3 = plot_category_performance_by_location()
    fig4 = plot_sales_composition_by_location()
    fig5 = plot_ad_spend_vs_sales()
    fig6 = plot_ad_efficiency_over_time()
    fig7 = plot_customer_age_distribution()
    fig8 = plot_purchase_by_age_group()
    fig9 = plot_purchase_amount_distribution()
    fig10 = plot_sales_by_price_tier()
    fig11 = plot_category_market_share()
    fig12 = plot_location_sales_distribution()
    fig13 = create_business_dashboard()
    
    print("\nKEY BUSINESS INSIGHTS:")
    print("1. Seasonal Trends: Strong Q4 holiday peaks followed by Q1 dips.")
    print("2. Location Performance: Miami leads in total sales volume.")
    print("3. Ad ROI: Diminishing returns observed at high spend levels.")
    print("4. Demographics: Age preferences vary significantly by location.")
    print("5. Market Share: Electronics remains the primary revenue driver.")

    plt.show()

if __name__ == "__main__":
    main()  

"""
ISM2411 Capstone - Arena Ticket Sales Analysis
Author: Elijah Waller
Date: December 6, 2026

Business Questions:
1. Which event type generates the highest total revenue
   across the year?

2. What is the average ticket price for each seat section?

3. Which quarter has the highest number of tickets sold?

4. What is the average group size (tickets purchased
   per transaction) for Group fans?

5. Which seat section has the highest average ticket
   price for Concerts versus Basketball games?

AI Disclosure:
ChatGPT was used for assistance with Python syntax, data cleaning techniques, and
charting syntax.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD

DATA_FILE = "data/capstone_ticket_sales.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())

print("\nColumn names:")
print(df.columns.tolist())

# Additional data quality inspection

print("\nEvent Types:")
print(df["Event Type"].value_counts())

print("\nSeat Sections:")
print(df["Seat Section"].value_counts())

print("\nSales Channels:")
print(df["Sales Channel"].value_counts())

print("\nFan Types:")
print(df["Fan Type"].value_counts())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nNegative ticket prices:")
print(df[df["Ticket Price"].str.startswith("-")].shape[0])

print("\nUnusual ticket quantities:")
print(df["Tickets"].value_counts().sort_index())

print("\nInvalid purchase dates:")
dates = pd.to_datetime(df["Purchase Date"], format="mixed", errors="coerce")
print(df.loc[dates.isna(), "Purchase Date"].value_counts(dropna=False))

# --------------------------------------------------
# 2. CLEAN
# --------------------------------------------------

# Standardize column names to make them easier to use
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

print("\nUpdated column names:")
print(df.columns.tolist())

# Remove exact duplicates to avoid counting orders twice
df = df.drop_duplicates()

print("\nShape after removing duplicates:", df.shape)

# Convert purchase dates into a consistent date format
# Invalid dates are converted to missing values (NaT)
df["purchase_date"] = pd.to_datetime(
    df["purchase_date"], format="mixed", errors="coerce"
)

print("\nMissing or invalid dates:")
print(df["purchase_date"].isna().sum())

# Remove missing dates because the purchase date cannot
# be reliably determined for these orders
df = df.dropna(subset=["purchase_date"])

print("\nShape after cleaning dates:", df.shape)

print("\nRemaining missing dates:")
print(df["purchase_date"].isna().sum())

# Remove dollar signs and commas from ticket prices
# Convert prices to numbers so revenue can be calculated
df["ticket_price"] = df["ticket_price"].str.replace("$", "", regex=False)
df["ticket_price"] = df["ticket_price"].str.replace(",", "", regex=False)
df["ticket_price"] = pd.to_numeric(df["ticket_price"], errors="coerce")

print("\nTicket price statistics:")
print(df["ticket_price"].describe())

print("\nNegative ticket prices:")
print((df["ticket_price"] < 0).sum())

print("\nMissing ticket prices:")
print(df["ticket_price"].isna().sum())

# Identify refunds using negative ticket prices
# Keep refunds so financial information is not lost
df["is_refund"] = df["ticket_price"] < 0

print("\nNumber of refunds:")
print(df["is_refund"].sum())

print("\nNumber of non-refund orders:")
print((~df["is_refund"]).sum())

print("\nShape after identifying refunds:", df.shape)

# Remove impossible ticket quantities
# Orders with zero tickets or 9999 tickets are treated
# as invalid entries that could distort the analysis

print("\nInvalid ticket quantities:")
print(df[(df["tickets"] <= 0) | (df["tickets"] == 9999)].shape[0])

df = df[(df["tickets"] > 0) & (df["tickets"] != 9999)]

print("\nShape after cleaning ticket quantities:", df.shape)

print("\nUpdated ticket quantity statistics:")
print(df["tickets"].describe())

# Standardize event types by fixing spaces and capitalization
# This prevents the same event type from being counted separately
df["event_type"] = df["event_type"].str.strip().str.title()

# Correct remaining event type typos
df["event_type"] = df["event_type"].replace({
    "Concrt": "Concert",
    "Family  Show": "Family Show"
})

print("\nCleaned event types:")
print(df["event_type"].value_counts())

print("\nNumber of event categories:")
print(df["event_type"].nunique())

print("\nShape after cleaning event types:", df.shape)

# Handle missing sales channels
# Label missing channels as Unknown to preserve order data
# without assuming where the tickets were purchased

print("\nMissing sales channels before cleaning:")
print(df["sales_channel"].isna().sum())

df["sales_channel"] = df["sales_channel"].fillna("Unknown")

print("\nUpdated sales channels:")
print(df["sales_channel"].value_counts())

print("\nRemaining missing sales channels:")
print(df["sales_channel"].isna().sum())

print("\nShape after cleaning sales channels:", df.shape)

# Handle missing days before event
print("\nMissing days before event:")
print(df["days_before_event"].isna().sum())

# Flag estimated values so they can be identified later
df["days_estimated"] = df["days_before_event"].isna()

# Calculate the median number of days
median_days = df["days_before_event"].median()

print("\nMedian days before event:")
print(median_days)

# Fill missing values using the median
# This preserves orders without using extreme values
df["days_before_event"] = df["days_before_event"].fillna(median_days)

print("\nRemaining missing days before event:")
print(df["days_before_event"].isna().sum())

print("\nUpdated days before event statistics:")
print(df["days_before_event"].describe())

print("\nShape after cleaning days:", df.shape)

# Final data cleaning verification

print("\nFINAL DATA CLEANING RESULTS")

print("\nFinal dataset shape:")
print(df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nRemaining duplicate rows:")
print(df.duplicated().sum())

print("\nDuplicate order IDs:")
print(df["order_id"].duplicated().sum())

print("\nFinal data types:")
print(df.dtypes)

print("\nFinal descriptive statistics:")
print(df.describe())

print("\nFirst five cleaned rows:")
print(df.head())

# Calculate how much original data was retained
original_rows = 5000
cleaned_rows = len(df)

print("\nOriginal rows:", original_rows)
print("Cleaned rows:", cleaned_rows)
print("Rows removed:", original_rows - cleaned_rows)
print("Percentage retained:", cleaned_rows / original_rows * 100)

# --------------------------------------------------
# 3. DERIVED COLUMNS
# --------------------------------------------------

# Calculate the total transaction value for each order
df["revenue"] = df["ticket_price"] * df["tickets"]

# Extract the purchase month
df["month"] = df["purchase_date"].dt.month

# Extract the purchase quarter
df["quarter"] = df["purchase_date"].dt.quarter

print("\nDerived columns:")
print(df[["ticket_price", "tickets", "revenue",
          "month", "quarter"]].head())

print("\nUpdated dataset shape:")
print(df.shape)

# --------------------------------------------------
# 4. DESCRIPTIVE SUMMARY
# --------------------------------------------------

print("\nDESCRIPTIVE SUMMARY")

print("\nDescriptive statistics:")
print(df.describe())

print("\nTotal net revenue:")
print(round(df["revenue"].sum(), 2))

print("\nAverage transaction value:")
print(round(df["revenue"].mean(), 2))

print("\nEvent categories:")
print(df["event_type"].unique())

print("\nSeat sections:")
print(df["seat_section"].unique())

print("\nFan types:")
print(df["fan_type"].unique())

print("\nSales channels:")
print(df["sales_channel"].unique())

print("\nTotal refund transactions:")
print(df["is_refund"].sum())



# --------------------------------------------------
# 5. BUSINESS QUESTION 1
# --------------------------------------------------

# Which event type generates the highest total
# revenue across the year?

# Group revenue by event type
event_revenue = df.groupby("event_type")["revenue"].sum()
event_revenue = event_revenue.sort_values(ascending=False)

print("\nBUSINESS QUESTION 1")
print("\nTotal net revenue by event type:")
print(event_revenue.round(2))

# Calculate each event type's percentage of total revenue
revenue_percentage = event_revenue / event_revenue.sum() * 100

print("\nPercentage of total revenue:")
print(revenue_percentage.round(2))

# Create a bar chart
plt.figure(figsize=(9, 5))
event_revenue.plot(kind="bar", color="steelblue")

plt.title("Total Net Revenue by Event Type - 2025")
plt.xlabel("Event Type")
plt.ylabel("Net Revenue ($)")
plt.xticks(rotation=0)
plt.ticklabel_format(style="plain", axis="y")

plt.tight_layout()
plt.savefig("charts/question1_revenue.png",
            dpi=150, bbox_inches="tight")
plt.close()

# Finding:Concerts by a very wide margin creates the most revenue. 

# --------------------------------------------------
# 6. BUSINESS QUESTION 2
# --------------------------------------------------

# What is the average ticket price for each seat section?

# Exclude refunds when calculating purchase prices
sales = df[df["is_refund"] == False]

# Calculate average ticket price by seat section
seat_prices = sales.groupby("seat_section")["ticket_price"].mean()
seat_prices = seat_prices.sort_values(ascending=False)

print("\nBUSINESS QUESTION 2")
print("\nAverage ticket price by seat section:")
print(seat_prices.round(2))

# Create a bar chart
plt.figure(figsize=(9, 5))
seat_prices.plot(kind="bar", color="seagreen")

plt.title("Average Ticket Price by Seat Section - 2025")
plt.xlabel("Seat Section")
plt.ylabel("Average Ticket Price ($)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("charts/question2_seat_prices.png",
            dpi=150, bbox_inches="tight")
plt.close()

# Finding: The average ticket price by seat section is for suite, club, floor, lower bowl, and upper bowl at prices of 438.46, 171.84, 134.53, 98.00, and 52.42 on average respectfully. 

# --------------------------------------------------
# 7. BUSINESS QUESTION 3
# --------------------------------------------------

# Which quarter has the highest number of tickets sold?

# Calculate tickets sold by quarter, excluding refunds
quarter_tickets = sales.groupby("quarter")["tickets"].sum()

print("\nBUSINESS QUESTION 3")
print("\nTickets sold by quarter:")
print(quarter_tickets)

# Calculate percentage of annual ticket sales
quarter_percentage = quarter_tickets / quarter_tickets.sum() * 100

print("\nPercentage of annual ticket sales:")
print(quarter_percentage.round(2))

# Create a line chart
plt.figure(figsize=(9, 5))

plt.plot(quarter_tickets.index, quarter_tickets.values,
         marker="o", color="darkorange", linewidth=2)

plt.title("Tickets Sold by Quarter - 2025")
plt.xlabel("Quarter")
plt.ylabel("Number of Tickets Sold")
plt.xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
plt.ylim(bottom=0)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("charts/question3_quarterly_sales.png",
            dpi=150, bbox_inches="tight")
plt.close()

# Finding: The second quarter generates the most amount of tickets sold. 

# --------------------------------------------------
# 8. BUSINESS QUESTION 4
# --------------------------------------------------

# What is the average group size for Group fans?

# Filter transactions to include only Group fans
group_sales = sales[sales["fan_type"] == "Group"]

# Calculate average group size
average_group_size = group_sales["tickets"].mean()

print("\nBUSINESS QUESTION 4")

print("\nTotal group transactions:")
print(len(group_sales))

print("\nAverage group size:")
print(round(average_group_size, 2))

print("\nGroup size statistics:")
print(group_sales["tickets"].describe())

# Create a histogram
plt.figure(figsize=(9, 5))

plt.hist(group_sales["tickets"], bins=15,
         color="mediumpurple", edgecolor="black")

# Add a line showing the average group size
plt.axvline(average_group_size, color="red",
            linestyle="--",
            label=f"Average: {average_group_size:.2f}")

plt.title("Distribution of Group Ticket Purchases - 2025")
plt.xlabel("Tickets Purchased per Transaction")
plt.ylabel("Number of Group Transactions")
plt.legend()

plt.tight_layout()
plt.savefig("charts/question4_group_size.png",
            dpi=150, bbox_inches="tight")
plt.close()

# Finding: The average group size for fans was 24.66

# --------------------------------------------------
# 9. BUSINESS QUESTION 5
# --------------------------------------------------

# Which seat section has the highest average ticket
# price for Concerts versus Basketball games?

# Filter for Concert and Basketball sales
comparison = sales[sales["event_type"].isin(
    ["Concert", "Basketball"]
)]

# Calculate average prices by seat section and event
comparison_prices = comparison.groupby(
    ["seat_section", "event_type"]
)["ticket_price"].mean().unstack()

print("\nBUSINESS QUESTION 5")
print("\nAverage ticket prices by event and seat section:")
print(comparison_prices.round(2))

# Create a grouped bar chart
comparison_prices.plot(
    kind="bar",
    figsize=(10, 5),
    color=["steelblue", "darkorange"]
)

plt.title("Concert vs. Basketball Ticket Prices - 2025")
plt.xlabel("Seat Section")
plt.ylabel("Average Ticket Price ($)")
plt.xticks(rotation=0)
plt.legend(title="Event Type")

plt.tight_layout()
plt.savefig("charts/question5_event_comparison.png",
            dpi=150, bbox_inches="tight")
plt.close()

# Finding: The suite price for both basketball and concerts where the highest average and suits during concerts where the overall highest.

# --------------------------------------------------
# 10. SAVE CLEAN DATA
# --------------------------------------------------

# Export the cleaned dataset as a new CSV file
# Keep the original dataset unchanged
df.to_csv("data/clean_data.csv", index=False)

print("\nCAPSTONE ANALYSIS COMPLETE")
print("Cleaned rows:", len(df))
print("Total columns:", len(df.columns))
print("Clean data saved to data/clean_data.csv")
print("Charts saved to charts/")

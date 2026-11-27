
import os
import json
import csv

# ==========================================
# 1. FILE PATHS
# ==========================================

business_path = os.path.join(
    "yelp_datset",
    "yelp_academic_dataset_business.json"
)

review_path = os.path.join(
    "yelp_datset",
    "yelp_academic_dataset_review.json"
)

# Save CSV files inside Converted folder
output_folder = "Converted"

os.makedirs(output_folder, exist_ok=True)


# ==========================================
# 2. READ BUSINESS DATA AND FILTER RESTAURANTS
# ==========================================

restaurants = {}

print("=" * 55)
print("STEP 1: READING BUSINESS DATASET")
print("=" * 55)

with open(business_path, "r", encoding="utf-8") as file:

    for line in file:

        try:
            business = json.loads(line)

            categories = business.get("categories") or ""

            # Convert categories into a list
            category_list = [
                category.strip().lower()
                for category in categories.split(",")
            ]

            # Select businesses having Restaurants category
            if "restaurants" in category_list:

                business_id = business.get("business_id")

                if not business_id:
                    continue

                restaurants[business_id] = {
                    "business_id": business_id,
                    "name": business.get("name", ""),
                    "city": business.get("city", ""),
                    "state": business.get("state", ""),
                    "stars": business.get("stars", ""),
                    "categories": categories,
                    "is_open": business.get("is_open", "")
                }

        except (json.JSONDecodeError, AttributeError):
            continue


print("Total restaurants found:", len(restaurants))


# ==========================================
# 3. SAVE RESTAURANTS CSV
# ==========================================

restaurant_csv = os.path.join(
    output_folder,
    "restaurants.csv"
)

restaurant_columns = [
    "business_id",
    "name",
    "city",
    "state",
    "stars",
    "categories",
    "is_open"
]

with open(
    restaurant_csv,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=restaurant_columns
    )

    writer.writeheader()
    writer.writerows(restaurants.values())


print("Restaurants CSV created successfully!")


# ==========================================
# 4. READ REVIEWS AND MATCH RESTAURANTS
# ==========================================

print("\n" + "=" * 55)
print("STEP 2: PROCESSING CUSTOMER REVIEWS")
print("=" * 55)

review_csv = os.path.join(
    output_folder,
    "restaurant_reviews.csv"
)

review_columns = [
    "review_id",
    "business_id",
    "restaurant_name",
    "city",
    "categories",
    "restaurant_stars",
    "review_stars",
    "date",
    "text",
    "sentiment"
]

sentiment_counts = {
    "Positive": 0,
    "Neutral": 0,
    "Negative": 0
}

total_reviews = 0
skipped_reviews = 0

with open(
    review_path,
    "r",
    encoding="utf-8"
) as input_file:

    with open(
        review_csv,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as output_file:

        writer = csv.DictWriter(
            output_file,
            fieldnames=review_columns
        )

        writer.writeheader()

        for line in input_file:

            try:
                review = json.loads(line)

                business_id = review.get("business_id")

                # Ignore reviews not belonging to selected restaurants
                if business_id not in restaurants:
                    continue

                text = review.get("text")
                stars = review.get("stars")

                # Skip missing or empty review text
                if not isinstance(text, str) or not text.strip():
                    skipped_reviews += 1
                    continue

                # Validate individual review stars
                if stars not in [1, 2, 3, 4, 5]:
                    skipped_reviews += 1
                    continue

                # Assign sentiment using review stars
                if stars <= 2:
                    sentiment = "Negative"

                elif stars == 3:
                    sentiment = "Neutral"

                else:
                    sentiment = "Positive"

                business = restaurants[business_id]

                writer.writerow({

                    "review_id": review.get("review_id", ""),

                    "business_id": business_id,

                    "restaurant_name": business["name"],

                    "city": business["city"],

                    "categories": business["categories"],

                    "restaurant_stars": business["stars"],

                    "review_stars": stars,

                    "date": review.get("date", ""),

                    "text": text,

                    "sentiment": sentiment
                })

                sentiment_counts[sentiment] += 1
                total_reviews += 1

                # Display progress every 500,000 reviews
                if total_reviews % 500000 == 0:
                    print(
                        "Restaurant reviews processed:",
                        total_reviews
                    )

            except (json.JSONDecodeError, TypeError, AttributeError):
                skipped_reviews += 1
                continue


# ==========================================
# 5. DISPLAY FINAL RESULTS
# ==========================================

print("\n" + "=" * 55)
print("DATASET PREPARATION COMPLETED")
print("=" * 55)

print("Total restaurants:", len(restaurants))

print("Total restaurant reviews:", total_reviews)

print("Skipped reviews:", skipped_reviews)

print("\nSENTIMENT DISTRIBUTION")

for sentiment, count in sentiment_counts.items():

    print(f"{sentiment}: {count}")

print("\nGENERATED CSV FILES")

print("1.", os.path.abspath(restaurant_csv))

print("2.", os.path.abspath(review_csv))

print("\nBoth CSV files are saved in the Converted folder.")

import os

folder = "yelp_datset"

files = [
    "yelp_academic_dataset_business.json",
    "yelp_academic_dataset_review.json"
]

for filename in files:
    path = os.path.join(folder, filename)

    if os.path.exists(path):
        size_gb = os.path.getsize(path) / (1024 ** 3)

        print(f"FOUND: {filename}")
        print(f"Size: {size_gb:.2f} GB\n")

    else:
        print(f"NOT FOUND: {filename}\n")
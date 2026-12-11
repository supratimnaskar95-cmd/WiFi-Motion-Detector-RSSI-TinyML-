import csv

# Dataset rows
data = []

def add_sample(changes, label):
    # 20 CHANGE values থেকে features তৈরি
    high_count = sum(1 for x in changes if x > 3)
    very_high_count = sum(1 for x in changes if x > 5)

    average = sum(changes) / len(changes)
    maximum = max(changes)

    # পরপর বড় change কতবার এসেছে
    burst_count = 0
    for i in range(1, len(changes)):
        if changes[i] > 3 and changes[i-1] > 3:
            burst_count += 1

    data.append([
        average,
        maximum,
        high_count,
        very_high_count,
        burst_count,
        label
    ])


# =========================
# NO MOTION DATA
# =========================

add_sample(
    [1,1,0,4,1,0,1,1,0,1,1,2,0,1,1,1,2,3,1,2],
    "NO_MOTION"
)

add_sample(
    [2,1,0,2,1,0,1,3,0,1,1,1,1,0,0,1,1,0,0,2],
    "NO_MOTION"
)

add_sample(
    [1,1,0,1,1,1,1,1,0,1,1,0,0,0,0,1,1,0,0,1],
    "NO_MOTION"
)


# =========================
# MOTION DATA
# =========================

add_sample(
    [1,0,7,3,4,22,13,2,6,8,1,7,7,13,8,4,9,5,0,4],
    "MOTION"
)

add_sample(
    [2,1,4,7,8,11,8,4,1,17,2,10,1,5,8,16,1,8,10,11],
    "MOTION"
)

add_sample(
    [6,1,9,8,4,0,1,2,1,15,0,5,0,1,7,12,8,2,2,8],
    "MOTION"
)
# =========================
# ADDITIONAL NO MOTION DATA
# =========================

add_sample(
    [3,4,1,1,0,1,0,0,3,2,0,1,0,1,0,0,1,1,0,1],
    "NO_MOTION"
)

add_sample(
    [1,1,0,1,1,1,1,0,1,1,0,0,0,0,0,1,1,0,0,0],
    "NO_MOTION"
)

add_sample(
    [0,0,0,0,1,1,1,2,2,1,0,1,1,0,0,1,1,0,1,1],
    "NO_MOTION"
)


# =========================
# ADDITIONAL MOTION DATA
# =========================

add_sample(
    [0,1,8,4,7,1,4,5,1,1,0,2,6,1,2,2,1,0,5,3],
    "MOTION"
)

add_sample(
    [7,2,1,0,2,4,1,0,2,0,4,3,1,1,1,6,1,4,6,3],
    "MOTION"
)

add_sample(
    [0,1,2,5,3,5,0,0,6,3,1,6,2,8,1,3,3,3,6,8],
    "MOTION"
)


# =========================
# SAVE CSV
# =========================

with open("motion_dataset.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "average_change",
        "max_change",
        "high_change_count",
        "very_high_count",
        "burst_count",
        "label"
    ])

    writer.writerows(data)

print("Dataset created successfully!")
print("Total samples:", len(data))
print("File: motion_dataset.csv")
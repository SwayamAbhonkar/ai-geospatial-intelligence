import cv2
import matplotlib.pyplot as plt

# Load images
before = cv2.imread("data/raw/train/A/train_1.png")
after = cv2.imread("data/raw/train/B/train_1.png")

# Convert to grayscale
before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)

# Compute absolute difference
diff = cv2.absdiff(before_gray, after_gray)

# Apply threshold to highlight changes
_, change_map = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

# Show results
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("Before Image")
plt.imshow(cv2.cvtColor(before, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1,3,2)
plt.title("After Image")
plt.imshow(cv2.cvtColor(after, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Detected Changes")
plt.imshow(change_map, cmap="gray")
plt.axis("off")

plt.show()
import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic data
n_samples = 100

# Generate CGPA (normally distributed between 6.0 and 10.0)
cgpa = np.random.normal(8.0, 1.0, n_samples)
cgpa = np.clip(cgpa, 6.0, 10.0)  # Clip values to realistic CGPA range

# Generate Resume Score (normally distributed between 50 and 100)
resume_score = np.random.normal(75, 15, n_samples)
resume_score = np.clip(resume_score, 50, 100)

# Define placement probability based on CGPA and Resume Score
# Higher CGPA and Resume Score increase placement probability
placement_prob = 1 / (1 + np.exp(-(0.3 * (cgpa - 7.5) + 0.02 * (resume_score - 70))))

# Generate placement status based on probability
placed = np.random.binomial(1, placement_prob)

# Create DataFrame
student_data = pd.DataFrame({
    'CGPA': np.round(cgpa, 2),
    'ResumeScore': np.round(resume_score, 1),
    'Placed': placed
})

# Display first 10 rows
print("First 10 rows of the dataset:")
print(student_data.head(10))

# Display dataset statistics
print("\nDataset Statistics:")
print(f"Total students: {len(student_data)}")
print(f"Placed students: {student_data['Placed'].sum()}")
print(f"Not placed students: {len(student_data) - student_data['Placed'].sum()}")

print("\nAverage CGPA by placement status:")
print(student_data.groupby('Placed')['CGPA'].mean())

print("\nAverage Resume Score by placement status:")
print(student_data.groupby('Placed')['ResumeScore'].mean())

# Save to CSV
student_data.to_csv('student_placement_data.csv', index=False)
print("\nDataset saved as 'student_placement_data.csv'")

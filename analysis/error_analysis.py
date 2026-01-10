import csv
import json

import matplotlib.pyplot as plt
import numpy as np
import pymap3d as pm
import statsmodels.api as sm
from geopy.distance import geodesic
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

with open("vectors.json") as f:
    vectors = json.load(f)
with open("real_targets.json") as f:
    real_targets = json.load(f)
FRAME_W = 5312  # From VRES
FRAME_H = 2988  # From VRES
mid_x = FRAME_W / 2
mid_y = FRAME_H / 2


def distance_to_closest_target(predicted_coords):
    closest_distance = float("inf")
    for target in real_targets:
        distance = geodesic(predicted_coords, (target["latitude"], target["longitude"])).meters
        if distance < closest_distance:
            closest_distance = distance
            closest_target = target
    return closest_distance, closest_target


def intercept(vector_x, vector_y, vector_z, plane_lat, plane_lon, plane_alt):
    k = plane_alt / vector_z
    n_intercept = k * vector_x
    e_intercept = k * vector_y
    d_intercept = 0
    lat_int, lon_int, _ = pm.ned2geodetic(n_intercept, e_intercept, d_intercept, plane_lat, plane_lon, 0)
    return lat_int, lon_int


x_vals = []
y_vals = []
for vec_idx in vectors:
    vec = vectors[vec_idx]
    vector_x = vec["vector_x"]
    vector_y = vec["vector_y"]
    vector_z = vec["vector_z"]
    plane_lat = vec["latitude"]
    plane_lon = vec["longitude"]
    plane_alt = vec["altitude"]
    pixel_x = vec["pixel_x"]
    pixel_y = vec["pixel_y"]
    bank_angle = vec["bank_angle"]
    pitch = vec["pitch"]
    area= vec["area"]
    vertices = vec["vertices"]
    circularity = vec["circularity"]
    aspect_ratio = vec["aspect_ratio"]
    extent = vec["extent"]
    solidity = vec["solidity"]
    # Calculate predicted intercept coordinates
    plane_alt = plane_alt -11.0
    predicted_lat, predicted_lon = intercept(vector_x, vector_y, vector_z, plane_lat, plane_lon, plane_alt)
    print(predicted_lat, predicted_lon)
    # Find the corresponding real target


    # Calculate the distance between predicted and real coordinates
    predicted_coords = (predicted_lat, predicted_lon)
    target_distance, closest_target = distance_to_closest_target(predicted_coords)

    #Calculate plane distance from closest target
    plane_distance = geodesic((plane_lat,plane_lon), (closest_target["latitude"], closest_target["longitude"])).meters

    # 'o-' means: use circles as markers and a solid line to connect them
    dist_from_center_x = abs(pixel_x - mid_x)
    dist_from_center_y = abs(pixel_y - mid_y)
    dist_c = (dist_from_center_x ** 2 + dist_from_center_y ** 2) ** 0.5
    x_vals.append(abs(bank_angle))
    y_vals.append(target_distance)

# 1. Ensure data is in numpy arrays
x_vals = np.array(x_vals)
y_vals = np.array(y_vals)

# 2. Calculate Line of Best Fit & R-squared
coeffs = np.polyfit(x_vals, y_vals, 2)
trendline = np.poly1d(coeffs)

y_pred = trendline(x_vals)
residuals = y_vals - y_pred
r_squared = 1 - (np.sum(residuals**2) / np.sum((y_vals - np.mean(y_vals))**2))

# 3. Create a Figure with 2 Subplots (Top for Fit, Bottom for Residuals)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), gridspec_kw={'height_ratios': [2, 1]})

# --- TOP PLOT: Scatter + Best Fit ---
ax1.scatter(x_vals, y_vals, color='blue', edgecolors='black', s=100, label='Target Data')
x_range = np.linspace(min(x_vals), max(x_vals), 100)
ax1.plot(x_range, trendline(x_range), color='red', linestyle='--',
         label=f'Best Fit ($R^2={r_squared:.3f}$)')

ax1.set_xlabel('Abs Bank angle degrees')
ax1.set_ylabel('Error (meters)')
ax1.set_title('GPS Accuracy vs. Bank angle')
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend()

# --- BOTTOM PLOT: Residuals ---
ax2.scatter(x_vals, residuals, color='purple', edgecolors='black', s=80)
ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5) # Zero line

ax2.set_xlabel('Distance from center of camera (pixels)')
ax2.set_ylabel('Residual Error (m)')
ax2.set_title('Residual Plot (Difference from Best Fit)')
ax2.grid(True, linestyle='--', alpha=0.5)

# Adjust layout to prevent overlapping titles
plt.tight_layout()
plt.show()

slope, intercept_val, r_value, p_value, std_err = stats.linregress(x_vals, y_vals)

print(f"R-squared: {r_value**2:.4f}")
print(f"P-value: {p_value:.4f}") # If < 0.05, the relationship is significant

# Multiple Regression Analysis - Testing Different Models
print("\n" + "="*60)
print("MULTIPLE REGRESSION ANALYSIS - TESTING DIFFERENT MODELS")
print("="*60)

# Collect all potential predictor variables
roll_vals = []
alt_vals = []
pitch_vals = []
pixel_dist_vals = []  # Distance from center of camera
area_vals = []
circularity_vals = []
aspect_ratio_vals = []
error_vals = []

for vec_idx in vectors:
    vec = vectors[vec_idx]
    vector_x = vec["vector_x"]
    vector_y = vec["vector_y"]
    vector_z = vec["vector_z"]
    plane_lat = vec["latitude"]
    plane_lon = vec["longitude"]
    plane_alt = vec["altitude"] - 11.0
    bank_angle = vec["bank_angle"]
    pitch_angle = vec["pitch"]
    pixel_x = vec["pixel_x"]
    pixel_y = vec["pixel_y"]
    area = vec["area"]
    circularity = vec["circularity"]
    aspect_ratio = vec["aspect_ratio"]

    # Calculate predicted intercept coordinates
    predicted_lat, predicted_lon = intercept(vector_x, vector_y, vector_z, plane_lat, plane_lon, plane_alt)
    predicted_coords = (predicted_lat, predicted_lon)
    target_distance, _ = distance_to_closest_target(predicted_coords)

    # Calculate pixel distance from center
    dist_from_center = ((pixel_x - mid_x)**2 + (pixel_y - mid_y)**2)**0.5

    roll_vals.append(abs(bank_angle))
    alt_vals.append(plane_alt)
    pitch_vals.append(abs(pitch_angle))
    pixel_dist_vals.append(dist_from_center)
    area_vals.append(area)
    circularity_vals.append(circularity)
    aspect_ratio_vals.append(aspect_ratio)
    error_vals.append(target_distance)

# Convert to numpy arrays
roll_vals = np.array(roll_vals)
alt_vals = np.array(alt_vals)
pitch_vals = np.array(pitch_vals)
pixel_dist_vals = np.array(pixel_dist_vals)
area_vals = np.array(area_vals)
circularity_vals = np.array(circularity_vals)
aspect_ratio_vals = np.array(aspect_ratio_vals)
error_vals = np.array(error_vals)

# Dictionary of all predictors
predictors = {
    'Roll': roll_vals,
    'Altitude': alt_vals,
    'Pitch': pitch_vals,
    'PixelDist': pixel_dist_vals,
    'Area': area_vals,
    'Circularity': circularity_vals,
    'AspectRatio': aspect_ratio_vals
}

# ============== MODEL 1: Roll & Altitude ==============
print("\n--- Model 1: Roll & Altitude ---")
X1 = np.column_stack((roll_vals, alt_vals))
X1_const = sm.add_constant(X1)
model1 = sm.OLS(error_vals, X1_const).fit()
print(
    f"R-squared: {model1.rsquared:.4f}, Adj R-squared: {model1.rsquared_adj:.4f}, "
    f"AIC: {model1.aic:.2f}"
)
print(
    f"Coefficients - Intercept: {model1.params[0]:.4f}, Roll: {model1.params[1]:.4f}, "
    f"Altitude: {model1.params[2]:.4f}"
)

# ============== MODEL 2: Roll, Altitude & Pitch ==============
print("\n--- Model 2: Roll, Altitude & Pitch ---")
X2 = np.column_stack((roll_vals, alt_vals, pitch_vals))
X2_const = sm.add_constant(X2)
model2 = sm.OLS(error_vals, X2_const).fit()
print(
    f"R-squared: {model2.rsquared:.4f}, Adj R-squared: {model2.rsquared_adj:.4f}, "
    f"AIC: {model2.aic:.2f}"
)
print(
    f"Coefficients - Intercept: {model2.params[0]:.4f}, Roll: {model2.params[1]:.4f}, "
    f"Altitude: {model2.params[2]:.4f}, Pitch: {model2.params[3]:.4f}"
)

# ============== MODEL 3: Roll, Altitude & Pixel Distance ==============
print("\n--- Model 3: Roll, Altitude & Pixel Distance ---")
X3 = np.column_stack((roll_vals, alt_vals, pixel_dist_vals))
X3_const = sm.add_constant(X3)
model3 = sm.OLS(error_vals, X3_const).fit()
print(
    f"R-squared: {model3.rsquared:.4f}, Adj R-squared: {model3.rsquared_adj:.4f}, "
    f"AIC: {model3.aic:.2f}"
)
print(
    f"Coefficients - Intercept: {model3.params[0]:.4f}, Roll: {model3.params[1]:.4f}, "
    f"Altitude: {model3.params[2]:.4f}, PixelDist: {model3.params[3]:.6f}"
)

# ============== MODEL 4: Roll, Altitude, Pitch & Pixel Distance ==============
print("\n--- Model 4: Roll, Altitude, Pitch & Pixel Distance ---")
X4 = np.column_stack((roll_vals, alt_vals, pitch_vals, pixel_dist_vals))
X4_const = sm.add_constant(X4)
model4 = sm.OLS(error_vals, X4_const).fit()
print(
    f"R-squared: {model4.rsquared:.4f}, Adj R-squared: {model4.rsquared_adj:.4f}, "
    f"AIC: {model4.aic:.2f}"
)
print(
    f"Coefficients - Intercept: {model4.params[0]:.4f}, Roll: {model4.params[1]:.4f}, "
    f"Altitude: {model4.params[2]:.4f}, Pitch: {model4.params[3]:.4f}, "
    f"PixelDist: {model4.params[4]:.6f}"
)

# ============== MODEL 5: All Variables ==============
print("\n--- Model 5: All Variables (Roll, Alt, Pitch, PixelDist, Area, Circularity, AspectRatio) ---")
X5 = np.column_stack((roll_vals, alt_vals, pitch_vals, pixel_dist_vals, area_vals, circularity_vals, aspect_ratio_vals))
X5_const = sm.add_constant(X5)
model5 = sm.OLS(error_vals, X5_const).fit()
print(f"R-squared: {model5.rsquared:.4f}, Adj R-squared: {model5.rsquared_adj:.4f}, AIC: {model5.aic:.2f}")
print("Coefficients:")
var_names = ['Intercept', 'Roll', 'Altitude', 'Pitch', 'PixelDist', 'Area', 'Circularity', 'AspectRatio']
for name, coef in zip(var_names, model5.params):
    print(f"  {name}: {coef:.6f}")

# ============== MODEL COMPARISON ==============
print("\n" + "="*60)
print("MODEL COMPARISON SUMMARY")
print("="*60)
models = [
    ("Model 1: Roll & Altitude", model1),
    ("Model 2: Roll, Alt & Pitch", model2),
    ("Model 3: Roll, Alt & PixelDist", model3),
    ("Model 4: Roll, Alt, Pitch & PixelDist", model4),
    ("Model 5: All Variables", model5)
]

print(f"{'Model':<40} {'R²':<10} {'Adj R²':<10} {'AIC':<12} {'F p-value':<12}")
print("-" * 84)
for name, model in models:
    print(f"{name:<40} {model.rsquared:.4f}     {model.rsquared_adj:.4f}     {model.aic:<12.2f} {model.f_pvalue:.6f}")

# Find the best model based on Adjusted R-squared
best_model_idx = np.argmax([m[1].rsquared_adj for m in models])
print(f"\nBest model by Adjusted R²: {models[best_model_idx][0]}")

# Find the best model based on AIC (lower is better)
best_aic_idx = np.argmin([m[1].aic for m in models])
print(f"Best model by AIC: {models[best_aic_idx][0]}")

# ============== DETAILED OUTPUT FOR BEST MODEL ==============
print("\n" + "="*60)
print("DETAILED SUMMARY OF BEST MODEL (by Adj R²)")
print("="*60)
print(models[best_model_idx][1].summary())

# ============== INTERACTION EFFECTS ANALYSIS ==============
print("\n" + "="*60)
print("INTERACTION EFFECTS ANALYSIS")
print("="*60)

# Create interaction terms
roll_alt_interaction = roll_vals * alt_vals
roll_pitch_interaction = roll_vals * pitch_vals
alt_pitch_interaction = alt_vals * pitch_vals
roll_pixeldist_interaction = roll_vals * pixel_dist_vals
alt_pixeldist_interaction = alt_vals * pixel_dist_vals

# ============== MODEL 6: Roll, Altitude + Roll*Altitude Interaction ==============
print("\n--- Model 6: Roll, Altitude + Roll*Altitude Interaction ---")
X6 = np.column_stack((roll_vals, alt_vals, roll_alt_interaction))
X6_const = sm.add_constant(X6)
model6 = sm.OLS(error_vals, X6_const).fit()
print(f"R-squared: {model6.rsquared:.4f}, Adj R-squared: {model6.rsquared_adj:.4f}, AIC: {model6.aic:.2f}")
print("Coefficients:")
print(f"  Intercept: {model6.params[0]:.4f}")
print(f"  Roll: {model6.params[1]:.4f}")
print(f"  Altitude: {model6.params[2]:.4f}")
print(f"  Roll*Altitude: {model6.params[3]:.6f}")
print(f"P-values: Roll={model6.pvalues[1]:.4f}, Alt={model6.pvalues[2]:.4f}, Roll*Alt={model6.pvalues[3]:.4f}")

# ============== MODEL 7: Roll, Pitch + Roll*Pitch Interaction ==============
print("\n--- Model 7: Roll, Pitch + Roll*Pitch Interaction ---")
X7 = np.column_stack((roll_vals, pitch_vals, roll_pitch_interaction))
X7_const = sm.add_constant(X7)
model7 = sm.OLS(error_vals, X7_const).fit()
print(f"R-squared: {model7.rsquared:.4f}, Adj R-squared: {model7.rsquared_adj:.4f}, AIC: {model7.aic:.2f}")
print("Coefficients:")
print(f"  Intercept: {model7.params[0]:.4f}")
print(f"  Roll: {model7.params[1]:.4f}")
print(f"  Pitch: {model7.params[2]:.4f}")
print(f"  Roll*Pitch: {model7.params[3]:.6f}")
print(f"P-values: Roll={model7.pvalues[1]:.4f}, Pitch={model7.pvalues[2]:.4f}, Roll*Pitch={model7.pvalues[3]:.4f}")

# ============== MODEL 8: Roll, Altitude, Pitch + All 2-way Interactions ==============
print("\n--- Model 8: Roll, Altitude, Pitch + All 2-way Interactions ---")
X8 = np.column_stack(
    (
        roll_vals,
        alt_vals,
        pitch_vals,
        roll_alt_interaction,
        roll_pitch_interaction,
        alt_pitch_interaction,
    )
)
X8_const = sm.add_constant(X8)
model8 = sm.OLS(error_vals, X8_const).fit()
print(f"R-squared: {model8.rsquared:.4f}, Adj R-squared: {model8.rsquared_adj:.4f}, AIC: {model8.aic:.2f}")
print("Coefficients and P-values:")
var_names_8 = ['Intercept', 'Roll', 'Altitude', 'Pitch', 'Roll*Alt', 'Roll*Pitch', 'Alt*Pitch']
for i, name in enumerate(var_names_8):
    if model8.pvalues[i] < 0.001:
        sig = "***"
    elif model8.pvalues[i] < 0.01:
        sig = "**"
    elif model8.pvalues[i] < 0.05:
        sig = "*"
    else:
        sig = ""
    print(f"  {name}: {model8.params[i]:.6f} (p={model8.pvalues[i]:.4f}) {sig}")

# ============== MODEL 8 VISUALIZATION ==============
print("\n--- Model 8 Visualization ---")

# Get predictions from Model 8
y_pred_model8 = model8.predict(X8_const)
residuals_model8 = error_vals - y_pred_model8

# Create comprehensive visualization
fig = plt.figure(figsize=(16, 12))

# Plot 1: Predicted vs Actual (top left)
ax1 = fig.add_subplot(2, 3, 1)
ax1.scatter(y_pred_model8, error_vals, alpha=0.7, edgecolors='black', c=roll_vals, cmap='viridis')
ax1.plot([error_vals.min(), error_vals.max()], [error_vals.min(), error_vals.max()],
         'r--', lw=2, label='Perfect Prediction')
ax1.set_xlabel('Predicted Error (m)')
ax1.set_ylabel('Actual Error (m)')
ax1.set_title(f'Model 8: Predicted vs Actual\n(R² = {model8.rsquared:.3f})')
ax1.legend()
ax1.grid(True, alpha=0.3)
cbar1 = plt.colorbar(ax1.collections[0], ax=ax1)
cbar1.set_label('Roll (deg)')

# Plot 2: Residuals vs Predicted (top middle)
ax2 = fig.add_subplot(2, 3, 2)
ax2.scatter(y_pred_model8, residuals_model8, alpha=0.7, edgecolors='black')
ax2.axhline(y=0, color='red', linestyle='--', lw=2)
ax2.set_xlabel('Predicted Error (m)')
ax2.set_ylabel('Residuals (m)')
ax2.set_title('Residuals vs Predicted')
ax2.grid(True, alpha=0.3)

# Plot 3: Partial Dependence on Roll (top right)
ax3 = fig.add_subplot(2, 3, 3)
roll_range = np.linspace(roll_vals.min(), roll_vals.max(), 100)
alt_mean = np.mean(alt_vals)
pitch_mean = np.mean(pitch_vals)
# Predict for varying roll, holding alt and pitch at mean
X_roll_partial = np.column_stack((
    np.ones(100),  # constant
    roll_range,
    np.full(100, alt_mean),
    np.full(100, pitch_mean),
    roll_range * alt_mean,  # roll*alt interaction
    roll_range * pitch_mean,  # roll*pitch interaction
    np.full(100, alt_mean * pitch_mean)  # alt*pitch interaction
))
y_roll_partial = model8.predict(X_roll_partial)
ax3.plot(roll_range, y_roll_partial, 'b-', lw=2, label=f'Alt={alt_mean:.1f}m, Pitch={pitch_mean:.1f}°')
ax3.scatter(roll_vals, error_vals, alpha=0.5, edgecolors='black', s=50)
ax3.set_xlabel('Roll (deg)')
ax3.set_ylabel('Predicted Error (m)')
ax3.set_title('Partial Dependence: Roll Effect')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot 4: Partial Dependence on Altitude (bottom left)
ax4 = fig.add_subplot(2, 3, 4)
alt_range = np.linspace(alt_vals.min(), alt_vals.max(), 100)
roll_mean = np.mean(roll_vals)
# Predict for varying altitude, holding roll and pitch at mean
X_alt_partial = np.column_stack((
    np.ones(100),  # constant
    np.full(100, roll_mean),
    alt_range,
    np.full(100, pitch_mean),
    roll_mean * alt_range,  # roll*alt interaction
    np.full(100, roll_mean * pitch_mean),  # roll*pitch interaction
    alt_range * pitch_mean  # alt*pitch interaction
))
y_alt_partial = model8.predict(X_alt_partial)
ax4.plot(alt_range, y_alt_partial, 'g-', lw=2, label=f'Roll={roll_mean:.1f}°, Pitch={pitch_mean:.1f}°')
ax4.scatter(alt_vals, error_vals, alpha=0.5, edgecolors='black', s=50, c='green')
ax4.set_xlabel('Altitude (m)')
ax4.set_ylabel('Predicted Error (m)')
ax4.set_title('Partial Dependence: Altitude Effect')
ax4.legend()
ax4.grid(True, alpha=0.3)

# Plot 5: Partial Dependence on Pitch (bottom middle)
ax5 = fig.add_subplot(2, 3, 5)
pitch_range = np.linspace(pitch_vals.min(), pitch_vals.max(), 100)
# Predict for varying pitch, holding roll and alt at mean
X_pitch_partial = np.column_stack((
    np.ones(100),  # constant
    np.full(100, roll_mean),
    np.full(100, alt_mean),
    pitch_range,
    np.full(100, roll_mean * alt_mean),  # roll*alt interaction
    roll_mean * pitch_range,  # roll*pitch interaction
    alt_mean * pitch_range  # alt*pitch interaction
))
y_pitch_partial = model8.predict(X_pitch_partial)
ax5.plot(pitch_range, y_pitch_partial, 'm-', lw=2, label=f'Roll={roll_mean:.1f}°, Alt={alt_mean:.1f}m')
ax5.scatter(pitch_vals, error_vals, alpha=0.5, edgecolors='black', s=50, c='magenta')
ax5.set_xlabel('Pitch (deg)')
ax5.set_ylabel('Predicted Error (m)')
ax5.set_title('Partial Dependence: Pitch Effect')
ax5.legend()
ax5.grid(True, alpha=0.3)

# Plot 6: 3D Surface - Roll vs Altitude (bottom right)
ax6 = fig.add_subplot(2, 3, 6, projection='3d')
roll_grid = np.linspace(roll_vals.min(), roll_vals.max(), 30)
alt_grid = np.linspace(alt_vals.min(), alt_vals.max(), 30)
Roll_mesh, Alt_mesh = np.meshgrid(roll_grid, alt_grid)

# Predict for roll-altitude grid, holding pitch at mean
Z_pred = np.zeros_like(Roll_mesh)
for i in range(Roll_mesh.shape[0]):
    for j in range(Roll_mesh.shape[1]):
        r, a = Roll_mesh[i, j], Alt_mesh[i, j]
        X_point = np.array([[1, r, a, pitch_mean, r*a, r*pitch_mean, a*pitch_mean]])
        Z_pred[i, j] = model8.predict(X_point)[0]

surf = ax6.plot_surface(Roll_mesh, Alt_mesh, Z_pred, cmap='coolwarm', alpha=0.7, edgecolor='none')
ax6.scatter(roll_vals, alt_vals, error_vals, c='black', s=30, alpha=0.8, label='Actual Data')
ax6.set_xlabel('Roll (deg)')
ax6.set_ylabel('Altitude (m)')
ax6.set_zlabel('Error (m)')
ax6.set_title(f'3D Surface: Roll vs Altitude\n(Pitch held at {pitch_mean:.1f}°)')
fig.colorbar(surf, ax=ax6, shrink=0.5, label='Predicted Error')

plt.tight_layout()
plt.suptitle('Model 8: Roll, Altitude, Pitch + Interactions', y=1.02, fontsize=14, fontweight='bold')
plt.show()

# Additional: Interaction effect visualization
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))

# Roll*Altitude Interaction at different altitude levels
ax = axes2[0]
alt_levels = [np.percentile(alt_vals, 25), np.percentile(alt_vals, 50), np.percentile(alt_vals, 75)]
for alt_level in alt_levels:
    X_interact = np.column_stack((
        np.ones(100),  # constant
        roll_range,
        np.full(100, alt_level),
        np.full(100, pitch_mean),
        roll_range * alt_level,
        roll_range * pitch_mean,
        np.full(100, alt_level * pitch_mean)
    ))
    y_interact = model8.predict(X_interact)
    ax.plot(roll_range, y_interact, lw=2, label=f'Alt={alt_level:.1f}m')
ax.set_xlabel('Roll (deg)')
ax.set_ylabel('Predicted Error (m)')
ax.set_title('Roll Effect at Different Altitudes')
ax.legend()
ax.grid(True, alpha=0.3)

# Roll*Pitch Interaction at different pitch levels
ax = axes2[1]
pitch_levels = [np.percentile(pitch_vals, 25), np.percentile(pitch_vals, 50), np.percentile(pitch_vals, 75)]
for pitch_level in pitch_levels:
    X_interact = np.column_stack((
        np.ones(100),  # constant
        roll_range,
        np.full(100, alt_mean),
        np.full(100, pitch_level),
        roll_range * alt_mean,
        roll_range * pitch_level,
        np.full(100, alt_mean * pitch_level)
    ))
    y_interact = model8.predict(X_interact)
    ax.plot(roll_range, y_interact, lw=2, label=f'Pitch={pitch_level:.1f}°')
ax.set_xlabel('Roll (deg)')
ax.set_ylabel('Predicted Error (m)')
ax.set_title('Roll Effect at Different Pitch Angles')
ax.legend()
ax.grid(True, alpha=0.3)

# Altitude*Pitch Interaction at different roll levels
ax = axes2[2]
roll_levels = [np.percentile(roll_vals, 25), np.percentile(roll_vals, 50), np.percentile(roll_vals, 75)]
for roll_level in roll_levels:
    X_interact = np.column_stack((
        np.ones(100),  # constant
        np.full(100, roll_level),
        alt_range,
        np.full(100, pitch_mean),
        roll_level * alt_range,
        np.full(100, roll_level * pitch_mean),
        alt_range * pitch_mean
    ))
    y_interact = model8.predict(X_interact)
    ax.plot(alt_range, y_interact, lw=2, label=f'Roll={roll_level:.1f}°')
ax.set_xlabel('Altitude (m)')
ax.set_ylabel('Predicted Error (m)')
ax.set_title('Altitude Effect at Different Roll Angles')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.suptitle('Model 8: Interaction Effects', y=1.02, fontsize=14, fontweight='bold')
plt.show()

# ============== MODEL 9: Roll, Altitude, PixelDist + Interactions ==============
print("\n--- Model 9: Roll, Altitude, PixelDist + Interactions ---")
X9 = np.column_stack(
    (
        roll_vals,
        alt_vals,
        pixel_dist_vals,
        roll_alt_interaction,
        roll_pixeldist_interaction,
        alt_pixeldist_interaction,
    )
)
X9_const = sm.add_constant(X9)
model9 = sm.OLS(error_vals, X9_const).fit()
print(f"R-squared: {model9.rsquared:.4f}, Adj R-squared: {model9.rsquared_adj:.4f}, AIC: {model9.aic:.2f}")
print("Coefficients and P-values:")
var_names_9 = ['Intercept', 'Roll', 'Altitude', 'PixelDist', 'Roll*Alt', 'Roll*PixelDist', 'Alt*PixelDist']
for i, name in enumerate(var_names_9):
    if model9.pvalues[i] < 0.001:
        sig = "***"
    elif model9.pvalues[i] < 0.01:
        sig = "**"
    elif model9.pvalues[i] < 0.05:
        sig = "*"
    else:
        sig = ""
    print(f"  {name}: {model9.params[i]:.6f} (p={model9.pvalues[i]:.4f}) {sig}")

# ============== INTERACTION MODELS COMPARISON ==============
print("\n" + "="*60)
print("INTERACTION MODELS COMPARISON")
print("="*60)
interaction_models = [
    ("Model 1: Roll & Altitude (baseline)", model1),
    ("Model 6: Roll, Alt + Roll*Alt", model6),
    ("Model 7: Roll, Pitch + Roll*Pitch", model7),
    ("Model 8: Roll, Alt, Pitch + All 2-way", model8),
    ("Model 9: Roll, Alt, PixDist + Interactions", model9),
]

print(f"{'Model':<45} {'R²':<10} {'Adj R²':<10} {'AIC':<12}")
print("-" * 77)
for name, model in interaction_models:
    print(f"{name:<45} {model.rsquared:.4f}     {model.rsquared_adj:.4f}     {model.aic:<12.2f}")

# Find best interaction model
best_interaction_idx = np.argmax([m[1].rsquared_adj for m in interaction_models])
print(f"\nBest interaction model by Adjusted R²: {interaction_models[best_interaction_idx][0]}")

# ============== SIGNIFICANCE OF INTERACTION TERMS ==============
print("\n" + "="*60)
print("SIGNIFICANCE OF INTERACTION TERMS")
print("="*60)
print("(* p<0.05, ** p<0.01, *** p<0.001)")
print("\nModel 6 - Roll*Altitude interaction:")
print(f"  p-value: {model6.pvalues[3]:.4f}", "- SIGNIFICANT" if model6.pvalues[3] < 0.05 else "- Not significant")

print("\nModel 7 - Roll*Pitch interaction:")
print(f"  p-value: {model7.pvalues[3]:.4f}", "- SIGNIFICANT" if model7.pvalues[3] < 0.05 else "- Not significant")

print("\nModel 8 - All 2-way interactions:")
sig_roll_alt = "- SIGNIFICANT" if model8.pvalues[4] < 0.05 else "- Not significant"
sig_roll_pitch = "- SIGNIFICANT" if model8.pvalues[5] < 0.05 else "- Not significant"
sig_alt_pitch = "- SIGNIFICANT" if model8.pvalues[6] < 0.05 else "- Not significant"
print(f"  Roll*Altitude p-value: {model8.pvalues[4]:.4f} {sig_roll_alt}")
print(f"  Roll*Pitch p-value: {model8.pvalues[5]:.4f} {sig_roll_pitch}")
print(f"  Altitude*Pitch p-value: {model8.pvalues[6]:.4f} {sig_alt_pitch}")

# ============== BEST OVERALL MODEL ==============
print("\n" + "="*60)
print("BEST OVERALL MODEL (Including Interactions)")
print("="*60)
all_models = models + interaction_models[1:]  # Skip duplicate baseline
best_overall_idx = np.argmax([m[1].rsquared_adj for m in all_models])
print(f"Best model by Adjusted R²: {all_models[best_overall_idx][0]}")
print("\nDetailed Summary:")
print(all_models[best_overall_idx][1].summary())

# ============================================================================
# ADVANCED ANALYSIS: Centering, Scaling, Diagnostics, CV, and Ridge Regression
# ============================================================================

print("\n" + "="*60)
print("ADVANCED ANALYSIS")
print("="*60)

# ============== 1. CENTER AND SCALE PREDICTORS ==============
print("\n--- 1. Centered & Scaled Model 9 (Roll, Alt, PixelDist + Interactions) ---")

# Get frame numbers for residual analysis
frame_numbers = np.array([vectors[vec_idx]["frame_number"] for vec_idx in vectors])

# Scale the main predictors
scaler = StandardScaler()
X_main_scaled = scaler.fit_transform(np.column_stack((roll_vals, alt_vals, pixel_dist_vals)))
roll_scaled = X_main_scaled[:, 0]
alt_scaled = X_main_scaled[:, 1]
pixdist_scaled = X_main_scaled[:, 2]

# Create scaled interaction terms
roll_alt_scaled = roll_scaled * alt_scaled
roll_pixdist_scaled = roll_scaled * pixdist_scaled
alt_pixdist_scaled = alt_scaled * pixdist_scaled

# Build scaled Model 9
X9_scaled = np.column_stack(
    (
        roll_scaled,
        alt_scaled,
        pixdist_scaled,
        roll_alt_scaled,
        roll_pixdist_scaled,
        alt_pixdist_scaled,
    )
)
X9_scaled_const = sm.add_constant(X9_scaled)
model9_scaled = sm.OLS(error_vals, X9_scaled_const).fit()

print(f"R-squared: {model9_scaled.rsquared:.4f}, Adj R-squared: {model9_scaled.rsquared_adj:.4f}")
print(f"Condition Number: {model9_scaled.condition_number:.2f}")
print("\nCompare to unscaled Model 9 condition number: {:.2f}".format(model9.condition_number))
print("\nCoefficients (Standardized):")
var_names_scaled = ['Intercept', 'Roll(s)', 'Alt(s)', 'PixDist(s)', 'Roll*Alt(s)', 'Roll*PixDist(s)', 'Alt*PixDist(s)']
for i, name in enumerate(var_names_scaled):
    if model9_scaled.pvalues[i] < 0.001:
        sig = "***"
    elif model9_scaled.pvalues[i] < 0.01:
        sig = "**"
    elif model9_scaled.pvalues[i] < 0.05:
        sig = "*"
    else:
        sig = ""
    print(f"  {name}: {model9_scaled.params[i]:.4f} (p={model9_scaled.pvalues[i]:.4f}) {sig}")

print(model9_scaled.summary())

# ============== 2. DIAGNOSTIC PLOTS ==============
print("\n--- 2. Generating Diagnostic Plots ---")

# Get predictions and residuals from scaled model
y_pred_model9 = model9_scaled.predict(X9_scaled_const)
residuals_model9 = error_vals - y_pred_model9

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: Predicted vs Actual
ax1 = axes[0, 0]
ax1.scatter(y_pred_model9, error_vals, alpha=0.7, edgecolors='black')
ax1.plot([error_vals.min(), error_vals.max()], [error_vals.min(), error_vals.max()],
         'r--', lw=2, label='Perfect Prediction')
ax1.set_xlabel('Predicted Error (m)')
ax1.set_ylabel('Actual Error (m)')
ax1.set_title('Predicted vs Actual Error')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Residuals vs Frame Number (check for drift)
ax2 = axes[0, 1]
ax2.scatter(frame_numbers, residuals_model9, alpha=0.7, edgecolors='black')
ax2.axhline(y=0, color='red', linestyle='--', lw=2)
ax2.set_xlabel('Frame Number')
ax2.set_ylabel('Residual (m)')
ax2.set_title('Residuals vs Frame Number (Check for Drift)')
ax2.grid(True, alpha=0.3)

# Add trend line to residuals vs frame
z = np.polyfit(frame_numbers, residuals_model9, 1)
p = np.poly1d(z)
ax2.plot(np.sort(frame_numbers), p(np.sort(frame_numbers)), "g-", lw=2, label=f'Trend (slope={z[0]:.4f})')
ax2.legend()

# Plot 3: Residuals vs Fitted Values
ax3 = axes[1, 0]
ax3.scatter(y_pred_model9, residuals_model9, alpha=0.7, edgecolors='black')
ax3.axhline(y=0, color='red', linestyle='--', lw=2)
ax3.set_xlabel('Fitted Values (m)')
ax3.set_ylabel('Residuals (m)')
ax3.set_title('Residuals vs Fitted Values')
ax3.grid(True, alpha=0.3)

# Plot 4: Q-Q Plot for normality of residuals
ax4 = axes[1, 1]
stats.probplot(residuals_model9, dist="norm", plot=ax4)
ax4.set_title('Q-Q Plot (Residual Normality)')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.suptitle('Model 9 (Scaled) Diagnostic Plots', y=1.02, fontsize=14)
plt.show()

# Check for time drift significance
drift_corr, drift_p = stats.pearsonr(frame_numbers, residuals_model9)
print("\nResidual Drift Analysis:")
print(f"  Correlation with frame number: {drift_corr:.4f}")
print(f"  P-value: {drift_p:.4f}")
if drift_p < 0.05:
    print("  WARNING: Significant drift detected! Consider adding frame/time as predictor.")
else:
    print("  No significant drift detected.")

# ============== 3. CROSS-VALIDATION ==============
print("\n--- 3. Cross-Validation (5-Fold) ---")

# Prepare data for sklearn
X_cv = X9_scaled  # Without constant (sklearn adds it)

# 5-Fold Cross-Validation with OLS-equivalent (Ridge with alpha=0)
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

# Manual CV to get RMSE for each fold
cv_rmse_scores = []
cv_r2_scores = []

for fold, (train_idx, test_idx) in enumerate(kfold.split(X_cv)):
    X_train, X_test = X_cv[train_idx], X_cv[test_idx]
    y_train, y_test = error_vals[train_idx], error_vals[test_idx]

    # Fit OLS on training
    X_train_const = sm.add_constant(X_train)
    X_test_const = sm.add_constant(X_test)
    model_cv = sm.OLS(y_train, X_train_const).fit()

    # Predict on test
    y_pred_cv = model_cv.predict(X_test_const)

    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_cv))
    r2 = r2_score(y_test, y_pred_cv)

    cv_rmse_scores.append(rmse)
    cv_r2_scores.append(r2)
    print(f"  Fold {fold+1}: RMSE = {rmse:.4f} m, R² = {r2:.4f}")

print("\nCross-Validation Summary:")
print(f"  Mean RMSE: {np.mean(cv_rmse_scores):.4f} m (±{np.std(cv_rmse_scores):.4f})")
print(f"  Mean R²: {np.mean(cv_r2_scores):.4f} (±{np.std(cv_r2_scores):.4f})")
print(f"  In-sample R²: {model9_scaled.rsquared:.4f}")

if np.mean(cv_r2_scores) < model9_scaled.rsquared - 0.1:
    print("  WARNING: Large gap between in-sample and CV R² suggests overfitting!")
else:
    print("  Model appears to generalize reasonably well.")

# ============== 4. RIDGE REGRESSION ==============
print("\n--- 4. Ridge Regression (Handles Multicollinearity) ---")

# Use RidgeCV to find optimal alpha
alphas = np.logspace(-3, 3, 100)
ridge_cv = RidgeCV(alphas=alphas, cv=5, scoring='neg_mean_squared_error')
ridge_cv.fit(X_cv, error_vals)

print(f"Optimal alpha (regularization): {ridge_cv.alpha_:.4f}")

# Fit final Ridge model with optimal alpha
ridge_model = Ridge(alpha=ridge_cv.alpha_)
ridge_model.fit(X_cv, error_vals)

# Predictions
y_pred_ridge = ridge_model.predict(X_cv)
ridge_rmse = np.sqrt(mean_squared_error(error_vals, y_pred_ridge))
ridge_r2 = r2_score(error_vals, y_pred_ridge)

print(f"Ridge R²: {ridge_r2:.4f}")
print(f"Ridge RMSE: {ridge_rmse:.4f} m")

print("\nRidge Coefficients (Standardized):")
ridge_var_names = ['Roll(s)', 'Alt(s)', 'PixDist(s)', 'Roll*Alt(s)', 'Roll*PixDist(s)', 'Alt*PixDist(s)']
for name, coef in zip(ridge_var_names, ridge_model.coef_):
    print(f"  {name}: {coef:.4f}")
print(f"  Intercept: {ridge_model.intercept_:.4f}")

# Cross-validate Ridge
ridge_cv_scores = cross_val_score(Ridge(alpha=ridge_cv.alpha_), X_cv, error_vals,
                                   cv=5, scoring='neg_root_mean_squared_error')
ridge_cv_rmse = -ridge_cv_scores.mean()
ridge_cv_rmse_std = ridge_cv_scores.std()

print(f"\nRidge 5-Fold CV RMSE: {ridge_cv_rmse:.4f} m (±{ridge_cv_rmse_std:.4f})")

# ============== 5. MODEL COMPARISON SUMMARY ==============
print("\n" + "="*60)
print("FINAL MODEL COMPARISON")
print("="*60)

print(f"{'Model':<35} {'In-Sample R²':<15} {'CV RMSE':<15}")
print("-" * 65)
print(f"{'OLS Model 9 (Scaled)':<35} {model9_scaled.rsquared:.4f}          {np.mean(cv_rmse_scores):.4f} m")
print(f"{'Ridge Model 9':<35} {ridge_r2:.4f}          {ridge_cv_rmse:.4f} m")

# Plot comparison of OLS vs Ridge predictions
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax1 = axes[0]
ax1.scatter(error_vals, y_pred_model9, alpha=0.7, label='OLS Predictions', edgecolors='black')
ax1.scatter(error_vals, y_pred_ridge, alpha=0.7, label='Ridge Predictions', marker='s', edgecolors='black')
ax1.plot([error_vals.min(), error_vals.max()], [error_vals.min(), error_vals.max()],
         'r--', lw=2, label='Perfect')
ax1.set_xlabel('Actual Error (m)')
ax1.set_ylabel('Predicted Error (m)')
ax1.set_title('OLS vs Ridge Predictions')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2 = axes[1]
ax2.bar(['OLS (Scaled)', 'Ridge'], [np.mean(cv_rmse_scores), ridge_cv_rmse],
        yerr=[np.std(cv_rmse_scores), ridge_cv_rmse_std], capsize=5, color=['steelblue', 'coral'])
ax2.set_ylabel('Cross-Validated RMSE (m)')
ax2.set_title('Model Comparison: CV RMSE')
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("RECOMMENDATION")
print("="*60)
if ridge_cv_rmse < np.mean(cv_rmse_scores):
    print("Ridge regression has lower CV RMSE - recommended for prediction.")
    print(f"Expected prediction error: ~{ridge_cv_rmse:.2f} meters")
else:
    print("OLS has lower CV RMSE - Ridge regularization not needed.")
    print(f"Expected prediction error: ~{np.mean(cv_rmse_scores):.2f} meters")

# ============================================================================
# EXPORT ALL DATA TO CSV
# ============================================================================

print("\n" + "="*60)
print("EXPORTING DATA TO CSV")
print("="*60)

# Build comprehensive data rows
export_data = []

for vec_idx in vectors:
    vec = vectors[vec_idx]

    # Raw values from vectors.json
    frame_number = vec["frame_number"]
    plane_lat = vec["latitude"]
    plane_lon = vec["longitude"]
    plane_alt_raw = vec["altitude"]
    plane_alt_adjusted = plane_alt_raw - 11.0
    vector_x = vec["vector_x"]
    vector_y = vec["vector_y"]
    vector_z = vec["vector_z"]
    pixel_x = vec["pixel_x"]
    pixel_y = vec["pixel_y"]
    bank_angle = vec["bank_angle"]
    pitch = vec["pitch"]
    heading = vec["heading"]
    area = vec["area"]
    vertices = vec["vertices"]
    circularity = vec["circularity"]
    aspect_ratio = vec["aspect_ratio"]
    extent = vec["extent"]
    solidity = vec["solidity"]

    # Computed values
    predicted_lat, predicted_lon = intercept(vector_x, vector_y, vector_z, plane_lat, plane_lon, plane_alt_adjusted)
    predicted_coords = (predicted_lat, predicted_lon)
    target_distance, closest_target = distance_to_closest_target(predicted_coords)

    # Closest target info
    target_lat = closest_target["latitude"]
    target_lon = closest_target["longitude"]
    target_name = closest_target.get("name", "unknown")

    # Plane distance from target
    plane_distance_to_target = geodesic((plane_lat, plane_lon), (target_lat, target_lon)).meters

    # Pixel distance from center
    dist_from_center_x = pixel_x - mid_x
    dist_from_center_y = pixel_y - mid_y
    pixel_dist_from_center = ((dist_from_center_x)**2 + (dist_from_center_y)**2)**0.5

    # Absolute values used in models
    abs_bank_angle = abs(bank_angle)
    abs_pitch = abs(pitch)

    # Interaction terms (unscaled)
    roll_alt_interact = abs_bank_angle * plane_alt_adjusted
    roll_pitch_interact = abs_bank_angle * abs_pitch
    alt_pitch_interact = plane_alt_adjusted * abs_pitch
    roll_pixdist_interact = abs_bank_angle * pixel_dist_from_center
    alt_pixdist_interact = plane_alt_adjusted * pixel_dist_from_center

    export_data.append({
        "vec_idx": vec_idx,
        "frame_number": frame_number,
        "plane_lat": plane_lat,
        "plane_lon": plane_lon,
        "plane_alt_raw": plane_alt_raw,
        "plane_alt_adjusted": plane_alt_adjusted,
        "vector_x": vector_x,
        "vector_y": vector_y,
        "vector_z": vector_z,
        "pixel_x": pixel_x,
        "pixel_y": pixel_y,
        "pixel_dist_from_center_x": dist_from_center_x,
        "pixel_dist_from_center_y": dist_from_center_y,
        "pixel_dist_from_center": pixel_dist_from_center,
        "bank_angle": bank_angle,
        "abs_bank_angle": abs_bank_angle,
        "pitch": pitch,
        "abs_pitch": abs_pitch,
        "heading": heading,
        "area": area,
        "vertices": vertices,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "extent": extent,
        "solidity": solidity,
        "predicted_lat": predicted_lat,
        "predicted_lon": predicted_lon,
        "target_lat": target_lat,
        "target_lon": target_lon,
        "target_name": target_name,
        "error_meters": target_distance,
        "plane_distance_to_target_meters": plane_distance_to_target,
        "roll_alt_interaction": roll_alt_interact,
        "roll_pitch_interaction": roll_pitch_interact,
        "alt_pitch_interaction": alt_pitch_interact,
        "roll_pixdist_interaction": roll_pixdist_interact,
        "alt_pixdist_interaction": alt_pixdist_interact
    })

# Write to CSV
csv_filename = "error_analysis_data.csv"
fieldnames = list(export_data[0].keys())

with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(export_data)

print(f"Exported {len(export_data)} rows to '{csv_filename}'")
print(f"Columns: {len(fieldnames)}")
print("\nColumn names:")
for col in fieldnames:
    print(f"  - {col}")

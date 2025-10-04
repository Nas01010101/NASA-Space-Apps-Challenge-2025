# 📊 Exoplanet Feature Guide

## What Features Does the Model Use?

Our XGBoost classifier uses **9 key measurements** from NASA's Kepler Space Telescope to distinguish confirmed exoplanets from false positives.

---

## 🌟 Transit Measurements

These measure what happens when a planet crosses in front of its star:

### 1. Orbital Period (days)
- **Technical Name:** `koi_period`
- **What it means:** How long the planet takes to complete one orbit around its star
- **Example:** Earth = 365 days
- **Why it matters:** Real exoplanets follow predictable orbital mechanics

### 2. Transit Depth (parts per million)
- **Technical Name:** `koi_depth`
- **What it means:** How much the star's brightness dims when the planet passes in front
- **Example:** Jupiter blocking the Sun would cause ~1% dimming (10,000 ppm)
- **Why it matters:** Larger planets block more light; helps estimate planet size

### 3. Transit Duration (hours)
- **Technical Name:** `koi_duration`
- **What it means:** How long the planet takes to cross the star's disk
- **Example:** Earth's transit across the Sun takes ~13 hours
- **Why it matters:** Duration depends on planet's orbital speed and star's size

### 4. Signal-to-Noise Ratio
- **Technical Name:** `koi_model_snr`
- **What it means:** How strong/clear the detection signal is compared to background noise
- **Example:** SNR > 10 = high confidence, SNR < 5 = uncertain
- **Why it matters:** Higher SNR = more reliable detection

---

## ⭐ Star Properties

Properties of the host star:

### 5. Stellar Temperature (Kelvin)
- **Technical Name:** `koi_steff`
- **What it means:** Surface temperature of the star
- **Example:** Our Sun = 5,778 K
- **Why it matters:** Affects planet's temperature and false positive likelihood

### 6. Stellar Radius (solar radii)
- **Technical Name:** `koi_srad`
- **What it means:** Size of the star compared to our Sun
- **Example:** 1.0 = same size as Sun, 2.0 = twice as large
- **Why it matters:** Larger stars produce different transit signatures

---

## 🪐 Planet Properties

Properties of the candidate planet:

### 7. Planet Radius (Earth radii)
- **Technical Name:** `koi_prad`
- **What it means:** Estimated size of the planet
- **Example:** 1.0 = Earth-sized, 11.0 = Jupiter-sized
- **Why it matters:** Derived from transit depth and star size

### 8. Planet Temperature (Kelvin)
- **Technical Name:** `koi_teq`
- **What it means:** Estimated equilibrium temperature of the planet
- **Example:** Earth = 288 K (15°C)
- **Why it matters:** Indicates habitability potential

### 9. Insolation Flux (Earth flux)
- **Technical Name:** `koi_insol`
- **What it means:** Amount of stellar energy the planet receives compared to Earth
- **Example:** 1.0 = same as Earth, 4.0 = 4× more (like Mercury)
- **Why it matters:** Determines planet's temperature and atmosphere

---

## 🎯 How the Model Uses These Features

### Feature Importance Ranking (typical):
1. **Signal-to-Noise Ratio** - Most important; separates real signals from noise
2. **Transit Depth** - Key indicator of planet size
3. **Orbital Period** - Validates Kepler's laws
4. **Planet Radius** - Distinguishes planets from stars
5. **Stellar Temperature** - Context for false positives

### Common False Positive Patterns:
- **Binary Stars:** Wrong period, anomalous depth
- **Background Eclipsing Binaries:** Low SNR, inconsistent properties
- **Stellar Noise:** Irregular patterns, low SNR
- **Instrumental Artifacts:** Unphysical parameter combinations

### Real Exoplanet Patterns:
- **Consistent Measurements:** All features align with physics
- **High SNR:** Clear, repeatable signal
- **Physical Relationships:** Period, size, temperature all make sense together
- **Stable Parameters:** Values don't change between transits

---

## 📈 Typical Ranges

| Feature | False Positives | Confirmed Exoplanets |
|---------|----------------|---------------------|
| Period | Often < 1 day or > 500 days | 1-400 days (mostly) |
| Depth | Very small or very large | 10-10,000 ppm |
| SNR | Usually < 20 | Usually > 20 |
| Planet Radius | Often > 20 R⊕ | 0.5-20 R⊕ |

---

## 💡 Quick Reference for Predictions

When making predictions, think about:

✅ **Likely Real Exoplanet:**
- SNR > 50
- Period: 2-400 days
- Depth: 100-5,000 ppm
- Planet radius: 1-15 Earth radii
- All values physically consistent

❌ **Likely False Positive:**
- SNR < 15
- Extreme values (period < 0.5 days or > 500 days)
- Planet radius > 25 Earth radii
- Inconsistent temperature/flux values

---

## 🎓 Learn More

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [Kepler Mission Overview](https://www.nasa.gov/mission_pages/kepler/overview/index.html)
- [Transit Method Explanation](https://exoplanets.nasa.gov/alien-worlds/ways-to-find-a-planet/)

---

*Generated for NASA Space Apps Challenge 2025 - Exoplanet-AI Project*


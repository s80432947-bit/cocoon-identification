Cocoon AI Android project

Build:
1. Install Android Studio (with Android SDK 35).
2. Open this folder as a project.
3. Allow Gradle sync and dependency downloads.
4. Connect an Android phone or choose Build > Build Bundle(s) / APK(s) > Build APK(s).

APK output after a successful build:
app/build/outputs/apk/debug/app-debug.apk

Included:
- Your supplied TensorFlow Lite model and class_names.json
- Photo selection and on-device inference
- Six class daily manual counters
- Save prediction to daily counter
- Pie chart and bar chart

Important:
- The model input is read dynamically from the TFLite tensor. This starter assumes RGB image values normalized to 0..1 for float models.
- Validate input normalization, output ordering, and prediction confidence against your original Colab notebook before field use.
- Daily history is currently stored for the current date only; add a database/export module for long-term multi-day records.
